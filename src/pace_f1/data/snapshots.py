"""Strict decision-time snapshots (README §7, gold zone).

One snapshot per (race, driver, lap): the belief state at the *start* of the
decision lap. The cutoff clock is session-relative seconds; a snapshot may only
contain information with timestamp <= cutoff, plus evidence from weekend
sessions that finished before the race. Every snapshot records
`max_feature_time_session_s`, the largest timestamp of any in-race feature it
consumed, so leakage is testable as a table-wide invariant.

v1 belief fields are empirical placeholders (running race pace, quali/FP
priors); the hierarchical Bayesian posterior replaces them under a new
observation_version. Tyre inventory is an approximation from observed fresh-set
usage against the standard 8/3/2 dry allocation.

Future outcomes (finish position, points) are intentionally NOT in this table;
they live in results.parquet and may only be joined by evaluation code.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from pace_f1.settings import GOLD_DIR, SILVER_DIR

OBSERVATION_VERSION = "v1-empirical"
DRY_ALLOCATION = {"SOFT": 8, "MEDIUM": 3, "HARD": 2}
MAX_NORMAL_PIT_LANE_S = 120.0
FP_SESSIONS = ("FP1", "FP2", "FP3")


def _deficit_pct(medians: pd.Series) -> pd.Series:
    return (medians / medians.min() - 1.0) * 100.0


def build_priors(laps: pd.DataFrame, stints: pd.DataFrame) -> pd.DataFrame:
    """Pre-race pace evidence per (year, round, driver): quali + FP long runs."""
    q = laps[
        (laps["session_id"] == "Q") & ~laps["deleted"] & laps["lap_time_s"].notna()
    ]
    quali = q.groupby(["year", "round", "driver_id"])["lap_time_s"].min().to_frame("best")
    quali["quali_deficit_pct"] = quali.groupby(["year", "round"])["best"].transform(
        _deficit_pct
    )

    fp = stints[
        stints["session_id"].isin(FP_SESSIONS) & (stints["n_valid_laps"] >= 5)
    ]
    drv = (
        fp.groupby(["year", "round", "driver_id"])["median_valid_pace_s"]
        .min()
        .to_frame("longrun")
    )
    drv["fp_longrun_deficit_pct"] = drv.groupby(["year", "round"])[
        "longrun"
    ].transform(_deficit_pct)

    out = quali[["quali_deficit_pct"]].join(
        drv[["fp_longrun_deficit_pct"]], how="outer"
    )
    return out.reset_index()


def build_pit_loss_priors(pit_events: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    """Pit-lane loss prior per (year, round): stats from the SAME circuit in
    EARLIER seasons only (information-consistent)."""
    ev = sessions[sessions["session_id"] == "R"][["year", "round", "event_name"]]
    pe = pit_events[pit_events["session_id"] == "R"].merge(
        ev, on=["year", "round"], how="left"
    )
    pe = pe[pe["pit_lane_time_s"].between(0, MAX_NORMAL_PIT_LANE_S)]

    rows = []
    global_median = pe["pit_lane_time_s"].median()
    global_sd = pe["pit_lane_time_s"].std()
    for _, event in ev.iterrows():
        hist = pe[
            (pe["event_name"] == event["event_name"]) & (pe["year"] < event["year"])
        ]["pit_lane_time_s"]
        rows.append(
            {
                "year": event["year"],
                "round": event["round"],
                "pit_loss_prior_median_s": (
                    hist.median() if len(hist) >= 5 else global_median
                ),
                "pit_loss_prior_sd_s": hist.std() if len(hist) >= 5 else global_sd,
                "pit_loss_prior_n": len(hist),
            }
        )
    return pd.DataFrame(rows)


def _fresh_sets_used(weekend_stints: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Per driver: fresh dry sets used across the weekend BEFORE the race."""
    pre = weekend_stints[
        (weekend_stints["session_id"] != "R")
        & weekend_stints["compound"].isin(DRY_ALLOCATION)
    ]
    used: dict[str, dict[str, int]] = {}
    for (drv, comp), grp in pre.groupby(["driver_id", "compound"]):
        n_fresh = int((grp["tyre_life_start"].fillna(1) <= 1).sum())
        used.setdefault(drv, {})[comp] = n_fresh
    return used


def _race_snapshots(
    race: pd.DataFrame,
    grid: pd.DataFrame,
    priors: pd.DataFrame,
    pit_prior: pd.Series,
    pre_race_sets_used: dict[str, dict[str, int]],
) -> list[dict]:
    year, rnd = race["year"].iat[0], race["round"].iat[0]
    event_id = f"{year}_{rnd:02d}"
    is_wet = bool(race["is_wet_session"].iat[0])

    race = race.sort_values(["driver_id", "lap_number"])
    grid_map = grid.set_index("driver_id")["grid_position"].to_dict()
    prior_map = priors.set_index("driver_id")[
        ["quali_deficit_pct", "fp_longrun_deficit_pct"]
    ].to_dict("index")

    # per-driver lap arrays
    drivers: dict[str, pd.DataFrame] = {
        d: g.reset_index(drop=True) for d, g in race.groupby("driver_id")
    }
    lap1_pos = {
        d: g.loc[g["lap_number"] == 1, "position"].max() for d, g in drivers.items()
    }
    # rival lookup arrays: completed-lap end times per driver
    rival_ends = {
        d: g["lap_end_session_s"].to_numpy() for d, g in drivers.items()
    }

    snapshots = []
    for drv, g in drivers.items():
        n = len(g)
        valid = g["is_valid_for_pace"].to_numpy()
        times = g["lap_time_s"].to_numpy()
        for i in range(1, n):  # decision laps start at lap 2 (lap-1 adjustment)
            lap = g.iloc[i]
            prev = g.iloc[i - 1]
            cutoff = lap["lap_start_session_s"]
            if pd.isna(cutoff):
                continue

            hist_valid = valid[:i] & ~np.isnan(times[:i])
            pace_laps = times[:i][hist_valid]
            max_feature_t = float(np.nanmax(g["lap_end_session_s"].to_numpy()[:i]))
            if max_feature_t > cutoff:
                # non-monotonic source clock (red-flag restart); no consistent
                # cutoff can be constructed for this decision lap
                continue

            # rivals: last fully-completed lap before this cutoff
            rivals = {}
            for rdrv, rg in drivers.items():
                if rdrv == drv:
                    continue
                k = int(np.searchsorted(rival_ends[rdrv], cutoff, side="right"))
                if k == 0:
                    continue
                rlap = rg.iloc[k - 1]
                rivals[rdrv] = {
                    "laps_done": int(rlap["lap_number"]),
                    "position": None
                    if pd.isna(rlap["position"])
                    else int(rlap["position"]),
                    "compound": rlap["compound"],
                    "tyre_age": None
                    if pd.isna(rlap["tyre_life"])
                    else float(rlap["tyre_life"]),
                }

            # approximate remaining fresh dry sets
            pre_used = pre_race_sets_used.get(drv, {})
            race_stints = g.iloc[:i].drop_duplicates("stint_id")
            inventory = {}
            for comp, alloc in DRY_ALLOCATION.items():
                in_race = int(
                    (
                        (race_stints["compound"] == comp)
                        & (race_stints["tyre_life"].fillna(1) <= 1)
                    ).sum()
                )
                inventory[comp] = max(alloc - pre_used.get(comp, 0) - in_race, 0)
            legal = ["STAY_OUT"] + [
                f"PIT_{c}" for c, left in inventory.items() if left > 0
            ]

            if lap["pit_in"] and i + 1 < n:
                actual = f"PIT_{g.iloc[i + 1]['compound']}"
            elif lap["pit_in"]:
                # pit-in with no further laps = retirement entry, not a
                # strategic decision; emit no behavior snapshot for it
                continue
            else:
                actual = "STAY_OUT"

            p = prior_map.get(drv, {})
            snapshots.append(
                {
                    "event_id": event_id,
                    "year": year,
                    "round": rnd,
                    "driver_id": drv,
                    "decision_lap": int(lap["lap_number"]),
                    "decision_time_session_s": float(cutoff),
                    "observation_version": OBSERVATION_VERSION,
                    "grid_position": grid_map.get(drv),
                    "lap1_position": None
                    if pd.isna(lap1_pos.get(drv))
                    else int(lap1_pos[drv]),
                    "current_position": None
                    if pd.isna(prev["position"])
                    else int(prev["position"]),
                    "current_compound": prev["compound"],
                    "tyre_age_laps": None
                    if pd.isna(prev["tyre_life"])
                    else float(prev["tyre_life"]),
                    "stint_index": None
                    if pd.isna(prev["stint_id"])
                    else int(prev["stint_id"]),
                    "n_pit_stops_so_far": int(g.iloc[:i]["pit_in"].sum()),
                    "race_valid_laps_so_far": int(hist_valid.sum()),
                    "race_pace_mean_s": (
                        float(np.mean(pace_laps)) if len(pace_laps) >= 3 else None
                    ),
                    "race_pace_sd_s": (
                        float(np.std(pace_laps, ddof=1))
                        if len(pace_laps) >= 3
                        else None
                    ),
                    "pace_prior_quali_deficit_pct": p.get("quali_deficit_pct"),
                    "pace_prior_fp_longrun_deficit_pct": p.get(
                        "fp_longrun_deficit_pct"
                    ),
                    "pit_loss_prior_median_s": pit_prior["pit_loss_prior_median_s"],
                    "pit_loss_prior_sd_s": pit_prior["pit_loss_prior_sd_s"],
                    "track_status_prev_lap": prev["track_status"],
                    "is_wet_session": is_wet,
                    "remaining_inventory_json": json.dumps(inventory),
                    "legal_actions_json": json.dumps(legal),
                    "rival_states_json": json.dumps(rivals),
                    "actual_action": actual,
                    "max_feature_time_session_s": max_feature_t,
                }
            )
    return snapshots


def build_snapshots(years: list[int] | None = None) -> dict:
    laps = pd.read_parquet(SILVER_DIR / "laps_clean.parquet")
    stints = pd.read_parquet(SILVER_DIR / "stints.parquet")
    results = pd.read_parquet(SILVER_DIR / "results.parquet")
    sessions = pd.read_parquet(SILVER_DIR / "sessions.parquet")
    pit_events = pd.read_parquet(SILVER_DIR / "pit_events.parquet")

    priors = build_priors(laps, stints)
    pit_priors = build_pit_loss_priors(pit_events, sessions).set_index(
        ["year", "round"]
    )

    races = sessions[sessions["session_id"] == "R"][["year", "round"]]
    if years:
        races = races[races["year"].isin(years)]

    all_rows: list[dict] = []
    for _, ev in races.iterrows():
        year, rnd = ev["year"], ev["round"]
        race = laps[
            (laps["year"] == year)
            & (laps["round"] == rnd)
            & (laps["session_id"] == "R")
        ]
        if race.empty:
            continue
        weekend_stints = stints[(stints["year"] == year) & (stints["round"] == rnd)]
        grid = results[
            (results["year"] == year)
            & (results["round"] == rnd)
            & (results["session_id"] == "R")
        ]
        ev_priors = priors[(priors["year"] == year) & (priors["round"] == rnd)]
        all_rows.extend(
            _race_snapshots(
                race,
                grid,
                ev_priors,
                pit_priors.loc[(year, rnd)],
                _fresh_sets_used(weekend_stints),
            )
        )

    df = pd.DataFrame(all_rows)
    GOLD_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(GOLD_DIR / "decision_snapshots.parquet", index=False)
    leak = (df["max_feature_time_session_s"] > df["decision_time_session_s"]).sum()
    return {
        "snapshots": len(df),
        "races": int(races.shape[0]),
        "leakage_violations": int(leak),
    }
