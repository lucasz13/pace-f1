"""Lap cleaning: quality flags per study design §3.6.

Nothing is deleted — every rule adds a flag, and `is_valid_for_pace` is the
conjunction used by pace fitting. Robust outlier filtering runs only on laps
that already pass the domain flags, as the design requires. Also derives the
stint and pit_event tables.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pace_f1.settings import SILVER_DIR

# TrackStatus is a concatenation of digit codes: 1 green, 2 yellow, 4 SC,
# 5 red, 6 VSC deployed, 7 VSC ending.
_NON_GREEN = tuple("24567")

# Wet-session thresholds (see add_quality_flags for why tyre choice leads).
WET_COMPOUND_SHARE = 0.10   # share of laps on INTERMEDIATE/WET
SUSTAINED_RAIN_FRAC = 0.20  # share of weather samples reporting rainfall

FLAG_COLS = [
    "flag_first_lap",
    "flag_not_green",
    "flag_deleted",
    "flag_inaccurate",
    "flag_pit_in",
    "flag_pit_out",
    "flag_missing_time",
    "flag_missing_compound",
    "flag_wet_compound",
    "flag_outlier",
    "flag_time_anomaly",
]


# Pre-2019 Pirelli slick names, softest first; per event the three nominated
# slicks map onto the relative SOFT/MEDIUM/HARD scheme (§3.6).
_SLICK_SOFTNESS = [
    "HYPERSOFT", "ULTRASOFT", "SUPERSOFT", "SOFT", "MEDIUM", "HARD", "SUPERHARD"
]


def normalize_compounds(laps: pd.DataFrame) -> pd.DataFrame:
    laps = laps.copy()
    laps["compound_source"] = laps["compound"]
    laps["compound"] = (
        laps["compound"].replace(
            {"": None, "None": None, "nan": None, "TEST": "TEST_UNKNOWN"}
        )
    )
    legacy_mask = laps["compound"].isin(["HYPERSOFT", "ULTRASOFT", "SUPERSOFT"])
    legacy_events = laps.loc[legacy_mask, ["year", "round"]].drop_duplicates()
    for _, ev in legacy_events.iterrows():
        ev_mask = (laps["year"] == ev["year"]) & (laps["round"] == ev["round"])
        used = [
            c
            for c in _SLICK_SOFTNESS
            if c in set(laps.loc[ev_mask, "compound"].dropna())
        ]
        # softest nominated slick -> SOFT, hardest -> HARD, middle(s) -> MEDIUM
        mapping = {c: "MEDIUM" for c in used}
        if used:
            mapping[used[0]] = "SOFT"
            mapping[used[-1]] = "HARD"
        laps.loc[ev_mask, "compound"] = laps.loc[ev_mask, "compound"].replace(mapping)
    return laps


def add_quality_flags(laps: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    laps = laps.copy()
    ts = laps["track_status"].fillna("")
    laps["flag_first_lap"] = laps["lap_number"] == 1
    laps["flag_not_green"] = ts.apply(lambda s: any(c in s for c in _NON_GREEN))
    laps["flag_deleted"] = laps["deleted"]
    laps["flag_inaccurate"] = ~laps["is_accurate"]
    laps["flag_pit_in"] = laps["pit_in"]
    laps["flag_pit_out"] = laps["pit_out"]
    laps["flag_missing_time"] = laps["lap_time_s"].isna()
    laps["flag_missing_compound"] = (
        laps["compound"].isna() | laps["compound"].isin(["UNKNOWN", "TEST_UNKNOWN"])
    )
    laps["flag_wet_compound"] = laps["compound"].isin(["INTERMEDIATE", "WET"])

    # Session-level wet flag (§3.6). The FastF1 rainfall channel is a per-sample
    # boolean that cannot carry this decision alone: a single spurious sample
    # marked 26 of 183 races wet that ran start to finish on slicks, and some
    # readings are plainly faulty (2018 Spain reports rain in 79% of samples at
    # a 32 C track temperature). Tyre choice is the reliable signal — teams fit
    # intermediates/wets only when the track is genuinely wet — so wet-compound
    # share decides. Sustained rain corroborates, and stands in when compound
    # data is missing (2021 Spa: 3 laps, all UNKNOWN, 96% humidity at 15 C).
    skey = ["year", "round", "session_id"]
    rain_frac = (
        weather.assign(rain=weather["rainfall"].astype(bool))
        .groupby(skey)["rain"]
        .mean()
        .rename("session_rain_frac")
    )
    wet_share = (
        laps.groupby(skey)["flag_wet_compound"].mean().rename("session_wet_share")
    )
    unknown_share = (
        laps.groupby(skey)["flag_missing_compound"]
        .mean()
        .rename("session_unknown_compound_share")
    )
    laps = (
        laps.merge(rain_frac, on=skey, how="left")
        .merge(wet_share, on=skey, how="left")
        .merge(unknown_share, on=skey, how="left")
    )
    # positional arrays, not index-aligned Series: the merges above reset the
    # index and a silent misalignment would scramble the flag.
    rain_f = laps["session_rain_frac"].fillna(0.0).to_numpy()
    wet_s = laps["session_wet_share"].fillna(0.0).to_numpy()
    unknown_s = laps["session_unknown_compound_share"].fillna(0.0).to_numpy()
    sustained_rain = rain_f > SUSTAINED_RAIN_FRAC
    laps["is_wet_session"] = (
        (wet_s > WET_COMPOUND_SHARE)         # wets/inters actually fitted
        | (sustained_rain & (wet_s > 0.0))   # rain corroborated by tyre choice
        | (sustained_rain & (unknown_s > 0.5))  # no tyre evidence: trust the rain
    )

    # Non-monotonic session clock within a driver's session (red-flag restarts
    # can record a lap start earlier than the previous lap's end).
    laps = laps.sort_values(skey + ["driver_id", "lap_number"]).reset_index(drop=True)
    prev_end = laps.groupby(skey + ["driver_id"])["lap_end_session_s"].shift(1)
    laps["flag_time_anomaly"] = (
        laps["lap_start_session_s"].notna()
        & prev_end.notna()
        & (laps["lap_start_session_s"] < prev_end - 1.0)
    )

    # Robust outlier filter, applied only to laps passing the domain flags:
    # a lap is an outlier if slower than 1.30x the driver's clean median in
    # that session, or impossibly faster than 92% of the session-best clean lap.
    # NOTE: positional array, not an index-aligned Series — the merges below
    # reset the index and silent misalignment would scramble the flag.
    domain_ok = (
        ~laps[
            [c for c in FLAG_COLS if c not in ("flag_outlier", "flag_wet_compound")]
        ].any(axis=1)
    ).to_numpy()
    clean = laps[domain_ok & laps["lap_time_s"].notna()]
    drv_med = (
        clean.groupby(skey + ["driver_id"])["lap_time_s"]
        .median()
        .rename("_drv_median")
    )
    sess_best = clean.groupby(skey)["lap_time_s"].min().rename("_sess_best")
    laps = laps.merge(drv_med, on=skey + ["driver_id"], how="left").merge(
        sess_best, on=skey, how="left"
    )
    laps["flag_outlier"] = domain_ok & (
        (laps["lap_time_s"] > 1.30 * laps["_drv_median"])
        | (laps["lap_time_s"] < 0.92 * laps["_sess_best"])
    )
    laps = laps.drop(columns=["_drv_median", "_sess_best"])

    laps["is_green"] = ~laps["flag_not_green"]
    laps["is_first_lap"] = laps["flag_first_lap"]
    laps["is_valid_for_pace"] = ~laps[FLAG_COLS].any(axis=1)
    laps["quality_flags"] = _flag_lists(laps)
    return laps


def _flag_lists(laps: pd.DataFrame) -> pd.Series:
    mat = laps[FLAG_COLS].astype(bool).to_numpy()
    names = np.array([c.removeprefix("flag_") for c in FLAG_COLS])
    return pd.Series([list(names[row]) for row in mat], index=laps.index)


def build_stints(laps: pd.DataFrame) -> pd.DataFrame:
    key = ["year", "round", "session_id", "driver_id", "stint_id"]
    laps = laps[laps["stint_id"].notna()]
    g = laps.groupby(key)
    stints = g.agg(
        compound=("compound", lambda s: s.mode().iat[0] if not s.mode().empty else None),
        start_lap=("lap_number", "min"),
        end_lap=("lap_number", "max"),
        n_laps=("lap_number", "size"),
        n_valid_laps=("is_valid_for_pace", "sum"),
        tyre_life_start=("tyre_life", "min"),
    ).reset_index()
    valid = laps[laps["is_valid_for_pace"]]
    pace = (
        valid.groupby(key)["lap_time_s"].median().rename("median_valid_pace_s")
    )
    stints = stints.merge(pace, on=key, how="left")
    stints["n_valid_laps"] = stints["n_valid_laps"].astype(int)
    return stints


def build_pit_events(laps: pd.DataFrame) -> pd.DataFrame:
    """Pit events for race-type sessions. pit_lane_time_s = next-lap pit-out
    minus pit-in (includes the stop); stationary time needs OpenF1 enrichment.

    A pit-in on a driver's final recorded lap is a retirement entry, not a
    strategic stop (cross-source audit: 89/104 FastF1-vs-OpenF1 pit-count
    mismatches were retirements) and is excluded here."""
    races = laps[laps["session_id"].isin(["R", "S"])].sort_values(
        ["year", "round", "session_id", "driver_id", "lap_number"]
    )
    rows = []
    key = ["year", "round", "session_id", "driver_id"]
    for (year, rnd, sid, drv), g in races.groupby(key):
        g = g.reset_index(drop=True)
        stop_index = 0
        for i, lap in g.iterrows():
            if not lap["pit_in"]:
                continue
            nxt = g.iloc[i + 1] if i + 1 < len(g) else None
            if nxt is None:
                continue  # retirement entry: no further laps, not a strategic stop
            stop_index += 1
            pit_out_s = nxt["pit_out_session_s"] if nxt is not None else None
            lane_time = (
                pit_out_s - lap["pit_in_session_s"]
                if pit_out_s is not None and pd.notna(pit_out_s)
                and pd.notna(lap["pit_in_session_s"])
                else None
            )
            rows.append(
                {
                    "year": year,
                    "round": rnd,
                    "session_id": sid,
                    "driver_id": drv,
                    "stop_index": stop_index,
                    "lap_number": lap["lap_number"],
                    "pit_in_session_s": lap["pit_in_session_s"],
                    "pit_out_session_s": pit_out_s,
                    "pit_lane_time_s": lane_time,
                    "compound_before": lap["compound"],
                    "compound_after": nxt["compound"] if nxt is not None else None,
                }
            )
    return pd.DataFrame(rows)


def run_cleaning() -> dict:
    laps = pd.read_parquet(SILVER_DIR / "laps.parquet")
    weather = pd.read_parquet(SILVER_DIR / "weather.parquet")

    laps = normalize_compounds(laps)
    laps = add_quality_flags(laps, weather)
    laps.to_parquet(SILVER_DIR / "laps_clean.parquet", index=False)

    stints = build_stints(laps)
    stints.to_parquet(SILVER_DIR / "stints.parquet", index=False)

    pit_events = build_pit_events(laps)
    pit_events.to_parquet(SILVER_DIR / "pit_events.parquet", index=False)

    flag_summary = {c: int(laps[c].sum()) for c in FLAG_COLS}
    return {
        "lap_rows": len(laps),
        "valid_for_pace": int(laps["is_valid_for_pace"].sum()),
        "valid_share": round(float(laps["is_valid_for_pace"].mean()), 4),
        "stint_rows": len(stints),
        "pit_event_rows": len(pit_events),
        "flags": flag_summary,
    }
