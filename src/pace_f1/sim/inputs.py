"""Build simulator inputs for one race from silver tables + posterior artifacts.

Pace/degradation/base/fuel/noise come from the per-season Bayesian fits
(`artifacts/pace_models/bayes_v1_<year>`). Event/driver/compound indices are
recovered by re-running the fit's deterministic data preparation on the
unchanged laps_clean table. Pit loss uses same-circuit prior seasons (falls
back to global); SC and retirement hazards are global estimates from the
training years.
"""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
import pandas as pd

from pace_f1.pace.bayesian_ssm import DRY, prepare_data
from pace_f1.settings import ARTIFACT_DIR, SILVER_DIR
from pace_f1.sim.state import CarInputs, RaceInputs, Strategy

DEFAULT_ALLOCATION = {"SOFT": 8, "MEDIUM": 3, "HARD": 2}

# Which per-season pace-model generation to consume. v2 is the post-wet-flag-fix
# scope (27 races that ran entirely on slicks were previously excluded as wet).
# v3 = monotone compound wear (D-65). Overridable per run so a comparison can
# hold every other input fixed; the pool cache is keyed by it (rl/sampler.py).
PACE_MODEL_VERSION = os.environ.get("PACE_MODEL_VERSION", "v2")


def _check_index_map(model_dir, prep) -> None:
    """Fail loudly if a fit's index map disagrees with freshly prepared data.

    `prepare_data` re-derives de_idx/ec_idx/ev_idx by factorizing the current
    laps_clean table, so a posterior fitted on a DIFFERENT laps_clean would be
    indexed with silently wrong drivers and compounds. The fit writes its own
    index_map.parquet; this compares the two and refuses to mix generations.
    """
    path = model_dir / "index_map.parquet"
    if not path.exists():
        return  # pre-v2 fits without an index map: nothing to check against
    saved = pd.read_parquet(path)
    fresh = (
        prep["df"][["event", "driver_id", "de_idx", "ec_idx", "ev_idx"]]
        .drop_duplicates()
    )
    key = ["event", "driver_id"]
    merged = saved.merge(fresh, on=key, how="outer", suffixes=("_saved", "_fresh"))
    bad_de = merged["de_idx_saved"].to_numpy() != merged["de_idx_fresh"].to_numpy()
    bad_ev = merged["ev_idx_saved"].to_numpy() != merged["ev_idx_fresh"].to_numpy()
    if bad_de.any() or bad_ev.any():
        raise RuntimeError(
            f"{model_dir.name}: index map disagrees with current laps_clean "
            f"({int(bad_de.sum())} driver-event and {int(bad_ev.sum())} event "
            "mismatches). The pace model was fitted on a different cleaned "
            "table — refit it before running the simulator."
        )


@lru_cache(maxsize=16)
def _season(year: int, version: str = PACE_MODEL_VERSION):
    model_dir = ARTIFACT_DIR / "pace_models" / f"bayes_{version}_{year}"
    post = np.load(model_dir / "posterior_samples.npz")
    prep = prepare_data([year])
    _check_index_map(model_dir, prep)
    return post, prep


@lru_cache(maxsize=1)
def global_hazards(train_until: int = 2023) -> dict:
    laps = pd.read_parquet(SILVER_DIR / "laps_clean.parquet")
    races = laps[(laps["session_id"] == "R") & (laps["year"] <= train_until)]
    per_lap = races.groupby(["year", "round", "lap_number"])["track_status"].agg(
        lambda s: "".join(s.fillna(""))
    )
    is_sc = per_lap.str.contains("4")
    starts = (is_sc & ~is_sc.groupby(level=[0, 1]).shift(1, fill_value=False)).groupby(
        level=[0, 1]
    ).sum()
    durations = is_sc.groupby(level=[0, 1]).sum()
    n_laps = per_lap.groupby(level=[0, 1]).size()

    results = pd.read_parquet(SILVER_DIR / "results.parquet")
    res = results[(results["session_id"] == "R") & (results["year"] <= train_until)]
    dnf = res["status"].fillna("").str.contains("Finished|Lap", regex=True) == False
    dnf_rate = dnf.mean()

    total_laps = float(n_laps.sum())
    return {
        "sc_prob_per_lap": float(starts.sum() / total_laps),
        "sc_mean_laps": float(durations.sum() / max(starts.sum(), 1)),
        "retire_prob_per_lap": float(dnf_rate / n_laps.mean()),
    }


SC_SHRINK_RACES = 3.0   # pseudo-races at the field rate behind each circuit's own SC rate


@lru_cache(maxsize=1)
def _sc_starts_by_race() -> pd.DataFrame:
    """Per dry or wet race: laps run and safety-car periods started (status 4)."""
    laps = pd.read_parquet(SILVER_DIR / "laps_clean.parquet",
                           columns=["year", "round", "session_id", "lap_number", "track_status", "event_name"])
    races = laps[laps["session_id"] == "R"]
    per = races.groupby(["year", "round", "lap_number"]).agg(
        ts=("track_status", lambda x: "".join(x.fillna("").astype(str))), ev=("event_name", "first"))
    sc = per["ts"].str.contains("4")
    per["start"] = sc & ~sc.groupby(level=[0, 1]).shift(1, fill_value=False)
    vsc = per["ts"].str.contains("6")                  # VSC deployed (7 = ending)
    per["vsc_start"] = vsc & ~vsc.groupby(level=[0, 1]).shift(1, fill_value=False)
    per["vsc_lap"] = vsc
    out = per.groupby(level=[0, 1]).agg(event_name=("ev", "first"), laps=("ts", "size"), starts=("start", "sum"),
                                         vsc_starts=("vsc_start", "sum"), vsc_laps=("vsc_lap", "sum"))
    return out.reset_index()


def circuit_sc_rate(year: int, event_name: str) -> float:
    """SC periods started per lap at this circuit, from seasons before `year` (D-95).

    The field rate was one number for every track (2018-2023: 0.0133 per lap),
    but circuits differ about tenfold (Singapore 2.2x, Melbourne 2.3x, Hungary
    0.2x, Austin 0.3x). Each circuit's own count is shrunk towards the field
    rate by `SC_SHRINK_RACES` races' worth of laps, so a track with one or two
    seasons of history stays near the field.
    """
    from pace_f1.sim.pass_model import circuit_key

    t = _sc_starts_by_race()
    t = t[t["year"] < year]
    if t.empty:                        # the first season: the fixed field rate, as before
        return float(global_hazards()["sc_prob_per_lap"])
    field_rate = float(t["starts"].sum() / t["laps"].sum())
    here = t[t["event_name"].map(circuit_key) == circuit_key(event_name)]
    k = SC_SHRINK_RACES * float(t["laps"].mean())
    return float((here["starts"].sum() + k * field_rate) / (here["laps"].sum() + k))


def circuit_vsc(year: int, event_name: str, force: bool = False) -> tuple[float, float]:
    """(random VSC chance per lap, mean VSC length in laps) for a race of `year` (D-97).

    The author's rule: a surprise VSC is simulated only where neutralisations are
    common. A circuit qualifies when its SC plus VSC periods per race, from
    seasons before `year` and shrunk by `SC_SHRINK_RACES` races to the field,
    reach the field average (2018-2023: 1.38 per race; Melbourne, Jeddah,
    Singapore, Zandvoort, Interlagos, Imola, Mexico City, Baku, Bahrain,
    Montreal and Monza qualify for 2024). Elsewhere the chance is 0, unless
    `force` (rain already seen in the race, `review.snapshot_pace`). The chance
    itself is the circuit's own VSC starts per lap, shrunk the same way.
    """
    from pace_f1.sim.pass_model import circuit_key

    t = _sc_starts_by_race()
    t = t[t["year"] < year]
    if t.empty:
        return 0.0, 2.0
    here = t[t["event_name"].map(circuit_key) == circuit_key(event_name)]
    k = SC_SHRINK_RACES
    both = t["starts"] + t["vsc_starts"]
    field_per_race = float(both.mean())
    here_per_race = float(((here["starts"] + here["vsc_starts"]).sum() + k * field_per_race) / (len(here) + k))
    mean_laps = float(t["vsc_laps"].sum() / max(t["vsc_starts"].sum(), 1))
    if here_per_race < field_per_race and not force:
        return 0.0, mean_laps
    field_rate = float(t["vsc_starts"].sum() / t["laps"].sum())
    kl = k * float(t["laps"].mean())
    rate = float((here["vsc_starts"].sum() + kl * field_rate) / (here["laps"].sum() + kl))
    return rate, mean_laps


def _pit_loss_prior(year: int, rnd: int) -> tuple[float, float]:
    pit = pd.read_parquet(SILVER_DIR / "pit_events.parquet")
    sess = pd.read_parquet(SILVER_DIR / "sessions.parquet")
    ev = sess[sess["session_id"] == "R"][["year", "round", "event_name"]]
    pit = pit[pit["session_id"] == "R"].merge(ev, on=["year", "round"])
    pit = pit[pit["pit_lane_time_s"].between(12, 120)]
    name = ev[(ev["year"] == year) & (ev["round"] == rnd)]["event_name"].iat[0]

    # Prior seasons first, so the estimate is strictly causal. 2018 is the
    # earliest season in the dataset and has no prior at all, which previously
    # returned NaN for all 20 of its races — silently, since NaN parameters
    # propagate rather than raise. The fallbacks stay within the same season but
    # always exclude the race being simulated, so no race informs its own pit
    # loss; pit-lane time is a circuit and era property, not a race outcome.
    not_this_race = ~((pit["year"] == year) & (pit["round"] == rnd))
    candidates = (
        pit[(pit["event_name"] == name) & (pit["year"] < year)],
        pit[pit["year"] < year],
        pit[(pit["event_name"] == name) & not_this_race],
        pit[not_this_race & (pit["year"] == year)],
        pit[not_this_race],
    )
    for hist in candidates:
        v = hist["pit_lane_time_s"]
        if len(v) >= 5 and np.isfinite(v.median()) and np.isfinite(v.std()):
            return float(v.median()), float(v.std())
    raise ValueError(f"no usable pit-loss history for {year} R{rnd}")


@lru_cache(maxsize=1)
def _race_laps() -> pd.DataFrame:
    cols = [
        "year", "round", "session_id", "driver_id", "lap_number",
        "position", "track_status", "flag_pit_in", "flag_pit_out",
    ]
    return pd.read_parquet(SILVER_DIR / "laps_clean.parquet", columns=cols)


def race_position_changes(year: int, rnd: int) -> float:
    """Green-lap on-track position changes, counted as order inversions.

    Identical definition to the engines' counter: between consecutive green
    laps, count pairs of drivers whose relative order flipped. Two exclusions
    keep it from measuring the wrong thing:

    - the lap must be green for the WHOLE field (track status aggregated over
      all drivers), so SC restarts and red-flag shuffles are not counted;
    - a driver in a pit cycle on either side of the transition is dropped, so a
      stop is not scored as a run of passes. Without this the count inflates
      roughly fourfold (Bahrain 2024: 198 raw vs ~50 on-track).

    FastF1 marks the in-lap with pit_in and the following out-lap with pit_out,
    so both laps of the transition are checked.
    """
    lp = _race_laps()
    df = lp[(lp["year"] == year) & (lp["round"] == rnd) & (lp["session_id"] == "R")]
    if df.empty:
        return float("nan")

    # lap is green only if no driver recorded a non-green status on it
    status = df.groupby("lap_number")["track_status"].agg(
        lambda x: "".join(x.fillna(""))
    )
    green_lap = status.apply(lambda t: set(t) <= {"1"})

    pit = df["flag_pit_in"].fillna(False) | df["flag_pit_out"].fillna(False)
    pit_by_lap: dict[int, set[str]] = {
        int(lap): set(g.loc[pit.loc[g.index], "driver_id"])
        for lap, g in df.groupby("lap_number")
    }

    ranked = df[df["position"].notna()]
    total = 0
    prev_lap, prev_order = None, None
    for lap, g in ranked.groupby("lap_number", sort=True):
        lap = int(lap)
        order = g.sort_values("position")["driver_id"].tolist()
        if (
            prev_order is not None
            and lap == prev_lap + 1
            and bool(green_lap.get(lap, False))
            and bool(green_lap.get(prev_lap, False))
        ):
            excluded = pit_by_lap.get(lap, set()) | pit_by_lap.get(prev_lap, set())
            rank = {d: i for i, d in enumerate(prev_order) if d not in excluded}
            seq = [rank[d] for d in order if d in rank]
            total += sum(
                1
                for a in range(len(seq))
                for b in range(a + 1, len(seq))
                if seq[a] > seq[b]
            )
        prev_lap, prev_order = lap, order
    return float(total)



@lru_cache(maxsize=1)
def _position_change_table() -> pd.DataFrame:
    """Per-race on-track pass counts, cached to disk (it is a slow lap-wise scan)."""
    path = ARTIFACT_DIR / "simulator" / "position_changes.parquet"
    if path.exists():
        return pd.read_parquet(path)
    sess = pd.read_parquet(SILVER_DIR / "sessions.parquet")
    races = sess[sess["session_id"] == "R"]
    lp = _race_laps()
    wet = (
        pd.read_parquet(
            SILVER_DIR / "laps_clean.parquet",
            columns=["year", "round", "session_id", "is_wet_session"],
        )
        .query("session_id == 'R'")
        .groupby(["year", "round"])["is_wet_session"]
        .first()
    )
    rows = []
    for _, ev in races.iterrows():
        year, rnd = int(ev["year"]), int(ev["round"])
        if lp[(lp["year"] == year) & (lp["round"] == rnd)].empty:
            continue
        rows.append(
            {
                "year": year,
                "round": rnd,
                "event_name": str(ev["event_name"]),
                "is_wet": bool(wet.get((year, rnd), False)),
                "passes": race_position_changes(year, rnd),
            }
        )
    out = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return out


def circuit_overtaking_prior(year: int, rnd: int) -> float:
    """Relative overtaking difficulty at this circuit, from PRIOR dry seasons.

    Returns the circuit's historical passes per dry race divided by the
    all-circuit mean, so 1.0 is an average track, Monaco is far below and
    Interlagos far above. Real counts span 1.7 to 35 passes per race — a 21x
    range that a single global pass probability cannot represent, and the
    likeliest reason street circuits were always the simulator's weak spot.

    Only strictly earlier seasons are used, so this leaks nothing about the race
    being simulated. Circuits with no dry history fall back to 1.0.
    """
    tab = _position_change_table()
    dry = tab[(~tab["is_wet"]) & tab["passes"].notna()]
    prior = dry[dry["year"] < year]
    if prior.empty:
        return 1.0
    global_mean = float(prior["passes"].mean())
    if global_mean <= 0:
        return 1.0
    name = tab[(tab["year"] == year) & (tab["round"] == rnd)]["event_name"]
    if name.empty:
        return 1.0
    here = prior[prior["event_name"] == name.iat[0]]["passes"]
    if len(here) < 2:  # too little history to trust a circuit-specific rate
        return 1.0
    return float(here.mean() / global_mean)


@lru_cache(maxsize=1)
def traffic_calibration() -> dict:
    """Calibrated global traffic parameters, if `calibrate_traffic.py` has run."""
    path = ARTIFACT_DIR / "simulator" / "traffic_calibration.json"
    if not path.exists():
        return {}
    import json

    return json.loads(path.read_text())


def actual_strategies(year: int, rnd: int) -> dict[str, Strategy]:
    """Replay plans from the recorded stints, with off-model compounds imputed.

    A dry-classified race can still contain stints the dry simulator has no
    compound for: a missing or `UNKNOWN` label, or a driver who briefly fitted
    intermediates during a shower. Passing those through raised a bare KeyError
    deep in the engines, which the calling harness caught as "unbuildable" — so
    the affected races were dropped from results without ever being named
    (2026 Canada on `INTERMEDIATE`, 2026 Hungary on `None`). Worse, it made the
    replay and pre-race protocols score different race sets, since sampled plans
    only ever draw dry compounds.

    The stop itself definitely happened, so it is kept and the compound is
    imputed from what the rest of the field fitted for that stint number at the
    same event — data rather than a guess — falling back to the event's modal dry
    compound. 40 stints across 7 races are affected in 2018-2026.
    """
    stints = pd.read_parquet(SILVER_DIR / "stints.parquet")
    s = stints[
        (stints["year"] == year) & (stints["round"] == rnd) & (stints["session_id"] == "R")
    ].sort_values(["driver_id", "stint_id"])

    dry = set(DEFAULT_ALLOCATION)
    known = s[s["compound"].isin(dry)]
    by_stint = {
        int(k): str(v.mode().iat[0])
        for k, v in known.groupby("stint_id")["compound"]
        if len(v.mode())
    }
    event_modal = (
        str(known["compound"].mode().iat[0])
        if len(known) and len(known["compound"].mode())
        else "HARD"
    )

    out: dict[str, Strategy] = {}
    for drv, g in s.groupby("driver_id"):
        g = g.reset_index(drop=True)
        stops = []
        for k in range(len(g) - 1):
            nxt = g.iloc[k + 1]
            comp = str(nxt["compound"])
            if comp not in dry:
                comp = by_stint.get(int(nxt["stint_id"]), event_modal)
            stops.append((int(g.iloc[k]["end_lap"]), comp))
        out[drv] = Strategy(stops=tuple(stops))
    return out


@lru_cache(maxsize=512)
def strategy_pool(year: int, rnd: int) -> list[tuple[tuple[float, str], ...]]:
    """Pre-race strategy prior: observed plans at this circuit in PRIOR seasons.

    Each plan is stored as ((pit_fraction, compound), ...) with pit laps
    expressed as a fraction of race distance, so plans transfer across seasons
    whose race distance differs slightly. Only strictly earlier seasons are
    used, so sampling from this pool leaks nothing about the race being
    forecast; if the circuit has no history (a new venue) the pool falls back
    to every prior-season race.
    """
    stints = pd.read_parquet(SILVER_DIR / "stints.parquet")
    sess = pd.read_parquet(SILVER_DIR / "sessions.parquet")
    ev = sess[sess["session_id"] == "R"][["year", "round", "event_name", "total_laps"]]
    name = ev[(ev["year"] == year) & (ev["round"] == rnd)]["event_name"].iat[0]

    s = stints[stints["session_id"] == "R"].merge(ev, on=["year", "round"])
    hist = s[(s["event_name"] == name) & (s["year"] < year)]
    if hist["year"].nunique() < 1:
        hist = s[s["year"] < year]
    if hist.empty:
        return []

    pool: list[tuple[tuple[float, str], ...]] = []
    for (_, _, _), g in hist.groupby(["year", "round", "driver_id"]):
        g = g.sort_values("stint_id").reset_index(drop=True)
        laps = float(g["total_laps"].iat[0])
        if not laps or laps <= 0 or len(g) < 2:
            continue
        plan = tuple(
            (float(g.iloc[k]["end_lap"]) / laps, str(g.iloc[k + 1]["compound"]))
            for k in range(len(g) - 1)
        )
        if all(c in DEFAULT_ALLOCATION and 0.0 < f < 1.0 for f, c in plan):
            pool.append(plan)
    return pool


def sampled_strategies(race: RaceInputs, seed: int) -> dict[str, Strategy]:
    """Draw one legal pre-race plan per driver from the circuit's historical prior.

    A plan drawn from history does not know the driver's actual starting
    compound, so it can repeat it and break the mandatory two-compound rule, or
    ask for more sets than the allocation allows. Draws are therefore rejected
    and retried against `legal_strategy`; if the prior cannot produce a legal
    plan for a driver, the final stop is repaired onto the least-used legal
    compound rather than silently returning something the rules forbid.
    """
    from pace_f1.sim.scalar_engine import legal_strategy

    year, rnd = (int(v) for v in race.event_id.split("_"))
    pool = strategy_pool(year, rnd)
    rng = np.random.default_rng(seed)
    laps = race.total_laps
    out: dict[str, Strategy] = {}

    def _to_laps(plan) -> Strategy:
        stops: list[tuple[int, str]] = []
        for frac, comp in plan:
            lap = int(np.clip(round(frac * laps), 1, laps - 1))
            if stops and lap <= stops[-1][0]:
                lap = stops[-1][0] + 1
            if lap < laps:
                stops.append((lap, comp))
        return Strategy(stops=tuple(stops))

    for car in race.cars:
        chosen: Strategy | None = None
        if pool:
            for _ in range(24):  # reject-and-retry
                cand = _to_laps(pool[int(rng.integers(len(pool)))])
                if cand.stops and legal_strategy(race, car, cand):
                    chosen = cand
                    break
        if chosen is None:
            # repair: one stop at mid-distance onto a compound the car has not
            # started on, preferring the hardest available set
            alt = [
                c
                for c in ("HARD", "MEDIUM", "SOFT")
                if c != car.start_compound and car.tyre_sets.get(c, 0) > 0
            ]
            comp = alt[0] if alt else car.start_compound
            chosen = Strategy(stops=((max(1, laps // 2), comp),))
        out[car.driver_id] = chosen
    return out


def build_race_inputs(
    year: int,
    rnd: int,
    randomize_pace: bool = True,
    version: str = PACE_MODEL_VERSION,
) -> RaceInputs:
    post, prep = _season(year, version)
    df = prep["df"]
    event_key = f"{year}_{rnd}"
    ev_rows = df[df["event"] == event_key]
    if ev_rows.empty:
        raise ValueError(f"no dry valid laps for {event_key} in season model")
    ev_idx = int(ev_rows["ev_idx"].iat[0])

    # per-driver pace posterior (% vs event median)
    pace_samples = post["pace_de"]
    cars = []
    results = pd.read_parquet(SILVER_DIR / "results.parquet")
    race_results = results[
        (results["year"] == year) & (results["round"] == rnd) & (results["session_id"] == "R")
    ].set_index("driver_id")
    grid = race_results["grid_position"]
    team_of = race_results["team_id"]
    stints = pd.read_parquet(SILVER_DIR / "stints.parquet")
    first_stint = (
        stints[
            (stints["year"] == year)
            & (stints["round"] == rnd)
            & (stints["session_id"] == "R")
            & (stints["stint_id"] == stints.groupby(["driver_id"])["stint_id"].transform("min"))
        ]
        .set_index("driver_id")["compound"]
    )
    # A starting compound can be off-model for the same reasons a later stint
    # can (see actual_strategies): impute from the field's modal dry start.
    _dry = set(DEFAULT_ALLOCATION)
    _known_starts = first_stint[first_stint.isin(_dry)]
    start_modal = (
        str(_known_starts.mode().iat[0])
        if len(_known_starts) and len(_known_starts.mode())
        else "MEDIUM"
    )

    def _start_compound(drv: str) -> str:
        c = str(first_stint.get(drv, start_modal))
        return c if c in _dry else start_modal

    # Tyre inventory: the standard 8/3/2 allocation is an approximation of what
    # remains after practice. Where a driver's ACTUAL race plan used more sets
    # of a compound than that (e.g. three HARD stints), the car demonstrably had
    # them, so the inventory is raised to match. Without this the real plan is
    # illegal under our own rules, the mask forces a deviation, and the
    # pace-adjusted reference no longer scores exactly zero.
    race_stints = stints[
        (stints["year"] == year) & (stints["round"] == rnd) & (stints["session_id"] == "R")
    ]
    used_by_driver = race_stints.groupby("driver_id")["compound"].apply(
        lambda c: c.value_counts().to_dict()
    )

    for drv, g in ev_rows.groupby("driver_id"):
        de = int(g["de_idx"].iat[0])
        s = pace_samples[:, de]
        gp = grid.get(drv)
        sets = dict(DEFAULT_ALLOCATION)
        for comp, cnt in used_by_driver.get(drv, {}).items():
            if comp in sets and cnt > sets[comp]:
                sets[comp] = int(cnt)
        cars.append(
            CarInputs(
                driver_id=drv,
                grid_position=int(gp) if pd.notna(gp) and gp > 0 else 20,
                pace_mean=float(np.mean(s)),
                pace_sd=float(np.std(s)),
                start_compound=_start_compound(drv),
                tyre_sets=sets,
                team_id=str(team_of[drv]) if drv in team_of.index and pd.notna(team_of[drv]) else None,
            )
        )

    # event-specific compound base/degradation posteriors, season fallback
    deg_mean, deg_sd, base_mean = {}, {}, {}
    for k, comp in enumerate(DRY):
        rows = ev_rows[ev_rows["compound"] == comp]
        if len(rows):
            ec = int(rows["ec_idx"].iat[0])
            deg_s = post["deg_ec_c"][:, ec]
            base_s = post["base_ec_c"][:, ec]
        else:
            deg_s = post["mu_deg"][:, k]
            base_s = post["mu_base"][:, k] - post["mu_base"][:, DRY.index("MEDIUM")]
        deg_mean[comp] = float(np.mean(deg_s))
        deg_sd[comp] = float(np.std(deg_s))
        base_mean[comp] = float(np.mean(base_s))

    lapfrac = post["mu_lf"] + post["sd_lf"] * post["z_lf"][:, ev_idx]
    sigma_e = float(np.mean(post["sigma_e"][:, ev_idx]))
    ref_lap = float(
        pd.read_parquet(SILVER_DIR / "laps_clean.parquet", columns=None)
        .query("year == @year and round == @rnd and session_id == 'R' and is_valid_for_pace")[
            "lap_time_s"
        ]
        .median()
    )
    sess = pd.read_parquet(SILVER_DIR / "sessions.parquet")
    total_laps = int(
        sess[
            (sess["year"] == year) & (sess["round"] == rnd) & (sess["session_id"] == "R")
        ]["total_laps"].iat[0]
    )
    pit_med, pit_sd = _pit_loss_prior(year, rnd)
    hz = global_hazards()
    cal = traffic_calibration()
    difficulty = circuit_overtaking_prior(year, rnd)
    from pace_f1.sim.pass_model import logit_terms   # local: pass_model builds inputs to fit

    ev_name = sess[(sess["year"] == year) & (sess["round"] == rnd) & (sess["session_id"] == "R")]["event_name"]
    terms = logit_terms(year, str(ev_name.iat[0])) if len(ev_name) else None
    pass_v4 = (dict(zip(("pass_logit_base", "pass_logit_pace", "pass_logit_prox"), terms))
               if terms is not None else {})

    inputs = RaceInputs(
        event_id=event_key,
        total_laps=total_laps,
        ref_lap_s=ref_lap,
        cars=cars,
        deg_mean=deg_mean,
        deg_sd=deg_sd,
        base_mean=base_mean,
        fuel_effect_pct=float(np.mean(lapfrac)),
        pit_loss_mean_s=pit_med,
        pit_loss_sd_s=pit_sd,
        sc_prob_per_lap=(circuit_sc_rate(year, str(ev_name.iat[0])) if len(ev_name)
                         else hz["sc_prob_per_lap"]),
        **(dict(zip(("vsc_prob_per_lap", "vsc_mean_laps"), circuit_vsc(year, str(ev_name.iat[0]))))
           if len(ev_name) else {}),
        sc_mean_laps=hz["sc_mean_laps"],
        retire_prob_per_lap=hz["retire_prob_per_lap"],
        noise_sd_pct=sigma_e,
        overtake_difficulty=difficulty,
        randomize_pace=randomize_pace,
        **{
            k: cal[k]
            for k in ("overtake_base_prob", "overtake_pace_gain", "dirty_air_gap_s", "sc_pit_discount")
            if k in cal
        },
        **pass_v4,
    )
    inputs.check_finite()
    return inputs


# Pooled median stint length per compound, 2018-2025 dry races (D-63). A floor
# on every cap: a stint this long is ordinary on any circuit, so it is not an
# extrapolation in any sense a strategist would recognise. Without the floor a
# compound run only for a two-lap fastest-lap attempt gets a cap of 2, and the
# planner chains two-lap stints until the stop bound forces it past the cap.
UNOBSERVED_STINT_CAP = {"SOFT": 17, "MEDIUM": 20, "HARD": 27}


def regulatory_stint_cap(event_id: str) -> int | None:
    """Mandated maximum race laps per tyre set for this event, if any (D-72)."""
    import yaml

    from pace_f1.settings import PROJECT_ROOT

    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "regulatory_stint_caps.yaml").read_text())
    ev = (cfg.get("events") or {}).get(event_id) or {}
    return int(ev["max_laps_per_set"]) if "max_laps_per_set" in ev else None


def regulatory_min_stops(event_id: str) -> int | None:
    """Mandated minimum number of race stops for this event, if any (Monaco 2025: 2)."""
    import yaml

    from pace_f1.settings import PROJECT_ROOT

    cfg = yaml.safe_load((PROJECT_ROOT / "configs" / "regulatory_stint_caps.yaml").read_text())
    ev = (cfg.get("events") or {}).get(event_id) or {}
    return int(ev["min_stops"]) if "min_stops" in ev else None


def tyre_support(race: RaceInputs, strategies: dict[str, Strategy]) -> dict[str, int]:
    """Longest real stint per compound in this race, in simulator laps (D-63),
    floored at the pooled median stint for the compound, and never above a
    mandated per-set limit (`configs/regulatory_stint_caps.yaml`, D-72).

    Computed from the real plans themselves, so every real plan is inside its
    own race's support by construction and the pace-adjusted reference stays
    legal (and scores exactly zero).
    """
    cap: dict[str, int] = {}
    for car in race.cars:
        plan = strategies.get(car.driver_id)
        if plan is None:
            continue
        laps = [0] + [l for l, _ in plan.stops] + [race.total_laps]
        comps = [car.start_compound] + [c for _, c in plan.stops]
        for i, c in enumerate(comps):
            cap[c] = max(cap.get(c, 0), laps[i + 1] - laps[i])
    for c in race.deg_mean:
        cap[c] = max(cap.get(c, 0), UNOBSERVED_STINT_CAP.get(c, race.total_laps))
    reg = regulatory_stint_cap(race.event_id)
    if reg is not None:
        cap = {c: min(v, reg) for c, v in cap.items()}
    return cap


def with_tyre_support(race: RaceInputs, strategies: dict[str, Strategy]) -> RaceInputs:
    """`race` with `max_stint` set to the race's own tyre support."""
    import dataclasses
    return dataclasses.replace(race, max_stint=tyre_support(race, strategies))
