"""Ex-ante pace and tyre posteriors at a decision instant (v5 plan §2.4).

The season fits (`bayes_<v>_<year>`) see every lap of the race, including laps
after the call under review. A reviewer that values a call with them knows how
the tyres really wore after the decision, which is hindsight. This module
refits the same lap-time model on the race's laps up to the decision lap only,
with the hyperparameters of the *previous* season's fit as priors, so neither
the race's future nor its own season leaks in.

The model is the season model's (`pace.bayesian_ssm.model`) conditional on its
hyperparameters, for one event:

    y = pace_d + base_c + deg_c * age10 + lf * race_frac + e,  e ~ Student-t(nu, 0, sigma)

with base anchored at MEDIUM = 0. Given the hyperparameters it is a Bayesian
linear regression, so the posterior is closed form. The Student-t noise is
handled by iteratively reweighted least squares with the t weights (three
passes), which is the EM fixed point for a t likelihood with known nu.

`y` is the percentage deviation from the median valid lap so far. That
reference, `ref_lap_s`, is also ex-ante. A call in the first laps, before any
valid lap (a lap-1 SC, a red flag), takes the weekend's qualifying median times
the race/qualifying ratio of earlier seasons instead (`pre_race_reference`).

A compound nobody has run by the decision lap keeps its prior: an honest,
wide belief, which the robust bound then has to survive (§2.6).

**Monotone wear (default, as v3, D-65).** Early in a race tyre age and fuel
burn rise together and the unconstrained fit trades one for the other. At 2024
Hungary L8 it returned negative wear on MEDIUM and HARD and a fuel effect of
-5.3 % against the season prior's -3.7 %. Wear is reparametrised as
HARD = a, MEDIUM = a + b, SOFT = a + b + c with a, b, c >= 0. The posterior is
Gaussian, so the constrained mode is exact: enumerate the 8 active sets of the
three bounds and keep the feasible one with the smallest A-norm distance. The
covariance is the one conditional on the active bounds.
"""

from __future__ import annotations

import dataclasses
import itertools
from functools import lru_cache

import numpy as np
import pandas as pd

from pace_f1.pace.bayesian_ssm import DRY
from pace_f1.settings import ARTIFACT_DIR, SILVER_DIR
from pace_f1.sim.state import RaceInputs

REF = "MEDIUM"
PACE_PRIOR_SD = 2.0          # as the season model
IRLS_PASSES = 3
# D-103: a wear gap (MEDIUM-HARD, SOFT-MEDIUM) at its bound takes the prior season's gap
WEAR_GAP_FROM_PRIOR = True
# pit loss (D-77): the prior (same circuit, earlier seasons) misses a race's own
# loss by 3.3 s sd; one green stop of this race scatters 3.0 s around its median
PIT_PRIOR_SD = 3.3
PIT_STOP_SD = 3.0
# the prior (median pit-LANE time at the circuit, earlier seasons) overstates the
# green two-lap loss by 0.99 s on average over 109 races of 2018-2023 (D-77)
PIT_PRIOR_BIAS_S = 0.99
# the engine then still charges a green stop 1.29 s more than reality relative to
# cars that stay out, flat in laps on the new tyre (resume-tracking check, 274
# windows of 2018-2023, D-77): a mechanics offset (rejoining in traffic), so
# the engine is given the real loss minus it
ENGINE_REJOIN_CORRECTION_S = 1.29


@lru_cache(maxsize=8)
def season_hyperpriors(year: int, version: str = "v2") -> dict:
    """Posterior means of the season-level hyperparameters of `year`'s fit."""
    post = np.load(ARTIFACT_DIR / "pace_models" / f"bayes_{version}_{year}" / "posterior_samples.npz")
    mu_base = post["mu_base"].mean(axis=0)
    return {
        "mu_base": {c: float(mu_base[k] - mu_base[DRY.index(REF)]) for k, c in enumerate(DRY)},
        "sd_base": float(post["sd_base"].mean()),
        "mu_deg": {c: float(v) for c, v in zip(DRY, post["mu_deg"].mean(axis=0))},
        "sd_deg": float(post["sd_deg"].mean()),
        "mu_lf": float(post["mu_lf"].mean()),
        "sd_lf": float(post["sd_lf"].mean()),
        "sigma": float(post["sigma_e"].mean()),
        "nu": float(post["nu"].mean()),
    }


@lru_cache(maxsize=4)
def _clean_laps(year: int, rnd: int) -> pd.DataFrame:
    laps = pd.read_parquet(
        SILVER_DIR / "laps_clean.parquet",
        columns=["year", "round", "session_id", "driver_id", "lap_number", "compound",
                 "tyre_life", "lap_time_s", "is_valid_for_pace", "is_wet_session"],
    )
    return laps[(laps["year"] == year) & (laps["round"] == rnd) & (laps["session_id"] == "R")].copy()


@dataclasses.dataclass(frozen=True)
class SnapshotFit:
    upto_lap: int
    n_laps: int
    ref_lap_s: float
    pace: dict[str, tuple[float, float]]       # driver -> (mean, sd), % vs ref
    base: dict[str, tuple[float, float]]       # compound -> (mean, sd), % vs MEDIUM
    deg: dict[str, tuple[float, float]]        # compound -> (mean, sd), % per 10 laps
    lf: tuple[float, float]
    sigma: float
    compounds_seen: tuple[str, ...]


# wear columns in order HARD, MEDIUM, SOFT: deg = T @ (a, b, c)
_WEAR = ("HARD", "MEDIUM", "SOFT")
_T = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])


def _constrained_mode(m: np.ndarray, A: np.ndarray, idx: list[int],
                      lb: dict[int, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Mode and covariance of N(m, A^-1) restricted to theta[j] >= lb[j] (0 by default) for j in idx."""
    lb = lb or {}
    S = np.linalg.inv(A)
    best, best_obj, best_cov = None, np.inf, None
    for r in range(len(idx) + 1):
        for act in itertools.combinations(idx, r):
            if act:
                E = np.zeros((len(m), len(act)))
                E[list(act), range(len(act))] = 1.0
                G = np.linalg.inv(E.T @ S @ E)
                lo = np.array([lb.get(j, 0.0) for j in act])
                th = m + S @ E @ G @ (lo - E.T @ m)
                cov = S - S @ E @ G @ E.T @ S
            else:
                th, cov = m, S
            if any(th[j] < lb.get(j, 0.0) - 1e-12 for j in idx if j not in act):
                continue
            d = th - m
            obj = float(d @ A @ d)
            if obj < best_obj:
                best, best_obj, best_cov = th, obj, cov
    return best, best_cov


def fit_snapshot(year: int, rnd: int, total_laps: int, drivers: list[str], upto_lap: int,
                 prior_year: int | None = None, version: str = "v2",
                 monotone: bool = True) -> SnapshotFit:
    """Closed-form posterior from valid dry laps with lap_number <= `upto_lap`."""
    py = prior_year if prior_year is not None else year - 1
    if not (ARTIFACT_DIR / "pace_models" / f"bayes_{version}_{py}").exists():
        # only 2018, the first season, has no earlier fit. It is a training season
        # and is never reviewed; its own season-level hyperparameters stand in.
        if year > 2018:
            raise FileNotFoundError(f"no {version} season fit for {py}, the prior of {year}")
        py = year
    hp = season_hyperpriors(py, version)
    df = _clean_laps(year, rnd)
    df = df[df["is_valid_for_pace"] & ~df["is_wet_session"] & df["compound"].isin(DRY)
            & df["tyre_life"].notna() & (df["lap_number"] <= upto_lap)
            & df["driver_id"].isin(drivers)]
    ref = float(df["lap_time_s"].median()) if len(df) else pre_race_reference(year, rnd)

    nd = len(drivers)
    others = [c for c in DRY if c != REF]
    # columns: pace per driver | base per non-reference compound | deg per compound | lf
    jb = {c: nd + k for k, c in enumerate(others)}
    jd = {c: nd + len(others) + k for k, c in enumerate(DRY)}
    jl = nd + len(others) + len(DRY)
    p = jl + 1

    m0 = np.zeros(p)
    v0 = np.full(p, PACE_PRIOR_SD ** 2)
    for c in others:
        m0[jb[c]] = hp["mu_base"][c]
        v0[jb[c]] = 2.0 * hp["sd_base"] ** 2          # difference of two partially pooled offsets
    for c in DRY:
        m0[jd[c]] = hp["mu_deg"][c]
        v0[jd[c]] = hp["sd_deg"] ** 2
    m0[jl], v0[jl] = hp["mu_lf"], hp["sd_lf"] ** 2
    P0 = np.diag(1.0 / v0)
    # wear block, either per compound or as monotone increments (a, b, c)
    wcols = [jd[c] for c in _WEAR]
    M = np.eye(p)                      # theta_compound = M @ theta_model
    if monotone:
        M[np.ix_(wcols, wcols)] = _T
    Minv = np.linalg.inv(M)
    m0 = Minv @ m0
    P0 = M.T @ P0 @ M

    sigma = hp["sigma"]
    if len(df):
        di = {d: k for k, d in enumerate(drivers)}
        n = len(df)
        X = np.zeros((n, p))
        X[np.arange(n), df["driver_id"].map(di).to_numpy()] = 1.0
        comp = df["compound"].to_numpy()
        age10 = (df["tyre_life"].to_numpy() - 1.0).clip(min=0) / 10.0
        for c in others:
            X[comp == c, jb[c]] = 1.0
        for c in DRY:
            X[comp == c, jd[c]] = age10[comp == c]
        X[:, jl] = (df["lap_number"].to_numpy() / total_laps).clip(0, 1)
        X = X @ M
        y = (df["lap_time_s"].to_numpy() / ref - 1.0) * 100.0

        w = np.ones(n)
        for _ in range(IRLS_PASSES):
            A = P0 + (X * w[:, None]).T @ X / sigma ** 2
            b = P0 @ m0 + (X * w[:, None]).T @ y / sigma ** 2
            m = np.linalg.solve(A, b)
            r = y - X @ m
            w = (hp["nu"] + 1.0) / (hp["nu"] + (r / sigma) ** 2)
    else:
        m, A = m0, P0
    if monotone:
        m_free = m
        m, cov = _constrained_mode(m_free, A, wcols)
        # D-103: a gap at its bound means this race's laps cannot tell the
        # compounds apart (or pull them the wrong way). Equal wear then makes the
        # fastest new compound best for any stint length, so the gap falls back
        # to the previous season's (prior mean, at least 0) instead of 0.
        gaps = {j: max(float(m0[j]), 0.0) for j in wcols[1:]
                if WEAR_GAP_FROM_PRIOR and m[j] <= 1e-9}
        if gaps:
            m, cov = _constrained_mode(m_free, A, wcols, gaps)
    else:
        cov = np.linalg.inv(A)
    m, cov = M @ m, M @ cov @ M.T          # back to per-compound wear
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    seen = tuple(c for c in DRY if (df["compound"] == c).any())
    return SnapshotFit(
        upto_lap=upto_lap, n_laps=len(df), ref_lap_s=ref,
        pace={d: (float(m[k]), float(sd[k])) for k, d in enumerate(drivers)},
        base={REF: (0.0, 0.0), **{c: (float(m[jb[c]]), float(sd[jb[c]])) for c in others}},
        deg={c: (float(m[jd[c]]), float(sd[jd[c]])) for c in DRY},
        lf=(float(m[jl]), float(sd[jl])), sigma=sigma, compounds_seen=seen,
    )


@lru_cache(maxsize=1)
def _session_medians() -> pd.DataFrame:
    """Median valid lap per (year, round) for the race and qualifying."""
    laps = pd.read_parquet(SILVER_DIR / "laps_clean.parquet",
                           columns=["year", "round", "session_id", "lap_time_s", "is_valid_for_pace"])
    laps = laps[laps["is_valid_for_pace"] & laps["session_id"].isin(["R", "Q"])]
    return laps.groupby(["year", "round", "session_id"])["lap_time_s"].median().unstack()


def pre_race_reference(year: int, rnd: int) -> float:
    """Reference lap known before the start: qualifying median x race/Q ratio.

    The ratio (fuel, tyre management, traffic) is the median over races of
    earlier seasons: 1.069 on 2018-2023, 80% of races within [1.045, 1.086].
    """
    med = _session_medians()
    if (year, rnd) not in med.index or not np.isfinite(med.loc[(year, rnd), "Q"]):
        return np.nan
    past = med[med.index.get_level_values("year") < year]
    if past.empty:                      # 2018, never reviewed: its own season
        past = med[med.index.get_level_values("year") == year]
    ratio = float((past["R"] / past["Q"]).median())
    return float(med.loc[(year, rnd), "Q"]) * ratio


@lru_cache(maxsize=4)
def _raw_laps(year: int, rnd: int) -> pd.DataFrame:
    laps = pd.read_parquet(
        SILVER_DIR / "laps.parquet",
        columns=["year", "round", "session_id", "driver_id", "lap_number", "lap_time_s",
                 "pit_in", "pit_out", "track_status"])
    L = laps[(laps["year"] == year) & (laps["round"] == rnd) & (laps["session_id"] == "R")]
    return L.sort_values(["driver_id", "lap_number"]).reset_index(drop=True)


def observed_pit_losses(year: int, rnd: int, upto_lap: int) -> np.ndarray:
    """Green-flag stops of this race whose out-lap ended by `upto_lap`.

    Loss = in-lap + out-lap minus the median two-lap time of cars that did not
    stop on those laps: the quantity the engine adds as `pit_loss_mean_s`.
    """
    L = _raw_laps(year, rnd)
    L = L[L.lap_number <= upto_lap].copy()
    if L.empty:
        return np.zeros(0)
    L["green"] = L.track_status.fillna("").astype(str).map(lambda x: bool(x) and set(x) <= {"1"})
    nx = L.groupby("driver_id").shift(-1)
    L["two"] = L.lap_time_s + nx.lap_time_s
    L["g2"] = L.green & nx.green.fillna(False).astype(bool)
    pin, pout = L.pit_in.fillna(False).astype(bool), L.pit_out.fillna(False).astype(bool)
    npin, npout = nx.pit_in.fillna(False).astype(bool), nx.pit_out.fillna(False).astype(bool)
    clean = ~pin & ~pout & ~npin & ~npout
    ref = L[clean & L.g2].groupby("lap_number").two.median()
    stop = L[pin & npout & L.g2]
    loss = stop.two.to_numpy() - stop.lap_number.map(ref).to_numpy()
    loss = loss[np.isfinite(loss)]
    return loss[(loss >= 8) & (loss <= 45)]


def pit_loss_posterior(prior_s: float, losses: np.ndarray) -> tuple[float, float]:
    """Normal update of the race's pit loss on its own stops so far (median, robust)."""
    if losses.size == 0:
        return prior_s, PIT_PRIOR_SD
    prec = 1 / PIT_PRIOR_SD ** 2 + losses.size / PIT_STOP_SD ** 2
    mean = (prior_s / PIT_PRIOR_SD ** 2 + losses.size * float(np.median(losses)) / PIT_STOP_SD ** 2) / prec
    return float(mean), float(prec ** -0.5)


def snapshot_inputs(race: RaceInputs, upto_lap: int, prior_year: int | None = None,
                    version: str = "v2") -> tuple[RaceInputs, SnapshotFit]:
    """`race` with pace, tyre, fuel, noise and reference lap from laps <= `upto_lap`.

    The pit loss is the prior (same circuit, earlier seasons) updated on this
    race's green stops completed by `upto_lap` (D-77). Everything else in `race`
    (hazards, traffic, grid, allocation) is already causal: prior seasons or
    global fits (`sim.inputs`).
    """
    year, rnd = (int(v) for v in race.event_id.split("_"))
    drivers = [c.driver_id for c in race.cars]
    fit = fit_snapshot(year, rnd, race.total_laps, drivers, upto_lap, prior_year, version)
    if not np.isfinite(fit.ref_lap_s):
        raise ValueError(f"{race.event_id}: no valid laps up to lap {upto_lap} and no qualifying")
    cars = [dataclasses.replace(c, pace_mean=fit.pace[c.driver_id][0],
                                pace_sd=fit.pace[c.driver_id][1]) for c in race.cars]
    comps = list(race.deg_mean)
    pit_mean, _ = pit_loss_posterior(race.pit_loss_mean_s - PIT_PRIOR_BIAS_S,
                                     observed_pit_losses(year, rnd, upto_lap))
    pit_mean -= ENGINE_REJOIN_CORRECTION_S
    out = dataclasses.replace(
        race, cars=cars, ref_lap_s=fit.ref_lap_s,
        deg_mean={c: fit.deg[c][0] for c in comps},
        deg_sd={c: fit.deg[c][1] for c in comps},
        base_mean={c: fit.base[c][0] for c in comps},
        fuel_effect_pct=fit.lf[0], noise_sd_pct=fit.sigma,
        pit_loss_mean_s=pit_mean,
    )
    if out.vsc_prob_per_lap == 0.0 and rain_seen(year, rnd, upto_lap):
        # D-97: after rain in the race a surprise VSC is simulated at any circuit
        from pace_f1.sim.inputs import circuit_vsc

        ev = pd.read_parquet(SILVER_DIR / "sessions.parquet").query(
            "year == @year and round == @rnd and session_id == 'R'")["event_name"]
        rate, mean_laps = circuit_vsc(year, str(ev.iat[0]), force=True)
        out = dataclasses.replace(out, vsc_prob_per_lap=rate, vsc_mean_laps=mean_laps)
    out.check_finite()
    return out, fit


@lru_cache(maxsize=64)
def _race_rain_times(year: int, rnd: int) -> tuple[float, ...]:
    w = pd.read_parquet(SILVER_DIR / "weather.parquet")
    w = w[(w["year"] == year) & (w["round"] == rnd) & (w["session_id"] == "R") & w["rainfall"].fillna(False)]
    return tuple(float(t) for t in w["time_session_s"])


def rain_seen(year: int, rnd: int, upto_lap: int) -> bool:
    """Rain recorded in the race between the start and the end of `upto_lap` (D-97)."""
    times = _race_rain_times(year, rnd)
    if not times or upto_lap < 1:
        return False
    laps = _race_lap_times(year, rnd)
    start = laps.get(1, (None, None))[0]
    end = laps.get(upto_lap, (None, None))[1]
    if start is None or end is None:
        return False
    return any(start <= t <= end for t in times)


@lru_cache(maxsize=64)
def _race_lap_times(year: int, rnd: int) -> dict[int, tuple[float, float]]:
    """Per lap: the leader's start and end in session seconds."""
    l = pd.read_parquet(SILVER_DIR / "laps.parquet",
                        columns=["year", "round", "session_id", "lap_number", "lap_start_session_s",
                                 "lap_end_session_s"])
    l = l[(l["year"] == year) & (l["round"] == rnd) & (l["session_id"] == "R")]
    g = l.groupby("lap_number").agg(a=("lap_start_session_s", "min"), b=("lap_end_session_s", "min"))
    return {int(k): (float(r.a), float(r.b)) for k, r in g.iterrows() if pd.notna(r.a) and pd.notna(r.b)}
