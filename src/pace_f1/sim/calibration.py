"""Simulator probability calibration and held-out backtest (README §10.5).

Turns Monte-Carlo race replays into scored probabilistic forecasts. For each
race we run N posterior-sampled stochastic worlds and read off the simulator's
implied probabilities for win / podium / points / head-to-head, then score them
against the real result with Brier, log loss, ECE and reliability tables.

Two references make the Brier numbers interpretable:

- base rate: the constant "always predict the sample base rate" forecast;
- grid climatology: empirical outcome rates by starting slot, estimated on the
  training seasons only. This is the same grid-only anchor the pace layer was
  measured against (README §9), so a positive skill score here means the
  simulator adds information beyond where the cars started.

Distribution realism (pit stops, SC laps, on-track passes) is measured against
the same quantity computed from the real laps, using identical definitions.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from pace_f1.evaluation import calibration as cal
from pace_f1.settings import SILVER_DIR
from pace_f1.sim.inputs import (
    PACE_MODEL_VERSION,
    actual_strategies,
    build_race_inputs,
    sampled_strategies,
)
from pace_f1.sim.inputs import _race_laps as _laps
from pace_f1.sim.inputs import (
    race_position_changes as real_overtakes,
)
from pace_f1.sim.rng import make_scenarios
from pace_f1.sim.scalar_engine import simulate_race
from pace_f1.sim.vector_engine import simulate_races

PODIUM_CUTOFF = 3
POINTS_CUTOFF = 10
TRAIN_UNTIL = 2023  # splits: train 2018-2023, val 2024, test 2025-2026


# --------------------------------------------------------------------------
# real-world reference quantities
# --------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _results() -> pd.DataFrame:
    r = pd.read_parquet(SILVER_DIR / "results.parquet")
    return r[r["session_id"] == "R"]


def real_stops(year: int, rnd: int) -> float:
    pit = pd.read_parquet(SILVER_DIR / "pit_events.parquet")
    p = pit[(pit["year"] == year) & (pit["round"] == rnd) & (pit["session_id"] == "R")]
    if p.empty:
        return float("nan")
    return float(p.groupby("driver_id").size().mean())


def real_sc_laps(year: int, rnd: int) -> float:
    lp = _laps()
    df = lp[(lp["year"] == year) & (lp["round"] == rnd) & (lp["session_id"] == "R")]
    if df.empty:
        return float("nan")
    per_lap = df.groupby("lap_number")["track_status"].agg(
        lambda s: "".join(s.fillna(""))
    )
    return float(per_lap.str.contains("4").sum())


# --------------------------------------------------------------------------
# grid-climatology reference forecaster
# --------------------------------------------------------------------------


@lru_cache(maxsize=4)
def grid_climatology(train_until: int = TRAIN_UNTIL) -> dict:
    """Empirical outcome rates by starting slot, from training seasons only.

    Slots are smoothed with a Beta(1,1) prior and pooled into the neighbouring
    slot when a slot is thin, so back-of-grid slots do not produce 0 or 1.
    Head-to-head is tabulated by grid gap, which is symmetric by construction.
    """
    r = _results()
    tr = r[(r["year"] <= train_until) & r["grid_position"].notna()]
    tr = tr[(tr["grid_position"] > 0) & tr["finish_position"].notna()]

    def rate_by_slot(mask: pd.Series) -> dict[int, float]:
        num = mask.groupby(tr["grid_position"].astype(int)).sum()
        den = mask.groupby(tr["grid_position"].astype(int)).size()
        out = {}
        for slot in range(1, 25):
            n = int(den.get(slot, 0))
            k = float(num.get(slot, 0.0))
            if n < 30:  # pool thin slots with their neighbours
                for nb in (slot - 1, slot + 1, slot - 2, slot + 2):
                    if n >= 30:
                        break
                    n += int(den.get(nb, 0))
                    k += float(num.get(nb, 0.0))
            out[slot] = (k + 1.0) / (n + 2.0)
        return out

    win = rate_by_slot(tr["finish_position"] == 1)
    podium = rate_by_slot(tr["finish_position"] <= PODIUM_CUTOFF)
    points = rate_by_slot(tr["finish_position"] <= POINTS_CUTOFF)

    # Head-to-head by grid gap: P(A finishes ahead of B | grid_A - grid_B).
    # Both ordered directions of every pair are recorded. The results table is
    # stored in finish order, so enumerating only a < b would make the outcome
    # almost always 1 and collapse the table to ~1.0 at every gap; adding both
    # directions makes it symmetric by construction (h2h[d] + h2h[-d] == 1).
    gaps: dict[int, list[int]] = {}
    for (_, _), g in tr.groupby(["year", "round"]):
        gp = g["grid_position"].astype(int).to_numpy()
        fp = g["finish_position"].to_numpy()
        n = len(g)
        for a in range(n):
            for b in range(a + 1, n):
                d = int(np.clip(gp[a] - gp[b], -23, 23))
                gaps.setdefault(d, []).append(int(fp[a] < fp[b]))
                gaps.setdefault(-d, []).append(int(fp[b] < fp[a]))
    h2h = {}
    for d in range(-23, 24):
        v = gaps.get(d, [])
        if len(v) < 30:
            v = v + gaps.get(d - 1, []) + gaps.get(d + 1, [])
        h2h[d] = (float(np.sum(v)) + 1.0) / (len(v) + 2.0) if v else 0.5
    return {"win": win, "podium": podium, "points": points, "h2h": h2h}


# --------------------------------------------------------------------------
# forecasting one race
# --------------------------------------------------------------------------


@dataclass
class RaceForecast:
    year: int
    rnd: int
    event_name: str
    drivers: list[str]
    positions: np.ndarray        # (n_scenarios, n_drivers) simulated positions
    actual: np.ndarray           # (n_drivers,) real finish position
    grid: np.ndarray             # (n_drivers,) starting slot
    sim_stops: float
    sim_sc_laps: float
    sim_overtakes: float
    real_stops: float
    real_sc_laps: float
    real_overtakes: float
    seconds_per_scenario: float

    def prob_at_most(self, cutoff: int) -> np.ndarray:
        return (self.positions <= cutoff).mean(axis=0)

    def prob_h2h(self, a: int, b: int) -> float:
        return float((self.positions[:, a] < self.positions[:, b]).mean())

    @property
    def sim_median(self) -> np.ndarray:
        return np.median(self.positions, axis=0)


def forecast_race(
    year: int,
    rnd: int,
    n_scenarios: int = 500,
    seed: int | None = None,
    version: str = PACE_MODEL_VERSION,
    engine: str = "vector",
    strategy_mode: str = "actual",
    traffic: bool = True,
    overrides: dict | None = None,
) -> RaceForecast:
    """Replay one race under N stochastic worlds and return scored forecasts.

    `engine` selects the vectorized path (default) or the scalar reference.
    They are exact-parity (tests/simulator_parity), so this only trades speed.

    `strategy_mode` decides what the forecast is allowed to know:

    - "actual": replay the drivers' real pit plans. Measures the pace, traffic
      and track-status layers in isolation, but conditions on a decision that
      was not knowable before the race.
    - "prerace": draw each driver's plan from the circuit's prior-season
      strategy distribution. Nothing about this race is used, so the result is
      a genuine pre-race forecast and is comparable with published systems
      whose oracle is pre-race.

    `traffic=False` collapses the dirty-air window to zero, disabling the
    dirty-air penalty, the overtake roll and the min-follow constraint. This
    reproduces the behaviour of the engine before the gap-measurement fix, when
    no gap ever fell inside the window, and so serves as the ablation for
    whether the traffic model as designed helps or hurts.
    """
    race = build_race_inputs(year, rnd, version=version)
    if not traffic:
        race = dataclasses.replace(race, dirty_air_gap_s=0.0)
    if overrides:
        # Gate C v3 sweeps: try candidate RaceInputs parameters (e.g. sc_pit_discount,
        # overtake_pace_gain) without touching the stored traffic calibration
        race = dataclasses.replace(race, **overrides)
    drivers = [c.driver_id for c in race.cars]
    if strategy_mode == "actual":
        strategies = actual_strategies(year, rnd)
    elif strategy_mode == "prerace":
        strategies = sampled_strategies(race, seed=7919 * year + rnd)
    else:
        raise ValueError(
            f"unknown strategy_mode {strategy_mode!r}: use 'actual' or 'prerace'"
        )
    # a driver with no recorded stint plan (e.g. lap-1 retirement) inherits a
    # plausible plan so the field size stays right; their own result is still
    # scored against reality.
    fallback = next(iter(strategies.values()))
    for d in drivers:
        strategies.setdefault(d, fallback)

    if seed is None:
        seed = 1000 * year + rnd
    scenarios = make_scenarios(n_scenarios, len(drivers), race.total_laps, seed=seed)

    if engine == "vector":
        t0 = time.time()
        vec = simulate_races(race, strategies, scenarios)
        dt = time.time() - t0
        pos = vec.finish_position.astype(np.int16)
        running = ~vec.retired
        # mean stops over cars still running, matching the scalar path
        stops_arr = np.where(running, vec.n_stops, np.nan)
        with np.errstate(invalid="ignore"):
            stops = np.nanmean(stops_arr, axis=1)
        sc, ot = vec.sc_laps, vec.n_overtakes
    elif engine == "scalar":
        pos = np.zeros((n_scenarios, len(drivers)), dtype=np.int16)
        stops, sc, ot = [], [], []
        t0 = time.time()
        for k, sc_rnd in enumerate(scenarios):
            res = simulate_race(race, strategies, sc_rnd)
            rank = {d: i + 1 for i, d in enumerate(res.finish_order)}
            pos[k] = [rank[d] for d in drivers]
            stops.append(
                np.mean([v for d, v in res.n_stops.items() if d not in res.retired])
            )
            sc.append(res.sc_laps)
            ot.append(res.n_overtakes)
        dt = time.time() - t0
    else:
        raise ValueError(f"unknown engine {engine!r}: use 'vector' or 'scalar'")

    res_df = _results()
    act = res_df[(res_df["year"] == year) & (res_df["round"] == rnd)].set_index(
        "driver_id"
    )
    sess = pd.read_parquet(SILVER_DIR / "sessions.parquet")
    name = sess[
        (sess["year"] == year) & (sess["round"] == rnd) & (sess["session_id"] == "R")
    ]["event_name"].iat[0]

    return RaceForecast(
        year=year,
        rnd=rnd,
        event_name=str(name),
        drivers=drivers,
        positions=pos,
        actual=np.array(
            [float(act["finish_position"].get(d, np.nan)) for d in drivers]
        ),
        grid=np.array([c.grid_position for c in race.cars]),
        sim_stops=float(np.mean(stops)),
        sim_sc_laps=float(np.mean(sc)),
        sim_overtakes=float(np.mean(ot)),
        real_stops=real_stops(year, rnd),
        real_sc_laps=real_sc_laps(year, rnd),
        real_overtakes=real_overtakes(year, rnd),
        seconds_per_scenario=dt / n_scenarios,
    )


# --------------------------------------------------------------------------
# pooling forecasts into calibration targets
# --------------------------------------------------------------------------


def build_targets(forecasts: list[RaceForecast]) -> dict[str, dict]:
    """Pool per-driver and per-pair forecasts across races into scored targets."""
    clim = grid_climatology()
    acc: dict[str, dict[str, list]] = {
        t: {"p": [], "y": [], "ref": []}
        for t in ("win", "podium", "points", "h2h")
    }

    for f in forecasts:
        ok = np.isfinite(f.actual)
        for target, cutoff in (
            ("win", 1),
            ("podium", PODIUM_CUTOFF),
            ("points", POINTS_CUTOFF),
        ):
            p = f.prob_at_most(cutoff)[ok]
            y = (f.actual[ok] <= cutoff).astype(float)
            slots = np.clip(f.grid[ok].astype(int), 1, 24)
            ref = np.array([clim[target][s] for s in slots])
            acc[target]["p"].extend(p.tolist())
            acc[target]["y"].extend(y.tolist())
            acc[target]["ref"].extend(ref.tolist())

        idx = np.flatnonzero(ok)
        for ai in range(len(idx)):
            for bi in range(ai + 1, len(idx)):
                a, b = int(idx[ai]), int(idx[bi])
                acc["h2h"]["p"].append(f.prob_h2h(a, b))
                acc["h2h"]["y"].append(float(f.actual[a] < f.actual[b]))
                gap = int(np.clip(f.grid[a] - f.grid[b], -23, 23))
                acc["h2h"]["ref"].append(clim["h2h"][gap])

    return {
        t: {k: np.asarray(v, dtype=float) for k, v in d.items()}
        for t, d in acc.items()
    }


def score_targets(targets: dict[str, dict], n_bins: int = 10) -> dict[str, dict]:
    return {
        t: cal.summarize(t, d["p"], d["y"], reference_probs=d["ref"], n_bins=n_bins).to_dict()
        for t, d in targets.items()
    }
