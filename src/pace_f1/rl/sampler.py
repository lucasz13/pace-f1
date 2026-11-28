"""Race pool and multi-race environment for policy training (Stage 4).

A policy trained on one race is a lookup table for that race. Training must
sample across many races and focal drivers, so `MultiRaceEnv` re-draws a
(race, focal driver) pair from a pool at every reset and delegates the episode
to a fresh `PitStopEnv`. Rivals replay their actual plans (design question 1 in
the manuscript: the default "best response to the observed field").

Building a pool is slow (silver-table reads per race), so it is cached on disk
keyed by seasons and pace-model version; delete the cache after any refit.
"""

from __future__ import annotations

import hashlib
import pickle

import gymnasium as gym
import numpy as np
import pandas as pd

from pace_f1.envs.gym_env import PitStopEnv
from pace_f1.settings import ARTIFACT_DIR, SILVER_DIR
from pace_f1.sim.state import RaceInputs, Strategy

Pool = list[tuple[RaceInputs, dict[str, Strategy]]]


def usable_focals(race: RaceInputs, strat: dict[str, Strategy]) -> list:
    """Cars whose ACTUAL plan is a legal full-race strategy under the dry rules.

    A driver who retired before stopping, or whose race ran under a red-flag
    waiver, leaves a plan the simulator cannot execute; measuring a policy
    against that reference is noise (the mask forces a deviation and A stops
    meaning 'places gained on the team's call'). Such cars remain in the field
    as rivals; they are just never the focal car.
    """
    from pace_f1.sim.scalar_engine import legal_strategy

    return [c for c in race.cars if legal_strategy(race, c, strat[c.driver_id])]


def build_pool(years: list[int], rounds: list[int] | None = None, use_cache: bool = True) -> Pool:
    """Every buildable dry race in `years` (optionally restricted to `rounds`)."""
    from pace_f1.sim.inputs import PACE_MODEL_VERSION, actual_strategies, build_race_inputs

    from pace_f1.sim.inputs import traffic_calibration
    cal_v = traffic_calibration().get("version", "v2")   # RaceInputs carry traffic params: new calibration = new pool
    key = hashlib.md5(f"{sorted(years)}|{rounds}|{PACE_MODEL_VERSION}|{cal_v}".encode()).hexdigest()[:12]
    cache = ARTIFACT_DIR / "policies" / "_pool_cache" / f"pool_{key}.pkl"
    if use_cache and cache.exists():
        with open(cache, "rb") as f:
            return pickle.load(f)

    sess = pd.read_parquet(SILVER_DIR / "sessions.parquet")
    races = sess[(sess["session_id"] == "R") & sess["year"].isin(years)].sort_values(["year", "round"])
    pool: Pool = []
    skipped = []
    for _, ev in races.iterrows():
        y, r = int(ev["year"]), int(ev["round"])
        if rounds is not None and r not in rounds:
            continue
        try:
            race = build_race_inputs(y, r)
        except (ValueError, KeyError, IndexError) as exc:
            skipped.append((y, r, str(exc)[:60]))
            continue
        strat = actual_strategies(y, r)
        for d in [c.driver_id for c in race.cars]:
            strat.setdefault(d, next(iter(strat.values())))
        pool.append((race, strat))
    if not pool:
        raise ValueError(f"no buildable races for years={years} rounds={rounds}")
    if use_cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump(pool, f)
    return pool


class MultiRaceEnv(gym.Env):
    """Samples a (race, focal) pair per episode; exposes the PitStopEnv API."""

    metadata = PitStopEnv.metadata

    def __init__(self, pool: Pool, seed: int = 0, focal: str | None = None, **env_kw) -> None:
        super().__init__()
        if not pool:
            raise ValueError("empty race pool")
        self.pool = pool
        self.fixed_focal = focal
        self.env_kw = env_kw
        self._rng = np.random.default_rng(seed)
        self.inner: PitStopEnv | None = None
        probe = PitStopEnv(pool[0][0], pool[0][1], pool[0][0].cars[0].driver_id, **env_kw)
        self.observation_space = probe.observation_space
        self.action_space = probe.action_space

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        race, strat = self.pool[int(self._rng.integers(len(self.pool)))]
        ids = [c.driver_id for c in usable_focals(race, strat)] or [c.driver_id for c in race.cars]
        focal = self.fixed_focal if self.fixed_focal in ids else ids[int(self._rng.integers(len(ids)))]
        self.inner = PitStopEnv(race, strat, focal, seed=int(self._rng.integers(2**31 - 1)), **self.env_kw)
        obs, info = self.inner.reset()
        info["event_id"], info["focal"] = race.event_id, focal
        return obs, info

    def step(self, action):
        assert self.inner is not None, "call reset() first"
        obs, r, done, trunc, info = self.inner.step(action)
        if done:
            info["event_id"], info["focal"] = self.inner.race.event_id, self.inner.focal
        return obs, r, done, trunc, info

    def action_masks(self) -> np.ndarray:
        assert self.inner is not None
        return self.inner.action_masks()
