"""Score fixed-plan planners on the SAME CRN worlds as the RL arms (README §13.5).

`evaluate_policy` in rl/ppo.py seeds every (race, focal, episode) world with
    seed + 10_000*race_index + 100*focal_index + episode
This module reproduces that seeding exactly, so a template, the DP relaxation
or an MCTS plan can be put in the same table as a learned policy and the
difference is attributable to the decision-maker, not to the worlds drawn.

A `plan_fn(race, rival_strategies, focal_id) -> Strategy` decides the whole
plan BEFORE the race (pre-race planning, Gate D); it is then executed in the
environment lap by lap so legality masking and the reference comparison are
identical to the learned arms.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from pace_f1.envs.gym_env import ACTION_COMPOUND, STAY_OUT, PitStopEnv
from pace_f1.rl.sampler import Pool, usable_focals
from pace_f1.sim.state import RaceInputs, Strategy

PlanFn = Callable[[RaceInputs, dict[str, Strategy], str], Strategy]
_COMP_TO_ACTION = {v: k for k, v in ACTION_COMPOUND.items()}


def evaluate_plan_fn(plan_fn: PlanFn, pool: Pool, cfg: dict, seed: int = 12345,
                     max_races: int | None = None, name: str = "planner") -> dict:
    rows = []
    for ri, (race, strat) in enumerate(pool[: max_races or len(pool)]):
        for fi, car in enumerate(usable_focals(race, strat)):
            plan = plan_fn(race, strat, car.driver_id)
            stops = dict(plan.stops)
            for ep in range(cfg["eval_episodes_per_race"]):
                from pace_f1.rl.ppo import _env_kw

                env = PitStopEnv(race, strat, car.driver_id,
                                 seed=seed + 10_000 * ri + 100 * fi + ep, **_env_kw(cfg))
                env.reset()
                done = False
                while not done:
                    comp = stops.get(env.lap + 1)
                    a = STAY_OUT if comp is None else _COMP_TO_ACTION[comp]
                    _, r, done, _, info = env.step(a)
                rows.append({
                    "planner": name, "event_id": race.event_id, "focal": car.driver_id, "episode": ep,
                    "finish_position": info["finish_position"], "reference_position": info["reference_position"],
                    "absolute_value": info["absolute_value"], "legal": info["legal"],
                    "n_stops": info["n_stops"], "illegal_actions": info["illegal_actions"],
                    "retired": info["retired"], "reward": r,
                    "peer_value": info.get("peer_value", 0.0), "n_peers": info.get("n_peers", 0),
                    "sc_total": info.get("sc_total", -1), "rival_reactions": info.get("rival_reactions", 0),
                    "stops": info.get("stops", []),
                })
    a = np.array([r["absolute_value"] for r in rows])
    return {
        "planner": name, "n_episodes": len(rows),
        "mean_finish_position": float(np.mean([r["finish_position"] for r in rows])),
        "mean_reference_position": float(np.mean([r["reference_position"] for r in rows])),
        "mean_absolute_value": float(a.mean()),
        "absolute_value_ci90": [float(np.quantile(a, 0.05)), float(np.quantile(a, 0.95))],
        "share_better_than_reference": float((a > 0).mean()),
        "share_worse_than_reference": float((a < 0).mean()),
        "illegal_plan_rate": float(np.mean([not r["legal"] for r in rows])),
        "illegal_action_rate_per_episode": float(np.mean([r["illegal_actions"] for r in rows])),
        "mean_stops": float(np.mean([r["n_stops"] for r in rows])),
        "mean_peer_value": float(np.mean([r["peer_value"] for r in rows])),
        "mean_n_peers": float(np.mean([r["n_peers"] for r in rows])),
        "episodes": rows,
    }


# ---- planners as plan functions ---------------------------------------------

def reference_plan(race, strat, focal) -> Strategy:
    """The driver's actual plan: absolute value is identically zero by construction."""
    return strat[focal]


def template_plan(name: str = "1-stop balanced hard") -> PlanFn:
    from pace_f1.planners.rules import rule_templates

    def _fn(race, strat, focal):
        car = next(c for c in race.cars if c.driver_id == focal)
        t = rule_templates(race, car)
        if name in t:
            return t[name]
        return next(iter(t.values())) if t else strat[focal]   # fall back if illegal for this car
    return _fn


def dp_plan(race, strat, focal) -> Strategy:
    """Traffic-free DP optimum (a relaxation; useful because it fails informatively)."""
    from pace_f1.planners import dynamic_programming as dp

    car = next(c for c in race.cars if c.driver_id == focal)
    return dp.solve(race, car).strategy


def mcts_plan(iterations: int = 200, scenarios: int = 120, seed: int = 7) -> PlanFn:
    """Pre-race MCTS. Expensive (~15 s per driver); use `max_races` when scoring."""
    from pace_f1.planners.mcts import StrategyMCTS
    from pace_f1.sim.rng import make_scenarios

    def _fn(race, strat, focal):
        pool = make_scenarios(scenarios, len(race.cars), race.total_laps, seed=seed)
        return StrategyMCTS(race, strat, focal, pool, lap_step=3, seed=seed).run(
            iterations=iterations, refine=8
        ).best_plan
    return _fn


# ---- closed-loop (state-reading) baselines ------------------------------------

def evaluate_state_policy(make_policy, pool: Pool, cfg: dict, seed: int = 12345,
                          max_races: int | None = None, name: str = "state-policy") -> dict:
    """Like `evaluate_plan_fn`, but the decision-maker reads the live env state each
    lap: `make_policy(race, strat, focal)` returns `f(env) -> action`."""
    rows = []
    for ri, (race, strat) in enumerate(pool[: max_races or len(pool)]):
        for fi, car in enumerate(usable_focals(race, strat)):
            pol = make_policy(race, strat, car.driver_id)
            for ep in range(cfg["eval_episodes_per_race"]):
                from pace_f1.rl.ppo import _env_kw

                env = PitStopEnv(race, strat, car.driver_id, seed=seed + 10_000 * ri + 100 * fi + ep, **_env_kw(cfg))
                env.reset()
                done = False
                while not done:
                    _, r, done, _, info = env.step(pol(env))
                rows.append({
                    "planner": name, "event_id": race.event_id, "focal": car.driver_id, "episode": ep,
                    "finish_position": info["finish_position"], "reference_position": info["reference_position"],
                    "absolute_value": info["absolute_value"], "legal": info["legal"],
                    "n_stops": info["n_stops"], "illegal_actions": info["illegal_actions"],
                    "retired": info["retired"], "reward": r,
                    "peer_value": info.get("peer_value", 0.0), "n_peers": info.get("n_peers", 0),
                    "sc_total": info.get("sc_total", -1), "rival_reactions": info.get("rival_reactions", 0),
                    "stops": info.get("stops", []),
                })
    a = np.array([r["absolute_value"] for r in rows])
    return {
        "planner": name, "n_episodes": len(rows),
        "mean_absolute_value": float(a.mean()),
        "absolute_value_ci90": [float(np.quantile(a, 0.05)), float(np.quantile(a, 0.95))],
        "share_better_than_reference": float((a > 0).mean()),
        "share_worse_than_reference": float((a < 0).mean()),
        "illegal_plan_rate": float(np.mean([not r["legal"] for r in rows])),
        "mean_stops": float(np.mean([r["n_stops"] for r in rows])),
        "episodes": rows,
    }


def dp_replanner(race, strat, focal, sc_react: bool = True):
    """Closed-loop traffic-free DP read from the live own-state each lap
    (planners.dynamic_programming.DPReplanner). With `sc_react` it re-decides
    under a safety car with the discounted pit loss; without it, it is the
    open-loop DP made aware of the real lap-1 state (a car that pitted on lap 1
    is planned from the tyre it is actually on)."""
    from pace_f1.planners.dynamic_programming import DPReplanner

    car = next(c for c in race.cars if c.driver_id == focal)
    rp = DPReplanner(race, car, sc_react=sc_react)

    def _act(env: PitStopEnv) -> int:
        st = env.state
        i = env.idx
        if st is not None and not bool(st.alive[0, i]):
            return 0          # retired: nothing to decide
        if st is None:
            comp, age, sc = car.start_compound, 0, False
        else:
            comp = st.compound_names[int(st.compound[0, i])]
            age = int(round(float(st.tyre_age[0, i])))
            sc = int(st.sc_remaining[0]) > 0
        used = [car.start_compound] + [c for _, c in env.stops]
        return rp.act(env.lap, comp, age, len(env.stops), used, sc, env.action_masks())
    return _act


def dp_lap1_plan(race, strat, focal):
    """Open-loop DP that plans from the real lap-1 tyre state (no SC reaction)."""
    return dp_replanner(race, strat, focal, sc_react=False)
