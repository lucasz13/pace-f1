"""C1: opponent-information leakage audit (NEXT_ICML2027.md §3, decision D-15).

These are correctness tests on numbers already in the manuscript draft, not
exploratory checks. The +0.170 positions attributed to supplying a planner with
the rivals' nominal plans (§3.7) is only meaningful if no *other* decision-maker
already had that information by a side channel. Three things must hold:

1. the focal policy's observation is a function of the realised race state and
   its own plan, never of what the rivals intend to do next;
2. nothing about the future — neither the world's randomness nor a rival
   reaction that has not yet fired — reaches the observation used to choose the
   current lap's action;
3. the closed-loop search's rival belief conditions on completed stops only.

Point 3 was audited by hand once and a defect was found that was worth 0.14
positions, roughly three times the headline gap it was being compared against.
It is asserted here rather than re-checked by eye.

The tests run against the production environment configuration, so they audit
the path that produced the reported results. They skip if the silver tables or
the fitted pace models are absent.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from pace_f1.envs.gym_env import OBS_DIM, OBS_V2_EXTRA, STAY_OUT, PitStopEnv
from pace_f1.sim.rng import make_scenarios
from pace_f1.sim.state import Strategy

CONFIG = "configs/rl/grpo_v2_10m_v3b.yaml"


@pytest.fixture(scope="module")
def pool():
    from pace_f1.rl.ppo import load_config
    from pace_f1.rl.sampler import build_pool

    try:
        p = build_pool([2024])
    except (FileNotFoundError, ValueError, KeyError) as exc:  # pragma: no cover
        pytest.skip(f"2024 race pool unavailable: {exc}")
    if not p:
        pytest.skip("2024 race pool is empty")
    load_config(CONFIG)  # fail early if the production config has moved
    return p


@pytest.fixture(scope="module")
def env_kw():
    from pace_f1.rl.ppo import DEFAULTS, _env_kw, load_config

    return _env_kw({**DEFAULTS, **load_config(CONFIG)})


def _advance(env, laps: int):
    """Step the environment forward, staying out, to a mid-race state."""
    while env.lap < laps and env.lap + 1 < env.race.total_laps:
        mask = env.action_masks()
        a = STAY_OUT if mask[STAY_OUT] else int(np.flatnonzero(mask)[-1])
        _, _, done, _, _ = env.step(a)
        if done:
            break


def _future_variants(plans: dict[str, Strategy], focal: str, lap: int, total_laps: int,
                     seed: int) -> dict[str, Strategy]:
    """Same completed history, deliberately different intentions from here on.

    Randomised rather than a fixed ladder. A deterministic replacement can leave
    a leaked *summary* of the rivals' plans unchanged by coincidence — a fixed
    offset made the earliest future stop land on the same lap as the real one,
    and an injected leak of that statistic went undetected. Drawing the
    replacement laps makes such a collision vanishingly unlikely, and the caller
    checks several draws.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for d, plan in plans.items():
        if d == focal:
            out[d] = plan
            continue
        done_stops = tuple(s for s in plan.stops if s[0] <= lap)
        n_future = sum(1 for s in plan.stops if s[0] > lap)
        laps = sorted(rng.choice(range(lap + 1, total_laps), size=min(n_future, max(1, total_laps - lap - 2)),
                                 replace=False).tolist()) if n_future else []
        comps = rng.choice(["SOFT", "MEDIUM", "HARD"], size=len(laps))
        out[d] = Strategy(stops=done_stops + tuple((int(l), str(c)) for l, c in zip(laps, comps)))
    return out


# --------------------------------------------------------------- observation


def test_observation_is_invariant_to_rival_future_plans(pool, env_kw):
    """No rival intention may reach the focal observation.

    Property rather than inspection: hold the realised state fixed, replace every
    rival's *future* stops with different ones, and require the observation to be
    bit-identical. This catches a leak through any feature, including ones added
    later without this test in mind.
    """
    race, strat = pool[0]
    focal = race.cars[0].driver_id
    for lap in (1, 12, 25):
        env = PitStopEnv(race, strat, focal, seed=17, **env_kw)
        env.reset()
        _advance(env, lap)
        before = env._obs().copy()
        mask_before = env.action_masks().copy()

        baseline = dict(env.episode_rivals)
        for draw in range(5):
            env.episode_rivals = _future_variants(baseline, focal, env.lap,
                                                  race.total_laps, seed=1000 + draw)
            assert np.array_equal(before, env._obs()), (
                f"observation at lap {env.lap} changed when rivals' future plans changed "
                f"(draw {draw})"
            )
            assert np.array_equal(mask_before, env.action_masks())


def test_observation_is_invariant_to_future_randomness(pool, env_kw):
    """Nothing about the unrealised future may reach the current observation."""
    race, strat = pool[0]
    focal = race.cars[0].driver_id
    env = PitStopEnv(race, strat, focal, seed=23, **env_kw)
    env.reset()
    _advance(env, 15)
    before = env._obs().copy()

    env.scenario = make_scenarios(1, len(race.cars), race.total_laps, seed=999_983)[0]
    assert np.array_equal(before, env._obs()), "observation depends on future world randomness"


def test_observation_width_is_declared(pool, env_kw):
    """Guard the feature count, so a rival-plan feature cannot be added silently."""
    race, strat = pool[0]
    env = PitStopEnv(race, strat, race.cars[0].driver_id, seed=1, **env_kw)
    obs, _ = env.reset()
    expected = OBS_DIM + (OBS_V2_EXTRA if env.obs_version == "v2" else 0)
    assert env.obs_dim == expected
    assert obs.shape == (expected,)
    assert np.isfinite(obs).all()


# ------------------------------------------------------------- rival reaction


def test_focal_is_excluded_from_the_rival_rule(pool, env_kw):
    """The focal car must never be driven by the reactive rule it is measured against."""
    if env_kw.get("rival_rule") is None:
        pytest.skip("configuration has no reactive rival rule")
    race, strat = pool[0]
    for car in race.cars[:5]:
        env = PitStopEnv(race, strat, car.driver_id, seed=5, **env_kw)
        assert car.driver_id in env.rival_rule.exclude


def test_reaction_is_not_visible_before_it_fires(pool, env_kw):
    """A reaction taken during lap L+1 cannot appear in the observation used to
    choose lap L+1's action: that observation is a function of the state after L
    completed laps, which the reaction has not yet touched."""
    if env_kw.get("rival_rule") is None:
        pytest.skip("configuration has no reactive rival rule")
    race, strat = pool[0]
    focal = race.cars[0].driver_id
    env = PitStopEnv(race, strat, focal, seed=31, **env_kw)
    env.reset()
    _advance(env, 18)

    lap_before = env.lap
    obs_before = env._obs().copy()
    state_before = env.state
    env.step(STAY_OUT)

    # the pre-decision observation is reproducible from the pre-decision state
    # alone, after the step has advanced the race and possibly fired reactions
    probe = PitStopEnv(race, strat, focal, seed=31, **env_kw)
    probe.reset()
    probe.state, probe.lap, probe.stops = state_before, lap_before, []
    assert np.array_equal(obs_before, probe._obs())


# ------------------------------------------------------ search rival belief


def _planner(race, strat, focal, knowledge):
    from pace_f1.planners.rollout_search import RolloutSearchPlanner

    return RolloutSearchPlanner(race, strat, focal, n_rollouts=4, seed=3,
                                rival_knowledge=knowledge)


def test_search_belief_ignores_the_rivals_actual_plans(pool, env_kw):
    """Belief mode must read completed stops, never the episode's rival plans."""
    race, strat = pool[0]
    focal = race.cars[0].driver_id
    env = PitStopEnv(race, strat, focal, seed=41, **env_kw)
    env.reset()
    _advance(env, 20)

    pl = _planner(race, strat, focal, "belief")
    pl._belief = {c.driver_id: Strategy(stops=((12, "MEDIUM"), (34, "HARD"))) for c in race.cars}
    first, reset_ptr = pl._rival_plans(env, env.lap)
    assert reset_ptr, "belief plans hold only future stops and must reset the plan pointer"

    for draw in range(5):
        env.episode_rivals = _future_variants(env.episode_rivals, focal, env.lap,
                                              race.total_laps, seed=2000 + draw)
        second, _ = pl._rival_plans(env, env.lap)
        assert first == second, "the search's rival belief leaked the rivals' actual plans"


def test_search_belief_has_no_past_due_stops(pool, env_kw):
    """Every believed stop must lie in the future of the decision lap."""
    race, strat = pool[0]
    focal = race.cars[0].driver_id
    env = PitStopEnv(race, strat, focal, seed=43, **env_kw)
    env.reset()
    _advance(env, 30)
    pl = _planner(race, strat, focal, "belief")
    pl._belief = {c.driver_id: Strategy(stops=((8, "MEDIUM"), (20, "HARD"))) for c in race.cars}
    plans, _ = pl._rival_plans(env, env.lap)
    for d, plan in plans.items():
        assert all(l > env.lap for l, _ in plan.stops), f"{d} believed to stop in the past"


def test_search_belief_conditions_on_completed_stops(pool, env_kw):
    """Regression for the defect worth 0.14 positions.

    Discarding believed stops that fall before the current lap leaves mid-race
    rivals with nothing left to do, so the rollouts depict a field that never
    pits again. The belief must instead carry forward the stops a rival has not
    yet made: a car that has made none of its two believed stops still owes two.
    """
    race, strat = pool[0]
    focal = race.cars[0].driver_id
    env = PitStopEnv(race, strat, focal, seed=47, **env_kw)
    env.reset()
    _advance(env, 30)

    pl = _planner(race, strat, focal, "belief")
    pl._belief = {c.driver_id: Strategy(stops=((8, "MEDIUM"), (20, "HARD"))) for c in race.cars}
    plans, _ = pl._rival_plans(env, env.lap)

    ids = [c.driver_id for c in race.cars]
    made = env.state.stops[0]
    for i, d in enumerate(ids):
        if d == focal:
            continue
        owed = max(0, 2 - int(made[i]))
        assert len(plans[d].stops) == owed, (
            f"{d} has made {int(made[i])} of 2 believed stops but is believed to owe "
            f"{len(plans[d].stops)}; the belief is not conditioned on completed stops"
        )
    assert any(len(p.stops) > 0 for d, p in plans.items() if d != focal), (
        "no rival is believed to stop again by lap 30 — the mid-race belief has collapsed"
    )


def test_search_actual_mode_does_use_the_rival_plans(pool, env_kw):
    """Control: the oracle rung must genuinely differ, or the ladder measures nothing."""
    race, strat = pool[0]
    focal = race.cars[0].driver_id
    env = PitStopEnv(race, strat, focal, seed=53, **env_kw)
    env.reset()
    _advance(env, 20)

    pl = _planner(race, strat, focal, "actual")
    first, reset_ptr = pl._rival_plans(env, env.lap)
    assert not reset_ptr
    env.episode_rivals = _future_variants(env.episode_rivals, focal, env.lap,
                                          race.total_laps, seed=3000)
    second, _ = pl._rival_plans(env, env.lap)
    assert first != second, "'actual' mode ignored the rivals' plans; the ladder has no top rung"
