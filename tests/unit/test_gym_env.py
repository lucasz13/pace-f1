"""Tests for the pit-stop Gymnasium environment (Stage 4, README §16)."""

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from pace_f1.envs.gym_env import (
    ACTION_COMPOUND,
    ACTIONS,
    OBS_DIM,
    STAY_OUT,
    PitStopEnv,
)
from pace_f1.sim.scalar_engine import legal_strategy
from pace_f1.sim.state import CarInputs, RaceInputs, Strategy


def _race(n_cars=8, total_laps=40, **over) -> RaceInputs:
    cars = [
        CarInputs(
            driver_id=f"D{i:02d}", grid_position=i + 1, pace_mean=0.15 * i, pace_sd=0.2,
            start_compound=["SOFT", "MEDIUM", "HARD"][i % 3],
            tyre_sets={"SOFT": 8, "MEDIUM": 3, "HARD": 2},
        )
        for i in range(n_cars)
    ]
    base = dict(
        event_id="2024_1", total_laps=total_laps, ref_lap_s=92.0, cars=cars,
        deg_mean={"SOFT": 0.9, "MEDIUM": 0.6, "HARD": 0.4},
        deg_sd={"SOFT": 0.1, "MEDIUM": 0.1, "HARD": 0.1},
        base_mean={"SOFT": -0.35, "MEDIUM": 0.0, "HARD": 0.3},
        fuel_effect_pct=-3.5, pit_loss_mean_s=22.0, pit_loss_sd_s=1.5,
        sc_prob_per_lap=0.02, sc_mean_laps=4.0, retire_prob_per_lap=0.002, noise_sd_pct=0.4,
    )
    base.update(over)
    return RaceInputs(**base)


def _rivals(race):
    return {c.driver_id: Strategy(stops=((18, "HARD"),)) for c in race.cars}


def _env(**kw) -> PitStopEnv:
    race = _race()
    rivals = _rivals(race)
    rivals["D02"] = Strategy(stops=((14, "MEDIUM"), (28, "HARD")))  # D02 starts HARD
    return PitStopEnv(race, rivals, "D02", seed=3, **kw)


def _replay(env, stops):
    """Drive the env with a fixed plan, returning the terminal info."""
    obs, info = env.reset(seed=11)
    plan = dict(stops)
    done, last = False, None
    while not done:
        lap = env.lap + 1
        comp = plan.get(lap)
        a = STAY_OUT if comp is None else {v: k for k, v in ACTION_COMPOUND.items()}[comp]
        obs, r, done, _trunc, info = env.step(a)
        last = (obs, r, info)
    return last


def test_spaces_and_reset_contract():
    env = _env()
    obs, info = env.reset(seed=1)
    assert obs.shape == (OBS_DIM,) and obs.dtype == np.float32
    assert env.observation_space.contains(obs)
    assert env.action_space.n == len(ACTIONS) == 4
    assert "action_mask" in info and info["action_mask"].shape == (4,)
    assert env.ref_position is not None and 1 <= env.ref_position <= len(env.race.cars)


def test_episode_lasts_exactly_total_laps_and_pays_only_at_the_end():
    env = _env()
    env.reset(seed=2)
    rewards, steps, done = [], 0, False
    while not done:
        _, r, done, _, _ = env.step(STAY_OUT if steps != 19 else 3)  # one HARD stop at lap 20
        rewards.append(r); steps += 1
    assert steps == env.race.total_laps
    assert all(r == 0.0 for r in rewards[:-1])


def test_replaying_the_reference_plan_reproduces_the_reference_position():
    """Same world + same plan through lap-by-lap injection == the one-shot run."""
    env = _env()
    _obs, r, info = _replay(env, env.reference.stops)
    assert info["finish_position"] == env.ref_position
    assert info["absolute_value"] == 0.0
    assert r == pytest.approx(0.0)
    assert info["legal"] and info["stops"] == list(env.reference.stops)


def test_mask_never_lets_an_illegal_plan_through():
    env = _env()
    rng = np.random.default_rng(5)
    for _ in range(4):
        env.reset(seed=int(rng.integers(1000)))
        done = False
        while not done:
            mask = env.action_masks()
            assert mask[STAY_OUT] or mask.any(), "no legal action at all"
            legal = np.flatnonzero(mask)
            _, _, done, _, info = env.step(int(rng.choice(legal)))
        assert info["illegal_actions"] == 0
        assert legal_strategy(env.race, env.car, Strategy(stops=tuple(env.stops)))
        assert info["legal"]


def test_illegal_action_is_executed_as_stay_out_and_counted():
    env = _env(min_stint=5)   # stint length is a heuristic; request it to make lap 1 illegal
    env.reset(seed=7)
    # D02 has 2 HARD sets and started on HARD -> one more HARD is fine, two are not
    env.step(3)                       # lap 1: pit HARD (legal? min stint 5 -> masked)
    assert env.illegal_actions == 1 and env.stops == []


def test_no_stop_is_ever_offered_on_the_final_lap_or_inside_min_stint():
    env = _env(min_stint=6)
    env.reset(seed=8)
    env.lap = 0
    env.step(STAY_OUT)
    for _ in range(4):
        env.step(STAY_OUT)
    # now at lap 5; a stop at lap 6 is min_stint from lap 0 -> allowed; at lap 5 it was not
    env.step(2)                       # lap 6 MEDIUM
    assert env.stops and env.stops[-1] == (6, "MEDIUM")
    mask = env.action_masks()         # lap 7 next: within min_stint of lap 6
    assert mask[STAY_OUT] and not mask[1:].any()
    # run to the last lap and check the mask there
    while env.lap < env.race.total_laps - 1:
        env.step(STAY_OUT)
    mask = env.action_masks()
    assert mask[STAY_OUT] and not mask[1:].any()


def test_same_seed_same_world_same_outcome():
    a = _env(); b = _env()
    ra = _replay(a, ((15, "MEDIUM"),))
    rb = _replay(b, ((15, "MEDIUM"),))
    assert ra[2]["finish_position"] == rb[2]["finish_position"]
    assert np.array_equal(ra[0], rb[0])


def test_observations_stay_in_bounds_throughout():
    env = _env()
    env.reset(seed=9)
    done = False
    while not done:
        mask = env.action_masks()
        obs, _, done, _, _ = env.step(int(np.flatnonzero(mask)[-1]))
        assert env.observation_space.contains(obs), obs
        assert np.isfinite(obs).all()


def test_unknown_focal_is_rejected():
    race = _race()
    with pytest.raises(ValueError, match="not in race"):
        PitStopEnv(race, _rivals(race), "ZZZ")


def test_mask_forces_a_stop_before_a_one_compound_finish_becomes_inevitable():
    """Regression: an agent that stays out whenever allowed must still finish legal.

    The random-action test above passes by luck (random pits legalise the plan);
    the always-stay-out agent is the case that exposes a permissive STAY_OUT.
    """
    env = _env()
    for seed in range(6):
        env.reset(seed=seed)
        done = False
        while not done:
            mask = env.action_masks()
            if mask[STAY_OUT]:
                a = STAY_OUT
            else:
                # forced to stop: take the hardest legal compound
                a = int(np.flatnonzero(mask[1:])[-1] + 1)
            _, _, done, _, info = env.step(a)
        assert info["legal"], f"seed {seed}: plan {info['stops']} ended illegal"
        assert info["illegal_actions"] == 0
        assert legal_strategy(env.race, env.car, Strategy(stops=tuple(env.stops)))


def test_mask_is_never_empty():
    env = _env()
    for seed in range(3):
        env.reset(seed=seed)
        done = False
        while not done:
            mask = env.action_masks()
            assert mask.any()
            _, _, done, _, _ = env.step(int(np.flatnonzero(mask)[0]))


def test_mask_in_obs_appends_the_legality_bits():
    env = _env(mask_in_obs=True)
    obs, _ = env.reset(seed=4)
    assert obs.shape == (OBS_DIM + len(ACTIONS),)
    assert np.array_equal(obs[OBS_DIM:].astype(bool), env.action_masks())
    obs, *_ = env.step(STAY_OUT)
    assert np.array_equal(obs[OBS_DIM:].astype(bool), env.action_masks())


def test_illegal_penalty_is_charged_on_the_step_and_action_still_not_executed():
    env = _env(illegal_penalty=0.7, min_stint=5)
    env.reset(seed=4)
    _, r, _, _, _ = env.step(3)         # lap 1 pit is inside min_stint -> illegal
    assert r == pytest.approx(-0.7)
    assert env.illegal_actions == 1 and env.stops == []
    _, r, _, _, _ = env.step(STAY_OUT)  # legal -> no charge
    assert r == 0.0


def test_unmasked_always_stay_out_policy_is_forced_legal_and_counted():
    """Regression: an illegal STAY_OUT on the forced-stop lap must be replaced by
    a legal pit, so even a policy that ignores the mask cannot finish illegal."""
    env = _env(illegal_penalty=0.5)
    for seed in range(4):
        env.reset(seed=seed)
        done, charged = False, 0.0
        while not done:
            _, r, done, _, info = env.step(STAY_OUT)   # ignores the mask entirely
            charged += -r if r < 0 and not done else 0.0
        assert info["legal"], f"seed {seed}: {info['stops']}"
        assert info["illegal_actions"] >= 1
        assert info["n_stops"] >= 1
        assert legal_strategy(env.race, env.car, Strategy(stops=tuple(env.stops)))


def test_mask_hits_are_counted_per_rule_and_reported():
    env = _env()
    env.reset(seed=1)
    done = False
    while not done:
        _, _, done, _, info = env.step(STAY_OUT)
    hits = info["mask_hits"]
    assert set(hits) == {"inventory", "two_compound", "final_lap", "pit_closed",
                         "stop_bound", "tyre_support"}
    assert hits["final_lap"] >= 1 and hits["two_compound"] >= 1   # forced stop happened
    assert hits["pit_closed"] == 0                                # hook inert until red flags exist


def test_reactive_rivals_draw_fresh_plans_but_keep_the_focal_reference():
    from pace_f1.sim.state import RivalRule

    race = _race()
    rivals = _rivals(race)
    env = PitStopEnv(race, rivals, "D02", seed=3, rival_plans="sampled",
                     rival_rule=RivalRule(sc_window_laps=8, undercut_gap_s=2.5))
    assert "D02" in env.rival_rule.exclude                       # focal never reacts
    plans_a = None
    for seed in (1, 2):
        env.reset(seed=seed)
        others = {d: s.stops for d, s in env.episode_rivals.items() if d != "D02"}
        assert env.episode_rivals["D02"].stops == rivals["D02"].stops   # reference unchanged
        assert any(st != rivals[d].stops for d, st in others.items())   # rivals were re-drawn
        if plans_a is None:
            plans_a = others
        else:
            assert others != plans_a                                    # and differ per episode
    # episode still runs to the flag and reports reactions
    done = False
    while not done:
        _, _, done, _, info = env.step(STAY_OUT)
    assert "rival_reactions" in info and info["rival_reactions"] >= 0


def test_unknown_rival_plans_mode_is_rejected():
    race = _race()
    with pytest.raises(ValueError, match="rival_plans"):
        PitStopEnv(race, _rivals(race), "D02", rival_plans="telepathic")


def test_tyre_support_caps_every_stint_and_keeps_real_plans_legal():
    """D-63: with `max_stint` set, the DP never plans a stint past the cap, the
    mask forbids staying out past it, and the race's own real plans stay legal."""
    from pace_f1.planners.dynamic_programming import solve
    from pace_f1.sim.inputs import tyre_support, with_tyre_support

    env = _env()
    race, strat = env.race, env.rivals
    cap = tyre_support(race, strat)
    for car in race.cars:          # every real plan sits inside its own support
        plan = strat[car.driver_id]
        laps = [0] + [l for l, _ in plan.stops] + [race.total_laps]
        comps = [car.start_compound] + [c for _, c in plan.stops]
        assert all(laps[i + 1] - laps[i] <= cap[c] for i, c in enumerate(comps))

    tight = {c: max(6, v // 2) for c, v in cap.items()}
    import dataclasses
    capped = dataclasses.replace(race, max_stint=tight)
    res = solve(capped, capped.cars[env.idx], max_stops=8)
    laps = [0] + [l for l, _ in res.strategy.stops] + [race.total_laps]
    comps = [res.start_compound] + [c for _, c in res.strategy.stops]
    assert all(laps[i + 1] - laps[i] <= tight[c] for i, c in enumerate(comps))

    env2 = type(env)(capped, strat, env.focal, max_stops=8)
    env2.reset(seed=0)
    done = False
    while not done:
        _, _, done, _, info = env2.step(STAY_OUT)     # stay out whenever allowed
    assert info["mask_hits"]["tyre_support"] >= 1
    assert with_tyre_support(race, strat).max_stint == cap
