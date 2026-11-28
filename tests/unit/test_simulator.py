"""Property tests for the scalar race engine (README §16)."""

import numpy as np
import pytest

from pace_f1.sim.rng import make_scenarios
from pace_f1.sim.scalar_engine import legal_strategy, simulate_race
from pace_f1.sim.state import CarInputs, RaceInputs, Strategy


def _race(n_cars=6, total_laps=40, **overrides) -> RaceInputs:
    cars = [
        CarInputs(
            driver_id=f"D{i:02d}",
            grid_position=i + 1,
            pace_mean=0.1 * i,
            pace_sd=0.2,
            start_compound="MEDIUM",
            tyre_sets={"SOFT": 3, "MEDIUM": 3, "HARD": 3},
        )
        for i in range(n_cars)
    ]
    base = dict(
        event_id="test",
        total_laps=total_laps,
        ref_lap_s=90.0,
        cars=cars,
        deg_mean={"SOFT": 0.8, "MEDIUM": 0.55, "HARD": 0.4},
        deg_sd={"SOFT": 0.1, "MEDIUM": 0.1, "HARD": 0.1},
        base_mean={"SOFT": -0.3, "MEDIUM": 0.0, "HARD": 0.25},
        fuel_effect_pct=-3.5,
        pit_loss_mean_s=22.0,
        pit_loss_sd_s=1.5,
        sc_prob_per_lap=0.01,
        sc_mean_laps=4.0,
        retire_prob_per_lap=0.0005,
        noise_sd_pct=0.4,
    )
    base.update(overrides)
    return RaceInputs(**base)


def _strategies(race, pit_lap=18, compound="HARD"):
    return {c.driver_id: Strategy(stops=((pit_lap, compound),)) for c in race.cars}


def test_crn_identical_scenario_identical_outcome():
    race = _race()
    strat = _strategies(race)
    rnd = make_scenarios(1, len(race.cars), race.total_laps, seed=42)[0]
    r1 = simulate_race(race, strat, rnd)
    r2 = simulate_race(race, strat, rnd)
    assert r1.finish_order == r2.finish_order
    assert r1.total_time_s == r2.total_time_s


def test_no_nan_and_positive_times():
    race = _race()
    strat = _strategies(race)
    for rnd in make_scenarios(20, len(race.cars), race.total_laps, seed=7):
        res = simulate_race(race, strat, rnd)
        for t in res.total_time_s.values():
            assert np.isfinite(t) and t > 0


def test_higher_pit_loss_never_helps_deterministically():
    slow = _race(pit_loss_mean_s=30.0, sc_prob_per_lap=0.0, retire_prob_per_lap=0.0,
                 randomize_pace=False, noise_sd_pct=0.0, pit_loss_sd_s=0.0)
    fast = _race(pit_loss_mean_s=20.0, sc_prob_per_lap=0.0, retire_prob_per_lap=0.0,
                 randomize_pace=False, noise_sd_pct=0.0, pit_loss_sd_s=0.0)
    strat = _strategies(fast)
    rnd = make_scenarios(1, len(fast.cars), fast.total_laps, seed=1)[0]
    r_fast = simulate_race(fast, strat, rnd)
    r_slow = simulate_race(slow, strat, rnd)
    for d in r_fast.total_time_s:
        assert r_slow.total_time_s[d] >= r_fast.total_time_s[d]


def test_stops_counted_and_legality():
    race = _race()
    strat = _strategies(race, pit_lap=15)
    rnd = make_scenarios(1, len(race.cars), race.total_laps, seed=3)[0]
    res = simulate_race(race, strat, rnd)
    for d, n in res.n_stops.items():
        if d not in res.retired:
            assert n == 1
    car = race.cars[0]
    assert legal_strategy(race, car, Strategy(stops=((15, "HARD"),)))
    # one-compound race violates the mandatory two-compound rule
    assert not legal_strategy(race, car, Strategy(stops=((15, "MEDIUM"),)))
    # cannot use more sets than allocated
    too_many = Strategy(stops=tuple((5 + k, "SOFT") for k in range(4)))
    assert not legal_strategy(race, car, too_many)
    # pit lap outside race distance is illegal
    assert not legal_strategy(race, car, Strategy(stops=((race.total_laps, "HARD"),)))


def test_faster_car_usually_wins():
    # fixed pace (no posterior redraw): only lap noise can shuffle the order
    race = _race(sc_prob_per_lap=0.0, retire_prob_per_lap=0.0, randomize_pace=False)
    strat = _strategies(race)
    wins = 0
    scenarios = make_scenarios(50, len(race.cars), race.total_laps, seed=11)
    for rnd in scenarios:
        res = simulate_race(race, strat, rnd)
        if res.finish_order[0] == "D00":  # fastest car, pole
            wins += 1
    assert wins >= 35


def test_crn_branch_comparison_isolates_action_effect():
    """Same scenario, one driver pits later: only strategy-driven changes."""
    race = _race(sc_prob_per_lap=0.0, retire_prob_per_lap=0.0)
    rnd = make_scenarios(1, len(race.cars), race.total_laps, seed=9)[0]
    s1 = _strategies(race, pit_lap=15)
    s2 = dict(s1)
    s2["D03"] = Strategy(stops=((25, "HARD"),))
    r1 = simulate_race(race, s1, rnd)
    r2 = simulate_race(race, s2, rnd)
    assert r1.n_stops["D03"] == r2.n_stops["D03"] == 1
    # the two worlds are otherwise identical in latent randomness
    assert r1.retired == r2.retired


def test_regulatory_stint_cap_overrides_support_floor():
    """Qatar 2025's 25-lap limit binds even where the unobserved floor is higher (D-72)."""
    import dataclasses

    from pace_f1.sim.inputs import UNOBSERVED_STINT_CAP, regulatory_stint_cap, tyre_support

    assert regulatory_stint_cap("2025_23") == 25
    assert regulatory_stint_cap("2023_17") == 18
    assert regulatory_stint_cap("2024_1") is None
    assert UNOBSERVED_STINT_CAP["HARD"] > 25          # the floor alone would exceed the rule
    race = _race()
    strat = {c.driver_id: Strategy(stops=((20, "HARD"), (40, "MEDIUM"))) for c in race.cars}
    free = tyre_support(race, strat)
    capped = tyre_support(dataclasses.replace(race, event_id="2025_23"), strat)
    assert max(capped.values()) <= 25
    assert capped["HARD"] == min(free["HARD"], 25)
