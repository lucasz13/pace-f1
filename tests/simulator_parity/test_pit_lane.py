"""Pit-lane mechanics: the shared box (D-71, plan §2.1c) and pit lane is not track (D-72)."""

import dataclasses

import numpy as np
import pytest

from pace_f1.sim.rng import make_scenarios
from pace_f1.sim.scalar_engine import simulate_race
from pace_f1.sim.state import Strategy
from pace_f1.sim.vector_engine import simulate_races

from test_scalar_vector_parity import _race  # rootdir-relative (no package __init__)

CYCLE = 6.65


def _teamed(race, box_cycle_s=CYCLE):
    """Pairs D00/D01, D02/D03, ... share a team."""
    cars = [dataclasses.replace(c, team_id=f"T{k // 2}") for k, c in enumerate(race.cars)]
    return dataclasses.replace(race, cars=cars, box_cycle_s=box_cycle_s)


def _same_lap_pairs(race, lap=14, compound="HARD"):
    """Teammates stop on the same lap; pairs stagger by two laps."""
    return {c.driver_id: Strategy(stops=((lap + 2 * (k // 2), compound),))
            for k, c in enumerate(race.cars)}


def _quiet(**kw):
    return _race(n_cars=4, total_laps=30, sc_prob_per_lap=0.0, retire_prob_per_lap=0.0,
                 noise_sd_pct=0.0, pit_loss_sd_s=0.0, randomize_pace=False, **kw)


@pytest.mark.parametrize("overrides,n_scen", [
    pytest.param(dict(), 24, id="baseline"),
    pytest.param(dict(sc_prob_per_lap=0.25), 16, id="sc-heavy"),
    pytest.param(dict(retire_prob_per_lap=0.02), 16, id="attrition"),
    pytest.param(dict(dirty_air_gap_s=6.0, overtake_base_prob=0.02), 16, id="traffic"),
])
def test_vector_matches_scalar_with_shared_box(overrides, n_scen):
    race = _teamed(_race(**overrides))
    strat = _same_lap_pairs(race)
    scenarios = make_scenarios(n_scen, len(race.cars), race.total_laps, seed=23)
    vec = simulate_races(race, strat, scenarios)
    for s, rnd in enumerate(scenarios):
        ref = simulate_race(race, strat, rnd)
        for i, drv in enumerate(vec.drivers):
            assert vec.total_time_s[s, i] == pytest.approx(ref.total_time_s[drv], rel=1e-12, abs=1e-9)
        assert [vec.drivers[i] for i in np.argsort(vec.finish_position[s])] == ref.finish_order


def test_second_car_waits_cycle_minus_gap():
    base = _quiet()
    strat = _same_lap_pairs(base)
    rnd = make_scenarios(1, 4, base.total_laps, seed=1)[0]
    off = simulate_race(_teamed(base, 0.0), strat, rnd)
    on = simulate_race(_teamed(base), strat, rnd)
    # the leader of each pair is unaffected; the follower loses what the queue says
    for lead, follow in (("D00", "D01"), ("D02", "D03")):
        assert on.total_time_s[lead] == pytest.approx(off.total_time_s[lead])
        cost = on.total_time_s[follow] - off.total_time_s[follow]
        assert 0.0 < cost <= CYCLE + 1e-9


def test_no_wait_when_teammates_stop_on_different_laps():
    base = _quiet()
    strat = {c.driver_id: Strategy(stops=((12 + 3 * k, "HARD"),)) for k, c in enumerate(base.cars)}
    rnd = make_scenarios(1, 4, base.total_laps, seed=1)[0]
    off = simulate_race(_teamed(base, 0.0), strat, rnd)
    on = simulate_race(_teamed(base), strat, rnd)
    assert on.total_time_s == pytest.approx(off.total_time_s)


def test_disabled_without_team_ids():
    base = dataclasses.replace(_quiet(), box_cycle_s=CYCLE)   # no team_id on any car
    strat = _same_lap_pairs(base)
    rnd = make_scenarios(1, 4, base.total_laps, seed=1)[0]
    ref = simulate_race(dataclasses.replace(base, box_cycle_s=0.0), strat, rnd)
    assert simulate_race(base, strat, rnd).total_time_s == pytest.approx(ref.total_time_s)


# ---------------------------------------------------------------- D-72
def _one_stopper():
    return {"D00": Strategy(stops=((14, "HARD"),)), "D01": Strategy(stops=((20, "HARD"),)),
            "D02": Strategy(stops=((22, "HARD"),)), "D03": Strategy(stops=((24, "HARD"),))}


@pytest.mark.parametrize("legacy", [False, True])
def test_car_behind_gets_through_while_leader_stops(legacy):
    race = dataclasses.replace(_quiet(), legacy_pit_blocking=legacy)
    rnd = make_scenarios(1, 4, race.total_laps, seed=1)[0]
    before = simulate_race(race, _one_stopper(), rnd, until_lap=13).end_state.total_time
    after = simulate_race(race, _one_stopper(), rnd, until_lap=14).end_state.total_time
    gap = before[1] - before[0]
    assert 0 < gap < race.pit_loss_mean_s            # D01 is close behind D00 ...
    through = bool(after[1] < after[0])              # ... and passes it in the pit lane
    assert through == (not legacy)


def test_vector_matches_scalar_with_legacy_blocking():
    race = _race(legacy_pit_blocking=True)
    strat = {c.driver_id: Strategy(stops=((14 + 2 * k, "HARD"),)) for k, c in enumerate(race.cars)}
    scenarios = make_scenarios(12, len(race.cars), race.total_laps, seed=31)
    vec = simulate_races(race, strat, scenarios)
    for s, rnd in enumerate(scenarios):
        ref = simulate_race(race, strat, rnd)
        for i, drv in enumerate(vec.drivers):
            assert vec.total_time_s[s, i] == pytest.approx(ref.total_time_s[drv], rel=1e-12, abs=1e-9)
