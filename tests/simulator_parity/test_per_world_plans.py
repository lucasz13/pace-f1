"""Per-scenario plan sets in the vector engine (review engine, v5 plan §2.3).

Row s of a batched run with a list of plan sets must equal the scalar engine run
with plan set s, straight through and when resumed from a mid-race state.
"""

import dataclasses

import numpy as np
import pytest

from pace_f1.sim.rng import make_scenarios
from pace_f1.sim.scalar_engine import simulate_race
from pace_f1.sim.state import RivalRule, Strategy
from pace_f1.sim.vector_engine import simulate_races

from test_scalar_vector_parity import _race  # rootdir-relative (no package __init__)


def _plan_sets(race, n_worlds, seed=0):
    """A different legal one- or two-stop plan per car per world."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_worlds):
        ps = {}
        for c in race.cars:
            other = "HARD" if c.start_compound != "HARD" else "MEDIUM"
            a = int(rng.integers(8, 20))
            stops = [(a, other)]
            if rng.random() < 0.5:
                stops.append((int(rng.integers(a + 3, race.total_laps - 2)), "SOFT"))
            ps[c.driver_id] = Strategy(stops=tuple(stops))
        out.append(ps)
    return out


@pytest.mark.parametrize("overrides,rule", [
    pytest.param(dict(), None, id="baseline"),
    pytest.param(dict(sc_prob_per_lap=0.2), RivalRule(), id="sc-rival-rule"),
    pytest.param(dict(retire_prob_per_lap=0.02, box_cycle_s=6.65), None, id="attrition-box"),
])
def test_rows_match_scalar(overrides, rule):
    race = _race(**overrides)
    if race.box_cycle_s:
        race = dataclasses.replace(
            race, cars=[dataclasses.replace(c, team_id=f"T{k // 2}") for k, c in enumerate(race.cars)])
    plans = _plan_sets(race, 12)
    scen = make_scenarios(12, len(race.cars), race.total_laps, seed=5)
    vec = simulate_races(race, plans, scen, rival_rule=rule)
    for s, rnd in enumerate(scen):
        ref = simulate_race(race, plans[s], rnd, rival_rule=rule)
        for i, d in enumerate(vec.drivers):
            assert vec.total_time_s[s, i] == pytest.approx(ref.total_time_s[d], rel=1e-12, abs=1e-9)
        assert [vec.drivers[i] for i in np.argsort(vec.finish_position[s])] == ref.finish_order


def test_resume_with_per_world_plans():
    race = _race(sc_prob_per_lap=0.1)
    plans = _plan_sets(race, 8, seed=3)
    scen = make_scenarios(8, len(race.cars), race.total_laps, seed=9)
    straight = simulate_races(race, plans, scen)
    half = simulate_races(race, plans, scen, until_lap=17)
    resumed = simulate_races(race, plans, scen, start_state=half.end_state)
    np.testing.assert_allclose(resumed.total_time_s, straight.total_time_s, rtol=1e-12, atol=1e-9)
    np.testing.assert_array_equal(resumed.finish_position, straight.finish_position)


def test_single_plan_set_unchanged():
    race = _race()
    plans = _plan_sets(race, 1)[0]
    scen = make_scenarios(6, len(race.cars), race.total_laps, seed=2)
    a = simulate_races(race, plans, scen)
    b = simulate_races(race, [plans] * 6, scen)
    np.testing.assert_array_equal(a.total_time_s, b.total_time_s)


def test_wrong_count_rejected():
    race = _race()
    scen = make_scenarios(4, len(race.cars), race.total_laps, seed=2)
    with pytest.raises(ValueError):
        simulate_races(race, _plan_sets(race, 3), scen)
