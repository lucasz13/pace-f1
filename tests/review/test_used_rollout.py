"""A sourced used set keeps its wear through a policy-driven stop."""

from collections import defaultdict
from dataclasses import replace

import numpy as np
from test_scalar_vector_parity import _race

from pace_f1.review.behaviour_vec import history_from_plans, make_behaviour_noise, rollout
from pace_f1.sim.rng import make_scenarios
from pace_f1.sim.state import Strategy
from pace_f1.sim.vector_engine import simulate_races


class _AlwaysPit:
    def predict_proba(self, features):
        return np.tile([0.0, 1.0], (len(features), 1))


class _NeverPit:
    def predict_proba(self, features):
        return np.tile([1.0, 0.0], (len(features), 1))


class _AlwaysHard:
    classes_ = np.array(["SOFT", "MEDIUM", "HARD"])

    def predict_proba(self, features):
        return np.tile([0.0, 0.0, 1.0], (len(features), 1))


class _Policy:
    pit = _AlwaysPit()
    comp = _AlwaysHard()

    def race_tables(self, event_name):
        return defaultdict(float), defaultdict(lambda: [1 / 3] * 3)


class _StayPolicy(_Policy):
    pit = _NeverPit()


def test_policy_forced_stop_fits_retained_hard_at_its_recorded_age():
    race = _race(n_cars=3, total_laps=11, sc_prob_per_lap=0.0,
                 retire_prob_per_lap=0.0)
    car = replace(race.cars[0], tyre_sets={"SOFT": 0, "MEDIUM": 1, "HARD": 1},
                  used_set_ages={"HARD": (3,)})
    race = replace(race, cars=[car, *race.cars[1:]])
    plans = {"D00": Strategy(stops=()), "D01": Strategy(stops=((5, "HARD"),)),
             "D02": Strategy(stops=((5, "HARD"),))}
    scenarios = make_scenarios(2, 3, race.total_laps, seed=17)
    state = simulate_races(race, plans, scenarios, until_lap=9).end_state
    noise = make_behaviour_noise(2, 3, race.total_laps, seed=18)
    history = history_from_plans(race, plans, 9)
    result, fitted = rollout(race, [plans] * 2, state, scenarios, _Policy(), "test",
                             {"D00"}, noise, history, forced={"D00": (10, "HARD")})
    assert all(p["D00"].stops == ((10, "HARD"),) for p in fitted)
    assert all(p["D00"].stop_ages == (3,) for p in fitted)
    np.testing.assert_array_equal(result.end_state.tyre_age[:, 0], [4.0, 4.0])


def test_policy_stops_before_used_set_exceeds_supported_age():
    race = _race(n_cars=3, total_laps=11, sc_prob_per_lap=0.0,
                 retire_prob_per_lap=0.0, max_stint={"HARD": 4})
    car = replace(race.cars[0], tyre_sets={"SOFT": 0, "MEDIUM": 1, "HARD": 2},
                  used_set_ages={"HARD": (1, 1)})
    race = replace(race, cars=[car, *race.cars[1:]])
    plans = {"D00": Strategy(stops=((5, "HARD"),), stop_ages=(1,)),
             "D01": Strategy(stops=((5, "HARD"),)),
             "D02": Strategy(stops=((5, "HARD"),))}
    scenarios = make_scenarios(2, 3, race.total_laps, seed=19)
    state = simulate_races(race, plans, scenarios, until_lap=7).end_state
    noise = make_behaviour_noise(2, 3, race.total_laps, seed=20)
    history = history_from_plans(race, plans, 7)
    result, fitted = rollout(race, [plans] * 2, state, scenarios, _StayPolicy(), "test",
                             {"D00"}, noise, history)
    assert all(p["D00"].stops == ((5, "HARD"), (8, "HARD")) for p in fitted)
    assert all(p["D00"].stop_ages == (1, 1) for p in fitted)
    np.testing.assert_array_equal(result.end_state.tyre_age[:, 0], [4.0, 4.0])
