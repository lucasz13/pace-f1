"""The model versions a verdict must survive (D-94, D-98)."""

import dataclasses

import numpy as np

from pace_f1.review.oracle import ambiguity_models
from pace_f1.sim.state import CarInputs, RaceInputs


def _snap(**kw):
    cars = [CarInputs("A", 1, 0.0, 0.1, "MEDIUM", {"SOFT": 2, "MEDIUM": 2, "HARD": 2})]
    base = dict(event_id="2024_1", total_laps=50, ref_lap_s=90.0, cars=cars,
                deg_mean={"SOFT": 1.5, "MEDIUM": 1.0, "HARD": 0.6}, deg_sd={"SOFT": 0.1, "MEDIUM": 0.1, "HARD": 0.1},
                base_mean={"SOFT": -0.5, "MEDIUM": 0.0, "HARD": 0.4}, fuel_effect_pct=-3.0, pit_loss_mean_s=21.0,
                pit_loss_sd_s=0.5, sc_prob_per_lap=0.01, sc_mean_laps=4.0, retire_prob_per_lap=0.0, noise_sd_pct=0.3)
    return RaceInputs(**(base | kw))


def test_rivals_that_cover_are_a_model_version():
    m = ambiguity_models(_snap(), 2024)
    assert m["rivals-react-x3"].rival_react_odds == 3.0
    assert m["snapshot"].rival_react_odds == 1.0


def test_overtaking_versions_shift_the_v4_pass_odds():
    m = ambiguity_models(_snap(pass_logit_base=-6.0, pass_logit_pace=2.4, pass_logit_prox=8.4), 2024)
    assert np.isclose(m["overtake-x2"].pass_logit_base, -6.0 + np.log(2))
    assert np.isclose(m["overtake-x0.5"].pass_logit_base, -6.0 - np.log(2))
    v3 = ambiguity_models(_snap(), 2024)
    assert np.isclose(v3["overtake-x2"].overtake_pace_gain, 2 * _snap().overtake_pace_gain)


def test_monaco_2025_two_stop_rule_is_known():
    from pace_f1.sim.inputs import regulatory_min_stops, regulatory_stint_cap

    assert regulatory_min_stops("2025_8") == 2
    assert regulatory_stint_cap("2025_8") is None
    assert regulatory_stint_cap("2025_23") == 25 and regulatory_min_stops("2025_23") is None
