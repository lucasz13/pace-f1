"""The per-circuit pass model (D-94): threshold by track, earlier seasons only."""

import numpy as np
import pandas as pd

from pace_f1.sim import pass_model as pm


def _pairs(rng, year, circuit, offset, n=4000):
    gap_s = rng.uniform(-1.0, 3.0, n)
    gap = rng.uniform(0.05, 1.95, n)
    z = -4.0 + offset + 2.4 * gap_s + 3.0 * (1 - gap / pm.WINDOW_S)
    return pd.DataFrame({"year": year, "circuit": circuit, "pace_gap_s": gap_s, "gap": gap,
                         "passed": rng.random(n) < 1 / (1 + np.exp(-z))})


def test_fit_recovers_a_harder_track_and_uses_earlier_seasons_only():
    rng = np.random.default_rng(0)
    pairs = pd.concat([_pairs(rng, y, c, off) for y in (2021, 2022, 2023, 2024)
                       for c, off in (("Monaco Grand Prix", -2.0), ("Bahrain Grand Prix", 0.5))])
    doc = pm.fit(pairs, as_of=2024)
    assert doc["train_years"] == [2021, 2022, 2023]
    assert doc["holdout"]["year"] == 2024
    assert abs(doc["pace"] - 2.4) < 0.3
    assert doc["circuits"]["Monaco Grand Prix"] < doc["circuits"]["Bahrain Grand Prix"] - 2.0


def test_pass_probability_has_a_track_threshold_and_a_window():
    easy, hard = (-4.0, 2.4, 8.4), (-6.0, 2.4, 8.4)
    assert pm.pass_probability(*hard, 1.0, 0.5) < pm.pass_probability(*easy, 1.0, 0.5)
    # the hard track needs more pace for the same chance
    assert pm.pass_probability(*hard, 1.0 + 2.0 / 2.4, 0.5) > 0.99 * pm.pass_probability(*easy, 1.0, 0.5)
    assert pm.pass_probability(*easy, 3.0, 0.0) == 0.0          # outside the window
    assert pm.pass_probability(*easy, 99.0, 1.0) == pm.MAX_P


def test_renamed_events_share_a_circuit():
    assert pm.circuit_key("São Paulo Grand Prix") == pm.circuit_key("Brazilian Grand Prix")
    assert pm.circuit_key("Mexico City Grand Prix") == "Mexican Grand Prix"
