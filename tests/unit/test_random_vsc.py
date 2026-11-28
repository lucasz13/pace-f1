"""Random VSC only where neutralisations are common, or after rain (D-97)."""

import dataclasses

import numpy as np
import pytest

from pace_f1.review.snapshot_pace import rain_seen
from pace_f1.sim.inputs import circuit_vsc
from pace_f1.sim.rng import make_scenarios
from pace_f1.sim.state import CarInputs, RaceInputs, Strategy
from pace_f1.sim.vector_engine import simulate_races


def _race(**kw):
    cars = [CarInputs(f"C{i}", i + 1, 0.2 * i, 0.0, "MEDIUM", {"SOFT": 2, "MEDIUM": 2, "HARD": 2}) for i in range(6)]
    base = dict(event_id="t_1", total_laps=40, ref_lap_s=90.0, cars=cars,
                deg_mean={"SOFT": 1.5, "MEDIUM": 1.0, "HARD": 0.6}, deg_sd={"SOFT": 0.1, "MEDIUM": 0.1, "HARD": 0.1},
                base_mean={"SOFT": -0.5, "MEDIUM": 0.0, "HARD": 0.4}, fuel_effect_pct=-3.0, pit_loss_mean_s=21.0,
                pit_loss_sd_s=0.5, sc_prob_per_lap=0.0, sc_mean_laps=4.0, retire_prob_per_lap=0.0, noise_sd_pct=0.3)
    base.update(kw)
    return RaceInputs(**base)


def test_random_vsc_slows_laps_only_when_switched_on():
    plans = {f"C{i}": Strategy(stops=((20, "HARD"),)) for i in range(6)}
    scen = make_scenarios(64, 6, 40, seed=3)
    off = simulate_races(_race(), plans, scen)
    on = simulate_races(_race(vsc_prob_per_lap=0.05), plans, scen)
    assert off.sc_laps.sum() == 0
    assert on.sc_laps.mean() > 1.0
    assert on.total_time_s.mean() > off.total_time_s.mean()


def test_vsc_rule_follows_the_circuit_history():
    assert circuit_vsc(2024, "Singapore Grand Prix")[0] > 0
    assert circuit_vsc(2024, "Hungarian Grand Prix")[0] == 0.0
    assert circuit_vsc(2024, "Miami Grand Prix")[0] == 0.0
    assert circuit_vsc(2024, "Hungarian Grand Prix", force=True)[0] > 0
    rate, mean_laps = circuit_vsc(2024, "Azerbaijan Grand Prix")
    assert 0.0 < rate < 0.05 and 1.0 <= mean_laps <= 5.0


@pytest.mark.parametrize("year,rnd,lap,expected", [(2024, 9, 10, True), (2024, 1, 50, False)])
def test_rain_is_only_counted_once_it_has_fallen(year, rnd, lap, expected):
    assert rain_seen(year, rnd, lap) is expected
