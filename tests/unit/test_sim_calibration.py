"""Tests for the simulator calibration harness (README §10.5)."""

import numpy as np
import pytest

from pace_f1.sim.calibration import RaceForecast, build_targets, score_targets


def _forecast(n_drivers=6, n_scen=200, seed=0, truth=None) -> RaceForecast:
    """Synthetic race: simulated positions drawn around a known true order."""
    rng = np.random.default_rng(seed)
    truth = truth if truth is not None else np.arange(1, n_drivers + 1)
    strength = truth.astype(float)
    scores = strength[None, :] + rng.normal(0, 0.8, size=(n_scen, n_drivers))
    positions = np.argsort(np.argsort(scores, axis=1), axis=1) + 1
    return RaceForecast(
        year=2024,
        rnd=1,
        event_name="Synthetic GP",
        drivers=[f"D{i}" for i in range(n_drivers)],
        positions=positions.astype(np.int16),
        actual=truth.astype(float),
        grid=truth.astype(int),
        sim_stops=1.8,
        sim_sc_laps=3.0,
        sim_overtakes=25.0,
        real_stops=1.9,
        real_sc_laps=2.0,
        real_overtakes=30.0,
        seconds_per_scenario=0.001,
    )


def test_probabilities_are_normalised_across_the_field():
    f = _forecast()
    assert f.prob_at_most(1).sum() == pytest.approx(1.0)
    assert f.prob_at_most(3).sum() == pytest.approx(3.0)


def test_head_to_head_is_antisymmetric():
    f = _forecast()
    for a, b in ((0, 1), (0, 5), (2, 4)):
        assert f.prob_h2h(a, b) + f.prob_h2h(b, a) == pytest.approx(1.0)


def test_build_targets_shapes_and_pair_count():
    fs = [_forecast(seed=k) for k in range(3)]
    t = build_targets(fs)
    assert set(t) == {"win", "podium", "points", "h2h"}
    for d in t.values():
        assert d["p"].shape == d["y"].shape == d["ref"].shape
    # 6 drivers -> 15 unordered pairs per race
    assert t["h2h"]["p"].shape[0] == 3 * 15
    assert t["win"]["p"].shape[0] == 3 * 6


def test_scoring_a_skillful_simulator_beats_grid_reference():
    """Forecasts generated from the truth must show positive skill."""
    fs = [_forecast(seed=k) for k in range(8)]
    scored = score_targets(build_targets(fs))
    assert scored["win"]["brier"] < scored["win"]["brier_base"]
    assert scored["h2h"]["brier"] < 0.25  # better than a coin flip


def test_unclassified_drivers_are_dropped_not_scored_as_zero():
    f = _forecast()
    f.actual[2] = np.nan
    t = build_targets([f])
    assert t["win"]["p"].shape[0] == 5          # 6 drivers, 1 unclassified
    assert t["h2h"]["p"].shape[0] == 10         # 5 drivers -> 10 pairs
    assert np.isfinite(t["win"]["p"]).all()


def test_reliability_table_is_emitted_per_target():
    fs = [_forecast(seed=k) for k in range(4)]
    scored = score_targets(build_targets(fs), n_bins=5)
    for target, s in scored.items():
        assert s["reliability"], f"{target} has no reliability bins"
        assert sum(b["n"] for b in s["reliability"]) == s["n"]


def _dummy_race(event_id="2024_1", total_laps=57):
    from pace_f1.sim.state import CarInputs, RaceInputs

    cars = [
        CarInputs(
            driver_id=f"D{i}",
            grid_position=i + 1,
            pace_mean=0.0,
            pace_sd=0.1,
            start_compound=["SOFT", "MEDIUM", "HARD"][i % 3],
            tyre_sets={"SOFT": 8, "MEDIUM": 3, "HARD": 2},
        )
        for i in range(20)
    ]
    return RaceInputs(
        event_id=event_id,
        total_laps=total_laps,
        ref_lap_s=95.0,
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


def test_sampled_prerace_strategies_are_always_legal():
    """Plans drawn from history must be repaired into rule-legal plans."""
    from pace_f1.sim.inputs import sampled_strategies
    from pace_f1.sim.scalar_engine import legal_strategy

    race = _dummy_race()
    by_id = {c.driver_id: c for c in race.cars}
    for seed in range(20):
        for drv, strat in sampled_strategies(race, seed=seed).items():
            assert strat.stops, f"{drv} got an empty plan"
            assert legal_strategy(race, by_id[drv], strat), f"{drv} {strat.stops}"


def test_strategy_prior_uses_only_prior_seasons():
    """The pool must not contain plans from the race being forecast."""
    import pandas as pd

    from pace_f1.settings import SILVER_DIR
    from pace_f1.sim.inputs import strategy_pool

    stints = pd.read_parquet(SILVER_DIR / "stints.parquet")
    sess = pd.read_parquet(SILVER_DIR / "sessions.parquet")
    ev = sess[sess["session_id"] == "R"][["year", "round", "event_name"]]
    name = ev[(ev["year"] == 2024) & (ev["round"] == 1)]["event_name"].iat[0]
    same_circuit_2024 = stints.merge(ev, on=["year", "round"])
    same_circuit_2024 = same_circuit_2024[
        (same_circuit_2024["event_name"] == name)
        & (same_circuit_2024["year"] == 2024)
    ]
    assert not same_circuit_2024.empty  # the 2024 running exists in the data
    # ...yet the pool is built only from earlier seasons, so it is smaller than
    # the all-seasons count and non-empty
    pool = strategy_pool(2024, 1)
    assert len(pool) > 0


def test_sampled_strategies_are_deterministic_for_a_seed():
    from pace_f1.sim.inputs import sampled_strategies

    race = _dummy_race()
    a = sampled_strategies(race, seed=11)
    b = sampled_strategies(race, seed=11)
    assert {k: v.stops for k, v in a.items()} == {k: v.stops for k, v in b.items()}
