"""Evidence cards: a claim identical to the real plan is within noise, and a
fastest-lap stop is reported as explained, never as supported."""
import pytest

from pace_f1.evaluation.evidence import evaluate_claim


def test_identical_plan_is_within_noise_with_zero_loss():
    card = evaluate_claim("2024_18", "LEC", [[36, "HARD"]], worlds=64, behaviour=False)
    assert card.loss == 0.0
    assert card.verdict == "within noise"
    assert set(card.checks) == {"noise", "parameters", "tyre_model", "tyre_support", "rules"}


def test_fastest_lap_stop_is_explained():
    card = evaluate_claim("2024_20", "LEC", [[25, "HARD"]], worlds=64, behaviour=False)
    assert card.verdict == "explained"
    assert any("fastest-lap" in f for f in card.checks["rules"]["fired"])


def test_unknown_driver_raises():
    with pytest.raises(ValueError):
        evaluate_claim("2024_18", "XXX", [[20, "HARD"]], worlds=8, behaviour=False)
