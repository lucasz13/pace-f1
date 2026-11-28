"""A grade worse than "fine" needs evidence, not just a loss estimate (D-93)."""

from pace_f1.review.card import grade
from pace_f1.review.oracle import DELTA_POINTS


def test_an_unflagged_loss_is_an_alternative_strategy():
    assert grade(0.0, 0.0, False) == "best"
    assert grade(0.1, 0.0, False) == "fine"
    # blind batch 2: Norris Baku L36, +1.67 points, e = 0.72: another strategy, not a mistake
    assert grade(1.67, 0.84, False) == "alternative"
    assert grade(3 * DELTA_POINTS, 0.0, False) == "alternative"


def test_only_a_flagged_call_is_a_mistake_or_blunder():
    # D-109: the flag level, not the loss estimate, separates a mistake from a blunder
    assert grade(1.0, 0.0, 1) == "mistake"
    assert grade(DELTA_POINTS, 0.0, 1) == "mistake"
    assert grade(DELTA_POINTS, 0.0, 2) == "blunder"
    assert grade(0.1, 0.0, 1) == "fine"
