"""The grade from the smallest loss over model versions, with the majority rule (D-108)."""

from pace_f1.review.card import grade, losing_share


def test_one_tied_version_no_longer_makes_a_clear_loss_best():
    # 2024 Hungary VER L41: three of four full-review versions lose 1.6-1.8 points, one ties
    arms = [(1.57, 0.44), (1.81, 0.52), (1.66, 0.60), (0.0, 0.0)]
    share = losing_share(arms)
    assert share == 0.75
    assert grade(0.0, 0.0, False) == "best"
    assert grade(0.0, 0.0, False, share) == "alternative"


def test_majority_rule_never_makes_a_mistake():
    arms = [(3.0, 1.5)] * 4 + [(0.0, 0.0)]
    assert grade(0.0, 0.0, False, losing_share(arms)) == "alternative"
    assert grade(0.0, 0.0, 1, losing_share(arms)) == "alternative"


def test_a_minority_of_losing_versions_keeps_the_grade():
    arms = [(1.6, 0.5), (0.0, 0.0), (0.1, 0.0)]
    assert grade(0.0, 0.0, False, losing_share(arms)) == "best"
    assert grade(0.2, 0.0, False, losing_share(arms)) == "fine"


def test_flag_rules_unchanged():
    assert grade(1.2, 0.0, False) == "alternative"
    assert grade(1.2, 0.0, 1) == "mistake"
    assert grade(2.5, 0.0, 1) == "mistake"
    assert grade(2.5, 0.0, 2) == "blunder"
    assert losing_share([]) == 0.0
