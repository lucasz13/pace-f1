"""Sign conventions and composition for the reward vector (README §12, §16)."""

import numpy as np
import pytest

from pace_f1.rewards.compose import (
    RewardWeights,
    absolute_position_value,
    compose,
    downside_risk,
    expected_points_value,
    legality_penalty,
    reward_vector,
)


def test_position_reward_sign_gaining_places_is_positive():
    """README §16: 'position reward sign'. Lower position is better."""
    assert absolute_position_value(ref_positions=[5, 5, 5], policy_positions=[3, 4, 5]) > 0
    assert absolute_position_value(ref_positions=[3, 3], policy_positions=[6, 6]) < 0
    assert absolute_position_value([4, 4], [4, 4]) == 0.0


def test_points_table_and_sign():
    """README §16: 'points table'. P1=25 ... P10=1, P11+=0; more points is positive."""
    assert expected_points_value(ref_positions=[2], policy_positions=[1]) == pytest.approx(25 - 18)
    assert expected_points_value(ref_positions=[1], policy_positions=[11]) == pytest.approx(-25)
    assert expected_points_value(ref_positions=[15], policy_positions=[12]) == 0.0


def test_downside_is_the_worst_tail_and_can_condition_on_finishing():
    pos = np.array([1, 2, 2, 3, 3, 3, 4, 5, 20, 20])       # two DNFs classified last
    assert downside_risk(pos, alpha=0.2) == pytest.approx(20.0)
    fin = pos < 20
    # among the 8 finishers the 80th-percentile cut interpolates to 3.6, so the
    # worst-20% tail is {4, 5}
    assert downside_risk(pos, alpha=0.2, finished=fin) == pytest.approx(4.5)
    assert downside_risk(pos, alpha=0.2, finished=fin) < downside_risk(pos, alpha=0.2)
    assert np.isnan(downside_risk(pos, finished=np.zeros(10, bool)))  # nobody finished


def test_legality_penalty_is_the_illegal_share():
    assert legality_penalty([True, True, True, True]) == 0.0
    assert legality_penalty([True, False, True, False]) == pytest.approx(0.5)


def test_compose_reports_missing_opponent_terms_instead_of_hiding_them():
    rv = reward_vector(ref_positions=[6, 6], policy_positions=[4, 5], legal_flags=[True, True])
    assert rv.oasv is None and rv.pairwise_value is None and rv.swap_value is None
    r, missing = compose(rv, RewardWeights.arm("A3"))
    assert set(missing) == {"oasv", "pairwise_value", "swap_value"}
    # with beta on but OASV missing, only the absolute term contributes
    assert r == pytest.approx(1.0 * rv.absolute_position_value)


def test_compose_arms_follow_the_readme_formula():
    rv = reward_vector(ref_positions=[6] * 10, policy_positions=[5] * 9 + [12],
                       legal_flags=[True] * 9 + [False], oasv=0.4, pairwise=0.2)
    w = RewardWeights(alpha=1.0, beta=0.5, gamma=0.25, eta=0.1, lam=0.5, mu=5.0)
    expect = (1.0 * rv.absolute_position_value + 0.5 * 0.4 + 0.25 * 0.2
              + 0.1 * rv.expected_points_value - 0.5 * rv.downside_risk - 5.0 * rv.legality_penalty)
    r, missing = compose(rv, w)
    assert r == pytest.approx(expect)
    assert missing == ["swap_value"]


def test_unknown_arm_is_rejected():
    with pytest.raises(ValueError, match="unknown ablation arm"):
        RewardWeights.arm("A9")


def test_illegal_plan_is_penalised_in_every_deployable_arm():
    rv_ok = reward_vector([5, 5], [5, 5], legal_flags=[True, True])
    rv_bad = reward_vector([5, 5], [5, 5], legal_flags=[False, False])
    for arm in ("A0", "A1", "A3", "A4", "A5", "A6"):
        w = RewardWeights.arm(arm)
        assert compose(rv_bad, w)[0] < compose(rv_ok, w)[0]
