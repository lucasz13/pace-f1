"""E-values and e-BH behind a flag (review/stats.py, plan §2.6)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pace_f1.review import stats


def test_evalue_is_valid_under_the_null():
    """Ville: P(e >= 1/alpha) <= alpha when E[d] = delta."""
    rng = np.random.default_rng(0)
    delta, alpha, hits, reps = 2.0, 0.1, 0, 400
    for _ in range(reps):
        d = np.clip(rng.normal(delta, 6.0, 256), -25, 25)
        d = d - d.mean() + delta            # exactly on the boundary of H0
        hits += stats.betting_evalue(d, delta, bound=25.0) >= 1 / alpha
    assert hits / reps <= alpha + 0.03


def test_evalue_has_power_when_the_loss_is_large():
    rng = np.random.default_rng(1)
    d = np.clip(rng.normal(6.0, 5.0, 256), -25, 25)
    assert stats.betting_evalue(d, 2.0, bound=25.0) > 100


def test_evalue_is_one_without_data_and_never_negative():
    assert stats.betting_evalue(np.array([]), 2.0, 25.0) == 1.0
    assert stats.betting_evalue(np.full(64, -25.0), 2.0, 25.0) > 0


def test_robust_and_combined():
    assert stats.robust_evalue([5.0, 2.0, 9.0]) == 2.0
    assert stats.combined_evalue(4.0, 0.0) == 2.0


def test_ebh_rejects_the_right_set():
    e = np.array([1000.0, 50.0, 3.0, 0.5])
    # m = 4, q = 0.1: thresholds 40, 20, 13.3, 10 -> k* = 2
    np.testing.assert_array_equal(stats.ebh(e, 0.1), [True, True, False, False])
    assert not stats.ebh(np.ones(10), 0.1).any()


def test_inventory_abstention_stays_in_the_ebh_denominator():
    from pace_f1.review.points import DecisionPoint
    from pace_f1.review.race import _abstain_row, require_current, summarise
    from pace_f1.sim.state import Strategy

    ctx = SimpleNamespace(real={"D": Strategy(stops=())}, team_of=lambda _: ["D"])
    row = _abstain_row(ctx, DecisionPoint(2024, 1, "D", 12), "inventory unknown")
    arms = pd.DataFrame([row])
    require_current(arms)
    point = summarise(arms).iloc[0]
    assert point.robust_e == 1.0 and point.abstained
    with pytest.raises(RuntimeError, match="rebuild the season"):
        require_current(arms.drop(columns="review_version"))


def test_review_point_abstains_before_simulation_without_tyre_inventory(monkeypatch):
    from pace_f1.review import race as review_race
    from pace_f1.review.points import DecisionPoint
    from pace_f1.sim.state import Strategy

    # 2022: teams chose their own mix, so there is no sheet and nothing to reconstruct
    ctx = SimpleNamespace(year=2022, rnd=2, real={"HAM": Strategy(stops=())},
                          team_of=lambda _: ["HAM"])
    monkeypatch.setattr(review_race, "decision_world",
                        lambda *args: pytest.fail("simulation should not start"))
    rows = review_race.review_point(ctx, DecisionPoint(2022, 2, "HAM", 7))
    assert len(rows) == 1 and rows[0]["abstained"]
    assert rows[0]["e"] == 1.0
    assert "pre-race tyre inventory unavailable" in rows[0]["selected_note"]
