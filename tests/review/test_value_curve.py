"""Value curve over p = P(neutralisation) and the break-even p* (review/oracle.py, D-78)."""

import pytest

from pace_f1.review.oracle import ValueCurve


def _curve(actual="STAY"):
    # pit gains under a flag, stay gains without one: lines cross at p = 0.4
    return ValueCurve(actual=actual, p_data=0.3, actions=["STAY", "PIT_MEDIUM"],
                      flag_points={"STAY": 4.0, "PIT_MEDIUM": 10.0},
                      none_points={"STAY": 8.0, "PIT_MEDIUM": 4.0},
                      flag_positions={"STAY": 9.0, "PIT_MEDIUM": 6.0},
                      none_positions={"STAY": 7.0, "PIT_MEDIUM": 9.0},
                      se_flag={"STAY": 0.0, "PIT_MEDIUM": 0.1}, se_none={"STAY": 0.0, "PIT_MEDIUM": 0.1})


def test_linear_in_p():
    c = _curve()
    assert c.points("STAY", 0.0) == 8.0 and c.points("STAY", 1.0) == 4.0
    assert c.points("PIT_MEDIUM", 0.5) == pytest.approx(7.0)


def test_break_even():
    c = _curve()
    lo, hi = c.actual_best_on()
    assert lo == 0.0 and hi == pytest.approx(0.4, abs=1e-3)
    assert [a for _, a in c.breakpoints()] == ["STAY", "PIT_MEDIUM"]
    assert c.breakpoints()[1][0] == pytest.approx(0.4, abs=2e-3)


def test_loss_at_data_p_and_beyond():
    c = _curve()
    assert c.loss_at(0.3) == 0.0                     # below p*: staying is right
    assert c.loss_at(1.0) == pytest.approx(6.0)
    pit = _curve("PIT_MEDIUM")
    assert pit.loss_at(0.3) == pytest.approx((0.3 * 4 + 0.7 * 8) - (0.3 * 10 + 0.7 * 4))
    assert pit.actual_best_on()[0] == pytest.approx(0.4, abs=1e-3)


def test_band_recovers_break_even():
    import numpy as np
    rng = np.random.default_rng(1)
    n = 4000
    c = _curve()
    c.d_flag = {"STAY": np.zeros(n), "PIT_MEDIUM": 6.0 + rng.normal(0, 1, n)}
    c.d_none = {"STAY": np.zeros(n), "PIT_MEDIUM": -4.0 + rng.normal(0, 1, n)}
    b = c.band(B=200)
    lo, mid, hi = b["p_star_q05_50_95"]
    assert lo <= 0.4 <= hi and abs(mid - 0.4) < 0.01
    assert b["loss"][0] == 0.0 and b["loss_hi90"][-1] > 5.5
