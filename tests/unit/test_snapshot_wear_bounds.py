"""The constrained wear mode with lower bounds (D-103)."""

import numpy as np

from pace_f1.review.snapshot_pace import _constrained_mode


def test_zero_bounds_match_the_unbounded_mode_when_feasible():
    m, A = np.array([0.5, 0.2, 0.1]), np.eye(3)
    th, _ = _constrained_mode(m, A, [0, 1, 2])
    assert np.allclose(th, m)


def test_a_violated_gap_sits_at_its_bound():
    m = np.array([0.5, -0.3, 0.1])
    A = np.array([[2.0, 0.5, 0.0], [0.5, 2.0, 0.3], [0.0, 0.3, 2.0]])
    th0, _ = _constrained_mode(m, A, [0, 1, 2])
    assert abs(th0[1]) < 1e-9 and th0[0] >= 0 and th0[2] >= 0
    th, cov = _constrained_mode(m, A, [0, 1, 2], {1: 0.12})
    assert abs(th[1] - 0.12) < 1e-9 and th[2] >= 0
    assert cov[1, 1] < 1e-9            # a coordinate on its bound has no variance left
