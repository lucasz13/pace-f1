"""Uninformative control reviewer (review/controls.py, V5)."""

import numpy as np

from pace_f1.review import controls


def test_case_hit_probability_matches_simulation():
    rng = np.random.default_rng(1)
    N, k, c = 200, 6, 3
    sims = np.mean([np.any(rng.choice(N, k, replace=False) < c) for _ in range(20000)])
    assert abs(controls.p_case_hit(N, k, c) - sims) < 0.01


def test_edges():
    assert controls.p_case_hit(100, 0, 3) == 0.0
    assert controls.p_case_hit(10, 9, 3) == 1.0
    assert controls.p_at_least(100, 5, [2, 2], 0) == 1.0


def test_tail_is_small_at_a_low_flag_rate():
    # 2% of 2000 points flagged; 7 cases of 4 points: hitting 4 by chance is rare
    assert controls.p_at_least(2000, 40, [4] * 7, 4, n_sim=4000) < 0.01
