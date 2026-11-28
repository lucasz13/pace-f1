"""Sequential confirmation and the candidate-only test family (D-109)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pace_f1.review import stats
from pace_f1.review.race import CONFIRM, CONFIRM_BATCHES, confirm_e, want_more

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from summarise_review import flag_points  # noqa: E402

N = CONFIRM[1]
BP, BQ = 25.0, 19.0


def _worlds(mean, n, seed=0, sd=6.0):
    rng = np.random.default_rng(seed)
    d = np.clip(rng.normal(mean, sd, n), -BP, BP)
    return d, np.clip(d / 4, -BQ, BQ)


def test_a_clear_loss_stops_once_the_evidence_is_enough():
    d, q = _worlds(4.0, N)
    assert confirm_e(d, q, BP, BQ) > 1000
    assert not want_more(d, q, BP, BQ)


def test_a_building_case_gets_more_worlds_up_to_the_cap():
    d, q = _worlds(1.6, N, seed=4)
    assert 1 < confirm_e(d, q, BP, BQ) < 1000
    assert want_more(d, q, BP, BQ)
    d, q = _worlds(1.6, N * CONFIRM_BATCHES, seed=4)
    assert not want_more(d, q, BP, BQ)                 # the cap


def test_a_cleared_or_fading_case_stops():
    d, q = _worlds(0.3, N, seed=2)
    assert not want_more(d, q, BP, BQ)                 # mean loss below the mistake δ
    d, q = _worlds(1.02, 2 * N, seed=3, sd=12.0)
    if confirm_e(d, q, BP, BQ) < 1:
        assert not want_more(d, q, BP, BQ)             # evidence against after two sets


def test_the_sequential_evalue_is_valid_under_the_null():
    # E[d] = δ exactly: the stopped e-value must average at most 1 (optional stopping)
    rng = np.random.default_rng(7)
    es = []
    for _ in range(300):
        d = np.clip(rng.normal(1.0, 6.0, N * CONFIRM_BATCHES), -BP, BP)
        q = np.full_like(d, 0.5)                       # positions exactly at their δ
        n = N
        while want_more(d[:n], q[:n], BP, BQ):
            n += N
        es.append(confirm_e(d[:n], q[:n], BP, BQ))
    assert np.mean(es) < 1.3                           # ≤ 1 in expectation, Monte Carlo slack
    assert np.mean(np.array(es) >= 50) < 0.05


def test_only_candidates_are_in_the_family():
    pts = pd.DataFrame({"year": 2025, "round": [1] * 500, "driver_id": "AAA", "lap": range(500)})
    e = {(2025, 1, "AAA", 3): 80.0, (2025, 1, "AAA", 4): 0.5}
    family = {(2025, 1, "AAA", 3), (2025, 1, "AAA", 4)}
    _, rej, m = flag_points(pts, e, family, 0.1, 2025)
    assert m == 2 and rej.sum() == 1 and rej[3]          # bar m/q = 20
    _, rej, m = flag_points(pts, e, None, 0.1, 2025)
    assert m == 500 and rej.sum() == 0                   # the season-wide bar is 5000


def test_stats_ebh_matches_the_bar():
    assert stats.ebh(np.array([20.0, 0.1]), 0.1).tolist() == [True, False]
    assert stats.ebh(np.array([19.0, 0.1]), 0.1).tolist() == [False, False]


def test_a_places_only_loss_is_not_tested(monkeypatch):
    # D-110 (2024 Baku RIC+TSU L36: 1-3 places lost outside the points, ~0.1 points)
    import json

    from summarise_review import point_evalues, points_family
    rng = np.random.default_rng(5)
    key = (2024, 17, "RIC", 36)
    dp = np.clip(rng.normal(0.1, 1.0, N), -BP, BP)
    dq = np.clip(rng.normal(2.0, 2.0, N), -BQ, BQ)
    conf = pd.DataFrame([dict(zip(["year", "round", "driver_id", "lap"], key), confirm_stopped=False,
                              d_points=json.dumps(dp.tolist()), d_positions=json.dumps(dq.tolist()),
                              bound_points=BP, bound_positions=BQ)])
    assert point_evalues(conf, "confirm", 1.0)[key] <= 1      # no evidence
    full = pd.DataFrame([dict(zip(["year", "round", "driver_id", "lap"], key), loss_points=0.2)])
    assert points_family(full, conf) == set()
    full.loss_points = 1.3
    assert points_family(full, conf) == {key}
