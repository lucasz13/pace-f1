"""Unit tests for calibration metrics (README §10.5)."""

import numpy as np
import pytest

from pace_f1.evaluation import calibration as cal


def test_perfect_forecast_scores_zero_brier():
    y = np.array([1.0, 0.0, 1.0, 0.0])
    assert cal.brier_score(y, y) == pytest.approx(0.0)


def test_brier_of_constant_half_is_quarter():
    y = np.array([1.0, 0.0, 1.0, 0.0])
    p = np.full(4, 0.5)
    assert cal.brier_score(p, y) == pytest.approx(0.25)


def test_log_loss_is_finite_at_certainty():
    """A confident miss must be large but finite, not inf."""
    ll = cal.log_loss(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
    assert np.isfinite(ll) and ll > 30


def test_reliability_bins_partition_the_sample():
    rng = np.random.default_rng(0)
    p = rng.random(500)
    y = (rng.random(500) < p).astype(float)
    bins = cal.reliability_bins(p, y, n_bins=10)
    assert sum(b["n"] for b in bins) == 500
    # p == 1.0 must land in the top bin rather than fall outside the range
    edge = cal.reliability_bins(np.array([1.0]), np.array([1.0]), n_bins=10)
    assert len(edge) == 1 and edge[0]["bin_hi"] == pytest.approx(1.0)


def test_well_calibrated_forecast_has_small_ece():
    """Outcomes drawn from the forecast itself must score as calibrated."""
    rng = np.random.default_rng(1)
    p = rng.random(20000)
    y = (rng.random(20000) < p).astype(float)
    assert cal.expected_calibration_error(p, y, n_bins=10) < 0.02


def test_systematically_overconfident_forecast_is_caught():
    rng = np.random.default_rng(2)
    truth = rng.random(20000)
    y = (rng.random(20000) < truth).astype(float)
    overconfident = np.clip(truth * 1.6, 0, 1)  # inflates every probability
    assert cal.expected_calibration_error(overconfident, y, n_bins=10) > 0.10


def test_murphy_decomposition_reconstructs_brier():
    """The identity holds exactly when forecasts are constant within a bin.

    Draw from the 10 bin centres so each bin carries a single distinct
    probability; otherwise within-bin spread breaks the decomposition.
    """
    rng = np.random.default_rng(3)
    centres = np.arange(10) / 10.0 + 0.05
    p = rng.choice(centres, size=5000)
    y = (rng.random(5000) < p).astype(float)
    d = cal.murphy_decomposition(p, y, n_bins=10)
    recon = d["reliability"] - d["resolution"] + d["uncertainty"]
    assert recon == pytest.approx(cal.brier_score(p, y), abs=1e-9)


def test_skill_scores_sign_convention():
    """Positive skill means better than the reference."""
    y = np.array([1.0, 1.0, 0.0, 0.0] * 50)
    good = np.where(y == 1, 0.9, 0.1)
    bad = np.full(len(y), 0.5)
    s = cal.summarize("t", good, y, reference_probs=bad)
    assert s.skill_vs_reference > 0
    s2 = cal.summarize("t", bad, y, reference_probs=good)
    assert s2.skill_vs_reference < 0


def test_summarize_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="probs"):
        cal.summarize("t", np.zeros(3), np.zeros(4))
