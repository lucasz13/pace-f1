"""Probability calibration metrics (README §10.5, §19 Gate C).

Pure functions over (probability, binary outcome) pairs — no simulator or
pandas dependency, so they are reusable for pace models, planners and RL
evaluation as well.

A Brier score is only interpretable against a reference, so every summary
carries skill scores: `skill_vs_base` against the event's own base rate
(climatology of the scored sample) and, where the caller supplies one,
`skill_vs_reference` against an informative baseline such as grid-position
climatology. Skill = 1 - BS/BS_ref; positive means better than the reference.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-15


def brier_score(probs: np.ndarray, outcomes: np.ndarray) -> float:
    """Mean squared error of probabilistic forecasts against 0/1 outcomes."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    return float(np.mean((p - y) ** 2))


def log_loss(probs: np.ndarray, outcomes: np.ndarray) -> float:
    """Negative log likelihood per forecast, clipped to keep 0/1 finite."""
    p = np.clip(np.asarray(probs, dtype=float), EPS, 1 - EPS)
    y = np.asarray(outcomes, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability_bins(
    probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10
) -> list[dict]:
    """Equal-width reliability table: forecast prob vs observed frequency.

    Empty bins are omitted rather than reported as zero frequency.
    """
    p = np.asarray(probs, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # rightmost bin closed so p == 1.0 lands in the top bin, not out of range
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    out = []
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        out.append(
            {
                "bin_lo": float(edges[b]),
                "bin_hi": float(edges[b + 1]),
                "n": int(m.sum()),
                "mean_pred": float(p[m].mean()),
                "observed_freq": float(y[m].mean()),
            }
        )
    return out


def expected_calibration_error(
    probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10
) -> float:
    """Count-weighted mean |mean_pred - observed_freq| over occupied bins."""
    bins = reliability_bins(probs, outcomes, n_bins)
    if not bins:
        return float("nan")
    n = sum(b["n"] for b in bins)
    return float(
        sum(b["n"] * abs(b["mean_pred"] - b["observed_freq"]) for b in bins) / n
    )


def maximum_calibration_error(
    probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10
) -> float:
    """Worst-bin calibration gap, ignoring bins with too few forecasts to judge."""
    bins = [b for b in reliability_bins(probs, outcomes, n_bins) if b["n"] >= 10]
    if not bins:
        return float("nan")
    return float(max(abs(b["mean_pred"] - b["observed_freq"]) for b in bins))


def murphy_decomposition(
    probs: np.ndarray, outcomes: np.ndarray, n_bins: int = 10
) -> dict:
    """Brier = reliability - resolution + uncertainty (Murphy 1973).

    reliability: calibration error (lower better); resolution: how much the
    forecasts separate outcomes (higher better); uncertainty: base-rate
    variance, the Brier of always predicting the base rate.
    """
    y = np.asarray(outcomes, dtype=float)
    base = float(y.mean()) if len(y) else float("nan")
    bins = reliability_bins(probs, outcomes, n_bins)
    n = len(y)
    rel = sum(b["n"] * (b["mean_pred"] - b["observed_freq"]) ** 2 for b in bins) / n
    res = sum(b["n"] * (b["observed_freq"] - base) ** 2 for b in bins) / n
    return {
        "reliability": float(rel),
        "resolution": float(res),
        "uncertainty": float(base * (1 - base)),
    }


@dataclass
class CalibrationSummary:
    """Full calibration summary for one binary target."""

    target: str
    n: int
    base_rate: float
    brier: float
    log_loss: float
    ece: float
    mce: float
    reliability: list[dict] = field(default_factory=list)
    decomposition: dict = field(default_factory=dict)
    brier_base: float = float("nan")
    skill_vs_base: float = float("nan")
    brier_reference: float = float("nan")
    skill_vs_reference: float = float("nan")
    log_loss_reference: float = float("nan")

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        return d


def _skill(bs: float, bs_ref: float) -> float:
    if not np.isfinite(bs_ref) or bs_ref <= 0:
        return float("nan")
    return float(1.0 - bs / bs_ref)


def summarize(
    target: str,
    probs: np.ndarray,
    outcomes: np.ndarray,
    reference_probs: np.ndarray | None = None,
    n_bins: int = 10,
) -> CalibrationSummary:
    """Score one binary target, optionally against an informative baseline.

    `reference_probs` should be a genuine competing forecast (e.g. grid-slot
    climatology). The always-predict-the-base-rate reference is computed
    internally and reported separately.
    """
    p = np.asarray(probs, dtype=float)
    y = np.asarray(outcomes, dtype=float)
    if p.shape != y.shape:
        raise ValueError(f"{target}: probs {p.shape} != outcomes {y.shape}")
    base = float(y.mean()) if len(y) else float("nan")
    bs = brier_score(p, y)
    bs_base = base * (1 - base)  # Brier of the constant base-rate forecast

    s = CalibrationSummary(
        target=target,
        n=len(y),
        base_rate=base,
        brier=bs,
        log_loss=log_loss(p, y),
        ece=expected_calibration_error(p, y, n_bins),
        mce=maximum_calibration_error(p, y, n_bins),
        reliability=reliability_bins(p, y, n_bins),
        decomposition=murphy_decomposition(p, y, n_bins),
        brier_base=float(bs_base),
        skill_vs_base=_skill(bs, bs_base),
    )
    if reference_probs is not None:
        r = np.asarray(reference_probs, dtype=float)
        s.brier_reference = brier_score(r, y)
        s.skill_vs_reference = _skill(bs, s.brier_reference)
        s.log_loss_reference = log_loss(r, y)
    return s
