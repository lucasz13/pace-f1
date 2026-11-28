"""Tests behind a flag (v5 plan §2.6): paired e-values, robust minimum, e-BH.

Per decision the score set gives paired differences d_w = V_w(best) - V_w(actual)
over i.i.d. worlds, bounded because points and positions are. The null is "the
call cost at most delta": H0: E[d] <= delta.

**E-value by betting** (Waudby-Smith & Ramdas 2024). The wealth process
K_t = prod_{w <= t} (1 + lambda_w (d_w - delta)), with lambda_w chosen from
worlds before w only and kept in [0, 1/(M + delta)), is a nonnegative
supermartingale under H0. So K_n is an e-value. lambda follows the GRAPA plug-in
(mean over variance of the past increments), clipped. Worlds are exchangeable,
so their order is fixed by index and never chosen after seeing the data.

**Robust e-value.** When the true world model is one of an ambiguity set (tyre
models, pit-discount and traffic settings, continuations), min_m e_m is still an
e-value: it is at most e_{m*}, whose expectation under H0 is at most 1.

**Two harm scales.** A call is flagged on points *or* positions (§2.5). The
null is the intersection (neither loss exceeds its delta), and the mean of the
two e-values is an e-value for it.

**e-BH** (Wang & Ramdas 2022). Over a season's m decisions, reject the k* with
the largest e-values, where k* = max{k : e_(k) >= m / (k q)}. The FDR is at most
q under arbitrary dependence, which decisions in one race have. Decisions that
were screened out cheaply still count in m; dropping them would inflate the
discoveries.

What "in the model" means: these control the simulator's Monte Carlo error and
the listed model uncertainty, not error outside the ambiguity set. The robust
bound and the validation (§3) exist for that.
"""

from __future__ import annotations

import numpy as np


def betting_evalue(d: np.ndarray, delta: float, bound: float) -> float:
    """E-value for H0: E[d] <= delta, from i.i.d. differences with |d| <= bound."""
    d = np.asarray(d, dtype=float)
    if d.size == 0:
        return 1.0
    cap = 0.5 / (bound + abs(delta))
    x = d - delta
    log_k, s1, s2, n = 0.0, 0.0, 0.0, 0
    for xi in x:
        if n == 0:
            lam = 0.0
        else:
            mu = s1 / n
            var = max(s2 / n - mu * mu, 1e-12)
            lam = float(np.clip(mu / (var + mu * mu), 0.0, cap))
        log_k += np.log1p(lam * xi)
        s1, s2, n = s1 + xi, s2 + xi * xi, n + 1
    return float(np.exp(log_k))


def combined_evalue(e_points: float, e_positions: float) -> float:
    """E-value for 'neither loss exceeds its threshold'."""
    return 0.5 * (e_points + e_positions)


def robust_evalue(es: list[float]) -> float:
    """Valid when the true model is in the ambiguity set."""
    return float(min(es)) if es else 1.0


def ebh(evalues: np.ndarray, q: float) -> np.ndarray:
    """Boolean mask of rejections by e-BH at level q."""
    e = np.asarray(evalues, dtype=float)
    m = e.size
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(-e)
    k = np.arange(1, m + 1)
    ok = e[order] >= m / (k * q)
    rej = np.zeros(m, dtype=bool)
    if ok.any():
        kstar = int(k[ok].max())
        rej[order[:kstar]] = True
    return rej


def paired_summary(d: np.ndarray) -> dict:
    d = np.asarray(d, dtype=float)
    n = d.size
    se = float(d.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    return {"mean": float(d.mean()) if n else np.nan, "se": se,
            "lo95": float(d.mean() - 1.96 * se) if n > 1 else np.nan, "n": n}
