"""Control arms for validation (plan §3, V5).

**Uninformative reviewer.** Flags the same number of decision points as the
reviewer, uniformly at random within the season. Its performance on the known
cases is exact (no simulation needed):

* a case with c decision points in its window is hit when at least one of them
  is flagged: P(hit) = 1 - C(N - c, k) / C(N, k), for k flags out of N points;
* the number of positives hit is a sum of dependent indicators; its tail
  P(hits >= h) is computed by Monte Carlo over random flag sets, with the
  cases' real point counts.

V5 then reports, for the reviewer's actual hits h_obs, the chance that random
flagging at the same rate does at least as well. The hindsight reviewer (real
rival plans) is the other control arm; it needs simulation and lives with the
card machinery (`card.build_card`, rivals="real").
"""

from __future__ import annotations

from math import comb

import numpy as np


def p_case_hit(n_points: int, n_flags: int, case_points: int) -> float:
    """P(a random size-k flag set touches a case of c points), out of N."""
    if case_points <= 0 or n_flags <= 0:
        return 0.0
    if n_flags > n_points - case_points:
        return 1.0
    return 1.0 - comb(n_points - case_points, n_flags) / comb(n_points, n_flags)


def p_at_least(n_points: int, n_flags: int, case_points: list[int], h_obs: int,
               n_sim: int = 20000, seed: int = 0) -> float:
    """P(random flagging hits >= h_obs of the cases), cases disjoint in points."""
    if h_obs <= 0:
        return 1.0
    total = sum(case_points)
    if total > n_points:
        raise ValueError("cases cover more points than the season has")
    rng = np.random.default_rng(seed)
    owner = np.full(n_points, -1)
    start = 0
    for j, c in enumerate(case_points):
        owner[start:start + c] = j
        start += c
    hits = 0
    for _ in range(n_sim):
        pick = rng.choice(n_points, size=min(n_flags, n_points), replace=False)
        o = owner[pick]
        hits += len(set(o[o >= 0].tolist())) >= h_obs
    return hits / n_sim
