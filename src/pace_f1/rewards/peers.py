"""Pace-matched rivals ("peers") for the opponent-relative reward (README §12.2).

A strategy call is best judged against the cars it was actually fighting: those
with the same underlying speed. Peers are selected from *pre-race* evidence
only — qualifying best lap and free-practice long-run pace — never from race
pace, so the match is leak-free.

Two cars are peers when

    |quali_i  - quali_j|   <= threshold_s          (best Q lap, seconds)
    |longrun_i - longrun_j| <= longrun_threshold_s  (median FP long-run lap, seconds)

with the long-run test skipped when either car has no long run. Weekend
features are stored as % deficit to the session best; they are converted to
seconds with the circuit reference lap.

Calibration on the 2024 pool (7,161 rival pairs): the median quali gap between
two cars is 0.72 s and the 5th percentile 0.06 s, so a 0.080 s window yields
about 1.2 peers per car on qualifying alone. FP long-run gaps are far noisier
(fuel load, programme: median 1.29 s, 5th percentile 0.12 s) and applying the
same 0.080 s window to them leaves 0.16 peers per car. The long-run test is
therefore a gross-mismatch filter (default 1.0 s), not a matching criterion.
If no rival falls inside the window the `fallback_k` nearest rivals by quali
gap are used and `fallback=True`.

Peer value of a finished race, for one world:

    peer_value = (#peers behind the focal under the policy)
               - (#peers behind the focal under the reference plan)

so, like A, it is zero when the policy reproduces the real plan and positive
when the focal beats more of its equals than the team did.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from pace_f1.settings import ARTIFACT_DIR
from pace_f1.sim.state import RaceInputs

DEFAULT_THRESHOLD_S = 0.080
DEFAULT_LONGRUN_THRESHOLD_S = 1.0
DEFAULT_FALLBACK_K = 2
_CACHE = ARTIFACT_DIR / "policies" / "weekend_peer_features.parquet"
_COLS = ["year", "round", "driver_id", "quali_deficit", "fp_longrun_mean"]


@lru_cache(maxsize=1)
def peer_features() -> pd.DataFrame:
    """(year, round, driver) -> quali and FP long-run % deficits; cached on disk."""
    if _CACHE.exists():
        return pd.read_parquet(_CACHE)
    from pace_f1.features.weekend import build_weekend_features

    df = build_weekend_features()[_COLS].copy()
    _CACHE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(_CACHE, index=False)
    return df


@dataclass(frozen=True)
class PeerSet:
    focal: str
    peers: tuple[str, ...]
    fallback: bool           # no rival inside the window; nearest one used
    quali_gap_s: dict[str, float]
    longrun_gap_s: dict[str, float]


def match_peers(race: RaceInputs, focal: str, threshold_s: float = DEFAULT_THRESHOLD_S,
                longrun_threshold_s: float = DEFAULT_LONGRUN_THRESHOLD_S,
                fallback_k: int = DEFAULT_FALLBACK_K) -> PeerSet:
    year, rnd = (int(x) for x in race.event_id.split("_"))
    feats = peer_features()
    ev = feats[(feats["year"] == year) & (feats["round"] == rnd)].set_index("driver_id")
    ref = race.ref_lap_s / 100.0     # % -> seconds

    def _get(drv: str, col: str) -> float:
        return float(ev[col].get(drv, np.nan)) * ref if drv in ev.index else np.nan

    q0, l0 = _get(focal, "quali_deficit"), _get(focal, "fp_longrun_mean")
    # no qualifying time for the focal: fall back to the posterior pace mean
    pace = {c.driver_id: c.pace_mean * ref for c in race.cars}
    if np.isnan(q0):
        q0 = pace[focal]

    qgap, lgap, inside, dist = {}, {}, [], {}
    for car in race.cars:
        d = car.driver_id
        if d == focal:
            continue
        q = _get(d, "quali_deficit")
        if np.isnan(q):
            q = pace[d]
        lr = _get(d, "fp_longrun_mean")
        dq = abs(q - q0)
        dl = abs(lr - l0) if not (np.isnan(lr) or np.isnan(l0)) else np.nan
        qgap[d], lgap[d] = dq, dl
        ok = dq <= threshold_s and (np.isnan(dl) or dl <= longrun_threshold_s)
        if ok:
            inside.append(d)
        dist[d] = dq
    if inside:
        return PeerSet(focal, tuple(sorted(inside)), False, qgap, lgap)
    nearest = sorted(dist, key=dist.get)[: max(1, fallback_k)]
    return PeerSet(focal, tuple(sorted(nearest)), True, qgap, lgap)


def peers_behind(finish_position: np.ndarray, ids: list[str], focal: str, peers: tuple[str, ...]) -> int:
    """Number of peers that finished behind the focal (retired cars count as behind)."""
    i = ids.index(focal)
    p0 = float(finish_position[i])
    return int(sum(1 for d in peers if float(finish_position[ids.index(d)]) > p0))
