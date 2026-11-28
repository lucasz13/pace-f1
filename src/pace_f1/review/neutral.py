"""The neutralisation call: can we pit, and does it pay? (v5 plan §2.1a)

The flag's *occurrence* is never predicted (D-70 item 2). Once a SC or VSC is
published, the review takes the real declaration instant and answers from each
car's real position on track:

1. **Can the car still make the pit entry?** Its distance round the lap at the
   declaration (`neutralisation_events.s_m`) against the race's commit point
   (`circuit_geometry.commit_s_frac`, A1 geometry). A car short of it decides at
   the flag lap k. A car past it has no "pit now" branch on lap k, so the
   decision is lap k+1, and only if the flag is still out when it gets there.
2. **Will the flag still be out at the pit lane?** The remaining duration is a
   draw from earlier seasons' events of the same kind, never the real end. At
   the k+1 decision it is conditioned on the flag having lasted until the
   focal car finished lap k. A VSC can end within a lap (median 103 s).
3. **Does it pay?** The oracle values the branches with the flag in every
   world. The engine runs lap k green up to the declaration and neutralised
   after it (`sc_from_s`). A VSC holds the gaps (D-75).

Rivals past their own commit point at the declaration cannot stop on lap k
either. The behaviour rollout is told so (`blocked`).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from pace_f1.settings import SILVER_DIR

KINDS = ("SC", "VSC")


@dataclass(frozen=True)
class FlagSpec:
    kind: str                     # "SC" or "VSC"
    declared_s: float             # engine clock (session clock minus race start)
    min_duration_s: float         # the flag is known to have lasted at least this long
    event_idx: int
    focal_can_commit: bool        # at the declaration, on the flag lap
    blocked: tuple[str, ...]      # cars that cannot stop on the flag lap


@lru_cache(maxsize=1)
def _events() -> pd.DataFrame:
    return pd.read_parquet(SILVER_DIR / "neutralisation_events.parquet")


@lru_cache(maxsize=16)
def duration_pool(kind: str, before_year: int) -> np.ndarray:
    """Durations of earlier seasons' events of this kind (one per event)."""
    E = _events()
    ev = E[(E.kind == kind) & (E.year < before_year) & ~E.ended_at_stream_end.fillna(False).astype(bool)
           & ~E.is_wet_race.fillna(False).astype(bool)]
    d = ev.drop_duplicates(["year", "round", "event_idx"]).duration_s.dropna().to_numpy(float)
    d = d[d > 0]
    if d.size < 20:
        raise ValueError(f"too few earlier {kind} events before {before_year}")
    return np.sort(d)


def draw_durations(kind: str, before_year: int, n: int, at_least_s: float, seed: int) -> np.ndarray:
    """n durations, conditional on lasting at least `at_least_s` (empirical tail)."""
    pool = duration_pool(kind, before_year)
    tail = pool[pool > at_least_s]
    rng = np.random.default_rng(seed)
    if tail.size >= 5:
        return rng.choice(tail, size=n)
    # beyond the observed range: elapsed plus an exponential with the pool's mean residual
    return at_least_s + rng.exponential(max(float(np.mean(pool) * 0.5), 10.0), size=n)


@lru_cache(maxsize=4)
def _geometry(year: int, rnd: int) -> float:
    g = pd.read_parquet(SILVER_DIR / "circuit_geometry.parquet")
    row = g[(g.year == year) & (g["round"] == rnd)]
    if row.empty or not np.isfinite(row.commit_s_frac.iat[0]):
        return np.nan
    return float(row.commit_s_frac.iat[0])


def race_events(year: int, rnd: int) -> pd.DataFrame:
    """Per (event, car): kind, declaration, lap, lap fraction and commit status."""
    E = _events()
    E = E[(E.year == year) & (E["round"] == rnd) & E.kind.isin(KINDS)].copy()
    if E.empty:
        return E
    commit = _geometry(year, rnd)
    lap_len = None
    g = pd.read_parquet(SILVER_DIR / "circuit_geometry.parquet")
    row = g[(g.year == year) & (g["round"] == rnd)]
    if len(row):
        lap_len = float(row.lap_length_m.iat[0])
    E["geo_frac"] = np.clip(E.s_m / lap_len, 0.0, 0.999) if lap_len else np.nan
    E["commit_frac"] = commit
    # short of the commit point on the flag lap; unknown geometry -> timing fraction
    frac = E.geo_frac.where(E.geo_frac.notna(), E.lap_frac)
    E["can_commit"] = frac < (commit if np.isfinite(commit) else 0.95)
    return E


def flag_decision(year: int, rnd: int, event_idx: int, driver_id: str, race_start_s: float,
                  lap_end_s: dict[int, float]) -> tuple[int, FlagSpec] | None:
    """(decision lap, flag) for one car at one real neutralisation, or None.

    `lap_end_s` maps lap number to the car's real lap-end session time, needed
    for the k+1 case: the flag must still be out when the car completes lap k.
    """
    E = race_events(year, rnd)
    ev = E[E.event_idx == event_idx]
    me = ev[ev.driver_id == driver_id]
    if me.empty or not np.isfinite(me.lap_number.iat[0]):
        return None
    k = int(me.lap_number.iat[0])
    kind = str(me.kind.iat[0])
    t_flag = float(me.event_start_s.iat[0])
    blocked = tuple(ev.loc[~ev.can_commit.astype(bool), "driver_id"])
    if bool(me.can_commit.iat[0]):
        return k, FlagSpec(kind, t_flag - race_start_s, 0.0, int(event_idx), True, blocked)
    end_k = lap_end_s.get(k)
    dur = float(me.duration_s.iat[0])
    if end_k is None or not np.isfinite(end_k) or (np.isfinite(dur) and t_flag + dur <= end_k):
        return None                     # the flag was gone before the car could react
    return k + 1, FlagSpec(kind, t_flag - race_start_s, end_k - t_flag, int(event_idx), False, ())


# ------------------------------------------------------------------ precursors
@dataclass(frozen=True)
class PrecursorSpec:
    """A yellow under green, seen before the car's commit point (plan §2.1b).

    Nothing here predicts a neutralisation. `p_flag` and the lag and kind pools
    are empirical frequencies after past yellow onsets (`analysis.precursor`,
    D-72), from seasons before the reviewed one.
    """

    onset_s: float                 # engine clock
    p_flag: float                  # P(SC/VSC declared within HORIZON_S | yellow)
    lags: tuple[float, ...]        # seconds from onset to declaration, escalated yellows
    kinds: tuple[str, ...]         # kind of each of those, aligned with `lags`
    kind: str = "PRECURSOR"
    min_duration_s: float = 0.0
    focal_can_commit: bool = True
    blocked: tuple[str, ...] = ()


PRECURSOR_HORIZON_S = 180.0


@lru_cache(maxsize=1)
def _precursor_events() -> pd.DataFrame:
    from pace_f1.settings import ARTIFACT_DIR
    return pd.read_parquet(ARTIFACT_DIR / "precursor" / "events.parquet")


@lru_cache(maxsize=8)
def precursor_pool(before_year: int) -> tuple[float, tuple[float, ...], tuple[str, ...]]:
    ev = _precursor_events()
    tr = ev[ev.year < before_year]
    use = tr.censor_s >= PRECURSOR_HORIZON_S
    hit = tr.secs_to_neutral.fillna(np.inf) <= PRECURSOR_HORIZON_S
    p = float(hit[use].mean())
    w = tr[hit & use]
    kinds = tuple("SC" if k == "RED" else str(k) for k in w.next_kind)   # a red flag is valued as a SC
    return p, tuple(float(x) for x in w.secs_to_neutral), kinds


def precursor_onsets(year: int, rnd: int) -> list[float]:
    """Session-clock instants of yellow onsets under green in this race."""
    ev = _precursor_events()
    return sorted(ev[(ev.year == year) & (ev["round"] == rnd)].t_s.astype(float))


def draw_world_flags(flag, n: int, seed: int, year: int):
    """Per-world (declared, lifted, is_vsc) arrays for a decision, or None.

    A published flag (`FlagSpec`) is out in every world, with its length drawn.
    A precursor is out in a share `p_flag` of worlds, declared after a drawn
    lag, of a drawn kind and length. In the other worlds no flag comes (-inf).
    """
    if flag is None:
        return None
    rng = np.random.default_rng(seed)
    if isinstance(flag, FlagSpec):
        dur = draw_durations(flag.kind, year, n, flag.min_duration_s, seed)
        return np.full(n, flag.declared_s), flag.declared_s + dur, np.full(n, flag.kind == "VSC")
    frm = np.full(n, -np.inf)
    until = np.full(n, -np.inf)
    vsc = np.zeros(n, dtype=bool)
    on = rng.random(n) < flag.p_flag
    if on.any() and flag.lags:
        j = rng.integers(len(flag.lags), size=int(on.sum()))
        kinds = np.array(flag.kinds)[j]
        frm[on] = flag.onset_s + np.array(flag.lags)[j]
        for kk in ("SC", "VSC"):
            m = kinds == kk
            if m.any():
                idx = np.flatnonzero(on)[m]
                until[idx] = frm[idx] + draw_durations(kk, year, int(m.sum()), 0.0, seed + (kk == "VSC"))
                vsc[idx] = kk == "VSC"
    return frm, until, vsc
