"""Circuit geometry and the pit-commit point (PACE-F1 v2, Aim A1 §2.3).

`time_to_commit` is the quantity the whole anticipatory decision turns on: how
many seconds a car has before it reaches the last point from which it can still
make the pit entry. Deriving it needs three things from the position stream, all
per circuit-season and none hand-annotated:

1. a **centreline**, so a car's location can be expressed as one number,
   distance travelled along the lap, rather than a pair of coordinates;
2. the **pit-entry point**, found where pitting cars' trajectories leave the
   racing line;
3. the **commit point**, the last place from which a car still entered, which is
   the entry minus a reaction-and-geometry margin that is estimated, not assumed.

**Why the centreline is resampled.** A single lap arrives as roughly 370 position
samples, about 17 m apart on a 6 km circuit, so nearest-*point* distance to it
carries a quantisation error of the same order as the pit-lane offset being
detected. The centreline is therefore resampled to a fixed spacing and distances
are measured to the nearest *segment*. Skipping this makes a pitting car look
150 m off-line while it is still on the racing line.

**Units.** FastF1 position coordinates are in tenths of a metre. Taking them for
metres makes Jeddah a 60.7 km circuit, so `XY_SCALE` converts once, here, and
every distance this module reports is in metres.

**Entry and commit are not the same point, and the commit point is earlier.** The
entry is the physical gate, recovered as the median place where pitting cars
leave the racing line; it is tight across cars. The commit point is where a car
must already have decided, which is the entry minus a margin it cannot recover
from. That margin is not observable from position alone, so it is a stated
parameter and the full divergence distribution is reported beside it rather than
collapsed to one number. An earlier version returned the 95th percentile of
divergences as the commit point, which put it *after* the entry — the opposite
of what the word means.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

XY_SCALE = 0.1          # FastF1 position units are tenths of a metre


@dataclass(frozen=True)
class Centreline:
    """A lap as a dense polyline, with cumulative distance along it."""

    xy: np.ndarray          # (N, 2) resampled points
    s: np.ndarray           # (N,) cumulative distance, metres
    length: float

    def project(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Distance along the lap and lateral offset for each point."""
        seg = self.xy[1:] - self.xy[:-1]
        seg_len2 = (seg ** 2).sum(1)
        seg_len2[seg_len2 == 0] = 1e-9
        d = pts[:, None, :] - self.xy[None, :-1, :]
        t = np.clip((d * seg[None]).sum(-1) / seg_len2[None], 0, 1)
        proj = self.xy[None, :-1, :] + t[..., None] * seg[None]
        dist = np.sqrt(((pts[:, None, :] - proj) ** 2).sum(-1))
        k = dist.argmin(1)
        i = np.arange(len(pts))
        along = self.s[k] + t[i, k] * np.sqrt(seg_len2[k])
        return along, dist[i, k]


def build_centreline(xy: np.ndarray, spacing_m: float = 5.0) -> Centreline:
    """Resample one lap's trajectory to a fixed spacing, in metres."""
    xy = np.asarray(xy, float) * XY_SCALE
    keep = np.r_[True, (np.abs(np.diff(xy, axis=0)).sum(1) > 0)]
    xy = xy[keep]
    seg = np.sqrt((np.diff(xy, axis=0) ** 2).sum(1))
    s = np.r_[0.0, np.cumsum(seg)]
    total = float(s[-1])
    grid = np.arange(0, total, spacing_m)
    out = np.column_stack([np.interp(grid, s, xy[:, 0]), np.interp(grid, s, xy[:, 1])])
    return Centreline(xy=out, s=grid, length=total)


def reference_lap(pos: dict, laps: pd.DataFrame, lap_number: int | None = None,
                  candidates: int = 40) -> np.ndarray | None:
    """Coordinates of the best-sampled clean green lap, used as the centreline.

    Taking the *first* clean lap gave a lap length that varied by several percent
    between runs on the same circuit, because a sparsely sampled lap cuts corners
    and measures short. The candidate with the most position samples is chosen
    instead, which is the one whose polyline follows the track most closely.
    """
    clean = laps[laps["pit_in_session_s"].isna() & laps["pit_out_session_s"].isna()]
    if lap_number is not None:
        clean = clean[clean["lap_number"] == lap_number]
    best, best_n = None, 0
    for r in list(clean.itertuples())[:candidates]:
        num = str(r.driver_number)
        if num not in pos:
            continue
        p = pos[num]
        t = p["SessionTime"].dt.total_seconds()
        seg = p[(t >= r.lap_start_session_s) & (t <= r.lap_end_session_s)]
        if len(seg) > best_n:
            best, best_n = seg[["X", "Y"]].to_numpy(float), len(seg)
    return best if best_n > 200 else None


def pit_entry_and_commit(pos: dict, laps: pd.DataFrame, cl: Centreline,
                         offset_m: float = 4.0, lookback_s: float = 30.0,
                         margin_m: float = 100.0) -> dict:
    """Locate the pit entry and the commit point along the lap.

    A pitting car is followed back from its recorded pit entry until its lateral
    offset from the racing line falls below `offset_m`: that crossing is the
    physical gate. The entry is the median crossing; the commit point is the
    entry minus `margin_m`. The whole divergence distribution is returned so the
    margin can be varied and its effect seen, which §2.3 requires.
    """
    pit_laps = laps[laps["pit_in_session_s"].notna()]
    crossings, lateral_at_entry = [], []
    for r in pit_laps.itertuples():
        num = str(r.driver_number)
        if num not in pos:
            continue
        p = pos[num]
        t = p["SessionTime"].dt.total_seconds().to_numpy()
        T = float(r.pit_in_session_s)
        m = (t >= T - lookback_s) & (t <= T)
        if m.sum() < 5:
            continue
        along, lat = cl.project(p.loc[m, ["X", "Y"]].to_numpy(float) * XY_SCALE)
        off = lat > offset_m
        if not off.any():
            continue
        first_off = int(np.argmax(off))          # first sample off the line in this window
        if first_off == 0:
            continue
        crossings.append(float(along[first_off - 1]))
        lateral_at_entry.append(float(lat[-1]))
    if len(crossings) < 5:
        return {"n": len(crossings)}
    c = np.asarray(crossings)
    # the pit entry sits late in the lap; drop crossings that wrapped past it
    med = float(np.median(c))
    keep = c[np.abs(c - med) < 0.25 * cl.length]
    entry = float(np.median(keep))
    return {
        "n": int(len(keep)),
        "entry_s_m": entry,
        "entry_s_frac": entry / cl.length,
        "divergence_p5_m": float(np.percentile(keep, 5)),
        "divergence_p25_m": float(np.percentile(keep, 25)),
        "divergence_p75_m": float(np.percentile(keep, 75)),
        "divergence_p95_m": float(np.percentile(keep, 95)),
        "spread_iqr_m": float(np.percentile(keep, 75) - np.percentile(keep, 25)),
        "margin_m": float(margin_m),
        "commit_s_m": entry - margin_m,
        "commit_s_frac": (entry - margin_m) / cl.length,
        "lap_length_m": cl.length,
        "median_lateral_at_pit_in_m": float(np.median(lateral_at_entry)) if lateral_at_entry else np.nan,
    }


def time_to_commit(pos_car: pd.DataFrame, cl: Centreline, commit_s_m: float, t_s: float,
                   speed_window_s: float = 5.0) -> dict:
    """Seconds until this car next reaches the commit point, from its state at `t_s`.

    Uses only samples at or before `t_s`: the car's current distance along the
    lap and the speed it has just been carrying. The result wraps, so a car that
    has already passed the commit point on this lap gets the time to reach it on
    the next one, which is the quantity that matters — the cheap stop is gone for
    a full lap, exactly the situation §2.1 is about.

    **Caution:** the speed is measured over the seconds immediately before `t_s`,
    and at a neutralisation the field is often already slowing for the yellow
    that preceded it. That depresses the speed estimate and inflates the time to
    commit. The bias is toward *over*stating how long a car had, so a finding that
    cars ran out of time is conservative under it; `speed_ms` is returned so the
    sensitivity can be checked against green-flag pace.
    """
    t = pos_car["SessionTime"].dt.total_seconds().to_numpy()
    past = (t <= t_s) & (t >= t_s - speed_window_s)
    if past.sum() < 2:
        return {"time_to_commit_s": np.nan, "s_m": np.nan, "speed_ms": np.nan,
                "passed_commit_this_lap": None}
    xy = pos_car.loc[past, ["X", "Y"]].to_numpy(float) * XY_SCALE
    along, _ = cl.project(xy)
    tt = t[past]
    # unwrap the lap boundary before differencing, or crossing the line reads as
    # a lap-length jump backwards and the speed estimate is nonsense
    d = np.diff(along)
    d = np.where(d < -0.5 * cl.length, d + cl.length, d)
    dt = np.diff(tt)
    ok = dt > 0
    speed = float(np.median(d[ok] / dt[ok])) if ok.any() else np.nan
    s_now = float(along[-1])
    if not np.isfinite(speed) or speed <= 1.0:
        return {"time_to_commit_s": np.nan, "s_m": s_now, "speed_ms": speed,
                "passed_commit_this_lap": None}
    ahead = (commit_s_m - s_now) % cl.length
    return {"time_to_commit_s": ahead / speed, "s_m": s_now, "speed_ms": speed,
            "passed_commit_this_lap": bool(ahead > 0.5 * cl.length)}


def circuit_geometry(pos: dict, laps: pd.DataFrame, margin_m: float = 100.0) -> dict | None:
    """Centreline plus entry and commit points for one race, or None if unusable."""
    ref = reference_lap(pos, laps)
    if ref is None or len(ref) < 200:
        return None
    cl = build_centreline(ref)
    res = pit_entry_and_commit(pos, laps, cl, margin_m=margin_m)
    if "entry_s_m" not in res:
        return None
    res["centreline"] = cl
    return res
