"""Instantaneous race order from the live timing stream (PACE-F1 v2, Aim A1).

The event dataset first took a car's position from its last *completed* lap.
That is wrong at the moment a flag flies, and wrong in the same way for
`gap_ahead`, `gap_behind` and `time_to_commit`: all four are lap-end quantities
being used as instantaneous ones, so two cars on different laps could report the
same position. They share one cause and are fixed from one source.

The source is the live timing stream, cached per session inside
`_extended_timing_data` as `(lap_records, position_stream, ...)`. The position
stream carries `Position`, `GapToLeader` and `IntervalToPositionAhead` per car
per update, on the session-relative second clock. Measured cadence is 3.9 s per
car, and every season 2018–2026 has it, so the coarse-season fallback
(laps plus sectors) specified as a third option is not needed and is not built.

Two feed quirks are handled explicitly:

* **Duplicate timestamps.** About 0.15% of (car, time) pairs carry two position
  values, the feed republishing a change at the same instant. The later record
  is the corrected one and is kept.
* **Lapped cars.** `GapToLeader` is usually `+23.509`, but a lapped car reads
  `1 L` or `LAP 2`. Those are not gaps in seconds; they are parsed to a
  `laps_down` count with the gap left missing, rather than coerced to a number.
* **The leader's gap is not a gap.** For the car in P1 the same field carries
  `LAP n`, the lap number, so a naive parse makes the race leader 26 laps down.
  `laps_down` is therefore forced to zero and the gap to zero at P1.
* **Stale updates.** A retired car's last record persists indefinitely, so a
  forward fill will happily place a car that stopped 40 minutes ago in the
  middle of the order. `order_at` reports `update_age_s` so callers can drop
  cars whose state is older than the feed's cadence by a wide margin.
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd

from pace_f1.data.streams import CACHE_DIR, _round_lookup, discover
from pace_f1.settings import SILVER_DIR

_GAP = re.compile(r"^[+-]?\d+(\.\d+)?$")
_LAPPED = re.compile(r"^(?:LAP\s*(\d+)|(\d+)\s*L)$", re.I)


def _parse_gap(v) -> tuple[float, int]:
    """(gap in seconds, laps down). A lapped car has no second-gap, not a zero."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan, 0
    s = str(v).strip()
    if _GAP.match(s):
        return float(s), 0
    m = _LAPPED.match(s)
    if m:
        return np.nan, int(m.group(1) or m.group(2))
    return np.nan, 0


def _position_stream(path: Path) -> pd.DataFrame | None:
    with open(path, "rb") as fh:
        obj = pickle.load(fh)
    d = obj["data"] if isinstance(obj, dict) and "data" in obj else obj
    if not (isinstance(d, tuple) and len(d) > 1 and isinstance(d[1], pd.DataFrame)):
        return None
    df = d[1]
    return df if {"Time", "Driver", "Position"} <= set(df.columns) else None


def build(cache_dir: Path = CACHE_DIR, session_ids: tuple[str, ...] = ("R",)) -> pd.DataFrame:
    """Normalise the per-session position streams into one table."""
    rounds = _round_lookup()
    norm = lambda s: re.sub(r"[^a-z0-9]", "", str(s).lower())
    frames = []
    for cs in discover(cache_dir):
        if cs.session_id not in session_ids:
            continue
        rnd = rounds.get((cs.year, norm(cs.event_slug.replace("_", " "))))
        if rnd is None:
            continue
        p = cs.path / "_extended_timing_data.ff1pkl"
        if not p.exists():
            continue
        df = _position_stream(p)
        if df is None or df.empty:
            continue
        out = pd.DataFrame({
            "year": cs.year, "round": rnd, "session_id": cs.session_id,
            "driver_number": df["Driver"].astype(str),
            "t_s": pd.to_timedelta(df["Time"]).dt.total_seconds(),
            "position": pd.to_numeric(df["Position"], errors="coerce"),
        })
        gl = [_parse_gap(v) for v in df.get("GapToLeader", pd.Series([np.nan] * len(df)))]
        iv = [_parse_gap(v) for v in df.get("IntervalToPositionAhead", pd.Series([np.nan] * len(df)))]
        out["gap_to_leader_s"] = [a for a, _ in gl]
        out["laps_down"] = [b for _, b in gl]
        out["interval_ahead_s"] = [a for a, _ in iv]
        # P1's "gap" is the lap number, not a deficit: the leader is never lapped
        lead = out["position"] == 1
        out.loc[lead, "laps_down"] = 0
        out.loc[lead, ["gap_to_leader_s", "interval_ahead_s"]] = 0.0
        # the feed republishes a change at the same instant; the later row is corrected
        out = out.dropna(subset=["position"]).drop_duplicates(
            subset=["year", "round", "session_id", "driver_number", "t_s"], keep="last")
        frames.append(out)
    if not frames:
        return pd.DataFrame()
    all_ = pd.concat(frames, ignore_index=True)
    return all_.sort_values(["year", "round", "session_id", "t_s", "position"]).reset_index(drop=True)


def _driver_map() -> pd.DataFrame:
    laps = pd.read_parquet(SILVER_DIR / "laps.parquet",
                           columns=["year", "round", "session_id", "driver_id", "driver_number"])
    return laps.drop_duplicates().dropna()


def order_at(stream: pd.DataFrame, t_s: float, max_age_s: float | None = 120.0) -> pd.DataFrame:
    """Every car's position and gaps as last published at or before `t_s`.

    Forward fill from the past only: reading the next update would be exactly the
    future information the advisor must not have (v2 plan §2.2). `update_age_s`
    is how stale each car's record is; `max_age_s` drops cars whose last update
    is older than that, which is how retired cars leave the order instead of
    lingering in it with a frozen gap.
    """
    past = stream[stream["t_s"] <= t_s]
    if past.empty:
        return past
    out = (past.sort_values("t_s").groupby("driver_number", as_index=False).last()
           .sort_values("position").reset_index(drop=True))
    out["update_age_s"] = t_s - out["t_s"]
    if max_age_s is not None:
        out = out[out["update_age_s"] <= max_age_s].reset_index(drop=True)
    return out


def write() -> dict:
    df = build()
    if df.empty:
        return {"rows": 0}
    dm = _driver_map()
    df = df.merge(dm, on=["year", "round", "session_id", "driver_number"], how="left")
    out = SILVER_DIR / "timing_position_stream.parquet"
    df.to_parquet(out, index=False)
    per = df.groupby(["year", "round"]).t_s.apply(
        lambda s: float(np.median(np.diff(np.sort(s.unique())))) if s.nunique() > 2 else np.nan)
    return {"rows": len(df),
            "races": int(df.groupby(["year", "round"]).ngroups),
            "median_update_interval_s": round(float(per.median()), 2),
            "unmatched_driver_ids": int(df.driver_id.isna().sum())}
