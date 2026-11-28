"""Incidents from car telemetry: a car that suddenly slows or stops (D-78).

The yellow flag is the earliest precursor in the timing feed, but it is not the
earliest a pit wall can see. Jeddah 2024: Stroll went from > 150 km/h to 0 at
t = 4140 s; the yellow came 17 s later and the SC 51 s later. This module finds
such moments in the telemetry (`data/silver/telemetry/`, FastF1 car and position
data, ~4 Hz) and describes each with features a strategist would read.

**Detection.** Each car's speed is compared with the track's normal speed at the
same place on the lap (the median over the field's green-flag samples in 25 m
bins). An incident starts when a car runs below `SLOW_RATIO` of normal for at
least `MIN_SLOW_S` seconds, on track (not in the pit lane, not on the grid at the
start, not on the pit exit lane before it merges, not after the flag) and under green or yellow (a car crawling behind a SC
is not an incident). Slow spells closer than `MERGE_S` are one incident.

**Features at a review instant** (`features_at`, onset + Δ): only samples up to
that instant. Speed now and its ratio to normal; stopped now (< 5 km/h) and for
how long; off the racing line (lateral offset) or flagged off track; where on
the lap (fraction and metres before the pit entry, so a car limping to the pits
can be told from one parked at a corner); how many other cars are slow at the
same time (a collision); a yellow already shown; lap and laps remaining.

**Outcome.** The first SC/VSC/red declared after the review instant, from the
track-status stream.

The speed profile uses the whole race's green samples. It is a description of
the circuit, not of any decision, and an incident moves it by nothing (medians
over thousands of samples per bin).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from pace_f1.data.geometry import XY_SCALE, Centreline, build_centreline
from pace_f1.settings import SILVER_DIR

TEL = SILVER_DIR / "telemetry"
BIN_M = 25.0
SLOW_RATIO = 0.5
MIN_SLOW_S = 3.0
MERGE_S = 10.0
STOPPED_KMH = 5.0
OFFLINE_M = 15.0          # lateral offset from the centreline that means off the racing line
START_GRACE_S = 30.0      # after the start and after a red-flag restart
RESTART_GRACE_S = 90.0    # after a SC/VSC ends the field is still bunched and slow
PIT_APPROACH_S = 15.0     # braking for the pit entry is not an incident
PIT_EXIT_S = 30.0         # after pit-out a car is still on the exit lane until it merges:
PIT_EXIT_OFFSET_M = 8.0   # within PIT_EXIT_S, wider than this off the racing line counts as pit lane
GREEN = {"1", "2"}        # all clear or yellow; 4 SC, 5 red, 6/7 VSC
FLAG = {"4": "SC", "5": "RED", "6": "VSC"}


@lru_cache(maxsize=2)
def _laps(year: int) -> pd.DataFrame:
    cols = ["year", "round", "session_id", "driver_id", "lap_number", "lap_start_session_s",
            "lap_end_session_s", "pit_in_session_s", "pit_out_session_s"]
    L = pd.read_parquet(SILVER_DIR / "laps.parquet", columns=cols)
    return L[(L.year == year) & (L.session_id == "R")]


@lru_cache(maxsize=1)
def _status_all() -> pd.DataFrame:
    return pd.read_parquet(SILVER_DIR / "track_status_stream.parquet")


def track_status(year: int, rnd: int) -> pd.DataFrame:
    s = _status_all()
    s = s[(s.year == year) & (s["round"] == rnd) & (s.session_id == "R")]
    return s.sort_values("t_s")[["t_s", "status"]].assign(status=lambda d: d.status.astype(str))


def flags_after(status: pd.DataFrame, t: float) -> tuple[float, str] | tuple[None, None]:
    """First SC/VSC/red declared strictly after t."""
    f = status[(status.t_s > t) & status.status.isin(FLAG.keys())]
    if f.empty:
        return None, None
    r = f.iloc[0]
    return float(r.t_s), FLAG[r.status]


def status_at(status: pd.DataFrame, t: np.ndarray) -> np.ndarray:
    i = np.searchsorted(status.t_s.to_numpy(), t, side="right") - 1
    out = np.where(i >= 0, status.status.to_numpy()[np.clip(i, 0, None)], "1")
    return out


def centreline(laps: pd.DataFrame, pos: pd.DataFrame, candidates: int = 40) -> Centreline | None:
    """As `geometry.reference_lap`: the best-sampled clean green lap."""
    clean = laps[laps.pit_in_session_s.isna() & laps.pit_out_session_s.isna() & (laps.lap_number > 1)]
    best, best_n = None, 0
    by = dict(tuple(pos.groupby("driver_id")))
    for r in list(clean.itertuples())[:candidates]:
        p = by.get(r.driver_id)
        if p is None:
            continue
        seg = p[(p.t_s >= r.lap_start_session_s) & (p.t_s <= r.lap_end_session_s)]
        if len(seg) > best_n:
            best, best_n = seg[["x", "y"]].to_numpy(float), len(seg)
    return build_centreline(best) if best_n > 200 else None


def _project(cl: Centreline, xy: np.ndarray, chunk: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    s, off = np.empty(len(xy)), np.empty(len(xy))
    for a in range(0, len(xy), chunk):
        s[a:a + chunk], off[a:a + chunk] = cl.project(xy[a:a + chunk] * XY_SCALE)
    return s, off


def _pit_mask(t: np.ndarray, laps_d: pd.DataFrame) -> np.ndarray:
    """True while the car is in the pit lane (pit-in to the next pit-out, or to the end)."""
    ins = np.sort(laps_d.pit_in_session_s.dropna().to_numpy())
    outs = np.sort(laps_d.pit_out_session_s.dropna().to_numpy())
    m = np.zeros(len(t), bool)
    for a in ins - PIT_APPROACH_S:
        later = outs[outs > a + PIT_APPROACH_S]
        b = later[0] if len(later) else np.inf
        m |= (t >= a) & (t <= b)
    return m


def race_samples(year: int, rnd: int, hz: float = 2.0) -> tuple[pd.DataFrame, Centreline] | None:
    """Per-car samples at `hz`: speed, place on the lap, lateral offset, eligibility."""
    fc, fp = TEL / f"car_{year}_{rnd:02d}.parquet", TEL / f"pos_{year}_{rnd:02d}.parquet"
    if not (fc.exists() and fp.exists()):
        return None
    car, pos = pd.read_parquet(fc), pd.read_parquet(fp)
    laps = _laps(year)
    laps = laps[laps["round"] == rnd]
    cl = centreline(laps, pos)
    if cl is None or laps.empty:
        return None
    status = track_status(year, rnd)
    start = float(laps.lap_start_session_s.min())
    reds = status[status.status == "5"].t_s.to_numpy()
    red_end = [float(status[(status.t_s > r) & (status.status != "5")].t_s.min()) for r in reds]
    out = []
    for d, c in car.groupby("driver_id"):
        Ld = laps[laps.driver_id == d]
        if Ld.empty:
            continue
        c = c.sort_values("t_s")
        grid = np.arange(np.ceil(c.t_s.iloc[0] * hz) / hz, c.t_s.iloc[-1], 1.0 / hz)
        g = pd.DataFrame({"t_s": grid})
        g = pd.merge_asof(g, c[["t_s", "speed"]], on="t_s", direction="nearest", tolerance=1.0)
        p = pos[pos.driver_id == d].sort_values("t_s")
        g = pd.merge_asof(g, p[["t_s", "x", "y", "on_track"]], on="t_s", direction="nearest", tolerance=1.0)
        g = g.dropna(subset=["speed", "x", "y"])
        end = float(Ld.lap_end_session_s.max())
        g = g[(g.t_s >= start) & (g.t_s <= end)]
        if g.empty:
            continue
        s, off = _project(cl, g[["x", "y"]].to_numpy(float))
        tt = g.t_s.to_numpy()
        # the pit-out timing line comes before the exit lane merges (D-81: 695 false
        # incidents, cars at pit speed ~15 m off the line, 0.2 s after pit-out)
        exit_lane = np.zeros(len(g), bool)
        for po in Ld.pit_out_session_s.dropna().to_numpy():
            exit_lane |= (tt >= po) & (tt <= po + PIT_EXIT_S) & (off > PIT_EXIT_OFFSET_M)
        g = g.assign(driver_id=d, s_m=s, offset_m=off,
                     lap=np.searchsorted(np.sort(Ld.lap_start_session_s.to_numpy()), tt),
                     in_pit=_pit_mask(tt, Ld) | exit_lane)
        out.append(g)
    S = pd.concat(out, ignore_index=True)
    st = status_at(status, S.t_s.to_numpy())
    grace = S.t_s < start + START_GRACE_S
    for e in red_end:
        if np.isfinite(e):
            grace |= (S.t_s >= e) & (S.t_s < e + START_GRACE_S)
    neutral = np.isin(status.status.to_numpy(), ["4", "6", "7"])
    ends = status.t_s.to_numpy()[1:][neutral[:-1] & ~neutral[1:]]
    for e in ends:
        grace |= (S.t_s >= e) & (S.t_s < e + RESTART_GRACE_S)
    S["status"] = st
    S["eligible"] = ~S.in_pit & ~grace & np.isin(st, list(GREEN))
    pin = laps.dropna(subset=["pit_in_session_s"])
    at = [S[(S.driver_id == r.driver_id) & (np.abs(S.t_s - r.pit_in_session_s) <= 0.5)].s_m
          for r in pin.itertuples()]
    at = pd.concat(at) if at else pd.Series(dtype=float)
    S.attrs["pit_entry_s_m"] = float(at.median()) if len(at) else None
    S["bin"] = (S.s_m // BIN_M).astype(int)
    norm = S[S.eligible & (S.offset_m < OFFLINE_M)].groupby("bin").speed.median()
    S["normal"] = S.bin.map(norm).fillna(S.speed[S.eligible].median())
    S["ratio"] = S.speed / S.normal.clip(lower=30.0)
    return S, cl


def detect(S: pd.DataFrame) -> pd.DataFrame:
    """Incidents: (driver, onset, end) spells below SLOW_RATIO for >= MIN_SLOW_S."""
    rows = []
    for d, g in S.groupby("driver_id"):
        g = g.sort_values("t_s")
        slow = (g.ratio < SLOW_RATIO) & g.eligible
        t = g.t_s.to_numpy()
        sl = slow.to_numpy()
        i, n = 0, len(g)
        spells = []
        while i < n:
            if not sl[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and sl[j + 1] and t[j + 1] - t[j] < 2.0:
                j += 1
            spells.append([t[i], t[j]])
            i = j + 1
        merged = []
        for a, b in spells:
            if merged and a - merged[-1][1] < MERGE_S:
                merged[-1][1] = b
            else:
                merged.append([a, b])
        for a, b in merged:
            if b - a >= MIN_SLOW_S:
                rows.append({"driver_id": d, "onset_s": a, "slow_end_s": b})
    return pd.DataFrame(rows, columns=["driver_id", "onset_s", "slow_end_s"])


def features_at(S: pd.DataFrame, inc: pd.Series, t: float, cl: Centreline,
                entry_s_m: float | None, total_laps: int) -> dict:
    """What a pit wall could know about incident `inc` at instant t (samples <= t only)."""
    g = S[(S.driver_id == inc.driver_id) & (S.t_s >= inc.onset_s) & (S.t_s <= t)]
    now = g.iloc[-1] if len(g) else None
    before = S[(S.driver_id == inc.driver_id) & (S.t_s < inc.onset_s) & (S.t_s >= inc.onset_s - 5)]
    stopped = g[g.speed < STOPPED_KMH]
    others = S[(S.driver_id != inc.driver_id) & (S.t_s > t - 1.0) & (S.t_s <= t) & S.eligible
               & (S.ratio < SLOW_RATIO)].driver_id.nunique()
    s_now = float(now.s_m) if now is not None else np.nan
    to_entry = np.nan
    if entry_s_m is not None and np.isfinite(s_now):
        to_entry = (entry_s_m - s_now) % cl.length
    lap = int(now.lap) if now is not None else int(inc.get("lap", 0))
    return {
        "driver_id": inc.driver_id, "onset_s": float(inc.onset_s), "t_s": float(t),
        "since_onset_s": float(t - inc.onset_s),
        "speed_before": float(before.speed.mean()) if len(before) else np.nan,
        "speed_now": float(now.speed) if now is not None else np.nan,
        "ratio_now": float(now.ratio) if now is not None else np.nan,
        "min_speed": float(g.speed.min()) if len(g) else np.nan,
        "stopped_now": bool(now is not None and now.speed < STOPPED_KMH),
        "stopped_s": float(len(stopped)) / 2.0,
        "offline_now": bool(now is not None and (now.offset_m > OFFLINE_M or not now.on_track)),
        "max_offset_m": float(g.offset_m.max()) if len(g) else np.nan,
        "lap_frac": s_now / cl.length if np.isfinite(s_now) else np.nan,
        "to_pit_entry_m": float(to_entry),
        "others_slow": int(others),
        "yellow_now": bool(now is not None and now.status == "2"),
        "lap": lap, "laps_left": int(total_laps - lap),
    }


def field_at(S: pd.DataFrame, t: float, cl: Centreline, entry_s_m: float | None) -> pd.DataFrame:
    """Every car at instant t (its last sample within 1 s): lap, place, metres to the pit entry.

    This is what decides who can still box this lap after an incident: a car
    short of the pit entry by more than its braking distance can.
    """
    g = S[(S.t_s <= t) & (S.t_s > t - 1.0)].sort_values("t_s").groupby("driver_id").tail(1)
    to_entry = (entry_s_m - g.s_m) % cl.length if entry_s_m is not None else np.nan
    return pd.DataFrame({"driver_id": g.driver_id.to_numpy(), "lap": g.lap.to_numpy(int),
                         "s_m": g.s_m.to_numpy(float), "to_pit_entry_m": np.asarray(to_entry, float),
                         "in_pit": g.in_pit.to_numpy(bool), "speed": g.speed.to_numpy(float),
                         "ratio": g.ratio.to_numpy(float)})


HAZARD_FEATURES = ["since_onset_s", "speed_before", "speed_now", "ratio_now", "min_speed",
                   "stopped_now", "stopped_s", "offline_now", "max_offset_m", "to_pit_entry_m",
                   "others_slow", "yellow_now"]


def hazard_features(df: pd.DataFrame) -> pd.DataFrame:
    """The incident hazard model's inputs (scripts/incident_hazard.py), from `features_at` rows."""
    X = df[HAZARD_FEATURES].astype(float).copy()
    X["first_lap"] = (df.lap <= 1).astype(float)
    # race fraction, not lap and laps left: those two together give the race
    # length, a circuit fingerprint (2024 check: Brier at 180 s 0.0875 vs 0.0910)
    X["race_frac"] = (df.lap / (df.lap + df.laps_left).clip(lower=1)).astype(float)
    X["to_pit_entry_m"] = X.to_pit_entry_m.clip(upper=2000)    # beyond 2 km: not limping in
    X["max_offset_m"] = X.max_offset_m.clip(upper=100)
    return X
