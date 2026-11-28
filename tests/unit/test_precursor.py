"""Precursor hazard (v5 plan §2.1b): onset detection, censoring, clock alignment."""
from __future__ import annotations

import numpy as np
import pandas as pd

from pace_f1.analysis import precursor as P

EPOCH = pd.Timestamp("2024-01-01 12:00:00")
OFFSET = 1000.0  # session_s = utc_s(relative to EPOCH) + OFFSET, by construction


def _status(rows):
    return pd.DataFrame([{"year": 2024, "round": 1, "session_id": "R", "t_s": t, "status": s}
                         for t, s in rows])


def _laps(t0=1000.0, t1=7000.0, n=60):
    edges = np.linspace(t0, t1, n + 1)
    return pd.DataFrame({"year": 2024, "round": 1, "session_id": "R", "lap_number": np.arange(1, n + 1),
                         "lap_start_session_s": edges[:-1], "lap_end_session_s": edges[1:]})


def _rc(rows):
    """rows of (session_s, message, flag) -> race-control table on the wall clock."""
    cols = ["year", "round", "session_id", "time_utc", "message", "flag"]
    return pd.DataFrame([{"year": 2024, "round": 1, "session_id": "R",
                          "time_utc": EPOCH + pd.Timedelta(seconds=t - OFFSET),
                          "message": m, "flag": f} for t, m, f in rows], columns=cols)


def _epoch_shift():
    # rc_clock_offsets measures utc from 1970; express the constructed offset on that scale
    return OFFSET - (EPOCH - pd.Timestamp("1970-01-01")).total_seconds()


def test_clock_offset_recovers_constructed_offset():
    st = _status([(1000, "1"), (3000, "2"), (3020, "6"), (3200, "7"), (3210, "1")])
    rc = _rc([(3020, "VSC DEPLOYED", None), (7000, "CHEQUERED FLAG", "CHEQUERED")])
    off = P.rc_clock_offsets(rc, st, _laps())
    assert len(off) == 1
    assert abs(off.offset_s.iloc[0] - _epoch_shift()) < 1e-6
    assert off.n_anchors.iloc[0] == 2 and off.spread_s.iloc[0] < 1e-6


def test_onsets_only_from_green_and_clustered():
    st = _status([(1000, "1"),
                  (2000, "2"), (2010, "1"), (2030, "2"),   # second yellow inside 60 s: same incident
                  (2100, "1"),
                  (3000, "4"), (3100, "2"),                # yellow under SC: not a precursor
                  (3400, "1"), (4000, "2"), (4040, "6"), (4200, "1")])
    off = pd.DataFrame({"year": [2024], "round": [1], "offset_s": [_epoch_shift()]})
    ev = P.precursor_events(st, _rc([]), off, _laps())
    assert ev.t_s.tolist() == [2000.0, 4000.0]
    assert ev.secs_to_neutral.tolist() == [1000.0, 40.0]   # first yellow's "next" is the SC at 3000
    assert ev.next_kind.tolist() == ["SC", "VSC"]


def test_rc_tags_and_hazard_censoring():
    st = _status([(1000, "1"), (6990, "2")])   # 10 s before the flag
    rc = _rc([(6995, "DOUBLE YELLOW IN TRACK SECTOR 4", "DOUBLE YELLOW")])
    off = pd.DataFrame({"year": [2024], "round": [1], "offset_s": [_epoch_shift()]})
    ev = P.precursor_events(st, rc, off, _laps())
    assert ev.kind.tolist() == ["double_yellow"]
    tab = P.hazard_table(ev, horizons=(5, 30))
    assert tab.set_index("horizon_s").n.to_dict() == {5: 1, 30: 0}   # <30 s of race left: censored


def test_wilson_contains_point_estimate():
    lo, hi = P.wilson(30, 100)
    assert lo < 0.3 < hi and 0 <= lo and hi <= 1
