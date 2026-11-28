"""G1 invariants for the event-resolved timing streams (PACE-F1 v2, Aim A1).

These are correctness tests on the instrument every later aim depends on. They
skip if the streams have not been built.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pace_f1.settings import SILVER_DIR


def _load(name):
    p = SILVER_DIR / name
    if not p.exists():
        pytest.skip(f"{name} not built")
    return pd.read_parquet(p)


@pytest.fixture(scope="module")
def stream():
    return _load("track_status_stream.parquet")


@pytest.fixture(scope="module")
def events():
    return _load("neutralisations.parquet")


@pytest.fixture(scope="module")
def meta():
    return _load("session_meta.parquet")


def test_every_race_has_a_stream_and_a_utc_anchor(stream, meta):
    """Coverage is the first G1 criterion; a missing race is a silent hole."""
    sessions = _load("sessions.parquet")
    races = {tuple(x) for x in sessions[sessions.session_id == "R"][["year", "round"]].drop_duplicates().values}
    have = set(stream[stream.session_id == "R"].groupby(["year", "round"]).groups)
    anchored = set(meta[meta.session_id == "R"].groupby(["year", "round"]).groups)
    assert not races - have, f"races with no track-status stream: {sorted(races - have)}"
    assert not races - anchored, f"races with no UTC anchor: {sorted(races - anchored)}"


def test_timestamps_are_monotonic_within_a_session(stream):
    for key, g in stream.groupby(["year", "round", "session_id"]):
        assert g.t_s.is_monotonic_increasing, f"{key} track status is out of order"


def test_neutralisation_periods_are_well_formed(events):
    assert (events.duration_s >= 0).all(), "negative neutralisation duration"
    assert events.end_s.notna().all(), "unterminated period left as NaN"
    for key, g in events.groupby(["year", "round", "session_id"]):
        g = g.sort_values("start_s")
        starts, ends = g.start_s.to_numpy(), g.end_s.to_numpy()
        assert (starts[1:] >= ends[:-1] - 1e-6).all(), f"{key} has overlapping periods"


def test_neutralisation_durations_are_physically_plausible(events):
    """Safety cars and virtual safety cars are bounded; red flags are not.

    A red flag suspends the race, so a multi-hour period is correct there and a
    bug anywhere else. Separating them stops a suspension inflating a safety-car
    duration statistic.
    """
    sc = events[events.kind == "SC"]
    vsc = events[events.kind == "VSC"]
    assert sc.duration_s.max() < 3600, f"safety car of {sc.duration_s.max():.0f}s"
    assert vsc.duration_s.max() < 1800, f"VSC of {vsc.duration_s.max():.0f}s"
    assert vsc.duration_s.median() < sc.duration_s.median(), "VSC should be shorter than SC"


def test_stream_agrees_with_the_lap_level_flags(stream, events):
    """Cross-source check: the sub-second stream and the per-lap track_status
    string are independent normalisations of the same feed and must agree on
    which races saw a safety car."""
    laps = pd.read_parquet(SILVER_DIR / "laps.parquet",
                           columns=["year", "round", "session_id", "track_status"])
    laps = laps[laps.session_id == "R"]
    by_lap = {k for k, g in laps.groupby(["year", "round"])
              if g.track_status.fillna("").astype(str).str.contains("4").any()}
    by_stream = {(y, r) for (y, r, s), g in events.groupby(["year", "round", "session_id"])
                 if s == "R" and (g.kind == "SC").any()}
    # the stream is the finer instrument, so it may see short events the lap
    # aggregate misses; it must not miss one the lap aggregate saw
    assert not by_lap - by_stream, f"lap flags show a safety car the stream missed: {sorted(by_lap - by_stream)}"


def test_status_at_never_reads_the_future(stream):
    """The leak rule in its most basic form (v2 plan §2.2)."""
    from pace_f1.data.streams import status_at

    g = stream[(stream.session_id == "R")].groupby(["year", "round"]).get_group(
        next(iter(stream[stream.session_id == "R"].groupby(["year", "round"]).groups)))
    g = g.sort_values("t_s").reset_index(drop=True)
    for i in range(1, len(g)):
        t = float(g.t_s.iloc[i]) - 1e-6          # an instant before a transition
        got = status_at(g, t)
        assert got is not None
        assert got.t_s <= t, "status_at used a transition that had not happened yet"
        assert got.status == g.status.iloc[i - 1]
