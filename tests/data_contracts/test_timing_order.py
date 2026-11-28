"""Instantaneous race order from the live timing stream (v2 Aim A1).

The event table first took position from the last completed lap, which is a
lap-end quantity used as an instantaneous one; `gap_ahead`, `gap_behind` and
`time_to_commit` share the defect. These tests pin the replacement.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pace_f1.settings import SILVER_DIR


@pytest.fixture(scope="module")
def stream():
    p = SILVER_DIR / "timing_position_stream.parquet"
    if not p.exists():
        pytest.skip("timing stream not built")
    return pd.read_parquet(p)


@pytest.fixture(scope="module")
def one_race(stream):
    key = (2024, 2)
    g = stream[(stream.year == key[0]) & (stream["round"] == key[1])]
    if g.empty:
        pytest.skip("reference race absent")
    return g


def test_position_is_unique_per_car_per_instant(stream):
    d = stream.groupby(["year", "round", "driver_number", "t_s"]).position.nunique()
    assert (d == 1).all(), f"{(d > 1).sum()} (car, instant) pairs carry two positions"


def test_order_is_a_permutation_at_sampled_instants(one_race):
    """Forward-filled from past updates only, the field must be a valid order."""
    from pace_f1.data.timing import order_at

    lo, hi = one_race.t_s.quantile([0.2, 0.9])
    bad = 0
    for t in np.linspace(lo, hi, 25):
        o = order_at(one_race, float(t))
        pos = o.position.dropna().to_numpy()
        if len(pos) != len(set(pos.tolist())):
            bad += 1
    assert bad <= 3, f"{bad} of 25 sampled instants had duplicate positions in the order"


def test_order_never_reads_the_future(one_race):
    from pace_f1.data.timing import order_at

    t = float(one_race.t_s.quantile(0.5))
    o = order_at(one_race, t)
    assert (o.t_s <= t + 1e-9).all(), "order_at used an update published after the query time"


def test_order_agrees_with_lap_end_position_at_lap_boundaries(one_race):
    """Cross-source check against the independent lap table."""
    from pace_f1.data.timing import order_at

    laps = pd.read_parquet(SILVER_DIR / "laps.parquet",
                           columns=["year", "round", "session_id", "driver_id", "lap_number",
                                    "position", "lap_end_session_s"])
    laps = laps[(laps.year == 2024) & (laps["round"] == 2) & (laps.session_id == "R")]
    laps = laps[laps.position.notna() & laps.lap_end_session_s.notna()]
    agree, total = 0, 0
    for lap_no in (10, 20, 30, 40):
        sub = laps[laps.lap_number == lap_no]
        if sub.empty:
            continue
        t = float(sub.lap_end_session_s.max()) + 1.0    # just after the whole field crossed
        o = order_at(one_race, t).dropna(subset=["driver_id"])
        merged = sub.merge(o[["driver_id", "position"]], on="driver_id", suffixes=("_lap", "_stream"))
        agree += int((merged.position_lap == merged.position_stream).sum())
        total += len(merged)
    assert total > 20, "too few comparable cars"
    assert agree / total > 0.80, f"stream and lap-end order agree on only {agree}/{total}"


def test_order_is_consistent_with_gap_to_leader(one_race):
    """Position and gap come from the same feed and must not contradict."""
    from pace_f1.data.timing import order_at

    ok, checked = 0, 0
    for t in np.linspace(*one_race.t_s.quantile([0.3, 0.8]), 20):
        o = order_at(one_race, float(t))
        o = o[(o.laps_down == 0) & o.gap_to_leader_s.notna()].sort_values("position")
        if len(o) < 5:
            continue
        checked += 1
        ok += int(o.gap_to_leader_s.is_monotonic_increasing)
    assert checked >= 5
    assert ok / checked > 0.7, f"gap-to-leader rises with position at only {ok}/{checked} instants"


def test_cars_in_the_pit_lane_stay_in_the_order(one_race):
    """A car that has just pitted must not vanish from the field."""
    from pace_f1.data.timing import order_at

    laps = pd.read_parquet(SILVER_DIR / "laps.parquet",
                           columns=["year", "round", "session_id", "driver_number", "pit_in_session_s"])
    laps = laps[(laps.year == 2024) & (laps["round"] == 2) & (laps.session_id == "R")]
    pits = laps.pit_in_session_s.dropna()
    assert len(pits), "no pit entries in the reference race"
    checked = 0
    for t0 in pits.head(10):
        drv = laps[laps.pit_in_session_s == t0].driver_number.iloc[0]
        o = order_at(one_race, float(t0) + 15.0)
        assert drv in set(o.driver_number), f"car {drv} left the order 15 s after entering the pit lane"
        checked += 1
    assert checked >= 5
