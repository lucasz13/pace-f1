"""Invariants for the event-level neutralisation dataset (v2 Aim A1 §2.5).

The leak rule and the outcome freeze are both enforced here, because this table
is what A3 will consume and neither can be checked once it has been joined to
outcomes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pace_f1.settings import SILVER_DIR

FROZEN = {"finish_position", "position_at_flag", "position_at_restart5",
          "points", "delta_vs_matched", "outcome"}


@pytest.fixture(scope="module")
def ev():
    p = SILVER_DIR / "neutralisation_events.parquet"
    if not p.exists():
        pytest.skip("event table not built")
    return pd.read_parquet(p)


def test_no_outcome_column_is_present(ev):
    """D-28 item F: outcomes stay sealed until the G1 addendum is logged."""
    leaked = FROZEN & set(ev.columns)
    assert not leaked, f"outcome columns present before the freeze lifted: {sorted(leaked)}"


def test_car_state_precedes_the_flag(ev):
    """Every timing feature must be knowable at the moment the flag flew."""
    fired = ev[ev.pit_in_s.notna()]
    assert (fired.pit_in_s >= fired.event_start_s - 1e-6).all(), \
        "a pit entry recorded as the response predates the flag"
    yel = ev[ev.first_yellow_s.notna()]
    assert (yel.first_yellow_s <= yel.event_start_s + 1e-6).all(), \
        "the precursor yellow is not before the declaration"


def test_lap_frac_is_a_fraction(ev):
    v = ev.lap_frac.dropna()
    assert ((v >= 0) & (v <= 1)).all(), "lap_frac outside [0, 1]"


def test_reaction_latency_is_consistent_with_its_parts(ev):
    r = ev[ev.reaction_latency_s.notna()]
    lhs = r.reaction_latency_s.to_numpy()
    rhs = (r.pit_in_s - r.first_yellow_s).to_numpy()
    assert np.allclose(lhs, rhs, atol=1e-6), "reaction latency does not equal pit entry minus first yellow"
    assert (r.pitted_during_event).all(), "latency recorded for a car that did not pit in the event"


def test_wet_and_dry_coverage_is_reported_separately(ev):
    """D-33: G1 must be able to state wet and dry coverage apart."""
    assert "is_wet_race" in ev.columns
    for kind in ("SC", "VSC"):
        g = ev[ev.kind == kind]
        assert g.is_wet_race.nunique() == 2, f"{kind} has no wet/dry contrast to report"


def test_weather_stops_are_tagged_not_dropped(ev):
    """D-33 keeps weather stops in the dataset and excludes them from A3's primary
    estimate; they must therefore be identifiable rather than silently removed."""
    pit = ev[ev.pitted_during_event]
    assert "stop_kind" in ev.columns
    assert (pit.stop_kind == "weather").any(), "no weather stop tagged anywhere in nine seasons"
    assert (pit.stop_kind == "strategic").any()


def test_every_event_has_at_least_one_car(ev):
    n = ev.groupby(["year", "round", "event_idx"]).size()
    assert (n > 0).all() and n.median() > 10, "events with implausibly few cars"
