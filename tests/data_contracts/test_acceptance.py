"""Gate A data acceptance tests (README §8).

Run against the built silver/gold tables; skipped if the tables are absent.
"""

import json

import pandas as pd
import pytest

from pace_f1.settings import GOLD_DIR, SILVER_DIR


def _load(path):
    if not path.exists():
        pytest.skip(f"{path} not built")
    return pd.read_parquet(path)


@pytest.fixture(scope="module")
def laps():
    return _load(SILVER_DIR / "laps_clean.parquet")


@pytest.fixture(scope="module")
def results():
    return _load(SILVER_DIR / "results.parquet")


@pytest.fixture(scope="module")
def snapshots():
    return _load(GOLD_DIR / "decision_snapshots.parquet")


def test_session_ids_unique(laps):
    sessions = laps[["year", "round", "session_id"]].drop_duplicates()
    assert not sessions.duplicated().any()


def test_lap_numbers_monotonic_within_driver_session(laps):
    grp = laps.groupby(["year", "round", "session_id", "driver_id"])["lap_number"]
    assert grp.apply(lambda s: s.is_monotonic_increasing).all()


def test_no_impossible_compounds(laps):
    allowed = {"SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET", "UNKNOWN", "TEST_UNKNOWN"}
    seen = set(laps["compound"].dropna().unique())
    assert seen <= allowed, f"unexpected compounds: {seen - allowed}"


def test_pit_in_out_consistency(laps):
    """Per race and driver, pit-out count is within 1 of pit-in count
    (start-from-pit and race-end pit entries create legitimate off-by-ones)."""
    races = laps[laps["session_id"] == "R"]
    counts = races.groupby(["year", "round", "driver_id"])[["pit_in", "pit_out"]].sum()
    assert (counts["pit_in"] - counts["pit_out"]).abs().le(1).all()


def test_results_cover_classified_drivers(results, laps):
    """Every driver with race laps has a result row."""
    race_drivers = laps[laps["session_id"] == "R"].groupby(["year", "round"])[
        "driver_id"
    ].unique()
    res = results[results["session_id"] == "R"].groupby(["year", "round"])[
        "driver_id"
    ].unique()
    for key, drivers in race_drivers.items():
        assert key in res.index
        assert set(drivers) <= set(res.loc[key]), f"missing result rows for {key}"


def test_lower_finish_position_is_better(results):
    """Sign convention: the race winner scores at least as many points as
    anyone else in the same race."""
    races = results[
        (results["session_id"] == "R") & results["finish_position"].notna()
    ]
    for (_, _), g in races.groupby(["year", "round"]):
        winner_points = g.loc[g["finish_position"].idxmin(), "points"]
        assert winner_points >= g["points"].max() - 1e-9


# --- decision snapshots -----------------------------------------------------


def test_snapshot_no_leakage(snapshots):
    """The central invariant: no in-race feature newer than the cutoff."""
    assert (
        snapshots["max_feature_time_session_s"]
        <= snapshots["decision_time_session_s"]
    ).all()


def test_snapshot_decisions_start_after_lap1(snapshots):
    assert (snapshots["decision_lap"] >= 2).all()


def test_snapshot_pace_uses_only_past_laps(snapshots):
    assert (
        snapshots["race_valid_laps_so_far"] < snapshots["decision_lap"]
    ).all()


def test_snapshot_actions_legal_and_actual_recorded(snapshots):
    sample = snapshots.sample(min(5000, len(snapshots)), random_state=0)
    for _, row in sample.iterrows():
        legal = json.loads(row["legal_actions_json"])
        assert "STAY_OUT" in legal
        assert row["actual_action"] == "STAY_OUT" or row["actual_action"].startswith(
            "PIT_"
        )


def test_snapshot_rivals_observed_before_cutoff(snapshots):
    sample = snapshots.sample(min(2000, len(snapshots)), random_state=1)
    for _, row in sample.iterrows():
        rivals = json.loads(row["rival_states_json"])
        for state in rivals.values():
            assert state["laps_done"] >= 1


def test_snapshot_no_future_outcome_columns(snapshots):
    forbidden = {"finish_position", "points", "classified_position", "status"}
    assert not (forbidden & set(snapshots.columns))
