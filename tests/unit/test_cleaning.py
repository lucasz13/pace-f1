"""Unit tests for cleaning logic on synthetic laps."""

import pandas as pd

from pace_f1.data.cleaning import add_quality_flags, normalize_compounds


def _mk_laps(**overrides):
    base = {
        "year": 2024,
        "round": 1,
        "session_id": "R",
        "driver_id": "VER",
        "lap_number": [1, 2, 3, 4],
        "stint_id": 1,
        "compound": "SOFT",
        "tyre_life": [1.0, 2.0, 3.0, 4.0],
        "position": 1,
        "track_status": "1",
        "deleted": False,
        "is_accurate": True,
        "pit_in": False,
        "pit_out": False,
        "lap_time_s": [95.0, 90.0, 90.5, 91.0],
        "lap_start_session_s": [0.0, 95.0, 185.0, 275.5],
        "lap_end_session_s": [95.0, 185.0, 275.5, 366.5],
    }
    base.update(overrides)
    return pd.DataFrame(base)


def _mk_weather():
    return pd.DataFrame(
        {
            "year": [2024],
            "round": [1],
            "session_id": ["R"],
            "time_session_s": [0.0],
            "rainfall": [False],
        }
    )


def test_first_lap_flagged():
    flagged = add_quality_flags(_mk_laps(), _mk_weather())
    assert flagged.loc[flagged["lap_number"] == 1, "flag_first_lap"].all()
    assert not flagged.loc[flagged["lap_number"] > 1, "flag_first_lap"].any()


def test_non_green_lap_not_valid_for_pace():
    laps = _mk_laps(track_status=["1", "1", "4", "1"])
    flagged = add_quality_flags(laps, _mk_weather())
    assert not flagged.loc[flagged["lap_number"] == 3, "is_valid_for_pace"].iat[0]
    assert flagged.loc[flagged["lap_number"] == 4, "is_valid_for_pace"].iat[0]


def test_time_anomaly_detected():
    laps = _mk_laps(lap_start_session_s=[0.0, 95.0, 150.0, 275.5])
    flagged = add_quality_flags(laps, _mk_weather())
    assert flagged.loc[flagged["lap_number"] == 3, "flag_time_anomaly"].iat[0]


def test_wet_session_from_wet_compounds():
    """Intermediates fitted on most laps is the primary wet signal."""
    laps = _mk_laps(compound=["INTERMEDIATE", "INTERMEDIATE", "INTERMEDIATE", "SOFT"])
    flagged = add_quality_flags(laps, _mk_weather())
    assert flagged["is_wet_session"].all()


def test_rain_channel_alone_does_not_mark_a_slick_race_wet():
    """A race run start-to-finish on slicks is dry however much rain is reported.

    The FastF1 rainfall channel is per-sample and unreliable (2018 Spain reads
    rain in 79% of samples at a 32 C track temperature); before this rule, a
    single spurious sample mis-flagged 26 of 183 races as wet.
    """
    weather = _mk_weather().assign(rainfall=True)
    flagged = add_quality_flags(_mk_laps(), weather)
    assert not flagged["is_wet_session"].any()


def test_sustained_rain_plus_any_wet_tyre_is_wet():
    """Sustained rain corroborated by even one wet-tyre lap counts as wet."""
    laps = _mk_laps(compound=["SOFT", "SOFT", "SOFT", "INTERMEDIATE"])
    weather = _mk_weather().assign(rainfall=True)
    flagged = add_quality_flags(laps, weather)
    assert flagged["is_wet_session"].all()


def test_sustained_rain_with_missing_compounds_is_wet():
    """No tyre evidence (2021 Spa: 3 laps, all UNKNOWN) falls back to rain."""
    laps = _mk_laps(compound="UNKNOWN")
    weather = _mk_weather().assign(rainfall=True)
    flagged = add_quality_flags(laps, weather)
    assert flagged["is_wet_session"].all()


def test_wet_flag_components_are_retained_for_audit():
    flagged = add_quality_flags(_mk_laps(), _mk_weather())
    for col in (
        "session_rain_frac",
        "session_wet_share",
        "session_unknown_compound_share",
    ):
        assert col in flagged.columns


def test_2018_compounds_normalized_relative():
    laps = _mk_laps(
        year=2018,
        compound=["HYPERSOFT", "ULTRASOFT", "SUPERSOFT", "SUPERSOFT"],
    )
    out = normalize_compounds(laps)
    assert list(out["compound"]) == ["SOFT", "MEDIUM", "HARD", "HARD"]
    assert list(out["compound_source"])[:2] == ["HYPERSOFT", "ULTRASOFT"]


def test_retirement_pit_entry_excluded_from_pit_events():
    from pace_f1.data.cleaning import build_pit_events

    laps = _mk_laps(
        pit_in=[False, True, False, True],  # lap 2: real stop; lap 4: retirement
        pit_out=[False, False, True, False],
        pit_in_session_s=[None, 180.0, None, 360.0],
        pit_out_session_s=[None, None, 210.0, None],
    )
    events = build_pit_events(laps)
    assert len(events) == 1
    assert events.iloc[0]["lap_number"] == 2
    assert events.iloc[0]["pit_lane_time_s"] == 30.0


def test_missing_compound_variants_normalized():
    laps = _mk_laps(compound=["SOFT", "nan", "None", ""])
    out = normalize_compounds(laps)
    assert out["compound"].isna().sum() == 3
