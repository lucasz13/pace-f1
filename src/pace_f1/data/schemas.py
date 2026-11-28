"""Canonical data contracts (README §7), enforced with Pandera.

Validation is a hard gate: silver tables must pass before cleaning, and clean
tables before snapshot generation. Schemas check types, ranges, and enums;
cross-row invariants (monotonic laps, pit consistency) live in the test suite.
"""

from __future__ import annotations

import pandera.pandas as pa
from pandera.pandas import Check, Column

COMPOUNDS = ["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET", "UNKNOWN", "TEST_UNKNOWN"]
SESSION_IDS = ["FP1", "FP2", "FP3", "Q", "SQ", "SS", "S", "R"]

_META = {
    "year": Column(int, Check.in_range(2018, 2030)),
    "round": Column(int, Check.in_range(1, 30)),
    "session_id": Column(str, Check.isin(SESSION_IDS)),
}

lap_schema = pa.DataFrameSchema(
    {
        **_META,
        "driver_id": Column(str, Check.str_length(2, 3)),
        "driver_number": Column(str),
        "team_id": Column(str, nullable=True),
        "lap_number": Column("Int64", Check.in_range(1, 200)),
        "stint_id": Column("Int64", Check.in_range(1, 40), nullable=True),
        "compound": Column(str, Check.isin(COMPOUNDS), nullable=True),
        "tyre_life": Column(float, Check.in_range(0, 100), nullable=True),
        "fresh_tyre": Column(object, nullable=True),
        "position": Column("Int64", Check.in_range(1, 24), nullable=True),
        "track_status": Column(str, nullable=True),
        "deleted": Column(bool),
        "is_accurate": Column(bool),
        "pit_in": Column(bool),
        "pit_out": Column(bool),
        "lap_time_s": Column(float, Check.in_range(25, 3600), nullable=True),
        "sector_1_s": Column(float, Check.ge(0), nullable=True),
        "sector_2_s": Column(float, Check.ge(0), nullable=True),
        "sector_3_s": Column(float, Check.ge(0), nullable=True),
        # small negatives occur when a lap starts just before the session clock zero
        "lap_start_session_s": Column(float, Check.in_range(-7200, 50000), nullable=True),
        "lap_end_session_s": Column(float, Check.in_range(-7200, 50000), nullable=True),
        "pit_in_session_s": Column(float, nullable=True),
        "pit_out_session_s": Column(float, nullable=True),
        "event_name": Column(str),
        "event_format": Column(str),
    },
    strict=False,
    coerce=True,
)

result_schema = pa.DataFrameSchema(
    {
        **_META,
        "driver_id": Column(str),
        "driver_number": Column(str),
        "team_id": Column(str, nullable=True),
        "grid_position": Column(float, Check.in_range(0, 24), nullable=True),
        "finish_position": Column(float, Check.in_range(1, 24), nullable=True),
        "classified_position": Column(str),
        "status": Column(str, nullable=True),
        "points": Column(float, Check.in_range(0, 34), nullable=True),
    },
    strict=False,
    coerce=True,
)

session_schema = pa.DataFrameSchema(
    {
        **_META,
        "event_name": Column(str),
        "event_format": Column(str),
        "date_utc": Column(str),
        "total_laps": Column(float, Check.in_range(1, 200), nullable=True),
        "n_laps": Column(int, Check.ge(0)),
        "n_drivers": Column(int, Check.in_range(0, 30)),
    },
    strict=False,
    coerce=True,
)

weather_schema = pa.DataFrameSchema(
    {
        **_META,
        "time_session_s": Column(float, Check.ge(0)),
        "air_temp_c": Column(float, Check.in_range(-10, 60), nullable=True),
        "track_temp_c": Column(float, Check.in_range(-10, 80), nullable=True),
        "humidity_pct": Column(float, Check.in_range(0, 100), nullable=True),
        "rainfall": Column(object, nullable=True),
    },
    strict=False,
    coerce=True,
)

stint_schema = pa.DataFrameSchema(
    {
        **_META,
        "driver_id": Column(str),
        "stint_id": Column("Int64", Check.ge(1)),
        "compound": Column(str, Check.isin(COMPOUNDS), nullable=True),
        "start_lap": Column("Int64", Check.ge(1)),
        "end_lap": Column("Int64", Check.ge(1)),
        "n_laps": Column(int, Check.ge(1)),
        "n_valid_laps": Column(int, Check.ge(0)),
        "tyre_life_start": Column(float, nullable=True),
        "median_valid_pace_s": Column(float, nullable=True),
    },
    strict=False,
    coerce=True,
)

pit_event_schema = pa.DataFrameSchema(
    {
        **_META,
        "driver_id": Column(str),
        "stop_index": Column(int, Check.ge(1)),
        "lap_number": Column("Int64", Check.ge(1)),
        "pit_in_session_s": Column(float, nullable=True),
        "pit_out_session_s": Column(float, nullable=True),
        # upper bound covers red-flag stoppages spent in the pit lane
        "pit_lane_time_s": Column(float, Check.in_range(0, 14400), nullable=True),
        "compound_before": Column(str, nullable=True),
        "compound_after": Column(str, nullable=True),
    },
    strict=False,
    coerce=True,
)
