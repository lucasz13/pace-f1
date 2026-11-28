"""FastF1 compounds checked against OpenF1 stint by stint (D-89)."""

import pandas as pd
import pytest

from pace_f1.data import compound_check as cc


def _laps(stints):
    rows = []
    for drv, num, stint, first, last, comp in stints:
        rows += [{"driver_id": drv, "driver_number": num, "stint_id": stint, "lap_number": lap,
                  "compound_fastf1": comp} for lap in range(first, last + 1)]
    return pd.DataFrame(rows)


def _of1(stints):
    return cc.openf1_lap_compounds([{"driver_number": n, "lap_start": a, "lap_end": b, "compound": c}
                                    for n, a, b, c in stints])


def _status(checks, drv, stint):
    return checks[(checks.driver_id == drv) & (checks.stint_id == stint)].iloc[0]


def test_whole_stint_disagreement_is_a_conflict_not_a_correction():
    laps = _laps([("ALO", 14, 1, 1, 13, "MEDIUM"), ("ALO", 14, 2, 14, 44, "MEDIUM")])
    c = cc.check_session(laps, _of1([(14, 1, 13, "MEDIUM"), (14, 14, 44, "HARD")]))
    assert _status(c, "ALO", 1).status == "agree"
    row = _status(c, "ALO", 2)
    assert (row.status, row.compound, row.openf1) == ("conflict", "MEDIUM", "HARD")


def test_a_wet_opening_stint_keeps_the_fastf1_tyre():
    laps = _laps([("BEA", 87, 1, 1, 3, "INTERMEDIATE"), ("BEA", 87, 2, 4, 39, "INTERMEDIATE")])
    c = cc.check_session(laps, _of1([(87, 1, 3, "INTERMEDIATE"), (87, 4, 39, "MEDIUM")]))
    row = _status(c, "BEA", 2)
    assert (row.status, row.compound) == ("wet_kept", "INTERMEDIATE")


def test_pit_lap_bookkeeping_is_not_a_conflict():
    # OpenF1 ends the first stint one lap later: only the stint's edge laps differ
    laps = _laps([("NOR", 4, 1, 1, 13, "MEDIUM"), ("NOR", 4, 2, 14, 30, "HARD"), ("NOR", 4, 3, 31, 32, "SOFT")])
    c = cc.check_session(laps, _of1([(4, 1, 14, "MEDIUM"), (4, 15, 31, "HARD"), (4, 32, 32, "SOFT")]))
    assert set(c.status) <= {"agree", "boundary"}
    assert _status(c, "NOR", 3).status == "boundary"


def test_missing_compound_is_filled_and_unseen_stints_unchecked():
    laps = _laps([("TSU", 22, 1, 1, 35, None), ("TSU", 22, 2, 36, 70, "nan"), ("BOT", 77, 1, 1, 9, "SOFT")])
    c = cc.check_session(laps, _of1([(22, 1, 35, "MEDIUM"), (22, 36, 70, "HARD")]))
    assert (_status(c, "TSU", 1).status, _status(c, "TSU", 1).compound) == ("filled", "MEDIUM")
    assert (_status(c, "TSU", 2).status, _status(c, "TSU", 2).compound) == ("filled", "HARD")
    assert _status(c, "BOT", 1).status == "unchecked"


def test_a_sourced_override_must_name_exactly_one_stint():
    checks = pd.DataFrame([{"year": 2024, "round": 14, "session_id": "R", "driver_id": "ALO", "stint_id": 2,
                            "first_lap": 14, "last_lap": 44, "status": "conflict", "compound": "MEDIUM",
                            "source": None}])
    o = {"year": 2024, "round": 14, "session_id": "R", "driver_id": "ALO", "laps": [14, 44],
         "compound": "HARD", "source": "team debrief"}
    out = cc.apply_overrides(checks, [o])
    assert out.iloc[0][["status", "compound", "source"]].tolist() == ["override", "HARD", "team debrief"]
    with pytest.raises(ValueError):
        cc.apply_overrides(checks, [o | {"laps": [13, 44]}])
