"""Fact-sheet anonymisation and the panel's citation/number checks (agents, D-78/D-79)."""

from pace_f1.agents.factsheet import FactSheet, _anon
from pace_f1.agents.panel import _check

NAMES = {"PIA": "OUR CAR", "RUS": "CAR P5", "GAS": "CAR P9"}


def test_race_control_text_is_anonymised():
    assert _anon("TURN 17 INCIDENT INVOLVING CARS 81 (PIA) AND 63 (RUS) NOTED", NAMES) == \
        "TURN 17 INCIDENT INVOLVING OUR CAR AND CAR P5 NOTED"
    out = _anon("CAR 10 (GAS) TIME 1:16.516 DELETED - TRACK LIMITS AT TURN 3 LAP 36 15:48:58", NAMES)
    assert "GAS" not in out and "10" not in out.split("TIME")[0] and "15:48" not in out and "LAP 36" not in out
    assert _anon("CAR 81 STOPPED AT TURN 4", NAMES) == "A CAR STOPPED AT TURN 4"
    assert _anon("PIA SPUN", NAMES) == "OUR CAR SPUN"


def test_check_separates_derived_and_invented_numbers():
    fs = FactSheet("k", "[S1] gap 2.7 s; 16.10 vs 18.22", {"S1": "x"})
    c = _check({"rationale": "gap 2.7 [S1] [Q9], loss 2.12, invented 7.5", "cited": ["S1"],
                "expected_loss_points": 1.0}, fs)
    assert c["bad_citations"] == ["Q9"]
    assert c["derived_numbers"] == ["2.12"] and c["unverifiable_numbers"] == ["7.5"]
