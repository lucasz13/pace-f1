"""Team-only information (D-113): the config loads, applies on its laps only, and reads plainly."""

from pace_f1.review.team_info import _entries, must_stop, sentence, team_info_at


def test_every_entry_has_a_source_and_a_known_effect():
    for e in _entries():
        assert e["source"].strip() and e["effect"] in ("must_stop", "note")
        assert e.get("public_from_lap", e["known_from_lap"]) >= e["known_from_lap"]


def test_brazil_2025_verstappen_lap_7_is_a_forced_stop_on_that_lap_only():
    assert must_stop(team_info_at(2025, 21, "VER", 7))["kind"] == "puncture"
    assert team_info_at(2025, 21, "VER", 6) == [] and team_info_at(2025, 21, "VER", 8) == []
    assert team_info_at(2024, 21, "VER", 7) == [] and team_info_at(2025, 21, "PER", 7) == []


def test_the_sentence_says_it_was_not_public_and_that_stay_out_is_off():
    s = sentence(must_stop(team_info_at(2025, 21, "VER", 7)))
    assert s == "Suspected puncture (team information, public only from lap 8). Staying out is not an option."


def test_a_tyre_life_entry_holds_to_the_end_and_merges(monkeypatch):
    import pace_f1.review.team_info as ti
    fake = ({"id": "X", "year": 2025, "round": 7, "driver": "PIA", "known_from_lap": 1, "kind": "tyre_life",
             "effect": "tyre_life", "max_laps": {"HARD": 36, "MEDIUM": 26}, "source": "team long runs"},)
    monkeypatch.setattr(ti, "_entries", lambda: fake)
    info = ti.team_info_at(2025, 7, "PIA", 40)
    assert ti.tyre_life(info) == {"HARD": 36, "MEDIUM": 26} and ti.must_stop(info) is None
    assert ti.sentence(info[0]) == "Tyre life from the team: up to hard 36, medium 26 laps per set (team information)."
