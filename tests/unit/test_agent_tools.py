"""The agent's tools never show what comes after the moment being judged (D-96)."""

import pytest

from pace_f1.agent import tools
from pace_f1.agent.tools import FutureAccess, Session


def test_live_mode_refuses_later_laps():
    s = Session(2024, 18, "live", max_lap=30)
    s.check_lap(30)
    with pytest.raises(FutureAccess):
        tools.race_timeline(s, 31)
    with pytest.raises(FutureAccess):
        tools.outcome(s, "LEC")


def test_the_result_waits_for_locked_verdicts(monkeypatch):
    def missing(year):
        raise FileNotFoundError
    monkeypatch.setattr(tools, "_verdicts", missing)
    with pytest.raises(FutureAccess, match="not locked"):
        tools.outcome(Session(2024, 18), "LEC")


def test_an_expert_note_needs_a_reason():
    with pytest.raises(ValueError):
        tools.expert_note(Session(2024, 18), "LEC", 30, "bad")


def test_sessions_validate_their_mode():
    with pytest.raises(ValueError):
        Session(2024, 18, "hindsight")
    with pytest.raises(ValueError):
        Session(2024, 18, "live")


def test_method_notes_follow_the_model_versions():
    from pace_f1.review.oracle import REVIEW_SC_DISCOUNT

    m = tools.method({"snapshot", "rivals-react-x3"})
    assert m["stop_cost_under_sc_share_of_green"] == REVIEW_SC_DISCOUNT
    assert "cover hard" in m["rivals"]
    assert "only partly weighed" in tools.method({"snapshot"})["rivals"]
    assert "prior-wear" in tools.method({"snapshot", "prior-wear"})["wear"]
    assert "never used" in tools.method({"snapshot"})["neutralisation_duration"]


def test_skills_do_not_carry_eval_cases():
    import json

    from pace_f1.settings import PROJECT_ROOT

    text = "\n".join(p.read_text(encoding="utf-8").lower()
                     for d in ("plugin", "packs") for p in (PROJECT_ROOT / d).rglob("*.md"))
    text += (PROJECT_ROOT / "src" / "pace_f1" / "agent" / "prompts" / "master.md").read_text(encoding="utf-8").lower()
    lines = (PROJECT_ROOT / "data" / "eval" / "pace_eval_2024_dev.jsonl").read_text(encoding="utf-8").splitlines()
    cases = [json.loads(x) for x in lines if x.strip()]
    for c in cases:
        place = c["event"].lower().replace(" grand prix", "")
        assert not (place in text and f"lap {c['lap']}" in text), c["case_id"]
    assert "author's review" not in text
