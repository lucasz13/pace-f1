"""Locked verdicts and decision episodes (D-96)."""

import json

import pandas as pd
import pytest

from pace_f1.agent import verdict
from pace_f1.review.race import REVIEW_VERSION

YEAR = 2099                      # no real stops: every point is in stint 1


def _arm(lap, stage, model, selected, loss, actual="STAY", d=(0.5, 0.5)):
    return {"review_version": REVIEW_VERSION, "year": YEAR, "round": 3, "driver_id": "AAA", "lap": lap,
            "reasons": "neutral", "flag": None, "stage": stage, "model": model, "continuation": "own",
            "actual": actual, "selected": selected, "selected_note": "abstained: no sheet" if model == "abstain" else "x",
            "loss_points": loss, "loss_positions": loss / 2, "d_points": json.dumps(list(d)),
            "d_positions": json.dumps(list(d)), "bound_points": 25.0, "bound_positions": 20.0}


@pytest.fixture
def season(tmp_path, monkeypatch):
    monkeypatch.setattr(verdict, "review_dir", lambda year: tmp_path)
    monkeypatch.setattr(verdict, "_stints", lambda year: {})
    arms = pd.DataFrame([
        _arm(10, "screen", "snapshot", "PIT_HARD", 2.6), _arm(10, "full", "snapshot", "PIT_HARD", 2.5),
        _arm(10, "full", "wear-25", "PIT_HARD", 2.4),
        _arm(11, "screen", "snapshot", "PIT_HARD", 1.2),
        _arm(12, "screen", "abstain", "STAY", 0.0),
    ])
    arms.to_parquet(tmp_path / "arms_R03.parquet", index=False)
    (tmp_path / "summary_dev.json").write_text(json.dumps({
        "review_version": REVIEW_VERSION,
        "by_delta": {},           # masked development flags: the verdicts never read them
        "final": {"1.0": {"flagged_q0.1": [[3, "AAA", 10], [3, "AAA", 11]], "withheld_q0.1": []},
                  "2.0": {"flagged_q0.1": [[3, "AAA", 10]], "withheld_q0.1": []}}}))
    return tmp_path


def test_grades_come_from_the_evidence(season):
    v = verdict.build_verdicts(YEAR).set_index("lap")
    assert v.loc[10, "grade"] == "blunder" and v.loc[10, "flagged"] and v.loc[10, "stage"] == "full"
    assert v.loc[10, "robust_loss_points"] == 2.4                      # the least damning model variant
    assert v.loc[10, "flag_level"] == 2
    assert v.loc[11, "grade"] == "mistake" and v.loc[11, "flag_level"] == 1   # flagged at δ = 1 only
    assert v.loc[12, "grade"] == "abstained" and v.loc[12, "abstain_reason"] == "no sheet"


def test_a_locked_verdict_cannot_change_unnoticed(season):
    path = verdict.lock(YEAR)
    assert len(verdict.load(YEAR)) == 3
    with pytest.raises(RuntimeError, match="already locked"):
        verdict.lock(YEAR)
    lines = path.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[1]); rec["grade"] = "best"
    path.write_text("\n".join([lines[0], json.dumps(rec), lines[2]]) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed after locking"):
        verdict.load(YEAR)


def test_the_author_override_keeps_the_original(season):
    verdict.lock(YEAR)
    verdict.override(YEAR, (3, "AAA", 11), "best", by="author", reason="tyre offset at a hard track")
    v = verdict.with_overrides(YEAR).set_index("lap")
    assert v.loc[11, "grade"] == "mistake" and v.loc[11, "grade_final"] == "best"
    assert verdict.load(YEAR).set_index("lap").loc[11, "grade"] == "mistake"


def test_laps_of_one_stint_are_one_episode(season):
    verdict.lock(YEAR)
    ep = verdict.episodes(verdict.load(YEAR))
    assert len(ep) == 1
    row = ep.iloc[0]
    assert (row.grade, row.flagged, row.worst_lap, row.n_points, row.n_abstained) == ("blunder", True, 10, 3, 1)


def test_the_stint_follows_the_real_stops():
    stops = {(5, "BBB"): [17, 40]}
    assert verdict.episode_id(2024, 5, "BBB", 17, False, stops) == "2024-R05-BBB-S1"
    assert verdict.episode_id(2024, 5, "BBB", 18, False, stops) == "2024-R05-BBB-S2"
    assert verdict.episode_id(2024, 5, "BBB", 41, True, stops) == "2024-R05-BBB-S3-flag"
