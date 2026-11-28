"""Score an exported blind-review batch against the reviewer (plan §3 V2, D-71/D-73).

    python scripts/score_blind_batch.py --year 2024 --batch 1 --export docs/annotation/<file>.json

Joins the author's answers with the batch key (artifacts/review/<year>/blind/)
and the model view, and reports:
* V2 on the flags: the share of flagged items rated questionable or clear error
  (D-73 gate on 2025–26: ≥ 60%; 2024 is dev, reported only);
* the random audit slice: the share rated clear error, and the implied rate
  over all decision points (each audit item stands for 1/p_audit points), with a
  Wilson interval; D-73's control bound is ≤ 15% clear error among unflagged controls;
* agreement between the author and the simulator call, and author verdict vs the
  model's grade, on all genuine items;
* annotator checks: the planted blunder caught or not; repeats answered the same
  or not; verdicts changed after the model view was shown.
Writes artifacts/review/<year>/blind/batch<k>_scores.json.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import sys
from math import sqrt
from pathlib import Path

from pace_f1.settings import ARTIFACT_DIR, PROJECT_ROOT

BAD = {"questionable", "error"}


def wilson(k: int, n: int, z: float = 1.96) -> list[float] | None:
    if n == 0:
        return None
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(c - h, 3), round(c + h, 3)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--batch", default="1")
    ap.add_argument("--export", required=True)
    a = ap.parse_args()
    key = json.loads((ARTIFACT_DIR / "review" / str(a.year) / "blind" / f"batch{a.batch}_key.json").read_text())
    path = Path(a.export) if Path(a.export).is_absolute() else PROJECT_ROOT / a.export
    exp = json.loads(path.read_text(encoding="utf-8"))
    html = (PROJECT_ROOT / "docs" / "annotation" / f"blind_{a.year}_batch{a.batch}.html").read_text(encoding="utf-8")
    items = json.loads(re.search(r"const ITEMS = (\[.*?\]);\n", html, re.S).group(1).replace("<\\/", "</"))
    reveal = {it["id"]: json.loads(base64.b64decode(it["reveal"])) for it in items}
    ans = exp["answers"]
    rows = []
    for k in key["items"]:
        a_ = ans.get(k["id"])
        if not a_ or not a_.get("verdict"):
            continue
        rv = reveal[k["id"]]
        first = a_.get("first_verdict") or a_["verdict"]          # the verdict before the model view
        first_call = a_.get("first_call") or a_.get("call")
        rows.append({**k, "verdict": first, "call": first_call, "remember": a_.get("remember"),
                     "changed": bool(a_.get("changed_after_reveal")), **{f"m_{x}": y for x, y in rv.items()}})
    genuine = [r for r in rows if r["kind"] in ("informative", "audit")]
    flags = [r for r in genuine if r.get("m_flagged")]
    audit = [r for r in rows if r["kind"] == "audit"]
    out = {"answered": len(rows), "of": len(key["items"]),
           "v2_flags": {"n": len(flags), "rated_questionable_or_error": sum(r["verdict"] in BAD for r in flags)},
           "audit": {"n": len(audit), "clear_error": sum(r["verdict"] == "error" for r in audit),
                     "questionable_or_error": sum(r["verdict"] in BAD for r in audit),
                     "insufficient": sum(r["verdict"] == "insufficient" for r in audit),
                     "p_audit": key["p_audit"], "pool": key["audit_pool"]}}
    au = out["audit"]
    au["clear_error_rate"] = round(au["clear_error"] / au["n"], 3) if au["n"] else None
    au["clear_error_ci95"] = wilson(au["clear_error"], au["n"])
    au["implied_clear_errors_in_pool"] = round(au["clear_error"] / key["p_audit"]) if au["n"] else None
    calls = [r for r in genuine if r["call"] not in (None, "unsure")]
    out["author_vs_simulator_call"] = {"n": len(calls), "same": sum(r["call"] == r["m_simulator_call"] for r in calls),
                                       "author_same_as_team": sum(r["call"] == r["m_team_call"] for r in calls)}
    grade_bad = {"mistake", "blunder"}
    out["verdict_vs_model_grade"] = {
        f"{v}": {g: sum(1 for r in genuine if r["verdict"] == v and r["m_grade"] == g)
                 for g in ("best", "fine", "inaccuracy", "alternative", "mistake", "blunder")}
        for v in ("defensible", "questionable", "error", "insufficient")}
    out["model_bad_author_bad"] = sum(1 for r in genuine if r["m_grade"] in grade_bad and r["verdict"] in BAD)
    out["model_bad"] = sum(1 for r in genuine if r["m_grade"] in grade_bad)
    pl = [r for r in rows if r["kind"] == "planted"]
    out["planted"] = {"n": len(pl), "caught": sum(r["verdict"] in BAD for r in pl)}
    by_id = {(r["round"], r["driver_id"], r["lap"], r["kind"]): r for r in rows}
    reps = []
    for r in rows:
        if r["kind"] == "repeat":
            o = by_id.get((r["round"], r["driver_id"], r["lap"], "informative"))
            if o:
                reps.append({"id": r["id"], "of": o["id"], "same_verdict": o["verdict"] == r["verdict"],
                             "same_call": o["call"] == r["call"]})
    out["repeats"] = reps
    out["changed_after_reveal"] = [r["id"] for r in rows if r["changed"]]
    out["remembered_race"] = sum(r["remember"] == "yes" for r in rows)
    f = ARTIFACT_DIR / "review" / str(a.year) / "blind" / f"batch{a.batch}_scores.json"
    f.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
