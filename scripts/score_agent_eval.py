"""Score the master agent's cards on the dev eval set (D-91, D-101).

    python scripts/score_agent_eval.py --year 2024 [--judge-model sonnet] [--no-judge]

Grades are locked before the agent runs (D-96), so grade agreement with the
locked verdict is a check, not a result. What the eval measures:

* the card keeps the locked grade (must be 100%);
* the checker approves it, first pass and after the revision round;
* escalation: the agent writes an expert note on the cases the author found
  questionable or wrong (recall) and not on the ones the author found
  defensible (false alarms);
* reasoning coverage: a judge on a model other than the master's reads the
  author's blind notes and the card, splits the notes into the author's
  distinct reasons and marks each covered, partly, missing or contradicted.
  Notes that only criticise the model, not the call, count as reasons too: they
  name what the card should weigh.

Every rate is given for all cases and without the cases whose blind field
showed a car on its in-lap (`field_inlap`, D-100) unless they were rechecked.
Reads artifacts/agents/master/<year>/<case>.json; writes per-case scores to
artifacts/agents/eval/<year>/scores.jsonl and a summary to summary.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from pace_f1.settings import ARTIFACT_DIR, PROJECT_ROOT

MASTER = ARTIFACT_DIR / "agents" / "master"
OUT = ARTIFACT_DIR / "agents" / "eval"
NOT_FINE = {"questionable", "wrong"}

JUDGE = ("You compare a review card about a Formula 1 pit call with the notes an expert wrote about the same "
         "call, blind, before seeing the card. Split the expert's notes into their distinct reasons (at most "
         "five; drop remarks with no content). For each reason say whether the card covers it: 'covered' "
         "(the card makes the same point), 'partly' (touches it without the substance), 'missing', or "
         "'contradicted' (the card says the opposite). Quote the card's words that cover it, or leave the "
         "quote empty. A remark aimed at the review model ('the model needs to consider X') is a reason "
         "about X. The verdict itself is not a reason; it is judged once, in 'overall'. Then say whether the card's overall judgement of the call agrees with the expert's "
         "verdict. Judge content, not wording; do not reward length.")

JUDGE_SCHEMA = {
    "type": "object", "required": ["reasons", "overall"],
    "properties": {
        "reasons": {"type": "array", "items": {
            "type": "object", "required": ["reason", "coverage", "quote"],
            "properties": {"reason": {"type": "string"},
                           "coverage": {"type": "string", "enum": ["covered", "partly", "missing", "contradicted"]},
                           "quote": {"type": "string"}}}},
        "overall": {"type": "string", "enum": ["agrees", "partly", "disagrees"]},
    },
}

CARD_TEXT = ("headline", "grade", "situation", "why", "alternatives", "context", "expert_note")


def judge(case: dict, card: dict, model: str) -> dict:
    from pace_f1.agents.llm import ClaudeCLI

    expert = {"verdict": case.get("author_verdict"), "own_call": case.get("author_call"),
              "confidence": case.get("confidence"), "notes": case["notes"]}
    prompt = (f"CALL: {case.get('event', 'round ' + str(case['round']))} {case['year']}, {case['driver']}, "
              f"lap {case['lap']}; the team's call: {case.get('team_call', 'see the card')}.\n\nEXPERT (blind)\n{json.dumps(expert, indent=1)}\n\n"
              f"CARD\n{json.dumps({k: card.get(k) for k in CARD_TEXT}, indent=1, ensure_ascii=False)}")
    res = ClaudeCLI(cache=True).complete(JUDGE, prompt, JUDGE_SCHEMA, model)
    return {"judge": res.output, "error": res.error, "cost_usd": res.cost_usd, "model": res.model}


def score(case: dict, run: dict, locked: dict, judge_model: str | None) -> dict:
    m, chk = run.get("master") or {}, run.get("checker") or {}
    card = m.get("card") or {}
    first = (run.get("earlier") or [{}])[0].get("checker", chk) if run.get("earlier") else chk
    row = {"case_id": case["case_id"], "label_source": case.get("label_source", "pack"),
           "kind": case.get("kind", "pack"),
           "field_inlap": case.get("field_inlap", False), "rechecked": case.get("rechecked", False),
           "author_verdict": case.get("author_verdict"), "has_card": bool(card), "error": m.get("error"),
           "grade": card.get("grade"), "locked_grade": locked.get("grade"),
           "keeps_locked_grade": card.get("grade") == locked.get("grade"),
           "approved_first": ((first or {}).get("check") or {}).get("decision") == "approve",
           "approved": (chk.get("check") or {}).get("decision") == "approve",
           "revisions": len(run.get("earlier") or []), "expert_note": bool(card.get("expert_note")),
           "author_not_fine": case.get("author_verdict") in NOT_FINE,
           "cost_usd": round((m.get("cost_usd") or 0) + (chk.get("cost_usd") or 0)
                             + sum((r["master"].get("cost_usd") or 0) + ((r.get("checker") or {}).get("cost_usd") or 0)
                                   for r in run.get("earlier") or []), 4),
           "seconds": m.get("seconds")}
    if judge_model and card and (case.get("notes") or "").strip():
        j = judge(case, card, judge_model)
        rs = (j["judge"] or {}).get("reasons") or []
        cov = {"covered": 1.0, "partly": 0.5, "missing": 0.0, "contradicted": 0.0}
        row.update(judge=j["judge"], judge_error=j["error"], judge_model=j["model"], n_reasons=len(rs),
                   coverage=round(sum(cov[r["coverage"]] for r in rs) / len(rs), 3) if rs else None,
                   contradicted=sum(r["coverage"] == "contradicted" for r in rs),
                   overall=(j["judge"] or {}).get("overall"), cost_usd=row["cost_usd"] + (j["cost_usd"] or 0))
    return row


def _rates(df: pd.DataFrame) -> dict:
    nf, ok = df[df.author_not_fine], df[~df.author_not_fine]
    cov = df["coverage"].dropna() if "coverage" in df else pd.Series(dtype=float)

    def pct(x: pd.Series) -> str:
        return f"{x.mean():.0%}" if len(x) else "n/a"

    return {"cases": len(df), "cards": int(df.has_card.sum()),
            "keeps locked grade": pct(df.keeps_locked_grade),
            "checker approves, first pass": pct(df.approved_first),
            "checker approves, final": pct(df.approved),
            "expert note when author says questionable/wrong": f"{int(nf.expert_note.sum())}/{len(nf)}",
            "expert note when author says defensible": f"{int(ok.expert_note.sum())}/{len(ok)}",
            "reason coverage (mean)": f"{cov.mean():.2f}" if len(cov) else "n/a",
            "cards contradicting an author reason": int((df.get("contradicted", pd.Series(dtype=float)) > 0).sum()),
            "judge: overall agrees": pct(df["overall"] == "agrees") if "overall" in df else "n/a",
            "cost (USD)": round(df.cost_usd.sum(), 2)}


def score_dir(year: int, master_dir: Path, cases: list[dict], judge_model: str | None,
              verbose: bool = True) -> pd.DataFrame:
    """Score every case with an output in `master_dir` against the locked verdicts."""
    from pace_f1.agent import verdict

    v = verdict.load(year).set_index(["round", "driver_id", "lap", "src"])
    rows = []
    for c in cases:
        f = master_dir / f"{c['case_id']}.json"
        if c.get("kind") == "planted" or not f.exists():
            continue
        k = (c["round"], c["driver"], c["lap"], c.get("src", "main"))
        locked = v.loc[k].to_dict() if k in v.index else {}
        rows.append(score(c, json.loads(f.read_text(encoding="utf-8")), locked, judge_model))
        if verbose:
            print(f"  {c['case_id']}: coverage {rows[-1].get('coverage')}, approved {rows[-1]['approved']}", flush=True)
    return pd.DataFrame(rows)


def md_table(cols: dict[str, dict]) -> str:
    t = pd.DataFrame(cols)
    out = ["| | " + " | ".join(t.columns) + " |", "|---" * (len(t.columns) + 1) + "|"]
    out += [f"| {i} | " + " | ".join(str(x) for x in r) + " |" for i, r in t.iterrows()]
    return "\n".join(out)


def dev_cases(year: int) -> list[dict]:
    f = PROJECT_ROOT / "data" / "eval" / f"pace_eval_{year}_dev.jsonl"
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--judge-model", default="sonnet")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--tag", default=None, help="score master outputs under packs/<tag> (D-104)")
    a = ap.parse_args()
    src = MASTER / str(a.year) / ("packs/" + a.tag if a.tag else "")
    df = score_dir(a.year, src, dev_cases(a.year), None if a.no_judge else a.judge_model)
    if df.empty:
        sys.exit("no master outputs; run scripts/run_master.py first")
    rows = df.to_dict("records")
    out = OUT / str(a.year) / ("packs/" + a.tag if a.tag else "")
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False, default=str) for r in rows) + "\n",
                                      encoding="utf-8")
    clean = df[~df.field_inlap | df.rechecked]
    table = md_table({"all cases": _rates(df), "without unrechecked field_inlap": _rates(clean),
                      "independent labels": _rates(df[df.label_source == "independent"])})
    md = (f"# Agent eval {a.year} (dev set)\n\nJudge: {a.judge_model if not a.no_judge else 'none'}; "
          f"{len(df)} cases with a master output.\n\n" + table + "\n")
    (out / "summary.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
