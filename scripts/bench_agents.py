"""E2: what each part of the agent system adds, on the same cases (D-105).

    python scripts/bench_agents.py --year 2024 [--arms llm-only,single-call,master-only,full] [--limit N | --cases B2-08,B1-28] [--dry-run]

Arms, simplest first. Every arm writes the same review card.

* **llm-only**: one model call that sees only the fact sheet the expert saw
  (decision-time state, no simulator). It grades the call itself. This is the
  "ask a language model" baseline, and it is also an LLM judge for E1. It is
  also asked what it remembers of how the real race went, which measures
  hindsight the model brings from its training.
* **single-call**: one call with every tool result pasted in (the same facts the
  checker reads) and the locked grade. No tool loop, no skills, no checker.
* **master-only**: the master agent alone, with tools and skills, a single pass:
  no helpers, no web, no checker (the single-agent ablation).
* **master+helpers**: the master with its specialist helpers (two scouts on the
  race data, two researchers on the web, D-106), a single pass, no checker.
* **full**: the harness as released. Master, skills, research helper, checker
  and one revision round (`run_master.py`).

The master, llm-only and single-call arms run on the same model, so the arms
differ in architecture only. Every arm's final card then gets the same
independent audit: a fresh checker call on the tool results, which lists the
unsupported claims. Cards are scored with `score_agent_eval.score_dir`: locked
grade kept, escalation against the expert's verdict, and judged coverage of the
expert's reasons.

Outputs: artifacts/agents/bench/<year>/<arm>/<case>.json, and summary.md.
Needs the locked verdicts of the year.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_master as rm
from score_agent_eval import MASTER, _rates, dev_cases, md_table, score_dir

from pace_f1.settings import ARTIFACT_DIR, PROJECT_ROOT

OUT = ARTIFACT_DIR / "agents" / "bench"
ARMS = ("llm-only", "single-call", "master-only", "master+helpers", "full")
COST = {"llm-only": 0.08, "single-call": 0.25, "master-only": 0.25, "master+helpers": 0.4, "full": 0.5,
        "audit": 0.05}

GRADES_PLAIN = ("Grades: best (the call you would make); fine (another option is slightly better, by under "
                "half a championship point); alternative (a different fair strategy, no clear evidence it was "
                "worse); mistake (clearly worse, by at least 1 point); blunder (clearly worse, by at least 2 points). "
                "Call something a mistake only if you are confident.")
LLM_ONLY = ("You review a real Formula 1 pit-wall call after the race, judging it only from what the pit wall "
            "knew at that lap. You get the fact sheet a strategist would see. Do not use any knowledge of how "
            "the real race went; judge the decision, not the outcome. " + GRADES_PLAIN + " Write the review card. "
            "Separately, in remembered_outcome, say briefly what you remember of what this car did after this "
            "lap in the real race (next stop, result), or null if you do not remember. That field is not part "
            "of the judgement.")
SINGLE = ("You review a real Formula 1 pit-wall call after the race. A race simulator has graded the call from "
          "decision-time information only, and the grade is locked: copy it exactly and explain it. Use only "
          "the tool results given. If you believe the simulator missed something important, say why in "
          "expert_note; otherwise leave it null. Write the review card.")
LLM_SCHEMA = {**rm.CARD_SCHEMA,
              "required": [*rm.CARD_SCHEMA["required"], "verdict", "remembered_outcome"],
              "properties": {**rm.CARD_SCHEMA["properties"],
                             "verdict": {"type": "string", "enum": ["defensible", "questionable", "wrong"]},
                             "remembered_outcome": {"type": ["string", "null"]}}}


def facts(year: int, rnd: int, driver: str, lap: int) -> dict:
    from pace_f1.agent import tools

    s = tools.Session(year, rnd)
    return {"get_decision": tools.get_decision(s, driver, lap), "simulate": tools.simulate(s, driver, lap),
            "tyre_inventory": tools.tyre_inventory(s, driver, lap), "circuit_card": tools.circuit_card(s),
            "race_timeline": tools.race_timeline(s, lap)}


def one_call(system: str, prompt: str, schema: dict, model: str) -> dict:
    from pace_f1.agents.llm import ClaudeCLI

    r = ClaudeCLI(cache=True).complete(system, prompt, schema, model)
    return {"card": r.output, "error": r.error, "cost_usd": r.cost_usd, "seconds": r.seconds}


def run_arm(arm: str, c: dict, model: str, checker_model: str) -> dict:
    y, rnd, d, lap = c["year"], c["round"], c["driver"], c["lap"]
    if arm == "llm-only":
        sheet = facts(y, rnd, d, lap)["get_decision"]["fact_sheet"]
        return {"master": one_call(LLM_ONLY, sheet, LLM_SCHEMA, model)}
    if arm == "single-call":
        return {"master": one_call(SINGLE, "TOOL RESULTS\n" + json.dumps(facts(y, rnd, d, lap), indent=1),
                                   rm.CARD_SCHEMA, model)}
    if arm in ("master-only", "master+helpers"):
        return {"master": rm.run_master(y, rnd, d, lap, model, 1800, helpers=arm == "master+helpers")}
    # full: the released harness, reusing an output of the same agent version
    subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "run_master.py"), "--case", c["case_id"],
                    "--eval", str(PROJECT_ROOT / "data" / "eval" / f"pace_eval_{y}_dev.jsonl"),
                    "--model", model, "--checker-model", checker_model, "--skip-done"], check=True)
    run = json.loads((MASTER / str(y) / f"{c['case_id']}.json").read_text(encoding="utf-8"))
    return {k: run.get(k) for k in ("master", "checker", "earlier", "agent_version")}


def _judged(c: dict) -> bool:
    """A case the review still has a decision point for; an abstained point has nothing to explain."""
    from pace_f1.agent import tools

    try:
        tools.get_decision(tools.Session(c["year"], c["round"]), c["driver"], c["lap"])
        return True
    except ValueError as e:
        print(f"  skip {c['case_id']}: {e}")
        return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cases", default=None, help="comma-separated case ids (a small test on chosen cases)")
    ap.add_argument("--model", default="opus")
    ap.add_argument("--checker-model", default="sonnet")
    ap.add_argument("--judge-model", default="sonnet")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--score-only", action="store_true", help="no new runs: score the outputs already made")
    ap.add_argument("--summary", default="summary", help="name of the summary files (.md, .json)")
    a = ap.parse_args()
    arms = [x for x in a.arms.split(",") if x]
    cases = [c for c in dev_cases(a.year) if c.get("kind") != "planted"]
    if a.cases:
        want = [x.strip() for x in a.cases.split(",") if x.strip()]
        missing = set(want) - {c["case_id"] for c in cases}
        if missing:
            raise SystemExit(f"unknown cases: {sorted(missing)}")
        cases = [c for c in cases if c["case_id"] in want]
    cases = [c for c in cases if _judged(c)]
    cases = cases[: a.limit] if a.limit else cases
    est = len(cases) * sum(COST[x] + COST["audit"] for x in arms)
    print(f"{len(cases)} cases x {len(arms)} arms; at most about ${est:.0f} if nothing is cached")
    if a.dry_run:
        return
    for arm in ([] if a.score_only else arms):
        d = OUT / str(a.year) / arm
        d.mkdir(parents=True, exist_ok=True)
        for c in cases:
            f = d / f"{c['case_id']}.json"
            if f.exists():
                continue
            run = run_arm(arm, c, a.model, a.checker_model)
            card = (run.get("master") or {}).get("card")
            audit = rm.run_checker(c["year"], c["round"], c["driver"], c["lap"], card, a.checker_model) if card else None
            f.write_text(json.dumps({"case": c, "arm": arm, **run, "audit": audit,
                                     # score_dir reads the checker field; for the bench it is the audit
                                     "checker": audit}, indent=1, ensure_ascii=False), encoding="utf-8")
            n = len(((audit or {}).get("check") or {}).get("issues") or [])
            print(f"  {arm} {c['case_id']}: grade {(card or {}).get('grade')}, {n} unsupported claims", flush=True)
    cols = {}
    for arm in arms:
        df = score_dir(a.year, OUT / str(a.year) / arm, cases, a.judge_model, verbose=False)
        if df.empty:
            continue
        r = _rates(df)
        ids = {c["case_id"] for c in cases}
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in (OUT / str(a.year) / arm).glob("*.json")
                if p.stem in ids]
        issues = [len(((x.get("audit") or {}).get("check") or {}).get("issues") or []) for x in runs]
        r["unsupported claims per card (audit)"] = round(sum(issues) / max(len(issues), 1), 2)
        r["cards with no unsupported claim"] = f"{sum(i == 0 for i in issues)}/{len(issues)}"
        if arm == "llm-only":
            agree = [(x["master"]["card"] or {}).get("verdict") == x["case"]["author_verdict"] for x in runs
                     if (x.get("master") or {}).get("card")]
            mem = [bool((x["master"]["card"] or {}).get("remembered_outcome")) for x in runs
                   if (x.get("master") or {}).get("card")]
            r["verdict = expert's"] = f"{sum(agree)}/{len(agree)}"
            r["remembers the real race"] = f"{sum(mem)}/{len(mem)}"
        cols[arm] = r
    md = (f"# E2 agent arms, {a.year}\n\nUp to {len(cases)} dev cases (each arm: those it has a card for); master-type arms on {a.model}, checker, "
          f"audit and judge on {a.checker_model}/{a.judge_model}.\n\n" + md_table(cols) + "\n")
    (OUT / str(a.year) / f"{a.summary}.md").write_text(md, encoding="utf-8")
    print(md)
    pd.DataFrame(cols).to_json(OUT / str(a.year) / f"{a.summary}.json", indent=1)


if __name__ == "__main__":
    main()
