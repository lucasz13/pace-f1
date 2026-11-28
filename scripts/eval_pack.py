"""Accept or block a skill pack by evidence: core agent vs core + pack on the same cases (D-104).

    python scripts/eval_pack.py --pack packs/pace-example-pack [--year 2024] [--limit 8] [--dry-run]

1. The pack is validated (`pace_f1.agent.packs.validate`); a blocked pack stops here.
2. The master runs on the dev eval set of the year, plus the pack's own cases for
   that year, once with the core plugin only and once with the pack beside it.
   Outputs already made by the same agent version are reused (`--skip-done`).
3. Both are scored by `score_agent_eval` (same judge, cached) and compared case by
   case. The pack passes the gate when, on the cases both runs answered:
   * every card keeps the locked grade (the simulator's grade is never moved);
   * the checker approves no fewer cards than the core, less one;
   * mean coverage of the experts' reasons drops by no more than GATE_COVERAGE;
   * no more cards contradict an expert reason than the core's;
   * expert notes on cases the expert found defensible rise by at most one.

Writes artifacts/agents/eval/<year>/packs/<tag>/compare.md and gate.json.
A full run costs about $0.25 per case and agent (two agents, so ~$16 for 32 cases).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from score_agent_eval import MASTER, OUT, _rates, dev_cases, md_table, score_dir

from pace_f1.agent.packs import validate
from pace_f1.settings import PROJECT_ROOT

GATE_COVERAGE = 0.05
COST_PER_CASE = 0.25


def pack_cases(pack: Path, year: int) -> list[dict]:
    man = json.loads((pack / "pace-pack.json").read_text(encoding="utf-8"))
    if not man.get("evals"):
        return []
    rows = [json.loads(x) for x in (pack / man["evals"]).read_text(encoding="utf-8").splitlines() if x.strip()]
    # prefixed so a pack's case never overwrites a core case's output
    return [{**r, "case_id": f"{man['name']}__{r['case_id']}", "kind": "pack", "label_source": "pack"}
            for r in rows if int(r["year"]) == year]


def gate(core: pd.DataFrame, pack: pd.DataFrame) -> dict:
    both = sorted(set(core.case_id) & set(pack.case_id))
    c, p = core.set_index("case_id").loc[both], pack.set_index("case_id").loc[both]
    cov_c = c["coverage"].dropna().mean() if "coverage" in c else float("nan")
    cov_p = p["coverage"].dropna().mean() if "coverage" in p else float("nan")
    contra = lambda d: int((d.get("contradicted", pd.Series(0, index=d.index)).fillna(0) > 0).sum())
    alarms = lambda d: int((d.expert_note & ~d.author_not_fine).sum())
    checks = {
        "keeps locked grade on every card": bool(p.keeps_locked_grade.all()),
        "checker approvals not lower (less one)": int(p.approved.sum()) >= int(c.approved.sum()) - 1,
        f"coverage drop at most {GATE_COVERAGE}": bool(pd.isna(cov_c) or pd.isna(cov_p) or cov_p >= cov_c - GATE_COVERAGE),
        "no more contradicted expert reasons": contra(p) <= contra(c),
        "expert-note false alarms up by at most one": alarms(p) <= alarms(c) + 1,
    }
    return {"cases_compared": len(both), "passed": all(checks.values()) and len(both) > 0, "checks": checks,
            "coverage_core": None if pd.isna(cov_c) else round(float(cov_c), 3),
            "coverage_pack": None if pd.isna(cov_p) else round(float(cov_p), 3)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--limit", type=int, default=None, help="first N dev cases only (a cheap first look)")
    ap.add_argument("--judge-model", default="sonnet")
    ap.add_argument("--model", default="opus")
    ap.add_argument("--checker-model", default="sonnet")
    ap.add_argument("--cases", default=None, help="comma-separated dev case ids (reuse the E2 full-arm cards)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    pack = Path(a.pack)
    rep = validate(pack)
    print(f"{rep.pack}: {'ok' if rep.ok else 'BLOCKED'}")
    for x in rep.problems + rep.warnings:
        print(f"  {x}")
    if not rep.ok:
        sys.exit(1)
    tag = json.loads((pack / "pace-pack.json").read_text(encoding="utf-8"))["name"]
    cases = [c for c in dev_cases(a.year) if c.get("kind") != "planted"]
    if a.cases:
        want = {x.strip() for x in a.cases.split(",") if x.strip()}
        cases = [c for c in cases if c["case_id"] in want]
    from bench_agents import _judged
    cases = [c for c in cases if _judged(c)]
    cases = (cases[: a.limit] if a.limit else cases) + pack_cases(pack, a.year)
    out = OUT / str(a.year) / "packs" / tag
    out.mkdir(parents=True, exist_ok=True)
    cf = out / "cases.jsonl"
    cf.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n", encoding="utf-8")
    print(f"{len(cases)} cases; at most ${2 * COST_PER_CASE * len(cases):.0f} if nothing is cached")
    if a.dry_run:
        return
    run = [sys.executable, str(PROJECT_ROOT / "scripts" / "run_master.py"), "--eval", str(cf),
           "--model", a.model, "--checker-model", a.checker_model, "--skip-done"]
    subprocess.run(run, check=True)                                   # core only
    subprocess.run([*run, "--pack", str(pack), "--tag", tag], check=True)
    core = score_dir(a.year, MASTER / str(a.year), cases, a.judge_model, verbose=False)
    withp = score_dir(a.year, MASTER / str(a.year) / "packs" / tag, cases, a.judge_model, verbose=False)
    g = gate(core, withp)
    (out / "gate.json").write_text(json.dumps(g, indent=1), encoding="utf-8")
    both = set(core.case_id) & set(withp.case_id)
    md = (f"# Skill pack {tag} vs core, {a.year}\n\n{g['cases_compared']} cases answered by both. "
          f"Gate: **{'passed' if g['passed'] else 'not passed'}**.\n\n"
          + md_table({"core": _rates(core[core.case_id.isin(both)]),
                      f"core + {tag}": _rates(withp[withp.case_id.isin(both)])})
          + "\n\n" + "\n".join(f"- {'yes' if v else 'NO'}: {k}" for k, v in g["checks"].items()) + "\n")
    (out / "compare.md").write_text(md, encoding="utf-8")
    print(md)
    sys.exit(0 if g["passed"] else 2)


if __name__ == "__main__":
    main()
