"""E1 known cases: every grader on the frozen dry known cases of 2024-2025 (D-71, D-105).

    python scripts/bench_known_cases.py [--review-root artifacts/review]

The cases and their roles are frozen in `docs/known_cases_v5_FROZEN.md` and are
copied here as data; the reviewer is never tuned on them. Wet cases (W*) are out
of scope, because wet laps are not reviewed. A role says what a grader should do:

* positive: the reviewer should flag the call (it is a known error);
* hard: uncertainty or no flag is acceptable; a confident flag is reported;
* must-not-blame and control: a flag is a false positive.

For each case the laps named in the frozen table are looked up; a case is
"flagged" by a grader if any of its laps is. Reported case by case (the protocol
forbids pooling it into a rate as the headline), with per-role tallies beside.
Writes artifacts/bench/known_cases.json and .md.
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from bench_graders import GRADERS, build

from pace_f1.settings import ARTIFACT_DIR

# (id, year, round, {driver: [laps]}, role, note) from docs/known_cases_v5_FROZEN.md, dry V1 rows
CASES = [
    ("B1", 2024, 13, {"VER": [21, 41]}, "positive", "first stop late after HAM's; no answer to HAM's second stop"),
    ("C1", 2024, 16, {"NOR": [14, 32], "PIA": [16, 38]}, "hard", "two-stop split against Ferrari's one stop"),
    ("C2", 2024, 13, {"NOR": [45]}, "must-not-blame", "second stop before the leader, to cover HAM"),
    ("C3", 2024, 2, {"NOR": [7]}, "must-not-blame", "stayed out under the SC while PIA pitted"),
    ("C4", 2024, 17, {"LEC": [19, 20]}, "must-not-blame", "loss was driver execution, not strategy"),
    ("K1", 2024, 16, {"LEC": [15]}, "control", "one stop that won"),
    ("A1", 2025, 23, {"PIA": [7, 8, 9, 10], "NOR": [7, 8, 9, 10]}, "positive", "both stayed out under the SC; team admitted"),
    ("B7", 2025, 21, {"ALB": [35]}, "positive", "first stint run too long"),
    ("C6", 2025, 4, {"ANT": [32]}, "positive", "third stop under the SC"),
    ("B2", 2025, 7, {"PIA": [13]}, "hard", "first stop before the VSC"),
    ("C5", 2025, 9, {"VER": [55]}, "hard", "hards under the SC; penalty confound"),
    ("K2", 2025, 23, {"VER": [7]}, "control", "stop under the SC"),
    ("K3", 2025, 14, {"NOR": [31]}, "control", "one stop that won"),
    ("K4", 2025, 21, {"VER": [7]}, "control", "stop under the VSC; partly luck"),
]
FALSE_IF_FLAGGED = {"must-not-blame", "control"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--review-root", default=str(ARTIFACT_DIR / "review"))
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    root = Path(a.review_root)
    frames = {}
    for y in sorted({c[1] for c in CASES}):
        if (root / str(y) / "verdicts.jsonl").exists():
            frames[y] = build(y, root / str(y), ARTIFACT_DIR / "bench" / f"hindsight_{y}.jsonl")
    rows = []
    for cid, y, rnd, laps, role, note in CASES:
        df = frames.get(y)
        row = {"case": cid, "year": y, "round": rnd, "role": role, "note": note,
               "calls": "; ".join(f"{d} L{','.join(map(str, ls))}" for d, ls in laps.items())}
        if df is None:
            row["status"] = "season not reviewed yet"
            rows.append(row)
            continue
        sel = df[(df["round"] == rnd) & df.apply(lambda r, laps=laps: r.lap in laps.get(r.driver_id, []), axis=1)]
        row["points_found"] = len(sel)
        row["grades"] = ", ".join(f"{r.driver_id} L{r.lap} {r.grade}" for r in sel.itertuples()) or "no decision point"
        for g in GRADERS:
            if g in sel and sel[g].notna().any():
                row[g] = bool(sel[g].fillna(False).astype(bool).any())
        rows.append(row)
    out = ARTIFACT_DIR / "bench"
    out.mkdir(parents=True, exist_ok=True)
    tally = {}
    for g in GRADERS:
        have = [r for r in rows if g in r]
        if not have:
            continue
        pos = [r for r in have if r["role"] == "positive"]
        neg = [r for r in have if r["role"] in FALSE_IF_FLAGGED]
        tally[g] = {"positives_flagged": f"{sum(r[g] for r in pos)}/{len(pos)}",
                    "false_flags": f"{sum(r[g] for r in neg)}/{len(neg)}",
                    "hard_flagged": f"{sum(r[g] for r in have if r['role'] == 'hard')}/"
                                    f"{sum(r['role'] == 'hard' for r in have)}"}
    (out / "known_cases.json").write_text(json.dumps({"cases": rows, "tally": tally}, indent=1, default=str),
                                          encoding="utf-8")
    gs = [g for g in GRADERS if g in tally]
    md = ["# E1 known cases (dry, 2024-2025)", "",
          "| case | season | role | calls | PACE grades | " + " | ".join(gs) + " |",
          "|---" * (5 + len(gs)) + "|"]
    for r in rows:
        md.append(f"| {r['case']} | {r['year']} R{r['round']} | {r['role']} | {r['calls']} | "
                  f"{r.get('grades', r.get('status'))} | "
                  + " | ".join({True: "flag", False: "-"}.get(r.get(g), "n/a") for g in gs) + " |")
    md += ["", "| grader | positives flagged | false flags (must-not-blame, control) | hard flagged |",
           "|---|---|---|---|"]
    md += [f"| {g} | {t['positives_flagged']} | {t['false_flags']} | {t['hard_flagged']} |" for g, t in tally.items()]
    (out / "known_cases.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    main()
