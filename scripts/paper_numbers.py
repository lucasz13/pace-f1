"""Write paper/numbers.tex: every number the preprint quotes, read from the runs (D-104).

    python scripts/paper_numbers.py                 # final: the current review folders only
    python scripts/paper_numbers.py --provisional   # fall back to archived reviews for a preview

The paper prints a number as \\val{key}; a key this script did not define prints
in red, so a draft never shows a stale number as if it were final. Rerun this after
every review rerun and recompile the paper.
"""

from __future__ import annotations

import argparse
import json
import math
import re

import pandas as pd

from pace_f1.settings import ARTIFACT_DIR, PROJECT_ROOT

OUT = PROJECT_ROOT / "paper" / "numbers.tex"
ARCHIVES = {2024: "2024_vsc_d97", 2025: "2025_rivals_d98"}      # previews only
GRADES = ("best", "fine", "alternative", "mistake", "blunder", "abstained")


def fmt(x) -> str:
    if isinstance(x, float):
        return f"{x:,.2f}".rstrip("0").rstrip(".") if abs(x) < 1000 else f"{x:,.0f}"
    if isinstance(x, int):
        return f"{x:,}"
    return str(x)


def season(year: int, provisional: bool) -> tuple[dict, str | None]:
    d = ARTIFACT_DIR / "review" / str(year)
    if not (d / "verdicts.jsonl").exists() and provisional and year in ARCHIVES:
        d = ARTIFACT_DIR / "review" / ARCHIVES[year]
    f = d / "verdicts.jsonl"
    if not f.exists():
        return {}, None
    v = pd.read_json(f, lines=True)
    out = {f"races-{year}": int(v["round"].nunique()), f"points-{year}": len(v),
           f"episodes-{year}": int(v.episode.nunique()), f"full-{year}": int((v.stage == "full").sum()),
           f"flagged-{year}": int(v.flagged.sum())}
    for g in GRADES:
        out[f"{g}-{year}"] = int((v.grade == g).sum())
    return out, str(v.review_version.iat[0])


def calibration(year: int) -> dict:
    f = PROJECT_ROOT / "docs" / "results" / f"calibration_{year}.md"
    if not f.exists():
        return {}
    out = {}
    for line in f.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\|\s*(\d+)%\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|", line)
        if m:
            out[f"cal-spearman-{m.group(1)}-{year}"] = float(m.group(2))
            out[f"cal-mae-{m.group(1)}-{year}"] = float(m.group(3))
    return out


def eval_set(year: int = 2024) -> dict:
    f = PROJECT_ROOT / "data" / "eval" / f"pace_eval_{year}_dev.jsonl"
    rows = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    return {"eval-cases": len(rows),
            "eval-independent": sum(r["label_source"] == "independent" for r in rows),
            "eval-research": sum(r["label_source"] == "research_assisted" for r in rows),
            "eval-rechecked": sum(bool(r.get("rechecked")) for r in rows),
            "eval-defensible": sum(r["author_verdict"] == "defensible" for r in rows),
            "eval-questionable": sum(r["author_verdict"] == "questionable" for r in rows)}


def method_constants(year: int = 2024) -> dict:
    import numpy as np

    from pace_f1.review import race
    from pace_f1.review.neutral import duration_pool
    from pace_f1.review.oracle import REVIEW_SC_DISCOUNT
    from pace_f1.sim import pass_model
    from pace_f1.sim.state import RaceInputs, RivalRule

    out = {"sc-median-s": round(float(np.median(duration_pool("SC", year)))),
           "sc-discount": REVIEW_SC_DISCOUNT,
           "vsc-discount": RaceInputs.__dataclass_fields__["vsc_pit_discount"].default,
           "sc-window": RivalRule.__dataclass_fields__["sc_window_laps"].default,
           "screen-select": race.SCREEN[0], "screen-score": race.SCREEN[1],
           "full-select": race.FULL[0], "full-score": race.FULL[1], "confirm-score": race.CONFIRM[1]}
    m = pass_model.load(year)
    if m:
        out["pass-pairs"] = int(m["n_pairs"])
        z = math.log(0.2 / 0.8)                       # 20% chance on one lap, from 1 s behind
        for key, event in (("monaco", "Monaco Grand Prix"), ("austin", "United States Grand Prix"),
                           ("singapore", "Singapore Grand Prix")):
            # the model fitted to real close-following cases, without the engine's level offset
            base = m["intercept"] + m["circuits"].get(pass_model.circuit_key(event), 0.0)
            pace, prox = m["pace"], m["prox"]
            closeness = 1.0 - 1.0 / pass_model.WINDOW_S
            out[f"pass-margin-{key}"] = round((z - base - prox * closeness) / pace, 1)
    return out


def agent_eval(year: int = 2024) -> dict:
    f = ARTIFACT_DIR / "agents" / "eval" / str(year) / "scores.jsonl"
    if not f.exists():
        return {}
    d = pd.DataFrame([json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()])
    out = {"agent-cases": len(d), "agent-keeps": f"{d.keeps_locked_grade.mean():.0%}",
           "agent-approve-first": f"{d.approved_first.mean():.0%}", "agent-approve": f"{d.approved.mean():.0%}",
           "agent-cost": round(float(d.cost_usd.mean()), 2)}
    if "coverage" in d:
        out["agent-coverage"] = round(float(d.coverage.dropna().mean()), 2)
    return out


def bench(year: int, provisional: bool) -> dict:
    """E1 (graders) and E2 (agent arms), from artifacts/bench and artifacts/agents/bench."""
    from pace_f1.review.race import REVIEW_VERSION

    out = {}
    sfx = "" if year == 2024 else f"-{year}"           # 2024 is the development season the paper leads with
    f = ARTIFACT_DIR / "bench" / f"graders_{year}.json"
    if f.exists():
        g = json.loads(f.read_text(encoding="utf-8"))
        if provisional or g.get("review_version") == REVIEW_VERSION:
            out[f"e1-points-{year}"] = g["points"]
            out[f"e1-bad-{year}"] = g["luck_events"].get("bad", 0)
            out[f"e1-good-{year}"] = g["luck_events"].get("good", 0)
            for name, v in g["graders"].items():
                out[f"e1-{name}-flag{sfx}"] = f"{v['flag_rate']:.1%}"
                if v.get("luck_gap") is not None:
                    out[f"e1-{name}-gap{sfx}"] = f"{v['luck_gap']:+.1%}"
                if v.get("luck_auc") is not None:
                    out[f"e1-{name}-auc{sfx}"] = f"{v['luck_auc']:.2f}"
                out[f"e1-{name}-fa{sfx}"] = v["false_alarms_on_defensible"]
    if year != 2024:
        return out
    kc = ARTIFACT_DIR / "bench" / "known_cases.json"
    if kc.exists():
        for name, t in json.loads(kc.read_text(encoding="utf-8"))["tally"].items():
            out[f"kc-{name}-pos"] = t["positives_flagged"]
            out[f"kc-{name}-false"] = t["false_flags"]
    d = ARTIFACT_DIR / "agents" / "bench" / str(year)
    if (d / "summary.json").exists():
        cols = json.loads((d / "summary.json").read_text(encoding="utf-8"))
        for arm, r in cols.items():
            n = r.get("cards") or 1
            out[f"e2-{arm}-claims"] = r.get("unsupported claims per card (audit)")
            out[f"e2-{arm}-keeps"] = r.get("keeps locked grade")
            out[f"e2-{arm}-coverage"] = r.get("reason coverage (mean)")
            out[f"e2-{arm}-cost"] = round(float(r.get("cost (USD)", 0)) / n, 2)
    llm = d / "llm-only"
    if llm.exists():
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(llm.glob("*.json"))]
        runs = [x for x in runs if (x.get("master") or {}).get("card")]
        flagged = [x["master"]["card"].get("grade") in ("mistake", "blunder") for x in runs]
        ok = [x["case"].get("author_verdict") == "defensible" for x in runs]
        if runs:
            out["e1-llm-flag"] = f"{sum(flagged) / len(runs):.1%}"
            out["e1-llm-fa"] = f"{sum(a and b for a, b in zip(flagged, ok))}/{sum(ok)}"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provisional", action="store_true")
    a = ap.parse_args()
    vals, versions = {}, set()
    for y in (2024, 2025):
        s, v = season(y, a.provisional)
        vals.update(s)
        if v:
            versions.add(v)
        vals.update(calibration(y))
    vals["review-version"] = "/".join(sorted(versions)) or None
    vals.update(eval_set())
    vals.update(method_constants())
    vals.update(agent_eval())
    vals.update(bench(2024, a.provisional))
    vals.update(bench(2025, a.provisional))
    lines = ["% Generated by scripts/paper_numbers.py" + (" (PROVISIONAL: archived reviews)" if a.provisional else ""),
             "% Do not edit by hand; rerun the script."]
    for k, v in sorted(vals.items()):
        if v is None:
            continue
        s = fmt(v).replace("%", r"\%").replace("_", r"\_")
        lines.append(rf"\expandafter\def\csname pace@{k}\endcsname{{{s}}}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{len(lines) - 2} numbers -> {OUT}")
    for k in ("review-version", "points-2024", "points-2025", "flagged-2024", "sc-median-s",
              "pass-margin-monaco", "pass-margin-austin"):
        print(f"  {k}: {vals.get(k)}")


if __name__ == "__main__":
    main()
