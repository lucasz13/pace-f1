"""E5 numbers: PACE live advice against F1 StratLab and the teams (D-112 to D-114).

    python scripts/e5_numbers.py --runs C:/Users/lucas/projects/F1-StratLab/pace_compare/runs

Run after scripts/bench_stratlab.py and scripts/bench_when_to_pit.py. Writes
docs/results/e5_live.{json,md}: the points table on the same free calls (mean,
95% bootstrap CI, share best, misses over 1 point, agreement with the team),
paired differences, the forced-lap rate of live mode, speed and LLM cost.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pace_f1.settings import ARTIFACT_DIR, PROJECT_ROOT

PRICES = {"gpt-4.1-mini": (0.40, 0.10, 1.60), "gpt-5.4-mini": (0.75, 0.075, 4.50)}   # $ per M tokens: in, cached, out
NAMES = {"team": "Team (real call)", "pace": "PACE review", "pace_live": "PACE live",
         "sl_nollm": "StratLab, no LLM", "sl_llm": "StratLab, LLM"}


def boot(x: np.ndarray, n: int = 4000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    m = [rng.choice(x, len(x)).mean() for _ in range(n)]
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    a = ap.parse_args()
    d = pd.read_json(ARTIFACT_DIR / "bench" / "stratlab_2025" / "points.jsonl", lines=True)
    g = d[(d.match == "own") & (d.grade != "abstained") & d.team_info.isna()]
    loss = g.pivot_table(index=["round", "driver_id", "lap"], columns="mode",
                         values=["team_loss_mean", "pace_loss_mean", "pace_live_loss_mean", "stratlab_loss_mean"],
                         aggfunc="first").dropna()
    calls = g[g["mode"] == "nollm"].set_index(["round", "driver_id", "lap"]).loc[loss.index]
    sl_llm_call = g[g["mode"] == "llm"].set_index(["round", "driver_id", "lap"]).stratlab.reindex(loss.index)
    t = pd.DataFrame({"team": loss[("team_loss_mean", "nollm")], "pace": loss[("pace_loss_mean", "nollm")],
                      "pace_live": loss[("pace_live_loss_mean", "nollm")],
                      "sl_nollm": loss[("stratlab_loss_mean", "nollm")], "sl_llm": loss[("stratlab_loss_mean", "llm")]})
    who_call = {"team": calls.team, "pace": calls.pace, "pace_live": calls.pace_live,
                "sl_nollm": calls.stratlab, "sl_llm": sl_llm_call}
    rows = []
    for k, name in NAMES.items():
        lo, hi = boot(t[k].to_numpy())
        rows.append({"who": k, "name": name, "mean": round(float(t[k].mean()), 3), "ci": [round(lo, 3), round(hi, 3)],
                     "best_share": round(float((t[k] < 0.05).mean()), 3), "misses_over_1": int((t[k] > 1).sum()),
                     "agrees_with_team": round(float((who_call[k] == calls.team).mean()), 3)})
    paired = {}
    for x, y in (("sl_llm", "pace_live"), ("team", "pace_live"), ("sl_nollm", "pace_live"), ("sl_nollm", "sl_llm"),
                 ("pace_live", "pace")):
        diff = (t[x] - t[y]).to_numpy()
        lo, hi = boot(diff)
        paired[f"{x}-{y}"] = {"mean": round(float(diff.mean()), 3), "ci": [round(lo, 3), round(hi, 3)]}

    live = [json.loads(x) for f in sorted((ARTIFACT_DIR / "bench" / "live").glob("2025_R*.jsonl"))
            for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    just = [r for r in live if (r.get("decision") or "").startswith("Stay out: the car has just stopped")]
    forced = [r for r in live if r.get("forced") and r not in just]
    secs = [r["seconds"] for r in live if r.get("call") and not r.get("forced")]
    flag_secs = [r["seconds"] for r in live if r.get("call") and not r.get("forced") and r.get("flag_kind")]
    green_secs = [r["seconds"] for r in live if r.get("call") and not r.get("forced") and not r.get("flag_kind")]

    cost = sec = n = 0.0
    for f in glob.glob(str(Path(a.runs) / "R*_llm.jsonl")):
        for x in Path(f).read_text(encoding="utf-8").splitlines():
            r = json.loads(x)
            n += 1
            sec += r["seconds"]
            for m, u in (r.get("usage") or {}).items():
                pi, pc, po = PRICES[m]
                cost += ((u["input"] - u["cached_input"]) * pi + u["cached_input"] * pc + u["output"] * po) / 1e6
    nol = [json.loads(x)["seconds"] for f in glob.glob(str(Path(a.runs) / "R*_nollm.jsonl"))
           for x in Path(f).read_text(encoding="utf-8").splitlines()]

    wtp = (ARTIFACT_DIR / "bench" / "when_to_pit_2025" / "summary.md")
    out = {"calls": len(t), "table": rows, "paired": paired,
           "live": {"laps": len(live), "forced": len(forced), "forced_share": round(len(forced) / max(1, len(live)), 3),
                    "just_stopped": len(just), "no_advice": sum(1 for r in live if r.get("call") is None),
                    "seconds_median": round(float(np.median(secs)), 1),
                    "seconds_green_median": round(float(np.median(green_secs)), 1) if green_secs else None,
                    "seconds_flag_median": round(float(np.median(flag_secs)), 1) if flag_secs else None},
           "stratlab": {"llm_laps": int(n), "llm_seconds_per_lap": round(sec / max(1, n), 1), "llm_cost_usd": round(cost, 2),
                        "nollm_seconds_per_lap": round(float(np.mean(nol)), 2) if nol else None},
           "prices_note": "third-party list prices (USD per million tokens), not OpenAI's page"}
    res = PROJECT_ROOT / "docs" / "results"
    res.mkdir(parents=True, exist_ok=True)
    (res / "e5_live.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    md = ["# E5: PACE live advice vs F1 StratLab and the teams (2025, 15 race-car cases)", "",
          f"{len(t)} free calls graded by the review and scored for every caller (simulator-scored; favours PACE).", "",
          "| caller | points lost per call | 95% CI | best option | misses > 1 pt | agrees with team |",
          "| --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        md.append(f"| {r['name']} | {r['mean']:.2f} | {r['ci'][0]:.2f} to {r['ci'][1]:.2f} | {r['best_share']:.0%} "
                  f"| {r['misses_over_1']} | {r['agrees_with_team']:.0%} |")
    md += ["", "Paired differences (first minus second; positive = second loses fewer points):", ""]
    md += [f"- {k}: {v['mean']:+.2f} (95% CI {v['ci'][0]:+.2f} to {v['ci'][1]:+.2f})" for k, v in paired.items()]
    lv, sl = out["live"], out["stratlab"]
    md += ["", (f"Live mode: {lv['laps']} laps; forced (nothing to compare, excluding just-stopped) {lv['forced']} "
                f"({lv['forced_share']:.0%}); no advice {lv['no_advice']}; median {lv['seconds_median']} s per lap "
                f"(green {lv['seconds_green_median']} s, under a flag {lv['seconds_flag_median']} s)."),
           (f"StratLab LLM: {sl['llm_laps']} laps, {sl['llm_seconds_per_lap']} s per lap, about ${sl['llm_cost_usd']} "
            f"at {out['prices_note']}; no LLM: {sl['nollm_seconds_per_lap']} s per lap."), ""]
    if wtp.exists():
        md += ["## When to pit (no simulator)", "", wtp.read_text(encoding="utf-8").split("\n", 2)[2]]
    (res / "e5_live.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md[:14 + len(paired)]))


if __name__ == "__main__":
    main()
