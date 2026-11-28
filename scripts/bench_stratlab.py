"""Head-to-head with F1 StratLab on 2025 decision points (comparison study, not a grader).

    python scripts/bench_stratlab.py --runs C:/Users/lucas/projects/F1-StratLab/pace_compare/runs

StratLab (github.com/VforVitorio/F1-StratLab, Apache-2.0; models trained on
2023-24, tested on 2025) replays a race lap by lap and recommends an action
each lap. `pace_compare_run.py` in its checkout saves one JSON line per lap to
`<runs>/R<round>_<DRIVER>_<mode>.jsonl` (mode `llm` or `nollm`).

Lap convention. Our decision at lap k is "pit at the end of lap k, seen from
the end of lap k-1". StratLab's state for lap N carries lap N's timing and track
status, and its own demo reads "PIT_NOW" at state N as boxing at the end of lap N
(Qatar 2025: the safety car comes out during lap 7 and the call is shown at lap 7).
`own` matching (the default) follows StratLab: our point k <- its state k. That
gives it the whole of lap k, slightly more than our reviewer sees. `strict`
matching gives it exactly our information: our point k <- its state k-1.

Scoring. Each stored review arm (model version x continuation) keeps the
expected points of every option at the point (`table`). A call's loss on an
arm is the best option's points minus the call's; we report the mean over the
point's arms and the least damning arm (the grade's rule). These numbers come
from our simulator, which favours our own calls; they are reported with that
caveat, next to agreement with the real team and the known cases.

PACE live (D-112). If `artifacts/bench/live/<year>_R<rr>_<DRV>.jsonl` exists
(`scripts/live_replay.py`), PACE's fast lap-by-lap call is scored the same way
as `pace_live`: one model version, 128 races (256 under a flag), the same
decision-time snapshot as the review. `pace` stays the full review's call.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pace_f1.review.team_info import team_info_at
from pace_f1.settings import ARTIFACT_DIR

YEAR = 2025
KNOWN = {(23, "PIA", 7): "A1", (23, "PIA", 8): "A1", (23, "NOR", 7): "A1", (23, "NOR", 8): "A1",
         (21, "ALB", 35): "B7", (4, "ANT", 32): "C6", (7, "PIA", 13): "B2", (9, "VER", 55): "C5",
         (23, "VER", 7): "K2", (14, "NOR", 31): "K3", (21, "VER", 7): "K4"}


def stratlab_call(rec: dict) -> tuple[str | None, dict]:
    """Map a StrategyRecommendation onto our action names (STAY, PIT_<COMPOUND>)."""
    r = rec.get("recommendation") or {}
    act = str(r.get("action") or "").upper()
    cmp_ = (r.get("compound_next") or "")
    cmp_ = str(cmp_).upper() if cmp_ else ""
    if act in ("PIT_NOW", "UNDERCUT"):
        call = f"PIT_{cmp_}" if cmp_ in ("SOFT", "MEDIUM", "HARD") else "PIT_?"
    elif act in ("STAY_OUT", "OVERCUT"):
        call = "STAY"
    elif act == "ALERT":
        tgt = r.get("pit_lap_target")
        call = (f"PIT_{cmp_}" if cmp_ else "PIT_?") if tgt is not None and int(tgt) <= rec["lap_state_lap"] + 1 else "STAY"
    else:
        call = None
    return call, {"action": act, "compound_next": cmp_ or None, "pit_lap_target": r.get("pit_lap_target"),
                  "confidence": r.get("confidence")}


def option_points(arms: pd.DataFrame) -> list[dict]:
    """Per arm: {action: expected points}."""
    out = []
    for t in arms.table:
        rows = json.loads(t) if isinstance(t, str) else (t or [])
        out.append({x["action"]: float(x["points"]) for x in rows})
    return out


def loss(call: str | None, tables: list[dict]) -> tuple[float, float] | None:
    if not call or not tables:
        return None
    ls = []
    for tb in tables:
        if call == "PIT_?":
            pits = [v for k, v in tb.items() if k.startswith("PIT_")]
            if not pits:
                return None
            val = float(np.mean(pits))
        elif call in tb:
            val = tb[call]
        else:
            return None                                  # not a legal option at this point
        ls.append(max(tb.values()) - val)
    return float(np.mean(ls)), float(np.min(ls))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    a = ap.parse_args()
    runs = Path(a.runs)
    v = pd.read_json(ARTIFACT_DIR / "review" / str(YEAR) / "verdicts.jsonl", lines=True)
    v = v[v.src == "main"]
    rows = []
    live_dir = ARTIFACT_DIR / "bench" / "live"

    def live_calls(rnd: int, drv: str) -> dict[int, str]:
        f = live_dir / f"{YEAR}_R{rnd:02d}_{drv}.jsonl"
        if not f.exists():
            return {}
        recs = [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
        return {int(r["lap"]): r["call"] for r in recs if r.get("call")}

    for f in sorted(runs.glob("R*_*_*.jsonl")):
        rnd, drv, mode = f.stem.split("_", 2)
        if mode not in ("llm", "nollm"):        # e.g. a pilot kept for the record with an agent switched off
            continue
        rnd = int(rnd[1:])
        recs = {}
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            recs[int(r["lap_state_lap"])] = r
        arms = pd.read_parquet(ARTIFACT_DIR / "review" / str(YEAR) / f"arms_R{rnd:02d}.parquet")
        live = live_calls(rnd, drv)
        for p, match in ((p, m) for p in v[(v["round"] == rnd) & (v.driver_id == drv)].itertuples(index=False)
                         for m in ("own", "strict")):
            g = arms[(arms.driver_id == drv) & (arms.lap == p.lap)]
            g = g[g.stage == ("full" if (g.stage == "full").any() else "screen")]
            tables = option_points(g)
            rec = recs.get(p.lap if match == "own" else p.lap - 1)
            call, info = stratlab_call(rec) if rec else (None, {})
            row = {"round": rnd, "driver_id": drv, "lap": p.lap, "mode": mode, "match": match, "grade": p.grade,
                   "known": KNOWN.get((rnd, drv, p.lap)), "team": p.team_call,
                   "pace": p.simulator_call if p.grade != "abstained" else None,
                   "team_info": ",".join(f"{e['kind']}:{e['effect']}" for e in team_info_at(YEAR, rnd, drv, p.lap))
                   or None,
                   "pace_live": live.get(p.lap), "stratlab": call, "stratlab_info": info, "options": sorted(tables[0]) if tables else [],
                   "seconds": rec.get("seconds") if rec else None}
            for who in ("team", "pace", "pace_live", "stratlab"):
                lv = loss(row[who], tables)
                row[f"{who}_loss_mean"], row[f"{who}_loss_robust"] = lv if lv else (np.nan, np.nan)
            rows.append(row)
    df = pd.DataFrame(rows)
    out = ARTIFACT_DIR / "bench" / "stratlab_2025"
    out.mkdir(parents=True, exist_ok=True)
    df.to_json(out / "points.jsonl", orient="records", lines=True)

    md = ["# PACE-F1 vs F1 StratLab, 2025 decision points", ""]
    forced = df[df.team_info.notna()].drop_duplicates(["round", "driver_id", "lap"])
    if len(forced):
        md += ["## Calls with team-only information (D-113): not scored", "",
               "A stop forced by what only the team could see (a puncture, damage) is not a free strategy",
               "choice. These points are left out of every score below.", "",
               "| race | car | lap | team information | team | PACE live | StratLab no-LLM |",
               "| --- | --- | --- | --- | --- | --- | --- |"]
        for r in forced.itertuples(index=False):
            md.append(f"| R{r.round} | {r.driver_id} | {r.lap} | {r.team_info} | {r.team} | {r.pace_live or '-'} "
                      f"| {r.stratlab or '-'} |")
        md.append("")
    for (mode, match), g in df[df.team_info.isna()].groupby(["mode", "match"]):
        graded = g[g.grade != "abstained"]
        md += [f"## StratLab mode: {mode}, lap matching: {match}", "",
               (f"{len(g)} decision points ({len(graded)} graded by PACE). Losses in expected championship "
                "points against the best option, scored by the PACE simulator (mean over model versions; "
                "favours PACE's own call)."), "",
               "| who | calls scored | mean loss (pts) | robust loss (pts) | best-option share | agrees with team |",
               "| --- | --- | --- | --- | --- | --- |"]
        for who in ("team", "pace", "pace_live", "stratlab"):
            s = graded[graded[f"{who}_loss_mean"].notna()]
            if s.empty:
                continue
            agree = (graded[who] == graded.team).mean() if who != "team" else 1.0
            md.append(f"| {who} | {len(s)} | {s[f'{who}_loss_mean'].mean():.2f} | {s[f'{who}_loss_robust'].mean():.2f} "
                      f"| {(s[f'{who}_loss_mean'] < 0.05).mean():.0%} | {agree:.0%} |")
        k = g[g.known.notna()].sort_values(["known", "round", "driver_id", "lap"])
        md += ["", "Known cases:", "",
               ("| case | race | car | lap | PACE grade | team | PACE call | StratLab call "
                "| StratLab loss (pts) |"), "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        for r in k.itertuples(index=False):
            md.append(f"| {r.known} | R{r.round} | {r.driver_id} | {r.lap} | {r.grade} | {r.team} | {r.pace or '-'} "
                      f"| {r.stratlab or '-'} | {'' if np.isnan(r.stratlab_loss_mean) else f'{r.stratlab_loss_mean:+.2f}'} |")
        md.append("")
    if df["mode"].nunique() > 1:                # the same points, both StratLab modes, side by side
        md += ["## Side by side (own-lap matching, points with both StratLab modes)", "",
               "| case | race | car | lap | PACE grade | team | PACE | PACE live | StratLab no-LLM | StratLab LLM |",
               "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
        own = df[(df.match == "own") & df.team_info.isna()]
        w = own.pivot_table(index=["round", "driver_id", "lap"], columns="mode", values="stratlab", aggfunc="first")
        wl = own.set_index(["round", "driver_id", "lap", "mode"]).stratlab_loss_mean.unstack("mode").reindex(w.index)
        base = own.drop_duplicates(["round", "driver_id", "lap"]).set_index(["round", "driver_id", "lap"])
        for key in w.dropna().index:
            b = base.loc[key]

            def cell(m, key=key):
                lv = wl.loc[key].get(m, np.nan)
                return f"{w.loc[key, m]}" + ("" if np.isnan(lv) else f" ({lv:+.2f})")
            pl = "" if np.isnan(b.pace_loss_mean) else f" ({b.pace_loss_mean:+.2f})"
            tl = "" if np.isnan(b.team_loss_mean) else f" ({b.team_loss_mean:+.2f})"
            ll = "" if np.isnan(b.pace_live_loss_mean) else f" ({b.pace_live_loss_mean:+.2f})"
            md.append(f"| {b.known or ''} | R{key[0]} | {key[1]} | {key[2]} | {b.grade} | {b.team}{tl} "
                      f"| {(b.pace or '-')}{pl if b.pace else ''} | {(b.pace_live or '-')}{ll if b.pace_live else ''} "
                      f"| {cell('nollm')} | {cell('llm')} |")
        md.append("")
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
