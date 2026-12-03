"""When to pit: PACE's live advice next to F1 StratLab, lap by lap (D-112).

    python scripts/bench_when_to_pit.py --runs <path/to/F1-StratLab>/pace_compare/runs

Reads PACE's live replay (`artifacts/bench/live/<year>_R<rr>_<DRV>.jsonl`, from
`scripts/live_replay.py`) and StratLab's per-lap runs (`R<rr>_<DRV>_<mode>.jsonl`).
Three tables, none scored by our simulator:

1. Flags: under each SC/VSC, the first lap each one calls a stop, next to the
   team's real stop. Under a flag the cheap stop is only there while it runs.
2. Plan stability on green laps: how far the planned next-stop lap moves from
   one lap to the next. A plan that jumps around is hard to act on.
3. Plan vs the real stop: on green laps up to 10 laps before the team's next
   real stop, the gap between the planned stop lap and that stop. Agreement with
   the team, not quality: teams make mistakes.

StratLab's "planned stop" is its `pit_lap_target`; PACE's is the best option's
stop lap (none when "no stop in the window" is best). Lap matching follows the
StratLab comparison's `own` rule (our lap k <- its state k), which favours it.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from pace_f1.review.team_info import team_info_at
from pace_f1.settings import ARTIFACT_DIR

YEAR = 2025
GP = {4: "Sakhir", 6: "Miami_Gardens", 7: "Imola", 9: "Barcelona", 10: "Montréal", 14: "Budapest",
      21: "São_Paulo", 22: "Las_Vegas", 23: "Lusail", 24: "Yas_Island"}
PIT_ACTIONS = ("PIT_NOW", "UNDERCUT")


def _jsonl(f: Path) -> list[dict]:
    return [json.loads(x) for x in f.read_text(encoding="utf-8").splitlines() if x.strip()] if f.exists() else []


def load_case(runs: Path, stratlab_data: Path, rnd: int, drv: str) -> pd.DataFrame | None:
    live = {r["lap"]: r for r in _jsonl(ARTIFACT_DIR / "bench" / "live" / f"{YEAR}_R{rnd:02d}_{drv}.jsonl")}
    if not live:
        return None
    sl = {m: {r["lap_state_lap"]: r for r in _jsonl(runs / f"R{rnd:02d}_{drv}_{m}.jsonl")} for m in ("nollm", "llm")}
    laps = pd.read_parquet(stratlab_data / "raw" / str(YEAR) / GP[rnd] / "laps.parquet")
    me = laps[laps.Driver == drv]
    stops = sorted(int(x) for x in me.loc[me.PitInTime.notna(), "LapNumber"])
    rows = []
    for k in sorted(set(live) | set(sl["llm"]) | set(sl["nollm"])):
        st = str((sl["nollm"].get(k) or sl["llm"].get(k) or {}).get("track_status") or "")
        lv = live.get(k) or {}
        row = {"round": rnd, "driver": drv, "lap": k, "status": st,
               "neutral": any(c in st for c in "467"),
               "team_next_stop": next((s for s in stops if s >= k), None), "team_stops_now": k in stops,
               "pace_call": lv.get("call"), "pace_plan": lv.get("best_stop_lap") if lv.get("call") else None,
               "pace_flag": lv.get("flag_kind")}
        for m in ("nollm", "llm"):
            rec = (sl[m].get(k) or {}).get("recommendation") or {}
            row[f"{m}_pits"] = str(rec.get("action") or "").upper() in PIT_ACTIONS if rec else None
            row[f"{m}_plan"] = rec.get("pit_lap_target")
        rows.append(row)
    return pd.DataFrame(rows)


def flags_table(d: pd.DataFrame) -> list[dict]:
    out = []
    for (rnd, drv), g in d.groupby(["round", "driver"]):
        g = g.sort_values("lap")
        ep, cur = [], None
        for r in g.itertuples(index=False):
            if r.neutral and cur is None:
                cur = [r.lap, r.lap, "4" in r.status]
            elif r.neutral:
                cur[1] = r.lap
                cur[2] = cur[2] or "4" in r.status
            elif cur:
                ep.append(cur)
                cur = None
        if cur:
            ep.append(cur)
        for a, b, sc in ep:
            w = g[g.lap.between(a, b + 1)]

            def first(col, w=w):
                hit = w[w[col].eq(True)]               # None means no record
                return int(hit.lap.iat[0]) if len(hit) else None
            team = w[w.team_stops_now]
            tl = int(team.lap.iat[0]) if len(team) else None
            ti = team_info_at(YEAR, int(rnd), drv, tl) if tl else []
            out.append({"race": f"R{rnd}", "car": drv, "flag": f"{'SC' if sc else 'VSC'} L{a}-{b}",
                        "team": (f"{tl} ({ti[0]['kind']}, team info)" if ti else tl) if tl else None,
                        "pace_live": next((int(r.lap) for r in w.itertuples() if str(r.pace_call).startswith("PIT_")), None),
                        "stratlab_nollm": first("nollm_pits"), "stratlab_llm": first("llm_pits")})
    return out


def stability(d: pd.DataFrame) -> dict:
    """Mean |change| of the planned stop lap between consecutive green laps (both laps planned)."""
    res = {}
    for col in ("pace_plan", "nollm_plan", "llm_plan"):
        ch = []
        for _, g in d[~d.neutral].sort_values("lap").groupby(["round", "driver"]):
            v = g.set_index("lap")[col].astype(float)
            prev = v.shift(1)
            ok = v.notna() & prev.notna() & (v.index.to_series().diff() == 1)
            ch += list((v[ok] - prev[ok]).abs())
        res[col] = {"pairs": len(ch), "mean_abs_change_laps": round(float(np.mean(ch)), 2) if ch else None,
                    "share_unchanged": round(float(np.mean(np.array(ch) == 0)), 2) if ch else None}
    return res


def vs_team(d: pd.DataFrame) -> dict:
    g = d[~d.neutral & d.team_next_stop.notna() & ((d.team_next_stop - d.lap) <= 10)]
    res = {}
    for col in ("pace_plan", "nollm_plan", "llm_plan"):
        x = g[g[col].notna()]
        e = (x[col].astype(float) - x.team_next_stop.astype(float))
        res[col] = {"laps": len(x), "median_abs_gap_laps": round(float(e.abs().median()), 1) if len(x) else None,
                    "within_2_laps": round(float((e.abs() <= 2).mean()), 2) if len(x) else None,
                    "mean_signed_gap_laps": round(float(e.mean()), 1) if len(x) else None}
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--stratlab-data", default=os.environ.get("STRATLAB_DATA", "F1-StratLab/data"))
    a = ap.parse_args()
    runs, data = Path(a.runs), Path(a.stratlab_data)
    frames = []
    for f in sorted((ARTIFACT_DIR / "bench" / "live").glob(f"{YEAR}_R*_*.jsonl")):
        _, r, drv = f.stem.split("_")
        c = load_case(runs, data, int(r[1:]), drv)
        if c is not None:
            frames.append(c)
    d = pd.concat(frames, ignore_index=True)
    out = ARTIFACT_DIR / "bench" / "when_to_pit_2025"
    out.mkdir(parents=True, exist_ok=True)
    d.to_json(out / "laps.jsonl", orient="records", lines=True)
    fl = pd.DataFrame(flags_table(d))
    st, vt = stability(d), vs_team(d)
    names = {"pace_plan": "PACE live", "nollm_plan": "StratLab no-LLM", "llm_plan": "StratLab LLM"}
    md = ["# When to pit: PACE live vs F1 StratLab, 2025", "",
          f"{d.groupby(['round', 'driver']).ngroups} race-car cases, {len(d)} laps.", "",
          "## 1. First lap each calls a stop under a SC/VSC", "",
          "| race | car | flag | team stopped | PACE live | StratLab no-LLM | StratLab LLM |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in fl.itertuples(index=False):
        f = (lambda x: "-" if x is None or (isinstance(x, float) and np.isnan(x)) else str(int(x)))
        md.append(f"| {r.race} | {r.car} | {r.flag} | {r.team if isinstance(r.team, str) else f(r.team)} "
                  f"| {f(r.pace_live)} | {f(r.stratlab_nollm)} "
                  f"| {f(r.stratlab_llm)} |")
    md += ["", "## 2. Plan stability on green laps (planned next-stop lap, lap to lap)", "",
           "| who | lap pairs | mean change (laps) | unchanged |", "| --- | --- | --- | --- |"]
    for k, v in st.items():
        md.append(f"| {names[k]} | {v['pairs']} | {v['mean_abs_change_laps']} | {v['share_unchanged']} |")
    md += ["", "## 3. Planned stop vs the team's real next stop (green, within 10 laps of it)", "",
           "Agreement with the team, not quality.", "",
           "| who | laps | median gap (laps) | within 2 laps | mean signed gap (laps) |",
           "| --- | --- | --- | --- | --- |"]
    for k, v in vt.items():
        md.append(f"| {names[k]} | {v['laps']} | {v['median_abs_gap_laps']} | {v['within_2_laps']} "
                  f"| {v['mean_signed_gap_laps']} |")
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
