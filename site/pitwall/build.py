"""Build pitwall.html from the template: Qatar 2025 NOR lap data, running order, figures.

Run with the pace repo's Python from the repo root:  python <this file>
Uses the live rerun (artifacts/bench/live) when it covers the race, else the first run (live_v1).
"""
import base64
import json
import os
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent          # site/pitwall/: template, tower data; writes pitwall.html here
REPO = Path(__file__).resolve().parents[2]
_SL_ROOT = Path(os.environ.get("STRATLAB_DIR", "../F1-StratLab"))
RUNS = _SL_ROOT / "pace_compare" / "runs"
SL_LAPS = _SL_ROOT / "data" / "raw" / "2025" / "Lusail" / "laps.parquet"


def jl(f):
    return [json.loads(x) for x in Path(f).read_text(encoding="utf-8").splitlines() if x.strip()]


new = REPO / "artifacts/bench/live/2025_R23_NOR.jsonl"
src = new if new.exists() and len(jl(new)) >= 50 else REPO / "artifacts/bench/live_v1/2025_R23_NOR.jsonl"
live = {r["lap"]: r for r in jl(src)}
sl = {m: {r["lap_state_lap"]: r for r in jl(RUNS / f"R23_NOR_{m}.jsonl")} for m in ("llm", "nollm")}
laps = pd.read_parquet(SL_LAPS)
me = laps[laps.Driver == "NOR"].set_index("LapNumber")
stops = sorted(int(x) for x in me.index[me.PitInTime.notna()])


def slrec(m, k):
    x = sl[m].get(k)
    if not x:
        return None
    rec = x["recommendation"]
    why = (rec.get("reasoning") or "").replace("\ufffd", "'")
    return {"action": rec.get("action"), "target": rec.get("pit_lap_target"), "tyre": rec.get("compound_next"),
            "why": why[:260] + ("…" if len(why) > 260 else "")}


rows = []
for k in range(1, 58):
    r = me.loc[k] if k in me.index else None
    st = str(sl["nollm"].get(k, {}).get("track_status") or "")
    lv = live.get(k, {})
    rows.append({"lap": k, "pos": None if r is None or pd.isna(r.Position) else int(r.Position),
                 "tyre": None if r is None else str(r.Compound),
                 "age": None if r is None or pd.isna(r.TyreLife) else int(r.TyreLife),
                 "flag": "SC" if "4" in st else ("VSC" if ("6" in st or "7" in st) else None),
                 "teamStop": k in stops,
                 "pace": None if not lv else {
                     "call": lv.get("call"), "decision": lv.get("decision"), "points": lv.get("key_points", []),
                     "window": lv.get("window_stop_laps", []), "best": lv.get("best_stop_lap"),
                     "forced": lv.get("forced", False), "traffic": lv.get("traffic", {}),
                     "ranked": [{"option": o["option"], "o": o["option"], "loss": o["loss_vs_best"], "se": o["se"],
                                 "points": o["points"], "places": o.get("places")} for o in lv.get("ranked", [])]},
                 "llm": slrec("llm", k), "nollm": slrec("nollm", k)})
data = {"race": "Qatar 2025", "driver": "NOR", "laps": 57, "teamStops": stops, "rows": rows, "source": src.parent.name}

t = (HERE / "pitwall.template.html").read_text(encoding="utf-8")
t = t.replace("__DATA__", json.dumps(data, ensure_ascii=False))
t = t.replace("__TOWER__", (HERE / "qatar_tower.json").read_text(encoding="utf-8"))
for n in ("compare", "sc_timing", "window", "live_qatar"):
    b = base64.b64encode((REPO / "paper/figures" / f"{n}.png").read_bytes()).decode()
    t = t.replace(f"__IMG_{n}__", "data:image/png;base64," + b)
assert "__" not in t.split("<script>")[1].split("</script>")[0].replace("__proto__", ""), "placeholder left"
(HERE / "pitwall.html").write_text(t, encoding="utf-8")
print("built from", src, "laps with places:", sum(1 for r in rows if r["pace"] and any(o["places"] is not None for o in r["pace"]["ranked"])))
