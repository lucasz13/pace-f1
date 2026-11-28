"""The agent's development eval set from the author's blind-review answers (D-91).

    python scripts/build_eval_set.py --year 2024

One row per answered item: the decision (race, driver, lap), what the team did,
the author's verdict, own call, confidence and notes, and where the label comes
from: batches 1, 1b and 1c are the author's independent judgement; batch 2 was
answered after reading the online research (research-assisted). Planted items
are kept and marked, since they test that a reviewer notices a call the team
never made. `field_inlap` marks an item whose blind field showed a car on its
in-lap as still running on old tyres (fixed in D-100). The frozen known-case
annotation is the final test and is not read here (D-71). Writes
data/eval/pace_eval_<year>_dev.jsonl.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from pace_f1.settings import ARTIFACT_DIR, PROJECT_ROOT, SILVER_DIR


def field_inlap(year: int, rnd: int, driver: str, lap: int) -> bool:
    """Was a car within the fact sheet's field on its in-lap at the decision (D-100)?"""
    from pace_f1.agents.factsheet import FIELD_SPAN
    from pace_f1.review.realstate import _race_laps

    L = _race_laps(year, rnd)
    at = L[L.lap_number == lap - 1].dropna(subset=["position"]).sort_values("position").reset_index(drop=True)
    if driver not in set(at.driver_id):
        return False
    i = int(at.index[at.driver_id == driver][0])
    near = at.iloc[max(0, i - FIELD_SPAN):i + FIELD_SPAN + 1]
    return bool((near.pit_in.fillna(False).astype(bool) & (near.driver_id != driver)).any())

BATCHES = {2024: {"1": ("2026-10-16", "independent"), "1b": ("2026-10-21", "independent"),
                  "1c": ("2026-10-26", "independent"), "2": ("2026-10-31", "research_assisted")},
           2025: {"1": ("2026-11-11", "independent")}}       # 2025 = held-out labels
# recheck batches: (key name, export tag); a recheck answer replaces the earlier label (D-100, D-116)
RECHECKS = {2024: [("r", "br")], 2025: [("1r", "b1r")]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2024)
    a = ap.parse_args()
    sess = pd.read_parquet(SILVER_DIR / "sessions.parquet").query("session_id == 'R' and year == @a.year")
    event = dict(zip(sess["round"], sess.event_name))
    pe = pd.read_parquet(SILVER_DIR / "pit_events.parquet").query("session_id == 'R' and year == @a.year")
    stop = {(int(r), d, int(l)): c for r, d, l, c in zip(pe["round"], pe.driver_id, pe.lap_number, pe.compound_after)}
    rows = []
    for b, (date, provenance) in BATCHES[a.year].items():
        key = json.loads((ARTIFACT_DIR / "review" / str(a.year) / "blind" / f"batch{b}_key.json").read_text())
        ans = json.loads((PROJECT_ROOT / "docs" / f"pace_v5_blind_{a.year}_b{b}_{date}.json")
                         .read_text(encoding="utf-8"))["answers"]
        for it in key["items"]:
            v = ans.get(it["id"]) or {}
            if not v.get("verdict"):
                continue
            rnd, drv, lap = int(it["round"]), it["driver_id"], int(it["lap"])
            real = stop.get((rnd, drv, lap))
            rows.append({"case_id": it["id"], "year": a.year, "round": rnd, "event": event.get(rnd), "driver": drv,
                         "lap": lap, "src": it.get("src", "main"), "kind": it["kind"],
                         "label_source": provenance, "team_call": f"PIT_{real}" if real else "STAY",
                         "author_verdict": v["verdict"], "author_call": v.get("call"),
                         "confidence": v.get("conf"), "remembered_race": v.get("remember"),
                         "notes": v.get("notes") or "", "p_audit": it.get("p_audit"),
                         "field_inlap": field_inlap(a.year, rnd, drv, lap), "rechecked": False})
    # the recheck batch (D-100): a new answer on the corrected field replaces the old label, which is kept
    for kname, tag in RECHECKS.get(a.year, []):
        rk = ARTIFACT_DIR / "review" / str(a.year) / "blind" / f"batch{kname}_key.json"
        exports = sorted((PROJECT_ROOT / "docs").glob(f"pace_v5_blind_{a.year}_{tag}_*.json"))
        if not (rk.exists() and exports):
            continue
        ans = json.loads(exports[-1].read_text(encoding="utf-8"))["answers"]
        by_id = {r["case_id"]: r for r in rows}
        for it in json.loads(rk.read_text())["items"]:
            v, r = ans.get(it["id"]) or {}, by_id.get(it["orig_id"])
            if not v.get("verdict") or r is None:
                continue
            r["first_label"] = {k: r[k] for k in ("round", "lap", "src", "author_verdict", "author_call",
                                                  "confidence", "notes")}
            rnd, drv, lap = int(it["round"]), it["driver_id"], int(it["lap"])
            real = stop.get((rnd, drv, lap))      # a recheck can move the case to the real decision (D-116)
            r.update(round=rnd, lap=lap, src=it.get("src", "main"), team_call=f"PIT_{real}" if real else "STAY",
                     field_inlap=field_inlap(a.year, rnd, drv, lap),
                     author_verdict=v["verdict"], author_call=v.get("call"), confidence=v.get("conf"),
                     notes=v.get("notes") or "", rechecked=True, recheck_id=it["id"])
    out = PROJECT_ROOT / "data" / "eval" / f"pace_eval_{a.year}_dev.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    df = pd.DataFrame(rows)
    print(f"{len(df)} labelled cases -> {out}")
    print(df.groupby(["label_source", "kind"]).size().to_string())
    print(df.author_verdict.value_counts().to_string())
    print("field showed a car on its in-lap:", ", ".join(df.case_id[df.field_inlap]) or "none")


if __name__ == "__main__":
    main()
