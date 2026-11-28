"""Every 2026 Ferrari stop through the decision map, to find a call PACE fixes. Local simulator only, no API.

    python scripts/ferrari_scan_2026.py          # resumes: skips (round, driver, stop) already in the output

For each real stop of LEC and HAM: move it to every lap and tyre (best_decision, hindsight, race fit, 128 worlds),
and write one line per stop to artifacts/review/2026_ferrari_scan/scan.jsonl with the best plan, its gain over
the team's plan, and the team's simulated against real points (how far to trust the race).
"""

from __future__ import annotations

import json
import os
import time
import traceback
import warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")

import pandas as pd

from pace_f1.settings import ARTIFACT_DIR, SILVER_DIR

OUT = ARTIFACT_DIR / "review" / "2026_ferrari_scan"
DRIVERS = ("LEC", "HAM")


def stops() -> list[tuple[int, str, int]]:
    L = pd.read_parquet(SILVER_DIR / "laps.parquet")
    L = L[(L.year == 2026) & (L.session_id == "R") & L.driver_id.isin(DRIVERS)]
    out = []
    for (r, d), g in L.groupby(["round", "driver_id"]):
        if g.compound.isin(["INTERMEDIATE", "WET"]).any():
            continue                                   # wet races: the map is for dry calls
        for s in g.dropna(subset=["pit_in_session_s"]).lap_number:
            if 3 <= s <= g.lap_number.max() - 3:
                out.append((int(r), d, int(s)))
    return out


def main() -> None:
    warnings.simplefilter("ignore")
    from pace_f1.review.decision_map import best_decision
    from pace_f1.review.oracle import race_context
    from pace_f1.review.policy import load_policy

    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "scan.jsonl"
    done = set()
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["round"], r["driver"], r["stop"]))
    todo = [s for s in stops() if s not in done]
    print(f"{len(todo)} stops to map", flush=True)
    ctxs = {}
    for rnd, drv, stop in todo:
        t0 = time.time()
        try:
            if rnd not in ctxs:
                ctxs.clear()
                ctxs[rnd] = race_context(2026, rnd, load_policy(2026))
            ctx = ctxs[rnd]
            r = best_decision(ctx, drv, stop, n=128)
            b = r["best"]
            team = next(x for x in r["team_baselines"] if x["from_lap"] == b["from_lap"])
            row = {"round": rnd, "driver": drv, "stop": stop, "best": b, "team_points": team["team_points"],
                   "real_points": r["real_points"], "by_lap": r["best_by_stop_lap"], "limit": r["limit"],
                   "seconds": r["seconds"]}
        except Exception as e:                         # report and go on
            traceback.print_exc()
            row = {"round": rnd, "driver": drv, "stop": stop, "error": repr(e)}
        with f.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")
        b = row.get("best")
        print(f"[{rnd} {drv} L{stop}] " + (f"best {b['plan']} {b['gain']:+.2f} pts; team sim {row['team_points']:.1f}"
              f" real {row['real_points']}" if b else row["error"]) + f" ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
