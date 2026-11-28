"""Replay races lap by lap and record PACE's live pit call on every lap (D-112).

    python scripts/live_replay.py 2025 23:NOR 23:PIA 4:ANT ...
    python scripts/live_replay.py 2025 --stratlab-cases          # the 15 cases of the StratLab comparison
    python scripts/live_replay.py 2025 23:NOR --laps 5-12 --n 64

Writes artifacts/bench/live/<year>_R<rr>_<DRV>.jsonl, one record per lap
(see pace_f1.review.live.advise). Resumes: laps already in the file are skipped.
"""

import argparse
import json
import sys
import time
import warnings

warnings.filterwarnings("ignore")

from pace_f1.review.live import FAST_MODELS, FAST_N, advise, live_points
from pace_f1.review.oracle import race_context
from pace_f1.review.policy import load_policy
from pace_f1.settings import ARTIFACT_DIR

STRATLAB_CASES = ["4:ANT", "4:NOR", "6:ALB", "7:PIA", "9:VER", "10:BEA", "14:NOR", "21:ALB", "21:VER", "21:PIA",
                  "22:HAM", "23:PIA", "23:NOR", "23:VER", "24:RUS"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("year", type=int)
    ap.add_argument("cases", nargs="*", help="round:DRIVER")
    ap.add_argument("--stratlab-cases", action="store_true")
    ap.add_argument("--laps", help="a-b (default: every lap)")
    ap.add_argument("--n", type=int, default=FAST_N)
    a = ap.parse_args()
    cases = a.cases + (STRATLAB_CASES if a.stratlab_cases else [])
    out_dir = ARTIFACT_DIR / "bench" / "live"
    out_dir.mkdir(parents=True, exist_ok=True)
    by_round: dict[int, list[str]] = {}
    for c in cases:
        r, d = c.split(":")
        by_round.setdefault(int(r), []).append(d)
    policy = load_policy(a.year)
    for rnd, drivers in by_round.items():
        ctx = race_context(a.year, rnd, policy)
        laps = None
        if a.laps:
            lo, hi = (int(x) for x in a.laps.split("-"))
            laps = range(lo, hi + 1)
        for drv in drivers:
            out = out_dir / f"{a.year}_R{rnd:02d}_{drv}.jsonl"
            done = set()
            if out.exists():
                done = {json.loads(x)["lap"] for x in out.read_text(encoding="utf-8").splitlines() if x.strip()}
            pts = live_points(ctx, drv)              # every lap, minus wet, red-flag and retired laps
            t0 = time.time()
            for k in sorted(pts):
                if k in done or (laps is not None and k not in laps):
                    continue
                rec = advise(ctx, pts[k], n=a.n, models=FAST_MODELS)
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, default=str) + "\n")
                print(f"R{rnd} {drv} L{k}: {rec['call']} ({rec['seconds']} s)", flush=True)
            print(f"=== R{rnd} {drv} done in {time.time() - t0:.0f} s", flush=True)
    print("=== all done", flush=True)


if __name__ == "__main__":
    sys.exit(main())
