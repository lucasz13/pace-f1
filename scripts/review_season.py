"""Run the review engine over every dry race of a season (plan §2, S1/S2).

    python scripts/review_season.py --year 2024 [--rounds 5,7] [--workers 2] [--min-free-gb 2] [--redo]

One process per race. Writes artifacts/review/<year>/arms_R<rr>.parquet (every
screen and full arm) and points_R<rr>.parquet (one row per decision point).
Known cases are NOT removed here: this is the reviewer's output, and V1 reads
it. Development summaries must go through `review.known.mask_known` (D-71).
Sealed races (2026 R12+) are refused by `race_context`. Rounds whose
points_R<rr>.parquet already exists are skipped, so an interrupted run resumes
where it stopped; --redo runs them again.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings

from pace_f1.settings import ARTIFACT_DIR


def _one(args):
    year, rnd = args
    warnings.simplefilter("ignore")
    import os
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"            # one core per race; set before numpy/sklearn load
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    from pace_f1.review.oracle import race_context
    from pace_f1.review.policy import load_policy
    from pace_f1.review.race import review_race

    out = ARTIFACT_DIR / "review" / str(year)
    out.mkdir(parents=True, exist_ok=True)
    t = time.time()
    try:
        ctx = race_context(year, rnd, load_policy(year))
    except (ValueError, KeyError, IndexError) as exc:
        return f"R{rnd:02d} skipped: {exc}"
    arms, pts = review_race(ctx, log=lambda m: print(m, flush=True))
    arms.to_parquet(out / f"arms_R{rnd:02d}.parquet", index=False)
    pts.to_parquet(out / f"points_R{rnd:02d}.parquet", index=False)
    full = int(pts.reviewed_full.sum()) if len(pts) else 0
    return f"R{rnd:02d}: {len(pts)} points, {full} full, {time.time() - t:.0f}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--rounds", type=str, default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--min-free-gb", type=float, default=2.0,
                    help="start another race only with this much RAM free (the first always starts)")
    ap.add_argument("--stagger-s", type=float, default=120.0,
                    help="seconds between race starts, so a loading worker's peak shows in free RAM")
    ap.add_argument("--redo", action="store_true", help="rerun rounds that already have output")
    a = ap.parse_args()
    import pandas as pd
    from pace_f1.settings import SILVER_DIR
    from pace_f1.review.policy import load_policy

    load_policy(a.year)          # train once before forking workers
    s = pd.read_parquet(SILVER_DIR / "sessions.parquet")
    rounds = sorted(s[(s.year == a.year) & (s.session_id == "R")]["round"].astype(int))
    if a.rounds:
        keep = {int(x) for x in a.rounds.split(",")}
        rounds = [r for r in rounds if r in keep]
    out = ARTIFACT_DIR / "review" / str(a.year)
    if not a.redo:
        done = [r for r in rounds if (out / f"points_R{r:02d}.parquet").exists()]
        from pace_f1.review.race import require_current
        for rnd in done:
            require_current(pd.read_parquet(out / f"arms_R{rnd:02d}.parquet"))
        rounds = [r for r in rounds if r not in done]
        if done:
            print(f"skipping finished rounds {done}", flush=True)
    if not rounds:
        return
    import os
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"            # inherited by the spawned workers
    from pace_f1.utils.workers import run_staggered
    dead = 0
    for msg in run_staggered(_one, [(a.year, r) for r in rounds], a.workers,
                             min_free_gb=a.min_free_gb, stagger_s=a.stagger_s):
        print(msg, flush=True)
        dead += "died without a result" in msg
    if dead:                           # a chain must not go on with a round missing (D-116)
        print(f"{dead} round(s) failed; rerun to resume", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
