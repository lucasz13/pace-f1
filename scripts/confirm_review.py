"""Confirmation stage of a season's review (review.race, "Confirmation").

    python scripts/confirm_review.py --year 2024 [--rounds 2,5] [--workers 2] [--redo]

Reads artifacts/review/<year>/arms_R<rr>.parquet, picks the candidates
(`race.confirm_candidates`) and re-scores them on fresh worlds. Writes
confirm_R<rr>.parquet (every confirmation arm; `confirm_stopped` per row).
Rounds with a confirm file are skipped unless --redo. Known cases are not
removed here; summaries mask them (D-71).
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
        os.environ[v] = "1"
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    import pandas as pd
    from pace_f1.review.oracle import race_context
    from pace_f1.review.points import decision_points
    from pace_f1.review.policy import load_policy
    from pace_f1.review.race import confirm_candidates, confirm_point

    out = ARTIFACT_DIR / "review" / str(year)
    t = time.time()
    arms = pd.read_parquet(out / f"arms_R{rnd:02d}.parquet")
    from pace_f1.review.race import require_current
    require_current(arms)
    cand = confirm_candidates(arms)
    rows = []
    if len(cand):
        ctx = race_context(year, rnd, load_policy(year))
        pts = {(p.driver_id, p.lap): p
               for p in decision_points(ctx.year, ctx.rnd, ctx.real, ctx.ids, ctx.race.total_laps)}
        for i, c in enumerate(cand.itertuples(index=False)):
            p = pts[(c.driver_id, c.lap)]
            try:
                r = confirm_point(ctx, p, c.order)
            except Exception as exc:          # noqa: BLE001 - logged, not fatal
                print(f"  {p.key}: {type(exc).__name__}: {exc}", flush=True)
                continue
            rows += r
            # counts only: candidates may be known cases, which development must not see
            print(f"  {year} R{rnd}: {i + 1}/{len(cand)} candidates, {time.time() - t:.0f}s", flush=True)
    pd.DataFrame(rows).to_parquet(out / f"confirm_R{rnd:02d}.parquet", index=False)
    return f"R{rnd:02d}: {len(cand)} candidates, {time.time() - t:.0f}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--rounds", type=str, default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--min-free-gb", type=float, default=2.0,
                    help="start another race only with this much RAM free (the first always starts)")
    ap.add_argument("--stagger-s", type=float, default=120.0,
                    help="seconds between race starts, so a loading worker's peak shows in free RAM")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    out = ARTIFACT_DIR / "review" / str(a.year)
    rounds = sorted(int(f.stem[-2:]) for f in out.glob("arms_R*.parquet"))
    if a.rounds:
        keep = {int(x) for x in a.rounds.split(",")}
        rounds = [r for r in rounds if r in keep]
    if not a.redo:
        done = [r for r in rounds if (out / f"confirm_R{r:02d}.parquet").exists()]
        rounds = [r for r in rounds if r not in done]
        if done:
            print(f"skipping confirmed rounds {done}", flush=True)
    if not rounds:
        return
    import os
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    from pace_f1.review.policy import load_policy
    load_policy(a.year)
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
