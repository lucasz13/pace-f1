"""Review the telemetry-incident decision points of a season (D-78/D-79).

    python scripts/review_incidents.py --year 2024 [--rounds 2,5] [--workers 2] [--redo]

The points are those `decision_points(..., incidents=True)` gives an INCIDENT
flag: new (car, lap) points, and existing points that had no flag before. Each
is reviewed as any other point (screen, then the full arms), and every point
that reaches the full review also gets its value curve over p (snapshot model,
C-typ). Writes artifacts/review/<year>/arms_inc_R<rr>.parquet,
points_inc_R<rr>.parquet and curves_inc_R<rr>.parquet. The season's main
output is left untouched. Known cases are not removed here (the reviewer's
output); development summaries mask them (D-71).
"""

from __future__ import annotations

import argparse
import json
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
    from pace_f1.review.oracle import decision_world, race_context, value_curve
    from pace_f1.review.points import decision_points
    from pace_f1.review.policy import load_policy
    from pace_f1.review.race import _abstain_row, review_point, scored_cars, summarise

    out = ARTIFACT_DIR / "review" / str(year)
    t = time.time()
    try:
        ctx = race_context(year, rnd, load_policy(year))
    except (ValueError, KeyError, IndexError) as exc:
        return f"R{rnd:02d} skipped: {exc}"
    pts = [p for p in decision_points(ctx.year, ctx.rnd, ctx.real, ctx.ids, ctx.race.total_laps, incidents=True)
           if p.flag is not None and p.flag.kind == "INCIDENT"]
    rows, curves = [], []
    for p in pts:
        try:
            r = review_point(ctx, p)
            if any(x["stage"] == "full" for x in r):
                dw = decision_world(ctx, p.lap, p.flag)
                vc = value_curve(dw, p.driver_id, team=len(scored_cars(ctx, p)) > 1)
                curves.append({"year": year, "round": rnd, "driver_id": p.driver_id, "lap": p.lap,
                               "curve": json.dumps(vc.to_dict() | {"band": vc.band()}, default=float)})
            rows += r
        except Exception as exc:          # noqa: BLE001
            print(f"  {p.key}: {type(exc).__name__}: {exc}", flush=True)
            rows.append(_abstain_row(ctx, p, f"{type(exc).__name__}: {exc}"))
    arms = pd.DataFrame(rows)
    arms.to_parquet(out / f"arms_inc_R{rnd:02d}.parquet", index=False)
    (summarise(arms) if len(arms) else pd.DataFrame()).to_parquet(out / f"points_inc_R{rnd:02d}.parquet", index=False)
    pd.DataFrame(curves).to_parquet(out / f"curves_inc_R{rnd:02d}.parquet", index=False)
    full = len(curves)
    return f"R{rnd:02d}: {len(pts)} incident points, {full} full, {time.time() - t:.0f}s"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--rounds", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--min-free-gb", type=float, default=2.0,
                    help="start another race only with this much RAM free (the first always starts)")
    ap.add_argument("--stagger-s", type=float, default=120.0,
                    help="seconds between race starts, so a loading worker's peak shows in free RAM")
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    import pandas as pd
    from pace_f1.review.policy import load_policy
    from pace_f1.settings import SILVER_DIR

    load_policy(a.year)
    s = pd.read_parquet(SILVER_DIR / "sessions.parquet")
    rounds = sorted(s[(s.year == a.year) & (s.session_id == "R")]["round"].astype(int))
    if a.rounds:
        keep = {int(x) for x in a.rounds.split(",")}
        rounds = [r for r in rounds if r in keep]
    out = ARTIFACT_DIR / "review" / str(a.year)
    if not a.redo:
        rounds = [r for r in rounds if not (out / f"points_inc_R{r:02d}.parquet").exists()]
    import os
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    print(f"{len(rounds)} rounds", flush=True)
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
