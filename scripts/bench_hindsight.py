"""E1 baseline: a post-race re-simulation of each call, in the style of Heilmeier (2022) (D-105).

    python scripts/bench_hindsight.py --year 2024 [--sample 200] [--review-dir DIR]

The same engine as the review, but fitted with hindsight: the season fit's pace
and wear (which have seen every lap of the race, including laps after the call),
the race's whole-race stop cost, and the rivals' real later plans. Safety cars
are still drawn at random, except one already out at the call. The team's own
later plan continues each option. The loss of the team's call is what a
post-race re-simulation would report.

Points: every dev eval case, plus a uniform random sample of the season's other
judged points (seeded). Resumable: rows already in the output are skipped.
Writes artifacts/bench/hindsight_<year>.jsonl, which `bench_graders.py` reads.
Each point costs about 10-30 s of CPU.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from pace_f1.settings import ARTIFACT_DIR, PROJECT_ROOT

N_HINDSIGHT = (64, 128)


def hindsight_loss(ctx, p, arms: pd.DataFrame) -> dict:
    from pace_f1.review.oracle import decision_world, evaluate_arm, world_set
    from pace_f1.review.snapshot_pace import (
        ENGINE_REJOIN_CORRECTION_S,
        PIT_PRIOR_BIAS_S,
        observed_pit_losses,
        pit_loss_posterior,
    )

    use = arms[arms.stage == "full"] if (arms.stage == "full").any() else arms[arms.stage == "screen"]
    scored = use.scored.iat[0].split("+")
    dw = decision_world(ctx, p.lap, p.flag)
    pit_all, _ = pit_loss_posterior(ctx.race.pit_loss_mean_s - PIT_PRIOR_BIAS_S,
                                    observed_pit_losses(ctx.year, ctx.rnd, ctx.race.total_laps))
    dw_h = dataclasses.replace(dw, models={"hindsight": dataclasses.replace(
        ctx.race, max_stint=dw.models["snapshot"].max_stint, pit_loss_mean_s=pit_all - ENGINE_REJOIN_CORRECTION_S)})
    sel = world_set(ctx.race, N_HINDSIGHT[0], p.key + "_hind_select", p.flag, ctx.year)
    sco = world_set(ctx.race, N_HINDSIGHT[1], p.key + "_hind_score", p.flag, ctx.year)
    h = evaluate_arm(dw_h, p.driver_id, "hindsight", "own", sel, sco, scored, rivals="real")
    return {"selected": h.selected, "note": h.selected_note, "loss_points": h.loss_points.get("mean", 0.0),
            "loss_positions": h.loss_positions.get("mean", 0.0)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--sample", type=int, default=200)
    ap.add_argument("--seed", type=int, default=105)
    ap.add_argument("--review-dir", default=None)
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    from pace_f1.review.oracle import race_context
    from pace_f1.review.points import decision_points
    from pace_f1.review.policy import load_policy

    rd = Path(a.review_dir) if a.review_dir else ARTIFACT_DIR / "review" / str(a.year)
    V = pd.read_json(rd / "verdicts.jsonl", lines=True)
    V = V[(V.src == "main") & (V.grade != "abstained")]
    key = ["round", "driver_id", "lap"]
    cf = PROJECT_ROOT / "data" / "eval" / f"pace_eval_{a.year}_dev.jsonl"
    dev = {(c["round"], c["driver"], c["lap"]) for c in map(json.loads, cf.read_text(encoding="utf-8").splitlines())
           if c.get("src", "main") == "main" and c.get("kind") != "planted"} if cf.exists() else set()
    allk = [tuple(x) for x in V[key].itertuples(index=False)]
    rest = [k for k in allk if k not in dev]
    rng = np.random.default_rng(a.seed)
    pick = [k for k in allk if k in dev] + [rest[i] for i in rng.choice(len(rest), min(a.sample, len(rest)), replace=False)]
    out = ARTIFACT_DIR / "bench" / f"hindsight_{a.year}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["round"], r["driver_id"], r["lap"]) for r in map(json.loads, out.read_text().splitlines())} \
        if out.exists() else set()
    todo = sorted(k for k in pick if k not in done)
    print(f"{len(pick)} points ({len(dev)} dev), {len(todo)} to run", flush=True)
    policy, ctxs, pts, arms = load_policy(a.year), {}, {}, {}
    with out.open("a", encoding="utf-8") as fh:
        for n, (rnd, drv, lap) in enumerate(todo, 1):
            t = time.time()
            if rnd not in ctxs:
                ctxs.clear(), pts.clear()            # one race in memory at a time
                ctxs[rnd] = race_context(a.year, rnd, policy)
                c = ctxs[rnd]
                pts[rnd] = {(p.driver_id, p.lap): p for p in decision_points(a.year, rnd, c.real, c.ids,
                                                                              c.race.total_laps)}
                arms = pd.read_parquet(rd / f"arms_R{rnd:02d}.parquet")
            p = pts[rnd].get((drv, lap))
            g = arms[(arms.driver_id == drv) & (arms.lap == lap)]
            if p is None or g.empty:
                continue
            try:
                h = hindsight_loss(ctxs[rnd], p, g)
            except (ValueError, KeyError, IndexError) as e:   # report and go on; a rerun retries it
                print(f"  {rnd} {drv} L{lap}: {type(e).__name__}: {e}", flush=True)
                continue
            fh.write(json.dumps({"round": rnd, "driver_id": drv, "lap": lap, "dev": (rnd, drv, lap) in dev, **h}) + "\n")
            fh.flush()
            print(f"  {n}/{len(todo)} R{rnd} {drv} L{lap}: hindsight loss {h['loss_points']:+.2f} "
                  f"({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
