"""PACE on the ten most-criticised 2026 pit calls, and nothing else (no season review, no AI).

    python scripts/top10_2026.py

For each case in docs/top10_2026_cases.json: the full evaluation at the fixed lap (every model version
and rival response, no early stop), the confirmation if the loss is at least 1 point in every version,
and the live pit-wall advice for that lap. Labels follow docs/top10_2026_protocol.md. Writes
artifacts/review/2026_top10/case_<rank>_<driver>.json (resumes) and top10.json.
"""

from __future__ import annotations

import json
import os
import time
import warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")

import pandas as pd

from pace_f1.settings import ARTIFACT_DIR, PROJECT_ROOT

OUT = ARTIFACT_DIR / "review" / "2026_top10"
YEAR = 2026
DROP = ["d_points", "d_positions"]


def label(grade: str) -> str:
    return {"best": "agrees", "fine": "agrees", "alternative": "disagrees", "mistake": "likely mistake",
            "blunder": "likely mistake", "abstained": "not judged"}[grade]


def evaluate(ctx, c: dict, points: dict, every: dict) -> dict:
    from pace_f1.agent.verdict import DELTA, DELTA_BLUNDER, Q, _robust_e
    from pace_f1.review.card import grade, losing_share
    from pace_f1.review.live import advise
    from pace_f1.review.race import confirm_candidates, confirm_point, review_point

    key = (c["driver"], c["lap"])
    p, source = (points[key], "review point") if key in points else (every.get(key), "every-lap point")
    if p is None:
        near = sorted((k for k in every if k[0] == c["driver"] and abs(k[1] - c["lap"]) <= 3),
                      key=lambda k: abs(k[1] - c["lap"]))
        if not near:
            return {**c, "label": "not judged", "grade": "abstained", "why": "no decision point within 3 laps"}
        p, source = every[near[0]], f"nearest point, lap {near[0][1]}"
    t0 = time.time()
    arms = pd.DataFrame(review_point(ctx, p, full=True, early_stop=False))
    base = {**c, "lap_used": p.lap, "point": source, "flag": getattr(p.flag, "kind", None),
            "reasons": list(p.reasons), "team_call": str(arms.actual.iat[0])}
    if (arms.model == "abstain").all():
        out = {**base, "grade": "abstained", "label": "not judged",
               "why": str(arms.selected_note.iat[0]).removeprefix("abstained: ")}
    else:
        use = arms[arms.stage == "full"] if (arms.stage == "full").any() else arms[arms.stage == "screen"]
        level, e1, e2, confirmed, conf_rows = 0, None, None, False, []
        cand = confirm_candidates(arms)
        if len(cand):
            conf = pd.DataFrame(confirm_point(ctx, p, cand.order.iat[0]))
            stopped = bool(conf.confirm_stopped.iat[0])
            e1 = 0.0 if stopped else float(_robust_e(conf, DELTA))
            e2 = 0.0 if stopped else float(_robust_e(conf, DELTA_BLUNDER))
            confirmed = not stopped
            level = 2 if e2 >= 1 / Q else 1 if e1 >= 1 / Q else 0
            conf_rows = conf.drop(columns=DROP, errors="ignore").to_dict("records")
        loss_pts, loss_pos = float(use.loss_points.min()), float(use.loss_positions.min())
        g = grade(loss_pts, loss_pos, level, losing_share(list(zip(use.loss_points, use.loss_positions))))
        out = {**base, "grade": g, "label": label(g), "pace_call": str(use.selected.mode().iat[0]),
               "robust_loss_points": round(loss_pts, 2), "robust_loss_places": round(loss_pos, 2),
               "mean_loss_points": round(float(use.loss_points.mean()), 2),
               "versions_losing_1pt": int((use.loss_points >= 1).sum()), "versions": int(len(use)),
               "confirmed": confirmed, "e_1pt": e1, "e_2pt": e2,
               "arms": use.drop(columns=DROP, errors="ignore").to_dict("records"), "confirm": conf_rows}
    out["review_seconds"] = round(time.time() - t0, 1)
    live = every.get((p.driver_id, p.lap))
    out["live"] = advise(ctx, live) if live is not None else None
    return out


def main() -> None:
    warnings.simplefilter("ignore")
    from pace_f1.review.oracle import race_context
    from pace_f1.review.points import decision_points
    from pace_f1.review.policy import load_policy

    OUT.mkdir(parents=True, exist_ok=True)
    cases = json.loads((PROJECT_ROOT / "docs" / "top10_2026_cases.json").read_text(encoding="utf-8"))["cases"]
    policy = load_policy(YEAR)
    t0 = time.time()
    for rnd in sorted({c["round"] for c in cases}):
        todo = [c for c in cases if c["round"] == rnd
                and not (OUT / f"case_{c['rank']:02d}_{c['driver']}.json").exists()]
        if not todo:
            continue
        ctx = race_context(YEAR, rnd, policy)
        points = {(p.driver_id, p.lap): p
                  for p in decision_points(ctx.year, ctx.rnd, ctx.real, ctx.ids, ctx.race.total_laps)}
        every = {(p.driver_id, p.lap): p
                 for p in decision_points(ctx.year, ctx.rnd, ctx.real, ctx.ids, ctx.race.total_laps, every_lap=True)}
        for c in todo:
            try:
                r = evaluate(ctx, c, points, every)
            except Exception as exc:  # noqa: BLE001 - reported per case, never hidden
                print(f"CASE FAILED {c['race']} {c['driver']}: {type(exc).__name__}: {exc}", flush=True)
                continue
            (OUT / f"case_{c['rank']:02d}_{c['driver']}.json").write_text(json.dumps(r, indent=1, default=str),
                                                                          encoding="utf-8")
            print(f"CASE {c['rank']} {c['race']} {c['driver']} L{r.get('lap_used')}: {r['label']} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    done = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(OUT.glob("case_*.json"))]
    (OUT / "top10.json").write_text(json.dumps(done, indent=1, default=str), encoding="utf-8")
    print(f"TOP10 DONE {len(done)}/{len(cases)} cases, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
