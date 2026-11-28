"""Development summary of the incident decision points, known cases removed (D-71, D-79).

    python scripts/summarise_incidents.py --year 2024

Reads artifacts/review/<year>/{arms,points,curves}_inc_R*.parquet
(scripts/review_incidents.py), masks known cases, and reports: how many points,
how many reached the full review, the incident model's p, the largest robust
losses, and for each value curve where the team call's break-even p* sits
against the model p (the decisions that hinge on judging the incident).
Writes incidents_dev.md next to the inputs.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from pace_f1.review.known import mask_known
from pace_f1.settings import ARTIFACT_DIR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()
    d = ARTIFACT_DIR / "review" / str(a.year)
    load = lambda pat: [x for x in (pd.read_parquet(f) for f in sorted(d.glob(pat))) if len(x)]  # noqa: E731
    pts = mask_known(pd.concat(load("points_inc_R*.parquet"), ignore_index=True))
    cur = load("curves_inc_R*.parquet")
    cur = mask_known(pd.concat(cur, ignore_index=True)) if cur else pd.DataFrame()
    key = ["round", "driver_id", "lap"]
    md = [f"# Incident decision points {a.year} (known cases removed)", "",
          f"{len(pts)} points in {pts['round'].nunique()} races; {int(pts.reviewed_full.sum())} reached the "
          f"full review; {len(cur)} value curves.", ""]
    rows = []
    for r in cur.itertuples(index=False):
        c = json.loads(r.curve)
        ps = c["band"]["p_star_q05_50_95"]
        rows.append({"round": r.round, "driver_id": r.driver_id, "lap": r.lap, "actual": c["actual"],
                     "sim_call": max(c["actions"], key=lambda x: c["p_data"] * c["flag_points"][x]
                                     + (1 - c["p_data"]) * c["none_points"][x]),
                     "p_model": c["p_data"], "loss_at_p": c["loss_at_p_data"],
                     "p_star": None if ps is None else ps[1],
                     "never_best": c["band"]["p_star_never_best_share"],
                     "loss_p0": c["band"]["loss"][0], "loss_p1": c["band"]["loss"][-1]})
    cv = pd.DataFrame(rows)
    top = pts.sort_values("robust_loss_points", ascending=False).head(a.top)
    md += ["| round | driver | lap | team call | robust loss pts | pos | model p | p* (median) | loss if p=0 | if p=1 |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in top.itertuples(index=False):
        m = cv[(cv["round"] == r.round) & (cv.driver_id == r.driver_id) & (cv.lap == r.lap)] if len(cv) else cv
        g = m.iloc[0] if len(m) else None
        f = lambda v: "" if g is None or v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}"  # noqa: E731
        md.append(f"| {r.round} | {r.driver_id} | {r.lap} | {r.actual} | {r.robust_loss_points:+.2f} | "
                  f"{r.robust_loss_positions:+.2f} | {f(g['p_model'] if g is not None else None)} | "
                  f"{f(g['p_star'] if g is not None else None)} | {f(g['loss_p0'] if g is not None else None)} | "
                  f"{f(g['loss_p1'] if g is not None else None)} |")
    if len(cv):
        hinge = cv[(cv.loss_p0 < 0.5) & (cv.loss_p1 >= 1.0)]
        md += ["", f"Calls that hinge on the incident (team call fine if no flag comes, ≥ 1 point lost if "
                   f"one does): {len(hinge)} of {len(cv)} curves; team stayed out in "
                   f"{int((hinge.actual == 'STAY').sum())}.",
               f"Model p over curved points: median {cv.p_model.median():.2f}, "
               f"range {cv.p_model.min():.2f}–{cv.p_model.max():.2f}."]
    (d / "incidents_dev.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
