"""Development summary of a season's review output, known cases removed (D-71).

    python scripts/summarise_review.py --year 2024 [--q 0.05,0.1,0.2]

Reads artifacts/review/<year>/arms_R*.parquet. Every (race, driver) in the
frozen known-case set is dropped first (`review.known.mask_known`), together
with team-scored rows that include one, so development never sees them.

For a grid of thresholds δ in championship points (D-110: places are reported, never
tested):
* each arm's points e-value is recomputed from its stored per-world differences;
* the point's e-value comes from the confirmation stage when confirm_R*.parquet
  exist (review.race, "Confirmation"): min over its confirmation arms, 0 if it
  stopped early. Without them (a run still in progress) it is the minimum over
  the full arms, for orientation only;
* e-BH runs over the confirmation candidates at each q (D-109; review.race,
  "Sequential confirmation and the test family") whose full review loses at
  least 1 point on every arm (D-110); a point outside that family is not flagged. Without a confirmation stage it runs over every point.

Forced stops and screens (D-82, `review.constraints`): points serving a stop-go or
drive-through are not decisions and leave the pool before e-BH; a flag whose
screens fire (collision, contact, spin or damage flag naming the car around the
call; a later retirement) is withheld and listed apart.

The same test is also run on the unmasked season (known cases kept) at the
mistake and blunder δ, and only its flag lists are stored, under "final": that
is the frozen reviewer's output the locked verdicts use (agent.verdict). Nothing
about it is printed.

Reports flag counts, the flag rate per decision point (D-73: at most 2% on the
prospective set) and the top flags. Writes summary_dev.json and summary_dev.md.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from pace_f1.review import stats
from pace_f1.review.known import mask_known
from pace_f1.settings import ARTIFACT_DIR

DELTAS = (1.0, 2.0, 3.0, 5.0)
FINAL_DELTAS = (1.0, 2.0)          # mistake and blunder δ (review.card, D-109)
KEY = ["year", "round", "driver_id", "lap"]
FAMILY_POINTS = 1.0               # a candidate enters the test if every full arm loses this much (D-110)


def points_family(full: pd.DataFrame, conf: pd.DataFrame) -> set:
    """Confirmation candidates whose full review loses FAMILY_POINTS on every arm.

    Chosen on the full review's worlds, independent of the confirmation's, so the
    confirmation e-values stay valid given the family (review.race).
    """
    lp = full.groupby(KEY).loss_points.min()
    keep = set(lp[lp >= FAMILY_POINTS].index)
    return keep & set(conf.groupby(KEY).groups)


def decision_pool(arms: pd.DataFrame, year: int) -> tuple[pd.DataFrame, int]:
    """One row per decision point (screen stage), penalty-serving points removed."""
    from pace_f1.review.constraints import penalty_laps
    pts = arms[arms.stage == "screen"][KEY + ["reasons", "flag", "scored", "actual", "selected",
                                               "loss_points", "loss_positions"]].reset_index(drop=True)
    forced = [r["lap"] in penalty_laps(year, int(r["round"])).get(r["driver_id"], set())
              for _, r in pts.iterrows()]
    return pts[[not f for f in forced]].reset_index(drop=True), int(sum(forced))


def point_evalues(src: pd.DataFrame, stage: str, delta: float) -> dict:
    """Robust points e-value per point at δ: min over its arms, 0 for a stopped confirmation (D-110)."""
    e = {}
    for k, g in src.groupby(KEY):
        if stage == "confirm" and bool(g.confirm_stopped.iloc[0]):
            e[k] = 0.0
            continue
        es = []
        for r in g.itertuples(index=False):
            dp = np.array(json.loads(r.d_points))
            es.append(1.0 if dp.size == 0 else stats.betting_evalue(dp, delta, r.bound_points))
        e[k] = stats.robust_evalue(es)
    return e


def flag_points(pts: pd.DataFrame, e: dict, family: set | None, q: float, year: int):
    """e-BH at level q over the family (None: every point); returns (e array, rejections, family size)."""
    keys = [tuple(r) for r in pts[KEY].itertuples(index=False, name=None)]
    ev = np.array([e.get(k, 1.0) for k in keys])
    idx = (np.arange(len(keys)) if family is None
           else np.array([i for i, k in enumerate(keys) if k in family], dtype=int))
    rej = np.zeros(len(keys), dtype=bool)
    if len(idx):
        rej[idx] = stats.ebh(ev[idx], q)
    return ev, rej, len(idx)


def flag_lists(pts: pd.DataFrame, rej: np.ndarray, year: int) -> tuple[list, list]:
    from pace_f1.review.constraints import withheld
    cand = [[int(r[1]), str(r[2]), int(r[3])] for r in pts[KEY][rej].itertuples(index=False, name=None)]
    held = {tuple(c): withheld(year, *c) for c in cand}
    return ([c for c in cand if not held[tuple(c)]], [c + [held[tuple(c)]] for c in cand if held[tuple(c)]])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--q", default="0.05,0.1,0.2")
    a = ap.parse_args()
    qs = [float(x) for x in a.q.split(",")]
    d = ARTIFACT_DIR / "review" / str(a.year)
    arms_all = pd.concat([pd.read_parquet(f) for f in sorted(d.glob("arms_R*.parquet"))], ignore_index=True)
    from pace_f1.review.race import REVIEW_VERSION, require_current
    require_current(arms_all)
    n_all = arms_all.groupby(["round", "driver_id", "lap"]).ngroups
    arms = mask_known(arms_all)
    cf = sorted(d.glob("confirm_R*.parquet"))
    conf_all = [pd.read_parquet(f) for f in cf]
    conf_all = [c for c in conf_all if len(c)]
    conf_all = pd.concat(conf_all, ignore_index=True) if conf_all else None
    if conf_all is not None:
        require_current(conf_all)
    conf = mask_known(conf_all) if conf_all is not None else None
    stage = "confirm" if cf else "full"
    pts, n_forced = decision_pool(arms, a.year)
    full = arms[arms.stage == "full"]
    out = {"review_version": REVIEW_VERSION, "year": a.year,
           "points_all": int(n_all), "points_masked": len(pts), "penalty_points_removed": n_forced,
           "full_reviewed": int(full.groupby(KEY).ngroups), "e_stage": stage,
           "confirmed": 0 if conf is None else int(conf.groupby(KEY).ngroups),
           "test_family": "confirmation candidates" if stage == "confirm" else "every point",
           "by_delta": {}}
    md = [f"# Review dev summary {a.year} (known cases removed)", "",
          f"{len(pts)} decision points after masking ({n_all} before) and removing {n_forced} "
          "penalty-serving points; "
          f"{out['full_reviewed']} passed the screen to the full review; "
          f"{out['confirmed']} were confirmation candidates. E-values from the {stage} stage; "
          f"e-BH over {out['test_family']}.", ""]
    empty = full.iloc[:0]
    src = full if stage == "full" else (conf if conf is not None else empty)
    family = None if stage == "full" else points_family(full, src)
    for delta in DELTAS:
        e = point_evalues(src, stage, delta)
        row = {}
        for q in qs:
            ev, rej, m = flag_points(pts, e, family, q, a.year)
            row["max_robust_e"] = float(ev.max()) if len(ev) else 1.0
            row["family"] = m
            row[f"flagged_q{q}"], row[f"withheld_q{q}"] = flag_lists(pts, rej, a.year)
            row[f"flags_q{q}"] = len(row[f"flagged_q{q}"])
            row[f"rate_q{q}"] = row[f"flags_q{q}"] / len(rej) if len(rej) else 0.0
        out["by_delta"][str(delta)] = row
        pts[f"e_d{delta:g}"] = ev

    # the frozen reviewer's flags, known cases kept (stored, never printed)
    pts_all, _ = decision_pool(arms_all, a.year)
    full_all = arms_all[arms_all.stage == "full"]
    src_all = full_all if stage == "full" else (conf_all if conf_all is not None else empty)
    family_all = None if stage == "full" else points_family(full_all, src_all)
    out["final"] = {}
    for delta in FINAL_DELTAS:
        e = point_evalues(src_all, stage, delta)
        row = {}
        for q in qs:
            _, rej, m = flag_points(pts_all, e, family_all, q, a.year)
            row["family"] = m
            row[f"flagged_q{q}"], row[f"withheld_q{q}"] = flag_lists(pts_all, rej, a.year)
        out["final"][str(delta)] = row

    rob = full.groupby(KEY).agg(robust_loss_points=("loss_points", "min"),
                                robust_loss_positions=("loss_positions", "min")).reset_index()
    if conf is not None:
        cr = conf.groupby(KEY).agg(confirm_loss_points=("loss_points", "min"),
                                   confirm_loss_positions=("loss_positions", "min"),
                                   confirm_stopped=("confirm_stopped", "first")).reset_index()
        rob = rob.merge(cr, on=KEY, how="left")
    pts = pts.merge(rob, on=KEY, how="left").fillna({"robust_loss_points": 0.0, "robust_loss_positions": 0.0})
    md += ["| δ points | family | max robust e | " + " | ".join(f"flags q={q}" for q in qs) + " |",
           "| --- | --- | --- | " + " | ".join("---" for _ in qs) + " |"]
    for delta, row in out["by_delta"].items():
        md.append(f"| {delta} | {row['family']} | {row['max_robust_e']:.1f} | "
                  + " | ".join(f"{row[f'flags_q{q}']} ({100 * row[f'rate_q{q}']:.2f}%)"
                               + (f" +{len(row[f'withheld_q{q}'])} withheld" if row[f"withheld_q{q}"] else "")
                               for q in qs) + " |")
    top = pts.sort_values("robust_loss_points", ascending=False).head(15)
    md += ["", "Largest robust losses (points):", "",
           "| round | driver | lap | why | actual | screen best | robust loss pts | pos "
           "| confirm loss pts | pos | e (δ=1) | e (δ=2) |",
           "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in top.itertuples(index=False):
        cp = getattr(r, "confirm_loss_points", np.nan)
        cq = getattr(r, "confirm_loss_positions", np.nan)
        cs = "" if pd.isna(cp) else f"{cp:+.2f}" + (" (stopped)" if getattr(r, "confirm_stopped", False) else "")
        md.append(f"| {r.round} | {r.driver_id} | {r.lap} | {r.reasons} | {r.actual} | {r.selected} | "
                  f"{r.robust_loss_points:+.2f} | {r.robust_loss_positions:+.2f} | {cs} | "
                  f"{'' if pd.isna(cq) else f'{cq:+.2f}'} | {r.e_d1:.3g} | {r.e_d2:.3g} |")
    out["top"] = top[KEY + ["reasons", "actual", "robust_loss_points", "robust_loss_positions"]].to_dict("records")
    (d / "summary_dev.json").write_text(json.dumps(out, indent=1, default=float))
    (d / "summary_dev.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
