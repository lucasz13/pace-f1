"""Evidence cards for a season's top reviewed calls, known cases removed (D-71, D-78).

    python scripts/review_cards.py --year 2024 [--top 15] [--q 0.1]
    python scripts/review_cards.py --year 2024 --incidents [--rounds 1,2]

With --incidents: a card for every telemetry-incident point that reached the full
review (scripts/review_incidents.py), in cards_inc/; there is no flag on these yet.

Ranks the masked decision points by robust loss in points (the confirmation
loss where there is one) and writes a card for each of the top ones and for
every flag: artifacts/review/<year>/cards/<key>.{md,json}. Flags are read from
summary_dev.json (scripts/summarise_review.py) at q: a flag at δ = 1 point is a
mistake, at δ = 2 a blunder (D-109).

Each card holds the state, the arms, hindsight, C-best, luck, screens, the
simulator call and, for precursor and incident points, the value curve over p.
These are the fact sheets the agents read (D-78, step 4).
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings

import pandas as pd

from pace_f1.review.known import mask_known
from pace_f1.settings import ARTIFACT_DIR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--q", type=float, default=0.1)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--incidents", action="store_true")
    ap.add_argument("--rounds", default=None)
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    from pace_f1.review.card import build_card
    from pace_f1.review.oracle import race_context
    from pace_f1.review.points import decision_points
    from pace_f1.review.policy import load_policy

    d = ARTIFACT_DIR / "review" / str(a.year)
    out = d / ("cards_inc" if a.incidents else "cards")
    out.mkdir(exist_ok=True)
    pat = "arms_inc_R*.parquet" if a.incidents else "arms_R*.parquet"
    arms = [x for x in (pd.read_parquet(f) for f in sorted(d.glob(pat))) if len(x)]
    arms = mask_known(pd.concat(arms, ignore_index=True))
    from pace_f1.review.race import REVIEW_VERSION, require_current
    require_current(arms)
    if a.rounds:
        arms = arms[arms["round"].isin({int(x) for x in a.rounds.split(",")})]
    key = ["round", "driver_id", "lap"]
    full = arms[arms.stage == "full"]
    rob = full.groupby(key).loss_points.min()
    if a.incidents:
        flagged, levels = set(), {}
        pick = list(rob.sort_values(ascending=False).index)
    else:
        summ = json.loads((d / "summary_dev.json").read_text())
        if summ.get("review_version") != REVIEW_VERSION:
            raise RuntimeError("card summary predates D-85 tyre rules; rebuild the review first")
        levels = {tuple(k): lv for lv, dl in ((1, "1.0"), (2, "2.0"))
                  for k in summ["by_delta"][dl].get(f"flagged_q{a.q}", [])}
        flagged = set(levels)
        conf = [pd.read_parquet(f) for f in sorted(d.glob("confirm_R*.parquet"))]
        conf = [c for c in conf if len(c)]
        if conf:
            c = mask_known(pd.concat(conf, ignore_index=True))
            rob.update(c.groupby(key).loss_points.min())
        pick = list(rob.sort_values(ascending=False).head(a.top).index) + sorted(flagged)
    pick = list(dict.fromkeys(pick))
    policy = load_policy(a.year)
    print(f"{len(pick)} cards ({len(flagged)} flagged at δ=1, q={a.q})", flush=True)
    for rnd in sorted({k[0] for k in pick}):
        todo = [k for k in pick if k[0] == rnd and (a.redo or not (out / f"{a.year}_{k[0]}_{k[1]}_{k[2]}.json").exists())]
        if not todo:
            continue
        ctx = race_context(a.year, rnd, policy)
        pts = {(p.driver_id, p.lap): p for p in decision_points(ctx.year, ctx.rnd, ctx.real, ctx.ids,
                                                                ctx.race.total_laps, incidents=a.incidents)
               if not a.incidents or (p.flag is not None and p.flag.kind == "INCIDENT")}
        for _, drv, lap in todo:
            p = pts.get((drv, lap))
            if p is None:
                print(f"  {a.year}_{rnd}_{drv}_{lap}: no longer a decision point", flush=True)
                continue
            g = arms[(arms["round"] == rnd) & (arms.driver_id == drv) & (arms.lap == lap)]
            try:
                card = build_card(ctx, p, g, flagged=levels.get((rnd, drv, lap), 0))
            except Exception as exc:          # noqa: BLE001 - one bad card must not stop the batch
                print(f"  {p.key}: card failed: {type(exc).__name__}: {exc}", flush=True)
                continue
            (out / f"{p.key}.md").write_text(card.to_markdown(), encoding="utf-8")
            (out / f"{p.key}.json").write_text(card.to_json(), encoding="utf-8")
            print(f"  {p.key}: card written", flush=True)     # no verdicts in the log


if __name__ == "__main__":
    sys.exit(main())
