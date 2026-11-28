"""A grade for the ten-call cars the locked review would not judge (D-119). Local, no AI.

    python scripts/top10_lowconf.py

The same full review, with the decision-time stint limit widened only for these cars: first 25% on every
tyre, then, if there is still no alternative, twice the limit on the hardest tyre. The result is reported
as low confidence beside the locked "not judged" label, which is not changed.
Writes artifacts/review/2026_top10/low_confidence.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")
sys.path.insert(0, str(Path(__file__).parent))

from pace_f1.settings import ARTIFACT_DIR  # noqa: E402

D = ARTIFACT_DIR / "review" / "2026_top10"
TIERS = ((1.25, False, False), (2.0, True, False), (1.25, False, True))  # limit, hardest tyre only, weekend used sets
SESSIONS = ("FP1", "FP2", "FP3", "SQ", "SS", "S", "Q")


def relaxed(base, factor: float, hardest_only: bool):
    def support(race, real, lap):
        s = base(race, real, lap)
        hardest = next(c for c in ("HARD", "MEDIUM", "SOFT") if c in s)
        return {c: int(v * factor) if (not hardest_only or c == hardest) else v for c, v in s.items()}
    return support


def weekend_used_sets(year: int, rnd: int, driver: str) -> dict[str, int]:
    """The least-worn set of each compound the car ran before the race, by following each set's tyre age."""
    import pandas as pd

    from pace_f1.settings import SILVER_DIR

    L = pd.read_parquet(SILVER_DIR / "laps.parquet", columns=["year", "round", "session_id", "driver_id", "stint_id",
                                                              "compound", "tyre_life"])
    L = L[(L.year == year) & (L["round"] == rnd) & (L.driver_id == driver) & L.session_id.isin(SESSIONS)
          & L.compound.isin(["SOFT", "MEDIUM", "HARD"])].dropna(subset=["tyre_life"])
    L = L.assign(order=L.session_id.map({s: i for i, s in enumerate(SESSIONS)}))
    st = L.groupby(["order", "stint_id", "compound"]).tyre_life.agg(["min", "max"]).reset_index().sort_values(["order", "stint_id"])
    sets: list[list] = []
    for r in st.itertuples(index=False):
        open_set = next((s for s in sets if s[0] == r.compound and s[1] + 1 == int(r.min)), None)
        if open_set:
            open_set[1] = int(r.max)
        else:
            sets.append([r.compound, int(r.max)])
    return {c: min(a for k, a in sets if k == c) for c in {k for k, _ in sets}}


def with_used_sets(base_inventory):
    """The car's inventory plus its least-worn used set of each compound (low confidence: reconstructed)."""
    import dataclasses

    def inventory(dw, race, focal):
        r = base_inventory(dw, race, focal)
        extra = weekend_used_sets(dw.ctx.year, dw.ctx.rnd, focal)
        cars = [c if c.driver_id != focal else dataclasses.replace(
            c, tyre_sets={k: v + (k in extra) for k, v in c.tyre_sets.items()},
            used_set_ages={**c.used_set_ages, **{k: (a,) for k, a in extra.items() if k in c.tyre_sets}}) for c in r.cars]
        return dataclasses.replace(r, cars=cars)
    return inventory


def main() -> None:
    warnings.simplefilter("ignore")
    from top10_2026 import evaluate

    from pace_f1.review import branches, oracle, window
    from pace_f1.review.points import decision_points
    from pace_f1.review.policy import load_policy

    base, base_inv = branches.exante_support, oracle._focal_inventory
    todo = [c for c in json.loads((D / "top10.json").read_text(encoding="utf-8")) if c["label"] == "not judged"]
    f_out = D / "low_confidence.json"
    done = [r for r in json.loads(f_out.read_text(encoding="utf-8")) if r["grade"] != "abstained"] if f_out.exists() else []
    have = {(r["rank"], r["driver"]) for r in done}
    todo = [c for c in todo if (c["rank"], c["driver"]) not in have]
    keep = ("rank", "round", "race", "driver", "lap", "call", "criticised")
    policy, out, t0 = load_policy(2026), list(done), time.time()
    for rnd in sorted({c["round"] for c in todo}):
        ctx = oracle.race_context(2026, rnd, policy)
        every = {(p.driver_id, p.lap): p for p in decision_points(ctx.year, ctx.rnd, ctx.real, ctx.ids,
                                                                  ctx.race.total_laps, every_lap=True)}
        points = {(p.driver_id, p.lap): p for p in decision_points(ctx.year, ctx.rnd, ctx.real, ctx.ids,
                                                                   ctx.race.total_laps)}
        for c in [c for c in todo if c["round"] == rnd]:
            r = None
            for factor, hardest, used in TIERS:
                f = relaxed(base, factor, hardest)
                branches.exante_support = oracle.exante_support = window.exante_support = f
                oracle._focal_inventory = window._focal_inventory = with_used_sets(base_inv) if used else base_inv
                try:
                    r = evaluate(ctx, {k: c[k] for k in keep}, points, every)
                finally:
                    branches.exante_support = oracle.exante_support = window.exante_support = base
                    oracle._focal_inventory = window._focal_inventory = base_inv
                r.update(limit_factor=factor, hardest_only=hardest, weekend_used_sets=used)
                if r["grade"] != "abstained":
                    break
            r.pop("live", None)
            out.append(r)
            print(f"{c['rank']} {c['race']} {c['driver']} L{c['lap']}: {r['grade']} at limit x{r['limit_factor']}, "
                  f"call {r.get('pace_call')}, min loss {r.get('robust_loss_points')}, mean {r.get('mean_loss_points')}, "
                  f"{r.get('versions_losing_1pt')}/{r.get('versions')} lose 1+ ({time.time() - t0:.0f}s)", flush=True)
    (D / "low_confidence.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(f"LOWCONF DONE {len(out)} cars, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
