"""The pit-wall shortlist (D-118) on the ten criticised 2026 calls. Local, no AI.

    python scripts/top10_shortlist.py

Writes artifacts/review/2026_top10/shortlist.json. The locked grades in top10.json are not touched.
"""

from __future__ import annotations

import json
import os
import time
import warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")

from pace_f1.settings import ARTIFACT_DIR, PROJECT_ROOT

OUT = ARTIFACT_DIR / "review" / "2026_top10" / "shortlist.json"


def main() -> None:
    warnings.simplefilter("ignore")
    from pace_f1.review.oracle import race_context
    from pace_f1.review.points import decision_points
    from pace_f1.review.policy import load_policy
    from pace_f1.review.shortlist import shortlist

    cases = json.loads((PROJECT_ROOT / "docs" / "top10_2026_cases.json").read_text(encoding="utf-8"))["cases"]
    policy, out, t0 = load_policy(2026), [], time.time()
    for rnd in sorted({c["round"] for c in cases}):
        ctx = race_context(2026, rnd, policy)
        every = {(p.driver_id, p.lap): p for p in decision_points(ctx.year, ctx.rnd, ctx.real, ctx.ids,
                                                                  ctx.race.total_laps, every_lap=True)}
        for c in [c for c in cases if c["round"] == rnd]:
            r = {"rank": c["rank"], "race": c["race"], **shortlist(ctx, every[(c["driver"], c["lap"])])}
            out.append(r)
            print(f"{c['rank']} {c['race']} {c['driver']} L{c['lap']} ({r['seconds']}s): {r['summary']}", flush=True)
    out.sort(key=lambda r: (r["rank"], r["driver"]))
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"SHORTLIST DONE {len(out)} cars, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
