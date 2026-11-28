"""The decision map for the ten criticised 2026 calls (D-120). Local simulator only, no AI, no API.

    python scripts/decision_map_all.py                 # every case not done yet
    python scripts/decision_map_all.py 1:LEC 8:VER     # only these

For each car: the best decision with hindsight (the stop moved to every lap, or an extra stop, or no
further stop; real flags, real retirements, pace and tyre wear fitted on the whole race), the same best
plan in every model version, the simulated against the real points of the team's plan, the real gap to the rival named in the
criticism, then live mode lap by lap around the best lap and the criticised lap. Writes
artifacts/review/2026_top10/map_<rnd>_<DRV>_{hindsight,live}.json and skips files already there.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")

from pace_f1.settings import ARTIFACT_DIR

OUT = ARTIFACT_DIR / "review" / "2026_top10"

# round, driver, criticised lap, the team's stop being moved (None: no further stop was made),
# the rival in the criticism and the laps for the real-gap check (before the stops, after them)
CASES = [
    (11, "HAM", 56, 56, None, None),
    (4, "NOR", 26, 27, "ANT", (25, 28)),
    (17, "HAM", 39, None, "LEC", (38, 41)),
    (1, "LEC", 12, 25, "RUS", (11, 26)),
    (1, "HAM", 12, 28, "RUS", (11, 29)),
    (8, "VER", 44, 49, "RUS", (42, 50)),
    (13, "HAM", 28, None, "ANT", (27, 30)),
    (14, "NOR", 15, 15, "ANT", (13, 16)),
    (4, "VER", 6, 6, None, None),
    (13, "RUS", 28, None, "ANT", (27, 30)),
    (8, "ANT", 44, 51, "RUS", (42, 52)),
]
LIVE_MAX = 9
NO_NEW_SETS = {(13, "RUS")}     # no new set left: the least-worn weekend sets are assumed, as in the low-confidence grade          # live laps per car (45-100 s each)


def _ctx(year: int, rnd: int):
    from pace_f1.review.oracle import race_context
    from pace_f1.review.policy import load_policy
    return race_context(year, rnd, load_policy(year))


def hindsight(rnd, drv, lap, stop, rival, gap) -> dict:
    from pace_f1.review.decision_map import best_decision, real_gap_check, robustness

    f = OUT / f"map_{rnd}_{drv}_hindsight.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    ctx = _ctx(2026, rnd)
    if (rnd, drv) in NO_NEW_SETS:
        from pace_f1.review.decision_map import USED_SETS
        USED_SETS.add((2026, rnd, drv))
    r = best_decision(ctx, drv, stop)
    r["used_weekend_sets"] = (rnd, drv) in NO_NEW_SETS
    b = r["best"]
    t = next(x for x in r["team_baselines"] if x["from_lap"] == b["from_lap"])
    print(f"[{rnd} {drv}] BEST {b['plan']} from L{b['from_lap']}: {b['gain']:+.2f} pts (se {b['se']:.2f}), "
          f"win {b['win']:.0%}; team plan {t['team_points']:.1f} pts simulated, {r['real_points']:.0f} real; "
          f"limit {r['limit']}", flush=True)
    r["versions"] = robustness(ctx, drv, b)
    g = [v["gain"] for v in r["versions"]]
    print(f"[{rnd} {drv}] best vs team over {len(g)} versions: {min(g):+.2f} to {max(g):+.2f}", flush=True)
    if rival:
        r["real_gap"] = real_gap_check(2026, rnd, drv, rival, *gap)
    r["case_lap"], r["case_stop"] = lap, stop
    f.write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
    return r


def live_laps(r: dict, lap: int) -> list[int]:
    """The laps up to the best lap and up to the criticised lap (each with two laps before), at most LIVE_MAX."""
    out = set(range(lap - 2, lap + 1))
    first = int(r["best"]["first_stop"])
    if first and r["best"]["gain"] >= 0.5:                     # a better stop than the team's
        out |= set(range(first - 3, first + 1))
    return sorted(k for k in out if k >= 2)[-LIVE_MAX:]


def live(rnd, drv, laps) -> None:
    from pace_f1.review.decision_map import season_tyre_limit
    from pace_f1.review.live import live_points
    from pace_f1.review.shortlist import shortlist

    f = OUT / f"map_{rnd}_{drv}_live.json"
    old = json.loads(f.read_text(encoding="utf-8"))["laps"] if f.exists() else []
    have = {s["lap"] for s in old}
    if set(laps) <= have:
        return
    ctx = _ctx(2026, rnd)
    lim = season_tyre_limit(2026, rnd)
    pts, rows = live_points(ctx, drv), list(old)
    for k in laps:
        if k not in pts or k in have:
            continue
        s = shortlist(ctx, pts[k], tyre_limit=lim)
        rows.append(s)
        sec = s["second"]["call"] if s.get("second") else "-"
        print(f"[{rnd} {drv}] live L{k:>2} flag {s['flag'] or '-':4s} main: {s['main']['call'] if s['main'] else None}"
              f" | second: {sec} ({s['seconds']} s)", flush=True)
        f.write_text(json.dumps({"limit": lim, "laps": sorted(rows, key=lambda s: s["lap"])}, indent=1, default=str),
                     encoding="utf-8")                      # saved each lap, so a restart resumes


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    want = set(sys.argv[1:])
    for rnd, drv, lap, stop, rival, gap in CASES:
        if want and f"{rnd}:{drv}" not in want:
            continue
        t0 = time.time()
        try:
            r = hindsight(rnd, drv, lap, stop, rival, gap)
            live(rnd, drv, live_laps(r, lap))
        except Exception as e:                       # report and go on to the next car
            import traceback
            print(f"[{rnd} {drv}] FAILED: {e!r}", flush=True)
            traceback.print_exc()
        print(f"[{rnd} {drv}] done in {time.time() - t0:.0f} s", flush=True)
