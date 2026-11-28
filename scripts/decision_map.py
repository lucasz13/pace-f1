"""The decision map for one car (D-120). Local simulator only, no AI, no API.

    python scripts/decision_map.py hindsight 2026 14 NOR 15 ANT     # best stop lap with hindsight, real-gap check
    python scripts/decision_map.py live 2026 14 NOR 2 15            # live call lap by lap, season tyre limit
    python scripts/decision_map.py instant 2026 14 NOR STR 4780 4900  # in-lap incident call, season tyre limit

Writes artifacts/review/2026_top10/map_<rnd>_<DRV>_<step>.json.
"""

from __future__ import annotations

import json
import os
import sys
import warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")

from pace_f1.settings import ARTIFACT_DIR

OUT = ARTIFACT_DIR / "review" / "2026_top10"


def _ctx(year: int, rnd: int):
    from pace_f1.review.oracle import race_context
    from pace_f1.review.policy import load_policy
    return race_context(year, rnd, load_policy(year))


def hindsight(year: int, rnd: int, driver: str, stop_lap: int, rival: str | None = None) -> None:
    from pace_f1.review.decision_map import best_decision, real_gap_check, robustness

    ctx = _ctx(year, rnd)
    r = best_decision(ctx, driver, stop_lap)
    b = r["best"]
    print(f"tyre limit (longest stint in this race): {r['limit']}")
    for x in r["team_baselines"]:
        print(f"  team plan from L{x['from_lap']}: {x['team_points']:.1f} pts, win {x['team_win']:.0%}")
    print(f"BEST: {b['plan']} (leaves the real race at L{b['from_lap']}): {b['gain']:+.2f} pts (se {b['se']:.2f}), "
          f"win {b['win']:.0%}")
    print("best per first-stop lap:")
    for x in r["best_by_stop_lap"]:
        print(f"  L{x['first_stop']:>2} {x['plan']:28s} {x['gain']:+6.2f} (se {x['se']:.2f}) win {x['win']:.0%}")
    r["versions"] = robustness(ctx, driver, b)
    g = [v["gain"] for v in r["versions"]]
    print(f"best vs team over {len(g)} model versions: {min(g):+.2f} to {max(g):+.2f}")
    if rival:
        before = stop_lap - 2
        r["real_gap"] = real_gap_check(year, rnd, driver, rival, before, stop_lap + 1)
        print("real gap check (no simulator):", r["real_gap"])
    (OUT / f"map_{rnd}_{driver}_hindsight.json").write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
    print(f"{r['seconds']:.0f} s")


def live(year: int, rnd: int, driver: str, a: int, b: int) -> None:
    from pace_f1.review.decision_map import season_tyre_limit
    from pace_f1.review.live import live_points
    from pace_f1.review.shortlist import shortlist

    ctx = _ctx(year, rnd)
    lim = season_tyre_limit(year, rnd)
    print("season tyre limit (95% of earlier 2026 dry stints):", lim)
    rows, pts = [], live_points(ctx, driver)
    for k in range(a, b + 1):
        p = pts[k]
        s = shortlist(ctx, p, tyre_limit=lim)
        rows.append(s)
        sec = s["second"]["call"] if s.get("second") else "-"
        print(f"L{k:>2} flag {s['flag'] or '-':4s} main: {s['main']['call'] if s['main'] else None} | second: {sec} "
              f"{s.get('second_vs_main', '')} ({s['seconds']} s)", flush=True)
    (OUT / f"map_{rnd}_{driver}_live.json").write_text(json.dumps({"limit": lim, "laps": rows}, indent=1, default=str),
                                                       encoding="utf-8")


def instant(year: int, rnd: int, driver: str, culprit: str, lo: float, hi: float) -> None:
    """The in-lap incident call again, with the season tyre limit (D-119 replay, D-120 limit)."""
    import time

    from pace_f1.analysis.incidents import race_samples
    from pace_f1.review.decision_map import season_tyre_limit
    from pace_f1.review.instant import alerts, precompute, replay

    ctx = _ctx(year, rnd)
    lim = season_tyre_limit(year, rnd)
    S, cl = race_samples(year, rnd)
    a = alerts(S, year, rnd)
    x = a[(a.driver_id == culprit) & a.onset_s.between(lo, hi)].iloc[0]
    lap = int(S[(S.driver_id == driver) & (S.t_s <= x.alert_s)].lap.iloc[-1])
    t0 = time.time()
    tb = precompute(ctx, driver, lap, tyre_limit=lim)
    print(f"table {driver} L{lap}: {tb.labels} ({tb.seconds} s)", flush=True)
    r = replay(S, cl, x, {driver: tb}, year, rnd, ctx.race.total_laps, S.attrs["pit_entry_s_m"], until_s=float(x.onset_s) + 60)
    print(r.iloc[::4][["since_onset_s", "p_flag", "m_to_commit", "call", "gain", "se", "option"]].to_string())
    firm = r[r.call.isin(["BOX", "STAY"])].head(1)
    out = {"limit": lim, "lap": lap, "options": tb.labels, "table_seconds": tb.seconds,
           "onset_s": float(x.onset_s), "alert_s": float(x.alert_s),
           "first_firm": firm.iloc[0].to_dict() if len(firm) else None, "last": r.iloc[-1].to_dict(),
           "decide_ms_median": float(r.decide_ms.median()), "rows": r.to_dict("records")}
    print("first firm call:", out["first_firm"], "| last:", r.call.iat[-1], r.gain.iat[-1], r.se.iat[-1])
    (OUT / f"map_{rnd}_{driver}_instant.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    step, args = sys.argv[1], sys.argv[2:]
    if step == "hindsight":
        hindsight(int(args[0]), int(args[1]), args[2], int(args[3]), args[4] if len(args) > 4 else None)
    elif step == "live":
        live(int(args[0]), int(args[1]), args[2], int(args[3]), int(args[4]))
    elif step == "instant":
        instant(int(args[0]), int(args[1]), args[2], args[3], float(args[4]), float(args[5]))
