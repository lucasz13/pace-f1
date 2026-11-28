"""Lap-by-lap advice: replay a race and give the pit-window call on every lap (D-112).

The live counterpart of the review. On each lap k it runs the pit-window planner
(D-111) in fast mode (one model version, 128 simulated races) and returns the call
for lap k: stop now (and onto which tyre) or stay out, the window, the ranked stop
laps and the 3-4 point brief.

What it may know. Everything comes from the decision-time snapshot (laps up to
k-1), as in the review. Laps are not chosen with hindsight: the review's own
decision points include laps picked because the team stopped soon after, so here
every lap is advised (`decision_points(every_lap=True)`), each with the flag that
was out when the car finished the lap before (the SC/VSC commit lap and every
lap the flag is still running). Wet and red-flag laps get no advice, as in the review.

Nothing of the team's own plan after lap k-1 is used (planner live mode): each
option finishes with the fewest further stops the tyre data supports, and
"stay out" means no stop in the planner's horizon. So no option is "the team's
plan"; the brief compares with the best option outside the window instead.
"""

from __future__ import annotations

import time
from collections.abc import Iterator

from .branches import MIN_STINT
from .oracle import decision_world
from .points import DecisionPoint, decision_points
from .team_info import must_stop, sentence, team_info_at, tyre_life
from .window import HORIZON, _options, brief, pit_window

FAST_N = 128
FLAG_N = 256                # under a SC/VSC: the calls are closer, so more races
FAST_MODELS = ("snapshot",)
LIVE_NOTE = "live: the team's plan after lap k-1 is not used; options finish with the fewest supported stops"


def _call(r, k: int) -> tuple[str, dict]:
    """STAY or PIT_<COMPOUND> for this lap, from the best option."""
    best = next(o for o in r.options if o["option"] == r.best)
    if best["stop_lap"] == k:
        return f"PIT_{best['compound']}", best
    return "STAY", best


def live_points(ctx, driver: str) -> dict[int, DecisionPoint]:
    """Every lap the car can be advised on, by lap, each with its decision-time flag."""
    return {p.lap: p for p in decision_points(ctx.year, ctx.rnd, ctx.real, [driver], ctx.race.total_laps,
                                              every_lap=True) if p.driver_id == driver}


def advise(ctx, p: DecisionPoint, n: int = FAST_N, models=FAST_MODELS) -> dict:
    """The call for decision point p (one record)."""
    k, driver = p.lap, p.driver_id
    info = team_info_at(ctx.year, ctx.rnd, driver, k)      # what only the team knew (D-113)
    ms = must_stop(info)
    tl = tyre_life(info) or None
    told = {"team_info": [e["id"] for e in info]} if info else {}
    if getattr(p.flag, "kind", None) in ("SC", "VSC"):
        n = max(n, FLAG_N)                       # stop and stay are close under a flag: more races
    t0 = time.time()
    try:
        r = pit_window(ctx, p, n=n, models=models, seed_key=f"{p.key}_live", live=True, must_stop=ms is not None,
                       tyre_life=tl)
    except ValueError as e:
        if "fewer than two options" not in str(e):  # e.g. no clean lap yet to fit pace: no advice this lap
            return {"lap": k, "driver": driver, "call": None, "why_none": f"ValueError: {e}",
                    "seconds": round(time.time() - t0, 1)}
        # nothing to compare: the car has just stopped, or only one plan is supported
        only = _options(decision_world(ctx, k, p.flag), driver, HORIZON, live=True, must_stop=ms is not None,
                        tyre_life=tl)
        first = next(((s, c) for s, c in (only[0].plan.stops if only else ()) if s >= k), None)
        now = first is not None and first[0] == k
        past = [st for st, _ in ctx.real[driver].stops if st < k]      # history only
        just = bool(past) and k - past[-1] < MIN_STINT
        why = (sentence(ms).rstrip(".") if ms and only else "the car has just stopped" if just else
               "no stop in the next laps gives a plan the tyre data supports" if not only else
               "it is the only plan the tyre data supports")
        return {"lap": k, "driver": driver, "flag": type(p.flag).__name__ if p.flag else None,
                "call": f"PIT_{first[1]}" if now else "STAY", "forced": True,
                "best_stop_lap": first[0] if first else None, "best_compound": first[1] if first else None,
                "decision": (f"Stop now for {first[1].lower()}s: {why}." if now else f"Stay out: {why}."),
                "key_points": [sentence(e) for e in info], "seconds": round(time.time() - t0, 1),
                "note": LIVE_NOTE, **told}
    except Exception as e:  # noqa: BLE001 -- any other failure: the lap gets no advice, and says why
        return {"lap": k, "driver": driver, "call": None, "why_none": f"{type(e).__name__}: {e}",
                "seconds": round(time.time() - t0, 1)}
    call, best = _call(r, k)
    team = next((o["option"] for o in r.options if "team's" in o["plan"]), None)
    b = brief(r, team_option=team)
    if info:                                     # the team's own information leads the brief
        b["key_points"] = [sentence(e) for e in info] + b["key_points"][: max(0, 4 - len(info))]
        if ms:
            b["decision"] = f"Stop now ({ms['kind'].replace('_', ' ')}, team information). " + b["decision"]
    stops = [o for o in r.options if o["stop_lap"]]
    return {"lap": k, "driver": driver, "flag": type(p.flag).__name__ if p.flag else None,
            "flag_kind": (r.reasons.get("traffic") or {}).get("flag"),
            "call": call, "best": r.best, "best_stop_lap": best["stop_lap"], "best_compound": best["compound"],
            "window": r.window,
            "window_stop_laps": sorted({o["stop_lap"] for o in r.options if o["option"] in r.window and o["stop_lap"]}),
            "team_option": team,
            "ranked": [{"option": o["option"], "points": o["points"], "places": o["places"],
                        "loss_vs_best": o["loss_vs_best"], "se": o["se"]} for o in r.options[:8]],
            # where the car is and where a stop puts it (decision-time state; rejoin on green only)
            "traffic": {k: v for k, v in (r.reasons.get("traffic") or {}).items()
                        if k in ("place_now", "pit_loss_s", "pit_loss_under_flag_s", "rejoin_place_if_stop_now",
                                 "places_lost_if_stop_now", "gap_to_car_behind_on_rejoin_s", "flag",
                                 "rejoin_place_under_flag", "rivals_stopping_this_lap")},
            "first_stop_lap_ranked": [o["stop_lap"] for o in sorted(stops, key=lambda o: -o["points"])][:5],
            "decision": b["decision"], "key_points": b["key_points"], "basis": b["basis"],
            "n_worlds": r.n_worlds, "models": r.models, "seconds": r.seconds, "note": LIVE_NOTE, **told}


def replay(ctx, driver: str, laps=None, n: int = FAST_N, models=FAST_MODELS) -> Iterator[dict]:
    """Advice on every lap the car can be advised on, or on the given laps."""
    pts = live_points(ctx, driver)
    for k in sorted(pts):
        if laps is None or k in laps:
            yield advise(ctx, pts[k], n=n, models=models)
