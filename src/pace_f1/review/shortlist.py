"""The pit-wall shortlist: one or two calls for this lap (D-118).

Live mode ranks many stop laps and tyres. A strategist needs the real choice. Options that make the same
number of further stops are one call, because moving a stop by a lap or changing the tyre is the same
strategy; the laps that score about the same are reported with it. So the choice is, for example, one
more stop or none, and at most two calls are returned.

The main call is the best option the tyre data supports, so it is live mode's call. The second call is
the best option with a different number of further stops, if it is within `CLOSE_POINTS` of the main
call or better. It may run a stint past the data, up to `THIN_DATA_LIMITS[0]` times the supported
length. Such an option is never the main call while a supported one exists: it is shown with its risk,
and the strategist decides. If no plan fits, the limit widens to twice the supported stint on the hardest
tyre only, because steady wear makes a long run on a softer tyre look too good. So PACE still gives a
call and says how far past the data it is.

Uses only what is known at the end of lap k-1. `advise` and the paper's live results do not change.
"""

from __future__ import annotations

import time

from pace_f1.sim.scalar_engine import legal_strategy
from pace_f1.sim.state import Strategy

from .branches import MIN_STINT, Variant, allocate_stop_ages, exante_support, stint_support_gaps
from .live import FAST_N, FLAG_N
from .oracle import _focal_inventory, decision_world, focal_real, values, world_set
from .team_info import must_stop, team_info_at, tyre_life
from .window import HORIZON, _options, _rollout

THIN_DATA_LIMITS = (1.25, 2.0)  # how far past the supported stint an option may run; widened only if no plan fits
CLOSE_POINTS = 1.0          # a second call must be within this many points of the main call, or better
SAME_CALL_POINTS = 0.25     # laps of one call this close to its best lap (or within 2 s.e.) are about equal
STRESS_MODEL = "wear+25"    # the second look at both calls: tyres wear 25% faster


def kind_of(plan: Strategy, k: int) -> str:
    """The kind of call a plan makes on lap k."""
    first = next((s for s, _ in plan.stops if s >= k), None)
    return "no_stop" if first is None else "stop_now" if first == k else "wait"


def further_stops(plan: Strategy, k: int) -> int:
    return sum(1 for s, _ in plan.stops if s >= k)


def pick(rows: list[dict], close: float = CLOSE_POINTS) -> tuple[dict | None, dict | None]:
    """(main, second) from rows holding `further`, `points` and `beyond` (stints past the data)."""
    if not rows:
        return None, None
    supported = [r for r in rows if not r["beyond"]]
    main = max(supported or rows, key=lambda r: r["points"])
    others = [r for r in rows if r["further"] != main["further"]]
    second = max(others, key=lambda r: r["points"]) if others else None
    if second is not None and second["points"] < main["points"] - close:
        second = None
    return main, second


def _label(plan: Strategy, k: int) -> str:
    later = [(s, c.lower()) for s, c in plan.stops if s >= k]
    if not later:
        return "Stay out to the finish"
    s, c = later[0]
    text = f"Stop now for {c}s" if s == k else f"Stay out, then stop on lap {s} for {c}s"
    return text + ("".join(f", then lap {a} for {b}s" for a, b in later[1:]) if later[1:] else " and run to the finish")


def _pool(dw, driver: str, ms: bool, tl: dict | None) -> tuple[list[Variant], dict, float]:
    """Live mode's options, plus the single-stint options up to the thin-data limit, and that limit."""
    ctx, k = dw.ctx, dw.lap
    race = _focal_inventory(dw, dw.models["snapshot"], driver)
    car = next(c for c in race.cars if c.driver_id == driver)
    T = race.total_laps
    support = {**exante_support(race, ctx.real, k), **(tl or {})}
    real = allocate_stop_ages(car, focal_real(ctx, driver, k), k) or ctx.real[driver]
    past = [s for s in real.stops if s[0] < k]
    st, i = dw.state, ctx.ids.index(driver)
    cur_c, cur_age = st.compound_names[int(st.compound[0, i])], int(st.tyre_age[0, i])

    def beyond(plan: Strategy) -> list[tuple[str, int, int]]:
        nxt = next((s for s, _ in plan.stops if s >= k), T)
        age = cur_age + nxt - (k - 1)                  # stopping on this lap always passes, as in live mode
        out = [(cur_c, age, support[cur_c])] if nxt > k and age > support.get(cur_c, T + 1) else []
        return out + stint_support_gaps(race, plan, k, support)

    pool = list(_options(dw, driver, HORIZON, live=True, must_stop=ms, tyre_life=tl))
    seen = {v.plan.stops for v in pool}
    used_limit = THIN_DATA_LIMITS[0]
    if not ms and not (past and k - past[-1][0] < MIN_STINT):
        tries = [list(past)] + [past + [(L, c)] for L in range(k, min(k + HORIZON, T - MIN_STINT) + 1)
                                for c in ("SOFT", "MEDIUM", "HARD") if c in race.deg_mean]
        plans = [p for p in (allocate_stop_ages(car, Strategy(stops=tuple(s)), k) for s in tries)
                 if p is not None and legal_strategy(race, car, p)]
        hardest = next(c for c in ("HARD", "MEDIUM", "SOFT") if c in race.deg_mean)
        for used_limit in THIN_DATA_LIMITS:
            allowed = plans if used_limit == THIN_DATA_LIMITS[0] else [
                p for p in plans if all(c == hardest for s, c in p.stops if s >= k)]
            for plan in allowed:
                if plan.stops not in seen and all(b > 0 and laps <= used_limit * b for _, laps, b in beyond(plan)):
                    seen.add(plan.stops)
                    pool.append(Variant("THIN", plan, "single stint past the data" if beyond(plan) else "supported"))
            if pool:
                break
    return pool, {v.plan.stops: beyond(v.plan) for v in pool}, used_limit


def shortlist(ctx, p, n: int = FAST_N, tyre_limit: dict[str, int] | None = None) -> dict:
    """One or two calls for decision point p, with what each is worth and its tyre risk.

    `tyre_limit` (D-120, optional): a decision-time stint limit per tyre, e.g. from earlier races of the
    season; the longer of it and the race's own support so far is used. The team's information still leads.
    """
    k, driver = p.lap, p.driver_id
    t0 = time.time()
    info = team_info_at(ctx.year, ctx.rnd, driver, k)
    ms, tl = must_stop(info) is not None, tyre_life(info) or None
    if getattr(p.flag, "kind", None) in ("SC", "VSC"):
        n = max(n, FLAG_N)
    dw = decision_world(ctx, k, p.flag)
    if tyre_limit:
        ex = exante_support(_focal_inventory(dw, dw.models["snapshot"], driver), ctx.real, k)
        tl = {**{c: max(v, ex.get(c, 0)) for c, v in tyre_limit.items()}, **(tl or {})}
    pool, past_data, limit = _pool(dw, driver, ms, tl)
    base = {"lap": k, "driver": driver, "flag": getattr(p.flag, "kind", None), "n_worlds": n,
            "far_past_data": limit > THIN_DATA_LIMITS[0]}
    if not pool:
        return {**base, "main": None, "second": None, "seconds": round(time.time() - t0, 1),
                "summary": f"No call: no legal plan runs within {limit:g} times the tyre data."}
    ws = world_set(dw.models["snapshot"], n, f"{p.key}_live", dw.flag, ctx.year)
    idx = [ctx.ids.index(driver)]
    res, _ = _rollout(dw, "snapshot", driver, pool, ws, live=True)
    rows = []
    for v, fp in zip(pool, res):
        pts, pos = values(fp, idx)
        rows.append({"variant": v, "kind": kind_of(v.plan, k), "further": further_stops(v.plan, k),
                     "points": float(pts.mean()), "places": float(pos.mean()), "per_world": pts,
                     "beyond": past_data[v.plan.stops]})
    main, second = pick(rows)

    def equal_laps(r: dict) -> list[int]:
        """First and last stop lap of this call that score about the same as its best lap."""
        laps = []
        for o in rows:
            first = next((s for s, _ in o["variant"].plan.stops if s >= k), None)
            if o["further"] == r["further"] and first is not None and bool(o["beyond"]) == bool(r["beyond"]):
                d = r["per_world"] - o["per_world"]
                if d.mean() <= max(SAME_CALL_POINTS, 2 * d.std(ddof=1) / n ** 0.5):
                    laps.append(first)
        return [min(laps), max(laps)] if laps and min(laps) != max(laps) else []

    def show(r: dict) -> dict:
        return {"call": _label(r["variant"].plan, k), "kind": r["kind"], "stops": [list(s) for s in r["variant"].plan.stops
                                                                                   if s[0] >= k],
                "points": round(r["points"], 2), "places": round(r["places"], 2), "about_equal_laps": equal_laps(r),
                "past_data": [{"tyre": c.lower(), "laps": a, "supported": b} for c, a, b in r["beyond"]]}

    out = {**base, "main": show(main), "second": show(second) if second else None}
    if second:
        d = second["per_world"] - main["per_world"]
        out["second_vs_main"] = round(float(d.mean()), 2)
        out["second_vs_main_se"] = round(float(d.std(ddof=1) / n ** 0.5), 2)
        if STRESS_MODEL in dw.models:
            (fm, fs), _ = _rollout(dw, STRESS_MODEL, driver, [main["variant"], second["variant"]], ws, live=True)
            out["second_vs_main_faster_wear"] = round(float((values(fs, idx)[0] - values(fm, idx)[0]).mean()), 2)
    out["summary"] = _summary(out)
    out["seconds"] = round(time.time() - t0, 1)
    return out


def _risk(o: dict) -> str:
    return "; ".join(f"the {x['tyre']} would run {x['laps']} laps and the data supports {x['supported']}"
                     for x in o["past_data"])


def _summary(r: dict) -> str:
    m, s = r["main"], r["second"]
    text = f"Main call: {m['call'].lower()}."
    if m["about_equal_laps"]:
        text += f" Stopping on laps {m['about_equal_laps'][0]} to {m['about_equal_laps'][1]} scores about the same."
    if m["past_data"]:
        text += f" {'Far past the tyre data' if r['far_past_data'] else 'Thin data'}: {_risk(m)}."
    if s is None:
        return text
    gap = r["second_vs_main"]
    text += f" Second call: {s['call'].lower()}, {abs(gap):.1f} points {'more' if gap > 0 else 'less'} than the main call"
    if "second_vs_main_faster_wear" in r:
        w = r["second_vs_main_faster_wear"]
        text += f" ({abs(w):.1f} {'more' if w > 0 else 'less'} if tyres wear 25% faster)"
    text += "."
    if s["past_data"]:
        text += f" Thin data: {_risk(s)}, so the strategist must judge the tyre."
    return text
