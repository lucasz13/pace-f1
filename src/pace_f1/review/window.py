"""When to pit: rank the next stop's lap and tyre over the coming laps (D-111, prototype).

A grade answers "was the call at lap k right?". This answers the pit wall's own
question at the end of lap k-1: "of stopping on lap k, k+1, ..., k+H, on which
tyre, which pays best, and why?". It is advice built from the same engine and
the same information set as the grade (ex-ante pace and wear, behaviour-model
rivals, the published flag, the car's tyre sets and stint support), never a
grade: nothing here is locked or tested.

Options. "Next stop on lap L onto compound c": the team's next stop (or an
extra one, if none is left) moved to L with compound c; later stops keep their
compounds and are spread evenly over the remaining laps, as a pit wall would
replan (D-108). Plans that break the tyre rules, need a set the car does not
have, or run a stint past the decision-time support are dropped, as in the
review (D-85, D-103). Keeping the later stops' number and compounds uses the
team's own later plan, as C-own does; for live use they would come from a
planner instead.

Values. All options run on the same worlds (CRN), under every model version,
with rivals driven by the behaviour model. Per option: expected points (and
places), the loss against the best option in each model version, the least
favourable of those, and the chance of being best (world bootstrap). The
**pit window** is the set of options not distinguishable from the best: the
paired loss is under `WINDOW_POINTS` or within two standard errors. The best
option is picked on the same worlds that value it, so the top value leans high;
the window, not a single lap, is the answer.

Reasons. Facts the agents turn into the 3-4 points of a brief, each with its
number, all from the simulation or the decision-time state: the tyre's lap-time
cost per lap, the stint length each option implies against its support, the
traffic on rejoining now, which rivals around the car the behaviour model
expects to stop first (undercut threat), and the flag picture.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from pace_f1.review.branches import (
    MIN_STINT,
    Variant,
    _push,
    _repair,
    _respace,
    allocate_stop_ages,
    exante_support,
    stint_support_gaps,
)
from pace_f1.review.oracle import (
    DecisionWorld,
    _focal_inventory,
    _tile_ws,
    decision_world,
    focal_real,
    start_state,
    values,
    world_set,
)
from pace_f1.sim.state import Strategy

HORIZON = 8                 # laps ahead the window looks (k .. k+HORIZON)
WINDOW_POINTS = 0.25        # options within this many points of the best are in the window
N_WORLDS = 256
MODELS = ("snapshot", "wear+25", "wear-25", "pitloss+2", "pitloss-2", "overtake-x2", "rivals-react-x3")


@dataclass
class WindowResult:
    year: int
    rnd: int
    driver: str
    lap: int
    options: list[dict]
    window: list[str]
    best: str
    reasons: dict
    models: list[str]
    n_worlds: int
    seconds: float = 0.0
    notes: list[str] = field(default_factory=list)

    def label(self, o: dict) -> str:
        return f"L{o['stop_lap']} {o['compound']}" if o["stop_lap"] else "no stop in window"


def _options(dw: DecisionWorld, focal: str, horizon: int, live: bool = False,
             must_stop: bool = False, tyre_life: dict[str, int] | None = None) -> list[Variant]:
    """The options at lap k: next stop on lap L (k..k+horizon) onto compound c, and staying out.

    Review mode (default): the stops after the next one keep the team's own plan
    (C-own, re-spaced) and the team's plan is an option. Live mode (D-112): nothing
    of the team's plan after lap k-1 is used. Each option finishes with the fewest
    further stops the tyre data supports (none, else one halfway, on the hardest
    supported compound), and "stay out" means no stop in the next `horizon` laps,
    then the same rule.

    `must_stop` (team information, D-113): the car stops now, so only lap k is
    offered, onto each compound, and no stint-support limit removes an option
    (the stop is not a choice; only the tyre is).

    `tyre_life` (team information, D-114): the team's expected maximum stint per
    compound replaces the decision-time support for those compounds.
    """
    ctx, k = dw.ctx, dw.lap
    race = _focal_inventory(dw, dw.models["snapshot"], focal)
    car = next(c for c in race.cars if c.driver_id == focal)
    real = allocate_stop_ages(car, focal_real(ctx, focal, k), k) or ctx.real[focal]
    support = {**exante_support(race, ctx.real, k), **(tyre_life or {})}
    st0, i0 = dw.state, ctx.ids.index(focal)
    cur_c = st0.compound_names[int(np.ravel(st0.compound)[i0])]       # the tyre on the car now
    cur_age = int(np.ravel(st0.tyre_age)[i0])                          # its age at the end of lap k-1
    past = [s for s in real.stops if s[0] < k]
    if past and k - past[-1][0] < MIN_STINT:
        return []
    future = [] if live else [s for s in real.stops if s[0] >= k]
    later = future[1:]
    comps = [c for c in ("SOFT", "MEDIUM", "HARD") if c in race.deg_mean]
    # a compound may run as long as the team's own plan runs it from here (D-103)
    real_len: dict[str, int] = {}
    for c, age, _ in ([] if live else stint_support_gaps(race, real, k, {})):
        real_len[c] = max(real_len.get(c, 0), age)
    out: list[Variant] = []
    seen = set()

    def runnable(stops: list, L: int | None, c: str | None, strict: bool = True) -> Strategy | None:
        """The plan as the car can run it, or None (illegal, or, when strict, a stint past the data)."""
        stops = _push(stops, race.total_laps)
        if stops is None:
            return None
        fixed = _repair(race, car, stops, L if L is not None else -1)
        if fixed is None or (L is not None and (L, c) not in fixed):
            return None
        plan = allocate_stop_ages(car, Strategy(stops=tuple(fixed)), k)
        if plan is None:
            return None
        gaps = stint_support_gaps(race, plan, k, support)
        if live and strict:
            # the tyre on the car must also reach its next stop within its supported
            # life (D-114); stopping on this lap always passes
            nxt = next((s for s, _ in plan.stops if s >= k), race.total_laps)
            if nxt > k and cur_age + nxt - (k - 1) > support.get(cur_c, race.total_laps):
                return None
        used = any(plan.age_at_stop(j) > 0 for j, (s, _) in enumerate(plan.stops) if s >= k)
        if strict and gaps and (used or any(age > real_len.get(cc, 0) for cc, age, _ in gaps)):
            return None
        return plan

    for L in range(k, (k if must_stop else min(k + horizon, race.total_laps - MIN_STINT)) + 1):
        for c in comps:
            rest = _respace(later, L, race.total_laps) if later else []
            plan = runnable(past + [(L, c)] + (rest or []), L, c)
            if plan is None and not later:
                # the team's plan has no later stop, so an early stop would leave a final
                # stint past the data: offer it with one extra stop halfway (D-112),
                # on the hardest compound that the data supports
                M = L + (race.total_laps - L) // 2
                for c2 in reversed(comps):
                    plan = runnable(past + [(L, c), (M, c2)], L, c)
                    if plan is not None:
                        rest = [(M, c2)]
                        break
            if plan is None and must_stop:
                # the stop is forced (D-113): if no supported plan follows, keep the
                # fewest-stop plan the rules allow rather than offer no tyre at all
                plan, rest = runnable(past + [(L, c)], L, c, strict=False), []
            if plan is None or plan.stops in seen:
                continue
            seen.add(plan.stops)
            out.append(Variant(f"L{L}_{c}", plan, f"next stop L{L} on {c}"
                               + (", later " + ", ".join(f"L{s} {cc}" for s, cc in rest) if rest else "")
                               + (" (one stop more than the team's plan)" if rest and not later and not live
                                  else "")))
    if live and not must_stop:
        # stay out: no stop in the window, then the fewest further stops the data supports
        S = k + horizon + 1
        tries = [(past, [])] + [(past + [(S, c2)], [(S, c2)]) for c2 in reversed(comps)]
        tries += [(past + [(S, c2), (S + (race.total_laps - S) // 2, c3)],
                   [(S, c2), (S + (race.total_laps - S) // 2, c3)]) for c2 in reversed(comps) for c3 in reversed(comps)]
        for stops, extra in tries:
            if extra and S >= race.total_laps - MIN_STINT:
                break
            plan = runnable(list(stops), None, None)
            if plan is not None and plan.stops not in seen:
                out.append(Variant("NO_STOP_IN_WINDOW", plan, f"no stop in the next {horizon} laps"
                                   + (", then " + ", ".join(f"L{s} {cc}" for s, cc in plan.stops if s >= k)
                                      if any(s >= k for s, _ in plan.stops) else ", no further stop")))
                break
    elif live:
        pass                                     # must stop: staying out is not an option
    elif not future or future[0][0] > k + horizon:
        # the team's own plan, if its next stop lies beyond the window (or there is none)
        out.append(Variant("NO_STOP_IN_WINDOW", real, "next stop after the window (team's own plan)"))
    elif real.stops not in seen:
        L, c = future[0]
        out.append(Variant(f"L{L}_{c}", real, f"team's plan: next stop L{L} on {c}"))
    team = future[0] if future else None
    return [dataclasses.replace(v, note=v.note + (" (team's plan)" if team and v.action == f"L{team[0]}_{team[1]}"
                                                  and "team's plan" not in v.note else "")) for v in out]


def _rollout(dw, model, focal, variants, ws, live: bool = False):
    """(per variant: (S,N) finishing positions), plus the plan sets each world ran."""
    from pace_f1.review.behaviour_vec import rollout

    race = dataclasses.replace(_focal_inventory(dw, dw.models[model], focal),
                               max_stint=exante_support(dw.models[model], dw.ctx.real, dw.lap),
                               sc_free_stop=live)              # D-115: live mode only
    ids, V, S = dw.ctx.ids, len(variants), ws.n
    big = _tile_ws(ws, V)
    plan_sets = []
    for v in variants:
        ps = dict(dw.ctx.real)
        ps[focal] = v.plan
        plan_sets += [ps] * S
    driven = set(ids) - {focal}
    forced = {}
    if dw.flag is not None and getattr(dw.flag, "focal_can_commit", False):
        forced.update({d: (dw.lap, None) for d in dw.flag.blocked if d in driven})
    # No D-95 safety-car rule for the focal car here: each option is an explicit
    # stop lap, and the rule would turn "stop on lap 13" into "stop under the
    # safety car" whenever one comes near it. A stop under a flag is its own option.
    res, ran = rollout(race, plan_sets, start_state(dw, big), big.scen, dw.ctx.policy, dw.ctx.event_name,
                       driven, big.noise, dw.history, rival_rule=None, forced=forced or None)
    return [res.finish_position[b * S:(b + 1) * S] for b in range(V)], ran


def _rival_threats(dw: DecisionWorld, focal: str, ran: list[dict], S: int, horizon: int) -> dict:
    """The pit-wall view at the decision, the cars around the focal one and their simulated stops.

    For each car within two places, the chance the behaviour model has it stop
    within the window, and its median stop lap there (first option's worlds).
    Also the traffic on rejoining if the car stopped now: places lost and the gap
    to the car it would rejoin behind.
    """
    from pace_f1.review.card import decision_pit_loss
    from pace_f1.review.realstate import pit_wall_view

    ctx, k = dw.ctx, dw.lap
    loss = decision_pit_loss(ctx, k)
    v = pit_wall_view(ctx.year, ctx.rnd, k - 1, loss).reset_index(drop=True)
    v = v[v.lap_end_session_s.notna()].reset_index(drop=True)
    if focal not in set(v.driver_id):
        return {"pit_loss_s": round(loss, 1), "around": []}
    i = int(v.index[v.driver_id == focal][0])
    t0 = float(v.at[i, "lap_end_session_s"])
    around = []
    for j in range(max(0, i - 2), min(len(v), i + 3)):
        if j == i:
            continue
        d = v.at[j, "driver_id"]
        stops = [min((s for s, _ in ran[w][d].stops if s >= k), default=None) for w in range(S)]
        first = [s for s in stops if s is not None and s <= k + HORIZON]
        around.append({"driver": d, "place": j + 1, "gap_s": round(float(v.at[j, "lap_end_session_s"]) - t0, 1),
                       "compound": str(v.at[j, "compound"]), "tyre_age": None if pd.isna(v.at[j, "tyre_life"]) else int(v.at[j, "tyre_life"]),
                       "p_stop_in_window": round(len(first) / S, 2),
                       "median_stop_lap": int(np.median(first)) if first else None})
    flag = getattr(dw.flag, "kind", None)
    if flag in ("SC", "VSC"):
        # under a SC/VSC the stop is cheaper and the field bunches: green gaps say little.
        # The car can stop under the flag on the decision lap itself: either it is
        # declared before the car's commit point, or it was already out when the car
        # finished the lap before (the k+1 case and every later lap it still runs).
        from pace_f1.review.oracle import REVIEW_SC_DISCOUNT
        fl = loss * REVIEW_SC_DISCOUNT
        # rejoin under the flag: every rival that the simulation stops on this lap
        # loses the same flag stop, so count, world by world, who stays ahead (D-115)
        gaps = {d: float(t) - t0 for d, t in zip(v.driver_id, v.lap_end_session_s) if d != focal}
        places = []
        for w in range(S):
            ahead = sum(1 for d, g in gaps.items()
                        if d in ran[w] and g + (fl if any(s == k for s, _ in ran[w][d].stops) else 0.0) < fl)
            places.append(ahead + 1)
        return {"pit_loss_s": round(loss, 1), "flag": flag,
                "rejoin_place_under_flag": round(float(np.mean(places)), 1),
                "rivals_stopping_this_lap": round(float(np.mean([sum(any(s == k for s, _ in ran[w][d].stops)
                                                                     for d in gaps if d in ran[w])
                                                                 for w in range(S)])), 1),
                "pit_loss_under_flag_s": round(loss * REVIEW_SC_DISCOUNT, 1),
                "can_reach_pit_entry": bool(dw.flag.focal_can_commit or dw.flag.min_duration_s > 0),
                "flag_out_for_s": round(float(dw.flag.min_duration_s), 1),
                "cars_that_cannot_stop_this_lap": list(dw.flag.blocked), "place_now": i + 1, "around": around}
    rejoin = t0 + loss
    behind = v[v.lap_end_session_s > rejoin]
    ahead_after = v[(v.lap_end_session_s <= rejoin) & (v.driver_id != focal)]
    return {"pit_loss_s": round(loss, 1), "place_now": i + 1,
            "rejoin_place_if_stop_now": len(ahead_after) + 1,
            "places_lost_if_stop_now": len(ahead_after) + 1 - (i + 1),
            "gap_to_car_ahead_on_rejoin_s": (round(rejoin - float(ahead_after.lap_end_session_s.max()), 1)
                                             if len(ahead_after) else None),
            "gap_to_car_behind_on_rejoin_s": (round(float(behind.lap_end_session_s.min()) - rejoin, 1)
                                              if len(behind) else None),
            "around": around}


def pit_window(ctx, p, horizon: int = HORIZON, models=MODELS, n: int = N_WORLDS, team: bool = False,
               seed_key: str | None = None, live: bool = False, must_stop: bool = False,
               tyre_life: dict[str, int] | None = None) -> WindowResult:
    """Rank the next stop's lap and tyre for decision point `p` (a review.points.DecisionPoint)."""
    import time

    t0 = time.time()
    dw = decision_world(ctx, p.lap, p.flag)
    variants = _options(dw, p.driver_id, horizon, live=live, must_stop=must_stop, tyre_life=tyre_life)
    if len(variants) < 2:
        raise ValueError("fewer than two options the car can run")
    scored = ctx.team_of(p.driver_id) if team else [p.driver_id]
    idx = [ctx.ids.index(d) for d in scored]
    ws = world_set(dw.models["snapshot"], n, seed_key or f"{p.key}_window", dw.flag, ctx.year)
    models = [m for m in models if m in dw.models]
    pts, pos, threats = {}, {}, {}
    for m in models:
        res, ran = _rollout(dw, m, p.driver_id, variants, ws, live=live)
        vals = [values(fp, idx) for fp in res]
        pts[m] = np.array([v[0] for v in vals])          # (V, S)
        pos[m] = np.array([v[1] for v in vals])
        if m == "snapshot":
            threats = _rival_threats(dw, p.driver_id, ran, n, horizon)
    V = len(variants)
    snap = pts["snapshot"]
    mean = snap.mean(axis=1)
    b = int(np.argmax(mean))
    d = snap - snap[b]                                   # paired against the best, per world
    se = d.std(axis=1, ddof=1) / np.sqrt(n)
    rng = np.random.default_rng(0)
    wins = np.zeros(V)
    for _ in range(500):
        i = rng.integers(0, n, n)
        wins[np.argmax(snap[:, i].mean(axis=1))] += 1
    worst = np.array([max(pts[m][:, :].mean(axis=1).max() - pts[m][j].mean() for m in models) for j in range(V)])
    # loss against the overall best option, in each model version (the grade's robust rule: min)
    vs_best = {m: pts[m][b].mean() - pts[m].mean(axis=1) for m in models}
    options = []
    for j, v in enumerate(variants):
        stop = None if v.action == "NO_STOP_IN_WINDOW" else int(v.action.split("_")[0][1:])
        options.append({"option": v.action, "stop_lap": stop,
                        "compound": None if stop is None else v.action.split("_", 1)[1],
                        "plan": v.note, "points": round(float(mean[j]), 2),
                        "places": round(float(pos["snapshot"][j].mean()), 2),
                        "loss_vs_best": round(float(-d[j].mean()), 2), "se": round(float(se[j]), 2),
                        "worst_model_loss": round(float(worst[j]), 2),
                        "loss_vs_best_min_over_models": round(float(min(vs_best[m][j] for m in models)), 2),
                        "loss_vs_best_max_over_models": round(float(max(vs_best[m][j] for m in models)), 2),
                        "chance_best": round(float(wins[j] / 500), 2),
                        "points_by_model": {m: round(float(pts[m][j].mean()), 2) for m in models}})
    window = [o["option"] for o in options
              if o["loss_vs_best"] <= max(WINDOW_POINTS, 2 * o["se"])]
    options.sort(key=lambda o: -o["points"])
    reasons = _reasons(dw, p.driver_id, variants, options, window, threats, tyre_life=tyre_life)
    return WindowResult(ctx.year, ctx.rnd, p.driver_id, p.lap, options, window, variants[b].action, reasons,
                        models, n, round(time.time() - t0, 1),
                        notes=["advice, not a grade: the best option is picked on the worlds that value it",
                               ("live: no part of the team's plan after lap k-1 is used; each option finishes "
                                "with the fewest further stops the tyre data supports") if live else
                               "later stops keep the team's own number and compounds (C-own), re-spaced"])


def _reasons(dw, focal, variants, options, window, threats, tyre_life: dict[str, int] | None = None) -> dict:
    """Decision-time facts behind the ranking, with their numbers (for the agents' brief)."""
    from pace_f1.review.card import model_view

    snap = dw.models["snapshot"]
    car = next(c for c in snap.cars if c.driver_id == focal)
    support = {**exante_support(snap, dw.ctx.real, dw.lap), **(tyre_life or {})}
    out = {"support_laps": support, "traffic": threats,
           "flag": getattr(dw.flag, "kind", None) if dw.flag is not None else None}
    st, i = dw.state, dw.ctx.ids.index(focal)
    out["current_tyre"] = {"compound": st.compound_names[int(np.ravel(st.compound)[i])],
                           "age": int(np.ravel(st.tyre_age)[i])}
    out["wear_s_per_lap"] = {c: round(snap.ref_lap_s * float(v) / 1000, 3) for c, v in snap.deg_mean.items()}
    out["stints"] = []
    k = dw.lap
    for v in variants:
        ends = [s for s, _ in v.plan.stops if s >= k] + [snap.total_laps]
        starts = [s for s, _ in v.plan.stops if s >= k]
        lens = [ends[j + 1] - starts[j] for j in range(len(starts))]
        out["stints"].append({"option": v.action, "stint_laps_after_stop": lens})
    _ = (car, model_view)  # kept for the card hook (rejoin traffic now is on the decision card)
    return out


def brief(r: WindowResult, team_option: str | None = None, max_points: int = 4) -> dict:
    """The decision and its 3-4 key reasons, each with its number (D-111).

    Deterministic: every sentence is filled from the simulation or the
    decision-time state, so the checker can trace it. The agents may reword it,
    never change a number or the order of the options.
    """
    opts = {o["option"]: o for o in r.options}
    best = opts[r.best]
    name = (lambda o: "no stop in the next laps" if o["stop_lap"] is None
            else f"stop on lap {o['stop_lap']} for {o['compound'].lower()}s")
    rs = r.reasons
    tr = rs.get("traffic") or {}
    window = [opts[w] for w in r.window]
    if len(window) > 1:
        laps = sorted({o["stop_lap"] for o in window if o["stop_lap"]})
        stay = any(o["stop_lap"] is None for o in window)
        if not laps:
            decision = f"{name(best).capitalize()}"
        elif stay:                               # stopping and staying out are within the noise
            span = f"lap {laps[0]}" if len(laps) == 1 else f"lap {laps[0]}-{laps[-1]}"
            decision = f"Close call: stop on {span} or stay out; {name(best)} is marginally best"
        elif len(laps) == 1:                     # one lap, several tyres about equal
            tyres = sorted({o["compound"].lower() + "s" for o in window if o["compound"]})
            decision = (f"Stop on lap {laps[0]}; {' or '.join(tyres)} about equal, "
                        f"{best['compound'].lower()}s marginally best")
        else:
            decision = f"Pit between lap {laps[0]} and lap {laps[-1]}; {name(best)} is marginally best"
    else:
        decision = f"{name(best).capitalize()}"
    points: list[tuple[float, str]] = []
    # 1. value against the next best clear alternative (or the team's plan)
    ref = opts.get(team_option) if team_option else None
    if ref is None or ref["option"] == best["option"]:
        ref = next((o for o in r.options if o["option"] not in r.window), None)
    if ref is not None:
        lo = ref["loss_vs_best_min_over_models"]
        if len(r.models) == 1:                  # fast (live) mode: no model check, give the noise instead
            hold = f"give or take {2 * ref['se']:.1f} (fast mode: one model version)"
        else:
            hold = (f"at least {lo:.1f} in every one of the {len(r.models)} model versions" if lo > 0
                    else f"but not in every model version (smallest: {lo:+.1f})")
        points.append((9, f"Worth {ref['loss_vs_best']:.1f} points over {name(ref)}"
                          + (" (the team's plan)" if team_option and ref["option"] == team_option else "")
                          + f"; {hold}."))
    # 2. the flag
    if tr.get("flag"):
        if tr.get("can_reach_pit_entry") and tr.get("flag_out_for_s"):
            points.append((10, (f"{tr['flag']} still out (for {tr['flag_out_for_s']:.0f} s so far): a stop this lap "
                               f"costs about {tr['pit_loss_under_flag_s']:.0f} s instead of {tr['pit_loss_s']:.0f} s, "
                               "for as long as it stays out.")))
        elif tr.get("can_reach_pit_entry"):
            points.append((10, (f"{tr['flag']} out and the car can still reach the pit entry: a stop costs about "
                               f"{tr['pit_loss_under_flag_s']:.0f} s instead of {tr['pit_loss_s']:.0f} s.")))
        else:
            points.append((10, f"{tr['flag']} out but the car is past the pit entry: the cheap stop is next lap."))
    # 3. rivals around: undercut threat or a car to cover
    threat = [a for a in tr.get("around", []) if a["p_stop_in_window"] >= 0.5 and a["median_stop_lap"]]
    if threat:
        s = "; ".join(f"{a['driver']} (P{a['place']}, {a['gap_s']:+.1f} s, {a['compound'].lower()}"
                      + (f" {a['tyre_age']} laps" if a.get("tyre_age") is not None else "")   # age can be unrecorded
                      + f") {a['p_stop_in_window']:.0%} by L{a['median_stop_lap']}" for a in threat[:2])
        first = best["stop_lap"] and best["stop_lap"] <= min(a["median_stop_lap"] for a in threat[:2])
        ahead = [a for a in threat[:2] if a["gap_s"] < 0]
        behind = [a for a in threat[:2] if a["gap_s"] >= 0]
        tail = ""
        if first and ahead and not behind:
            tail = " Stopping first is the chance to undercut them."
        elif first and behind and not ahead:
            tail = " Stopping first covers their undercut."
        elif first:
            tail = " Stopping first undercuts the cars ahead and covers the ones behind."
        points.append((7, f"Cars around are expected to stop soon: {s}.{tail}"))
    # 4. tyres
    ct, wear = rs.get("current_tyre") or {}, rs.get("wear_s_per_lap") or {}
    if ct.get("compound") in wear and best["stop_lap"]:
        slower = wear[ct["compound"]] * (ct.get("age") or 0)
        stint = next((s["stint_laps_after_stop"] for s in rs.get("stints", []) if s["option"] == best["option"]), [])
        sup = (rs.get("support_laps") or {}).get(best["compound"])
        n_laps = stint[0] if stint else None
        past_data = n_laps is not None and sup is not None and n_laps > sup
        points.append((6, (f"The {ct['compound'].lower()} is {ct.get('age')} laps old, about {slower:.1f} s a lap slower "
                          f"than a new set; a {best['compound'].lower()} from lap {best['stop_lap']} runs "
                          + (f"{n_laps} laps, more than the {sup} the tyre data supports, so the later stops "
                             "are uncertain." if past_data else
                             f"{n_laps if n_laps is not None else '?'} laps (supported: {sup})."))))
    # 5. rejoin traffic (green only)
    if "rejoin_place_if_stop_now" in tr and best["stop_lap"] == r.lap:
        gb = tr.get("gap_to_car_behind_on_rejoin_s")
        points.append((5, f"Stopping now rejoins P{tr['rejoin_place_if_stop_now']} "
                          f"({tr['places_lost_if_stop_now']} place(s) lost)"
                          + (f", {gb:.1f} s ahead of the next car." if gb is not None else ".")))
    # 6. cost of waiting
    later = sorted((o for o in r.options if o["stop_lap"] and o["compound"] == best["compound"]
                    and best["stop_lap"] and o["stop_lap"] > best["stop_lap"]), key=lambda o: o["stop_lap"])
    if len(later) >= 2:
        per_lap = (later[1]["loss_vs_best"]) / (later[1]["stop_lap"] - best["stop_lap"])
        points.append((4, (f"Each lap of waiting costs about {per_lap:.1f} points "
                          f"(lap {later[0]['stop_lap']}: -{later[0]['loss_vs_best']:.1f}, "
                          f"lap {later[1]['stop_lap']}: -{later[1]['loss_vs_best']:.1f}).")))
    points.sort(key=lambda x: -x[0])
    return {"lap": r.lap, "driver": r.driver, "decision": decision + ".",
            "key_points": [s for _, s in points[:max_points]],
            "window": r.window, "best": r.best, "basis": (f"{r.n_worlds} simulated races per option, "
                                                          f"{len(r.models)} model versions; advice, not a grade.")}
