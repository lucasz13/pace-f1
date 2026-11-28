"""Review every decision point of one race, with a cheap screen first (plan §2).

**Cascade.** Each point first gets one screen arm: snapshot model, C-own, small
world sets. A point goes on to the full review (every model of the ambiguity
set × {C-own, C-typ},
fresh worlds) only if the screen's loss reaches `SCREEN_POINTS` points or
`SCREEN_POSITIONS` positions. These are set below any blunder threshold S2 can
choose (δ ≥ 1 point), so a later δ never needs the screened-out points again.

**Validity.** The full review uses world sets keyed apart from the screen's, so
its e-values are independent of the decision to run it. A screened-out point
keeps e = 1, a valid e-value. Every point counts in the e-BH denominator.

**Early stop inside the full review.** A flag needs every arm to agree, so the
arms run in a fixed order and stop at the first one whose mean loss is below
the screen thresholds on both scales: no δ that S2 can choose would flag it.
The point's e-value is then the minimum over the arms computed. That is still
an e-value: it never exceeds the first arm's, whose expectation under H0 is at
most 1. Points that survive every arm get the full minimum.

**Confirmation** (2024 dev run). A season has ~3000 points, so e-BH at q = 0.1
needs e ~ 3e4 for a single flag; 128 score worlds reach about 10 for a 2-point
loss, because one world's points swing by ~12. Points whose full review loses
at least the mistake δ in points (`CONFIRM_POINTS`; D-110, places are not tested)
on every arm are re-scored on fresh, larger world sets (`CONFIRM`). The point's
e-value is then taken from the confirmation alone:

* not a candidate: e = 1;
* candidate, every arm run: e = min over the confirmation arms;
* candidate, stopped early (an arm's loss fell below both thresholds): e = 0.

Validity: the candidates are chosen from the full review's worlds, independent
of the confirmation's, so E[e | candidate] <= 1 under H0 in the true model,
provided that model's arm is among those run; a stopped point has e = 0, so
E[e] <= P(not candidate) + P(candidate) = 1. Arms run in increasing order of
their full-review loss, the one most likely to clear the call first.

**Sequential confirmation and the test family** (D-109). An arm starts on
CONFIRM[1] score worlds and gets further fresh sets while its evidence is still
building (`want_more`), up to CONFIRM_BATCHES sets. The selected alternative is
fixed by the selection worlds, so the per-world differences stay i.i.d. and the
betting e-value, a test martingale, is valid at this data-dependent stopping
time. The season's e-BH then runs over the confirmation candidates only: they
are chosen on worlds independent of the confirmation's, so their confirmation
e-values are valid given the selection, and e-BH controls the false discovery
rate among them; a point that is not a candidate cannot be flagged. The mistake
δ is 1 point (0.5 places), the blunder δ 2 points (1 place).

**Who is scored** (§2.5, D-71). Driver points, except a call that involves both
cars: the teammate stopped within one lap of k, or a SC/VSC is out (where
stacking is the question). Those are scored on the team's combined points.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from pace_f1.review.behaviour_vec import TyreFeasibilityError
from pace_f1.review.branches import action_of
from pace_f1.review.oracle import (
    DecisionWorld,
    RaceContext,
    decision_world,
    evaluate_arm,
    world_set,
)
from pace_f1.review.points import DecisionPoint, decision_points
from pace_f1.review.stats import betting_evalue, robust_evalue

SCREEN = (32, 64)                 # selection, score worlds
FULL = (64, 128)
SCREEN_POINTS = 0.5
SCREEN_POSITIONS = 0.25
CONTINUATIONS = ("own", "typ")
CONFIRM = (64, 1024)              # selection, score worlds per set
CONFIRM_POINTS = 1.0              # the mistake δ (D-109), on each scale
CONFIRM_POSITIONS = 0.5            # reported only; D-110 tests points
CONFIRM_BATCHES = 8               # at most 8 sets of score worlds per arm (D-109)
CONFIRM_E_STOP = 1000.0           # e at the mistake δ beyond which more worlds change nothing
KEY = ["year", "round", "driver_id", "lap"]
REVIEW_VERSION = "sets_d109"


def require_current(arms: pd.DataFrame) -> None:
    versions = set(arms.review_version.dropna()) if "review_version" in arms else set()
    if versions != {REVIEW_VERSION}:
        raise RuntimeError(f"review artifacts have version {sorted(versions)}, expected {REVIEW_VERSION}; rebuild the season")


def scored_cars(ctx: RaceContext, p: DecisionPoint) -> list[str]:
    team = ctx.team_of(p.driver_id)
    mates = [d for d in team if d != p.driver_id]
    near = any(abs(lap - p.lap) <= 1 for m in mates for lap, _ in ctx.real[m].stops)
    return team if (mates and (near or p.flag is not None)) else [p.driver_id]


def _arm_row(p: DecisionPoint, stage: str, a, scored: list[str]) -> dict:
    return {"review_version": REVIEW_VERSION,
            "year": p.year, "round": p.rnd, "driver_id": p.driver_id, "lap": p.lap,
            "reasons": "+".join(p.reasons), "flag": None if p.flag is None else p.flag.kind,
            "scored": "+".join(scored), "stage": stage, "model": a.model,
            "continuation": a.continuation, "actual": a.actual, "selected": a.selected,
            "selected_note": a.selected_note,
            "loss_points": a.loss_points.get("mean"), "loss_points_se": a.loss_points.get("se"),
            "loss_positions": a.loss_positions.get("mean"),
            "loss_positions_se": a.loss_positions.get("se"),
            "e_points": a.e_points, "e_positions": a.e_positions, "e": a.e,
            "table": json.dumps(a.table),
            "d_points": json.dumps(a.d_points), "d_positions": json.dumps(a.d_positions),
            "bound_points": a.bound_points, "bound_positions": a.bound_positions}


def _abstain_row(ctx: RaceContext, p: DecisionPoint, reason: str) -> dict:
    """Keep an unreviewable point in the multiple-testing denominator with e=1."""
    actual = action_of(ctx.real[p.driver_id], p.lap)
    return {"review_version": REVIEW_VERSION,
            "year": p.year, "round": p.rnd, "driver_id": p.driver_id, "lap": p.lap,
            "reasons": "+".join(p.reasons), "flag": None if p.flag is None else p.flag.kind,
            "scored": "+".join(scored_cars(ctx, p)), "stage": "screen", "model": "abstain",
            "continuation": "none", "actual": actual, "selected": actual,
            "selected_note": f"abstained: {reason}", "loss_points": 0.0,
            "loss_points_se": 0.0, "loss_positions": 0.0, "loss_positions_se": 0.0,
            "e_points": 1.0, "e_positions": 1.0, "e": 1.0,
            "table": "[]", "d_points": "[]", "d_positions": "[]",
            "bound_points": 0.0, "bound_positions": 0.0, "abstained": True}


def review_point(ctx: RaceContext, p: DecisionPoint, full: bool | None = None,
                 early_stop: bool = True) -> list[dict]:
    """Screen one point, then the full review if it passes (or if `full` forces it)."""
    from pace_f1.data.compound_check import compound_conflicts
    from pace_f1.review.branches import allocate_stop_ages, exante_support, stint_support_gaps
    from pace_f1.review.oracle import _focal_inventory, focal_real
    from pace_f1.review.tyre_sets import (
        future_dry_fits,
        inventory_source,
        race_fitted_sets,
        uniform_retained_used_age,
        unmodelled_future_used_stints,
    )

    if inventory_source(ctx.year, ctx.rnd, p.driver_id) is None:
        return [_abstain_row(ctx, p, "pre-race tyre inventory unavailable (no sheet, weekend data unsound)")]
    from pace_f1.sim.inputs import regulatory_min_stops

    if regulatory_min_stops(f"{ctx.year}_{ctx.rnd}"):
        return [_abstain_row(ctx, p, "a mandatory minimum number of stops applies (Monaco 2025); not modelled")]
    if compound_conflicts(ctx.year, ctx.rnd, [p.driver_id], ["R"]):
        return [_abstain_row(ctx, p, "race tyre compound disputed between timing sources (FastF1 vs OpenF1)")]
    # a later used fit is modelled at its recorded age (D-108); without one, abstain
    recorded = {(s + 1, c) for s, c, a in race_fitted_sets(ctx.year, ctx.rnd, p.driver_id, p.lap)
                if a is not None}
    for first_lap, compound in unmodelled_future_used_stints(ctx.year, ctx.rnd, p.driver_id, p.lap):
        if (first_lap, compound) in recorded:
            continue
        if uniform_retained_used_age(ctx.year, ctx.rnd, p.driver_id, compound, p.lap) is None:
            return [_abstain_row(ctx, p, f"future actual {compound} stint starts on used set at "
                                         f"L{first_lap}; no recorded tyre age")]
    dw: DecisionWorld = decision_world(ctx, p.lap, p.flag)
    race = _focal_inventory(dw, dw.models["snapshot"], p.driver_id)
    car = next(c for c in race.cars if c.driver_id == p.driver_id)
    plan = allocate_stop_ages(car, focal_real(ctx, p.driver_id, p.lap), p.lap)
    if plan is None:
        return [_abstain_row(ctx, p, "future actual plan has no distinct sourced dry sets")]
    for stop_lap, compound, fresh in future_dry_fits(ctx.year, ctx.rnd, p.driver_id, p.lap):
        stop_idx = next((i for i, stop in enumerate(plan.stops) if stop == (stop_lap, compound)), None)
        if stop_idx is None or fresh is None or (plan.age_at_stop(stop_idx) == 0) != fresh:
            return [_abstain_row(ctx, p,
                                 f"future actual {compound} fit at L{stop_lap} cannot be assigned to a sourced set")]
    support = exante_support(race, ctx.real, p.lap)
    gaps = [(c, age, bound) for c, age, bound in stint_support_gaps(race, plan, p.lap, support)
            if c in car.used_set_ages]
    if gaps:
        compound, projected, bound = gaps[0]
        return [_abstain_row(ctx, p,
                             f"used set {compound} reaches age {projected}, beyond decision-time support {bound}")]
    scored = scored_cars(ctx, p)
    snap = dw.models["snapshot"]
    rows = []
    sel = world_set(snap, SCREEN[0], p.key + "_screen_select", dw.flag, ctx.year)
    sco = world_set(snap, SCREEN[1], p.key + "_screen_score", dw.flag, ctx.year)
    try:
        a = evaluate_arm(dw, p.driver_id, "snapshot", "own", sel, sco, scored)
    except TyreFeasibilityError as exc:
        return [_abstain_row(ctx, p, str(exc))]
    if len(a.table) < 2:               # nothing to compare: not a judged call (D-89)
        return [_abstain_row(ctx, p, "no alternative the car could run under its own plan "
                                     "(tyre sets left, supported stint length)")]
    rows.append(_arm_row(p, "screen", a, scored))
    passes = ((a.loss_points.get("mean") or 0.0) >= SCREEN_POINTS
              or (a.loss_positions.get("mean") or 0.0) >= SCREEN_POSITIONS)
    if full is False or (full is None and not passes):
        return rows
    sel = world_set(snap, FULL[0], p.key + "_select", dw.flag, ctx.year)
    sco = world_set(snap, FULL[1], p.key + "_score", dw.flag, ctx.year)
    for m, c in arm_order(dw):
        try:
            a = evaluate_arm(dw, p.driver_id, m, c, sel, sco, scored)
        except TyreFeasibilityError as exc:
            return [_abstain_row(ctx, p, str(exc))]
        rows.append(_arm_row(p, "full", a, scored))
        if (early_stop and (a.loss_points.get("mean") or 0.0) < SCREEN_POINTS
                and (a.loss_positions.get("mean") or 0.0) < SCREEN_POSITIONS):
            break                      # this arm exonerates the call at every δ S2 can choose
    return rows


def confirm_candidates(arms: pd.DataFrame) -> pd.DataFrame:
    """Points whose full review loses at least the mistake δ in points on every arm (D-110).

    One row per point with its arm order for the confirmation (smallest
    full-review loss first). An early-stopped point has an arm below both
    screen thresholds, so it is never a candidate.
    """
    full = arms[arms.stage == "full"]
    out = []
    for k, g in full.groupby(KEY, sort=False):
        if g.loss_points.min() >= CONFIRM_POINTS:
            g = g.sort_values(["loss_points", "loss_positions"])
            out.append(dict(zip(KEY, k), order=list(zip(g.model, g.continuation))))
    return pd.DataFrame(out, columns=KEY + ["order"])


def confirm_e(d_pts, d_pos, bound_points: float, bound_positions: float) -> float:
    """The arm's points e-value at the mistake δ, the one that steers the extra worlds (D-110).

    Places are not tested; `d_pos` and `bound_positions` are kept for the caller's signature.
    """
    return betting_evalue(np.asarray(d_pts, dtype=float), CONFIRM_POINTS, bound_points)


def want_more(d_pts, d_pos, bound_points: float, bound_positions: float) -> bool:
    """Whether a confirmation arm gets another set of CONFIRM[1] worlds (D-109).

    No when: CONFIRM_BATCHES sets are done; the arm's mean points loss is below
    the mistake δ (it clears the call, D-110); its points e-value reached
    CONFIRM_E_STOP (more worlds cannot change a flag); or, after two sets, its
    e-value is below 1 (the evidence points the other way).
    """
    n = len(d_pts) // CONFIRM[1]
    if n >= CONFIRM_BATCHES or len(d_pts) == 0:
        return False
    if sum(d_pts) / len(d_pts) < CONFIRM_POINTS:
        return False
    e = confirm_e(d_pts, d_pos, bound_points, bound_positions)
    return e < CONFIRM_E_STOP and not (n >= 2 and e < 1.0)


def confirm_point(ctx: RaceContext, p: DecisionPoint, order: list[tuple[str, str]]) -> list[dict]:
    """Re-score a candidate on fresh worlds, arm by arm, stopping once an arm clears it.

    Each arm starts on CONFIRM[1] score worlds and gets further fresh sets of the
    same size while `want_more` says so. The first set is the one D-103 used.
    """
    dw = decision_world(ctx, p.lap, p.flag)
    scored = scored_cars(ctx, p)
    snap = dw.models["snapshot"]
    sel = world_set(snap, CONFIRM[0], p.key + "_confirm_select", dw.flag, ctx.year)
    sco = world_set(snap, CONFIRM[1], p.key + "_confirm_score", dw.flag, ctx.year)

    def more(d_pts, d_pos, bp, bq):
        if not want_more(d_pts, d_pos, bp, bq):
            return None
        b = len(d_pts) // CONFIRM[1]
        return world_set(snap, CONFIRM[1], f"{p.key}_confirm_score_{b}", dw.flag, ctx.year)

    rows = []
    for m, c in order:
        a = evaluate_arm(dw, p.driver_id, m, c, sel, sco, scored, more=more)
        rows.append(_arm_row(p, "confirm", a, scored))
        if (a.loss_points.get("mean") or 0.0) < CONFIRM_POINTS:       # clears the call (D-110)
            for r in rows:
                r["confirm_stopped"] = True
            return rows
    for r in rows:
        r["confirm_stopped"] = False
    return rows


def arm_order(dw: DecisionWorld) -> list[tuple[str, str]]:
    """Snapshot under C-typ, then C-own, then every other model, C-own before C-typ."""
    order = [("snapshot", "typ"), ("snapshot", "own")]
    for m in dw.models:
        if m != "snapshot":
            order += [(m, "own"), (m, "typ")]
    return order


def summarise(arms: pd.DataFrame) -> pd.DataFrame:
    """One row per decision point: robust e and robust losses over the full arms."""
    out = []
    for key, g in arms.groupby(["year", "round", "driver_id", "lap"], sort=False):
        full = g[g.stage == "full"]
        src = full if len(full) else None
        s = g[g.stage == "screen"].iloc[0]
        out.append({
            "year": key[0], "round": key[1], "driver_id": key[2], "lap": key[3],
            "reasons": s.reasons, "flag": s.flag, "scored": s.scored, "actual": s.actual,
            "screen_selected": s.selected, "screen_loss_points": s.loss_points,
            "screen_loss_positions": s.loss_positions, "reviewed_full": src is not None,
            "robust_e": robust_evalue(list(src.e)) if src is not None else 1.0,
            "robust_loss_points": float(src.loss_points.min()) if src is not None else 0.0,
            "robust_loss_positions": float(src.loss_positions.min()) if src is not None else 0.0,
            "selected_all_arms": "|".join(sorted(set(src.selected))) if src is not None else s.selected,
            "abstained": bool(pd.notna(s.get("abstained", False)) and s.get("abstained", False)),
        })
    return pd.DataFrame(out)


def review_race(ctx: RaceContext, log=print) -> tuple[pd.DataFrame, pd.DataFrame]:
    pts = decision_points(ctx.year, ctx.rnd, ctx.real, ctx.ids, ctx.race.total_laps)
    rows, t0 = [], time.time()
    for i, p in enumerate(pts):
        try:
            rows += review_point(ctx, p)
        except Exception as exc:          # noqa: BLE001 - a failed point is logged, not fatal
            log(f"  {p.key}: {type(exc).__name__}: {exc}")
            rows.append(_abstain_row(ctx, p, f"{type(exc).__name__}: {exc}"))
        if (i + 1) % 25 == 0:
            log(f"  {ctx.year} R{ctx.rnd}: {i + 1}/{len(pts)} points, {time.time() - t0:.0f}s")
    arms = pd.DataFrame(rows)
    return arms, summarise(arms) if len(arms) else pd.DataFrame()
