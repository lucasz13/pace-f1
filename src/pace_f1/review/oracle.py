"""The CRN oracle for one in-race decision (v5 plan §2.2–2.6).

For the call "pit at the end of lap k or not", seen from the real race at the
end of lap k-1:

1. **Information set (ex-ante, §2.4).** Pace and tyre posteriors from laps <= k-1
   (`snapshot_pace`). Rivals' futures come from the behaviour model
   (`behaviour_vec`), never from their real plans. The real plans give the
   hindsight view only.
2. **Branches (§2.2, `branches`).** Each action is valued under C-own (the team's
   own plan, edited minimally) and C-typ (the behaviour model drives the focal
   car after the forced call). C-best is not built yet.
3. **Select-then-score (§2.6.1).** Every variant is run on a selection world set.
   The best by expected points, ties by positions, is then re-run with the real
   call on an independent score set. Only the score set enters the loss and
   the e-value, so the max over noisy estimates cannot inflate it (D-49).
4. **Ambiguity set (§2.6.4).** The same is done under each model in
   `ambiguity_models`. The flag-side numbers are minima over models and over
   C-own/C-typ (§2.3: flagged only on both).

Harm (§2.5): championship points of the focal driver, or of the team for a
two-car call, and finishing positions. The fastest-lap point (2019–2024) is
not modelled.
"""

from __future__ import annotations

import dataclasses
import zlib
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from pace_f1.review import stats
from pace_f1.review.behaviour_vec import (
    BehaviourNoise,
    History,
    history_from_plans,
    make_behaviour_noise,
    rollout,
)
from pace_f1.review.branches import (
    Variant,
    action_of,
    allocate_stop_ages,
    best_variants,
    exante_support,
    own_variants,
)
from pace_f1.review.neutral import FlagSpec, PrecursorSpec, draw_world_flags
from pace_f1.review.realstate import real_state
from pace_f1.review.snapshot_pace import season_hyperpriors, snapshot_inputs
from pace_f1.settings import SILVER_DIR
from pace_f1.sim.inputs import actual_strategies, build_race_inputs
from pace_f1.sim.rng import ScenarioRandomness, make_scenarios
from pace_f1.sim.state import RaceInputs, RivalRule, Strategy, VectorRaceState

POINTS = np.array([25, 18, 15, 12, 10, 8, 6, 4, 2, 1] + [0] * 20, dtype=float)
BOX_CYCLE_S = 6.65                      # D-72
# SC pit-loss share for the review engine (D-76): post-D-72 the adopted 0.3
# favours stopping under a SC by 0.43 positions at restart+5 (2018-2023, 53
# events); the pitter-minus-stayer bias crosses zero near 0.6
REVIEW_SC_DISCOUNT = 0.6
DELTA_POINTS = 2.0                      # placeholders: set on 2024 in S2 (§2.5)
DELTA_POSITIONS = 1.0


# --------------------------------------------------------------------- context
@dataclass
class RaceContext:
    year: int
    rnd: int
    event_name: str
    race: RaceInputs                    # season-fit inputs: hindsight pace, used for the hindsight view
    real: dict[str, Strategy]
    policy: object

    @property
    def ids(self) -> list[str]:
        return [c.driver_id for c in self.race.cars]

    def team_of(self, d: str) -> list[str]:
        t = next(c.team_id for c in self.race.cars if c.driver_id == d)
        return [c.driver_id for c in self.race.cars if t is not None and c.team_id == t] or [d]


@lru_cache(maxsize=64)
def _event_name(year: int, rnd: int) -> str:
    s = pd.read_parquet(SILVER_DIR / "sessions.parquet")
    return str(s[(s.year == year) & (s["round"] == rnd) & (s.session_id == "R")].event_name.iat[0])


def race_context(year: int, rnd: int, policy, allow_sealed: bool = False) -> RaceContext:
    from pace_f1.data import sealed

    if sealed.is_sealed(year, rnd) and not allow_sealed:
        # the prospective set is reviewed once, by the frozen reviewer (D-69, D-73)
        raise PermissionError(f"{year} R{rnd} is sealed")
    race = dataclasses.replace(build_race_inputs(year, rnd), box_cycle_s=BOX_CYCLE_S,
                               sc_pit_discount=REVIEW_SC_DISCOUNT)
    real = actual_strategies(year, rnd)
    for c in race.cars:
        real.setdefault(c.driver_id, Strategy(stops=()))
    return RaceContext(year, rnd, _event_name(year, rnd), race, real, policy)


@dataclass
class DecisionWorld:
    """Everything shared by the branches of one decision at lap `lap`."""

    ctx: RaceContext
    lap: int
    models: dict[str, RaceInputs]       # ambiguity set, ex-ante
    state: VectorRaceState              # real state at the end of lap-1, one scenario
    history: History
    flag: FlagSpec | PrecursorSpec | None = None   # a published SC/VSC (§2.1a) or a precursor (§2.1b)
    new_sets: dict[str, dict[str, int] | None] = field(default_factory=dict)


def _overtake_scaled(snap: RaceInputs, f: float) -> RaceInputs:
    """Passing made f times as likely: the v3 rates scaled, or the v4 odds (D-94)."""
    if snap.pass_logit_base is None:
        return dataclasses.replace(snap, overtake_pace_gain=snap.overtake_pace_gain * f,
                                   overtake_base_prob=snap.overtake_base_prob * f)
    return dataclasses.replace(snap, pass_logit_base=snap.pass_logit_base + float(np.log(f)))


def ambiguity_models(snap: RaceInputs, year: int, flag: FlagSpec | None = None) -> dict[str, RaceInputs]:
    """The model set the robust bound is taken over (§2.6.4), all ex-ante.

    * snapshot: the ex-ante fit;
    * wear x0.75 and x1.25: tyre wear 25% off either way, the width a strategy
      engineer prepares for (Heilmeier 2022 uses ±15%);
    * prior wear: the previous season's per-compound wear, which is what a
      team expects before its own race data (and what early-race fits lean on);
    * overtaking x0.5 and x2: the traffic half of the D-17 envelope;
    * rivals react x3: the odds of a rival stopping tripled on the lap after a
      car within three places stopped (D-98, the author's Spa note);
    * pit loss ±2 s around the race-informed, mechanics-corrected value (D-77);
    * under a published flag, its pit discount at the edges of the D-17 grid
      ±0.15 around the review's SC share (0.45, 0.75) or ±0.1 around the VSC
      share (0.7, 0.9); D-76 found each pair consistent with no bias.
    """
    hp = season_hyperpriors(year - 1)
    rep = dataclasses.replace
    scale = lambda f: rep(snap, deg_mean={c: v * f for c, v in snap.deg_mean.items()})
    out = {
        "snapshot": snap,
        "wear-25": scale(0.75),
        "wear+25": scale(1.25),
        "prior-wear": rep(snap, deg_mean={c: hp["mu_deg"].get(c, v) for c, v in snap.deg_mean.items()},
                          deg_sd={c: hp["sd_deg"] for c in snap.deg_sd}),
        "overtake-x0.5": _overtake_scaled(snap, 0.5),
        "overtake-x2": _overtake_scaled(snap, 2.0),
        # D-98: rivals three times as likely to stop on the lap after a car within
        # three places stopped, so a verdict must survive rivals that cover
        "rivals-react-x3": rep(snap, rival_react_odds=3.0),
        # the D-77 stop-cost bias varies by season (-0.4 to +1.5 s after correction
        # on 2018-2023, -1.4 s on 2024): ±2 s brackets every season seen
        "pitloss-2": rep(snap, pit_loss_mean_s=snap.pit_loss_mean_s - 2.0),
        "pitloss+2": rep(snap, pit_loss_mean_s=snap.pit_loss_mean_s + 2.0),
    }
    if isinstance(flag, FlagSpec) and flag.kind == "SC":
        out["sc-disc-0.45"] = rep(snap, sc_pit_discount=0.45)
        out["sc-disc-0.75"] = rep(snap, sc_pit_discount=0.75)
    elif isinstance(flag, FlagSpec) and flag.kind == "VSC":
        out["vsc-disc-0.7"] = rep(snap, vsc_pit_discount=0.7)
        out["vsc-disc-0.9"] = rep(snap, vsc_pit_discount=0.9)
    return out


def decision_world(ctx: RaceContext, lap: int,
                   flag: FlagSpec | PrecursorSpec | None = None) -> DecisionWorld:
    if lap < 2:
        raise ValueError("decisions start at lap 2 (state after lap 1)")
    from pace_f1.review.tyre_sets import new_sets_left

    snap, _ = snapshot_inputs(ctx.race, lap - 1)
    new_sets = {car.driver_id: new_sets_left(ctx.year, ctx.rnd, car.driver_id, lap - 1)
                for car in snap.cars}
    st = real_state(snap, ctx.real, lap - 1)
    return DecisionWorld(ctx, lap, ambiguity_models(snap, ctx.year, flag), st,
                         history_from_plans(snap, ctx.real, lap - 1), flag, new_sets)


def focal_real(ctx: RaceContext, focal: str, lap: int) -> Strategy:
    """The team's own plan with each later fit's recorded set age (D-108)."""
    from pace_f1.review.tyre_sets import race_fitted_sets

    real = ctx.real[focal]
    rec = {(s, c): a for s, c, a in race_fitted_sets(ctx.year, ctx.rnd, focal, lap) if a is not None}
    ages = [real.age_at_stop(j) if s < lap else rec.get((s, c), real.age_at_stop(j))
            for j, (s, c) in enumerate(real.stops)]
    if not any(ages):
        return real
    return Strategy(stops=real.stops, stop_ages=tuple(ages))


def _focal_inventory(dw: DecisionWorld, race: RaceInputs, focal: str) -> RaceInputs:
    """Cap the reviewed car at its unused sets; leave uncertain rival reuse alone."""
    from pace_f1.review.tyre_sets import DRY, published_race_sets, race_fitted_sets, uniform_retained_used_age

    available = dw.new_sets.get(focal)
    if available is None:
        raise ValueError(f"tyre inventory unavailable for {dw.ctx.year} R{dw.ctx.rnd} {focal}")
    fits = race_fitted_sets(dw.ctx.year, dw.ctx.rnd, focal, dw.lap)
    cars = []
    for car in race.cars:
        if car.driver_id != focal:
            cars.append(car)
            continue
        past = [car.start_compound] + [c for k, c in dw.ctx.real[focal].stops if k < dw.lap]
        sheet = published_race_sets(dw.ctx.year, dw.ctx.rnd, focal)
        used: dict[str, tuple[int, ...]] = {}
        for c in DRY:
            age = uniform_retained_used_age(dw.ctx.year, dw.ctx.rnd, focal, c, dw.lap)
            if age is not None and sheet is not None:
                used[c] = (age,) * sheet["used"][c]
        new = {c: available.get(c, 0) for c in DRY}
        for c in DRY:
            # the sets the car's own race record shows from here on existed (D-108)
            ages = [a for _, k, a in fits if k == c and a is not None]
            new[c] = max(new[c], sum(1 for a in ages if a == 0))
            pool = list(used.get(c, ()))
            for a in sorted(a for a in ages if a > 0):
                if a in pool:
                    pool.remove(a)
                else:
                    used[c] = used.get(c, ()) + (a,)
        sets = {c: past.count(c) + new.get(c, 0) + len(used.get(c, ()))
                for c in car.tyre_sets}
        cars.append(dataclasses.replace(car, tyre_sets=sets, used_set_ages=used))
    return dataclasses.replace(race, cars=cars)


# ------------------------------------------------------------------ worlds
@dataclass(frozen=True)
class WorldSet:
    scen: list[ScenarioRandomness]
    noise: BehaviourNoise
    # per-world known flag, (S,) each: declared, lifted (engine clock), is a VSC.
    # -inf in both for a world where no flag comes (a precursor that did not escalate)
    flag_arrays: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None

    @property
    def n(self) -> int:
        return len(self.scen)


def world_set(race: RaceInputs, n: int, key: str, flag: FlagSpec | PrecursorSpec | None = None,
              year: int | None = None) -> WorldSet:
    seed = zlib.crc32(key.encode())
    return WorldSet(make_scenarios(n, len(race.cars), race.total_laps, seed=seed),
                    make_behaviour_noise(n, len(race.cars), race.total_laps, seed=seed ^ 0x5EED),
                    draw_world_flags(flag, n, seed ^ 0xF1A6, year))


def start_state(dw: DecisionWorld, ws: WorldSet) -> VectorRaceState:
    """The real state tiled over the worlds, with the published flag if any."""
    st = dw.state.tile(ws.n)
    if ws.flag_arrays is None:
        return st
    frm, until, vsc = ws.flag_arrays
    return dataclasses.replace(st, sc_from_s=frm, sc_until_s=until, sc_until_vsc=vsc)


# ------------------------------------------------------------------ branches
def run_branch(dw: DecisionWorld, model: str, focal: str, variant: Variant, continuation: str,
               ws: WorldSet, rivals: str = "behaviour") -> np.ndarray:
    """(S, N) finishing positions for one branch."""
    return run_branches(dw, model, focal, [variant], continuation, ws, rivals)[0]


def _tile_ws(ws: WorldSet, v: int) -> WorldSet:
    """The same worlds repeated `v` times along the world axis (one block per branch)."""
    nz = BehaviourNoise(np.concatenate([ws.noise.pit_u] * v), np.concatenate([ws.noise.comp_u] * v))
    fa = None if ws.flag_arrays is None else tuple(np.concatenate([a] * v) for a in ws.flag_arrays)
    return WorldSet(list(ws.scen) * v, nz, fa)


def slice_ws(ws: WorldSet, a: int, b: int) -> WorldSet:
    """Worlds a..b-1 of a set (the same worlds, so chunking leaves results unchanged)."""
    nz = BehaviourNoise(ws.noise.pit_u[a:b], ws.noise.comp_u[a:b])
    fa = None if ws.flag_arrays is None else tuple(x[a:b] for x in ws.flag_arrays)
    return WorldSet(list(ws.scen[a:b]), nz, fa)


def run_branches(dw: DecisionWorld, model: str, focal: str, variants: list[Variant],
                 continuation: str, ws: WorldSet, rivals: str = "behaviour") -> list[np.ndarray]:
    """(S, N) finishing positions per branch, all branches in one batched rollout.

    Block b of the batch is branch b on the same worlds, so the CRN pairing
    across branches is exact and the result equals running them one by one.
    """
    race = dataclasses.replace(_focal_inventory(dw, dw.models[model], focal),
                               max_stint=exante_support(dw.models[model], dw.ctx.real, dw.lap))
    ids = dw.ctx.ids
    V, S = len(variants), ws.n
    big = _tile_ws(ws, V)
    plan_sets = []
    for v in variants:
        ps = dict(dw.ctx.real)
        ps[focal] = v.plan
        plan_sets += [ps] * S
    if rivals == "behaviour":
        driven = set(ids) - {focal}
    elif rivals == "real":
        driven = set()
    else:
        raise ValueError(rivals)
    forced = {}
    if dw.flag is not None and dw.flag.focal_can_commit:
        # rivals already past their commit point at the declaration cannot stop this lap
        forced.update({d: (dw.lap, None) for d in dw.flag.blocked if d in driven})
    if continuation == "typ":
        driven = driven | {focal}
        forced[focal] = (dw.lap, [v.plan.compound_after(dw.lap) for v in variants for _ in range(S)])
    elif continuation not in ("own", "best"):
        raise ValueError(continuation)
    rule = None
    if continuation in ("own", "best"):
        # D-95: the reviewed car keeps its plan but, like any pit wall, takes a
        # safety-car stop when its next planned stop is near. Without this, a
        # "stay out" branch pitted on its planned lap whatever happened, so the
        # value of running long to catch a cheap stop was missing, and more
        # safety cars made staying out look worse.
        rule = RivalRule(undercut_gap_s=-1.0, exclude=frozenset(ids) - {focal})
    res, _ = rollout(race, plan_sets, start_state(dw, big), big.scen, dw.ctx.policy,
                     dw.ctx.event_name, driven, big.noise, dw.history, rival_rule=rule,
                     forced=forced or None)
    return [res.finish_position[b * S:(b + 1) * S] for b in range(V)]


def values(pos: np.ndarray, idx: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Per world: points and positions (summed over `idx`, the scored cars)."""
    return POINTS[pos[:, idx] - 1].sum(axis=1), pos[:, idx].sum(axis=1).astype(float)


@dataclass
class ArmResult:
    """One (model, continuation) evaluation of a decision."""

    model: str
    continuation: str
    actual: str
    selected: str
    selected_note: str
    table: list[dict]                   # per variant on the selection set
    loss_points: dict = field(default_factory=dict)
    loss_positions: dict = field(default_factory=dict)
    e_points: float = 1.0
    e_positions: float = 1.0
    # score-set paired differences per world (best minus real): kept so e-values
    # can be recomputed for any delta S2 chooses, without re-simulating
    d_points: list[float] = field(default_factory=list)
    d_positions: list[float] = field(default_factory=list)
    bound_points: float = 25.0           # |d| bounds the betting e-value uses
    bound_positions: float = 20.0

    @property
    def e(self) -> float:
        return stats.combined_evalue(self.e_points, self.e_positions)


def evaluate_arm(dw: DecisionWorld, focal: str, model: str, continuation: str,
                 sel: WorldSet, score: WorldSet, scored: list[str],
                 delta_points: float = DELTA_POINTS, delta_positions: float = DELTA_POSITIONS,
                 rivals: str = "behaviour", score_chunk: int = 256,
                 more: Callable[[np.ndarray, np.ndarray, float, float], WorldSet | None] | None = None,
                 ) -> ArmResult:
    ctx = dw.ctx
    race = _focal_inventory(dw, dw.models[model], focal)
    car = next(c for c in race.cars if c.driver_id == focal)
    real = allocate_stop_ages(car, focal_real(ctx, focal, dw.lap), dw.lap)
    if real is None:
        raise ValueError(f"no distinct sourced tyre sets for {focal} from L{dw.lap}")
    actual = action_of(real, dw.lap)
    support = exante_support(race, ctx.real, dw.lap)
    if continuation == "best":
        variants = best_variants(race, car, real, dw.lap, support,
                                 current_age=int(dw.state.tyre_age[0, ctx.ids.index(focal)]))
    else:
        variants = own_variants(race, car, real, dw.lap, support=support)
    if continuation == "typ":
        # C-typ needs one run per action: the policy decides everything after it
        seen, keep = set(), []
        for v in variants:
            if v.action not in seen:
                seen.add(v.action)
                keep.append(v)
        variants = keep
    idx = [ctx.ids.index(d) for d in scored]
    rows, real_v = [], None
    for v, fp in zip(variants, run_branches(dw, model, focal, variants, continuation, sel, rivals)):
        pts, pos = values(fp, idx)
        is_real = v.note == "real call" or (continuation in ("typ", "best") and v.action == actual)
        rows.append({"action": v.action, "note": v.note, "points": float(pts.mean()),
                     "positions": float(pos.mean()), "is_real": is_real})
        if is_real:
            real_v = v
    if real_v is None:
        raise RuntimeError(f"{ctx.year} R{ctx.rnd} {focal} L{dw.lap}: real call not among variants")
    best_i = max(range(len(rows)), key=lambda i: (rows[i]["points"], -rows[i]["positions"]))
    best = variants[best_i]
    out = ArmResult(model, continuation, actual, best.action, best.note, rows)
    if best is real_v or rows[best_i]["is_real"]:
        out.loss_points = out.loss_positions = {"mean": 0.0, "se": 0.0, "lo95": 0.0, "n": 0}
        return out
    def score_on(ws: WorldSet) -> tuple[np.ndarray, np.ndarray]:
        parts = [run_branches(dw, model, focal, [best, real_v], continuation,
                              slice_ws(ws, a, min(a + score_chunk, ws.n)), rivals)
                 for a in range(0, ws.n, score_chunk)]          # bounded memory for large sets
        fb, fa = np.concatenate([x[0] for x in parts]), np.concatenate([x[1] for x in parts])
        (pb, qb), (pa, qa) = values(fb, idx), values(fa, idx)
        return pb - pa, qa - qb

    nb = len(scored)
    # tight supports: nb cars score at most the top nb places' points, and their
    # summed positions differ by at most nb * (N - nb)
    out.bound_points = float(POINTS[:nb].sum())
    out.bound_positions = float(nb * (len(ctx.ids) - nb))
    d_pts, d_pos = score_on(score)
    # sequential scoring (D-109): the caller may ask for more worlds after each set;
    # the selection is fixed, so the differences stay i.i.d. and the betting
    # e-value, a test martingale, stays valid at any stopping time
    while more is not None and (ws := more(d_pts, d_pos, out.bound_points, out.bound_positions)) is not None:
        dp2, dq2 = score_on(ws)
        d_pts, d_pos = np.concatenate([d_pts, dp2]), np.concatenate([d_pos, dq2])
    out.d_points, out.d_positions = d_pts.tolist(), d_pos.tolist()
    out.loss_points = stats.paired_summary(d_pts)
    out.loss_positions = stats.paired_summary(d_pos)
    out.e_points = stats.betting_evalue(d_pts, delta_points, bound=out.bound_points)
    out.e_positions = stats.betting_evalue(d_pos, delta_positions, bound=out.bound_positions)
    return out


@dataclass
class DecisionReview:
    year: int
    rnd: int
    driver_id: str
    lap: int
    scored: list[str]
    actual: str
    arms: list[ArmResult]

    @property
    def robust_e(self) -> float:
        return stats.robust_evalue([a.e for a in self.arms])

    @property
    def robust_loss_points(self) -> float:
        return min(a.loss_points.get("mean", 0.0) for a in self.arms)

    @property
    def robust_loss_positions(self) -> float:
        return min(a.loss_positions.get("mean", 0.0) for a in self.arms)

    def to_rows(self) -> list[dict]:
        return [{"year": self.year, "round": self.rnd, "driver_id": self.driver_id, "lap": self.lap,
                 "scored": "+".join(self.scored), "actual": self.actual, "model": a.model,
                 "continuation": a.continuation, "selected": a.selected, "selected_note": a.selected_note,
                 "loss_points": a.loss_points.get("mean"), "loss_points_se": a.loss_points.get("se"),
                 "loss_positions": a.loss_positions.get("mean"),
                 "loss_positions_se": a.loss_positions.get("se"),
                 "e_points": a.e_points, "e_positions": a.e_positions, "e": a.e} for a in self.arms]


def review_decision(ctx: RaceContext, focal: str, lap: int, team: bool = False,
                    n_select: int = 64, n_score: int = 128,
                    models: tuple[str, ...] | None = None,
                    continuations: tuple[str, ...] = ("own", "typ"),
                    dw: DecisionWorld | None = None, flag: FlagSpec | None = None) -> DecisionReview:
    """Full review of one decision: every (model, continuation) arm."""
    dw = dw or decision_world(ctx, lap, flag)
    scored = ctx.team_of(focal) if team else [focal]
    key = f"{ctx.year}_{ctx.rnd}_{focal}_{lap}"
    sel = world_set(dw.models["snapshot"], n_select, key + "_select", dw.flag, ctx.year)
    score = world_set(dw.models["snapshot"], n_score, key + "_score", dw.flag, ctx.year)
    arms = [evaluate_arm(dw, focal, m, c, sel, score, scored)
            for m in (models or tuple(dw.models)) for c in continuations]
    return DecisionReview(ctx.year, ctx.rnd, focal, lap, scored, action_of(ctx.real[focal], lap), arms)


# ------------------------------------------------------------------ value curves (D-78)
@dataclass
class ValueCurve:
    """Each action's value as a function of p = P(a neutralisation comes).

    Under a precursor, a world either gets the SC/VSC or it does not, so the
    expected value of action a at any p is exactly p * F[a] + (1 - p) * N[a],
    with F and N the means over worlds with the flag forced on and forced off.
    Both halves use the same scenario draws (CRN), so differences between
    actions are paired within each half. The curve says at which p each call is
    best and where the team's call stops being best (its break-even p*).

    The curve takes the best action on the same worlds that value it, so its
    losses lean high (a max over noisy means); it is for the card and the
    agents, never for the e-value, which keeps select-then-score (D-49).
    """

    actual: str
    p_data: float                        # the hazard the data model gives
    actions: list[str]
    flag_points: dict[str, float]        # mean points with the flag forced on
    none_points: dict[str, float]        # ... forced off
    flag_positions: dict[str, float]
    none_positions: dict[str, float]
    se_flag: dict[str, float]            # se of (action - actual) points, paired
    se_none: dict[str, float]
    # per world, points of each action minus the team's call; world i of the
    # flag half and of the no-flag half share their scenario draws
    d_flag: dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    d_none: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    def points(self, a: str, p: float) -> float:
        return p * self.flag_points[a] + (1 - p) * self.none_points[a]

    def best_at(self, p: float) -> str:
        return max(self.actions, key=lambda a: self.points(a, p))

    def loss_at(self, p: float) -> float:
        """Points the team's call gives up against the best action at p."""
        return self.points(self.best_at(p), p) - self.points(self.actual, p)

    def actual_best_on(self, grid: int = 1001) -> tuple[float, float] | None:
        """[lo, hi] range of p where the team's call is best (None: nowhere)."""
        ps = np.linspace(0, 1, grid)
        ok = ps[[self.loss_at(p) <= 1e-9 for p in ps]]
        return (float(ok.min()), float(ok.max())) if len(ok) else None

    def breakpoints(self, grid: int = 1001) -> list[tuple[float, str]]:
        """(p from which, best action) along the upper envelope."""
        ps = np.linspace(0, 1, grid)
        out: list[tuple[float, str]] = []
        for p in ps:
            b = self.best_at(p)
            if not out or out[-1][1] != b:
                out.append((float(p), b))
        return out

    def band(self, ps=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0), B: int = 1000,
             seed: int = 0) -> dict:
        """Loss of the team's call at each p, with a 90% world bootstrap; and p*.

        p* is the lowest p at which the team's call stops being best (for a stay)
        or the highest at which it is not yet best (for a stop), per replicate.
        """
        rng = np.random.default_rng(seed)
        n = len(next(iter(self.d_flag.values())))
        acts = [a for a in self.actions if a != self.actual]
        loss, pstar = np.zeros((B, len(ps))), np.full(B, np.nan)
        grid = np.linspace(0, 1, 201)
        for b in range(B):
            i = rng.integers(0, n, n)
            F = np.array([self.d_flag[a][i].mean() for a in acts])
            N = np.array([self.d_none[a][i].mean() for a in acts])
            gain = np.maximum(0.0, (np.outer(grid, F) + np.outer(1 - grid, N)).max(axis=1))
            loss[b] = np.interp(ps, grid, gain)
            ok = grid[gain <= 1e-12]                 # the team's call is best here
            if len(ok) == 0:
                pstar[b] = np.nan
            elif self.actual == "STAY":
                pstar[b] = ok.max() if ok.min() == 0 else 0.0
            else:
                pstar[b] = ok.min() if ok.max() == 1 else 1.0
        q = lambda a: [float(x) for x in np.nanpercentile(a, [5, 50, 95])] if np.isfinite(a).any() else None  # noqa: E731
        return {"p": list(ps), "loss": [self.loss_at(p) for p in ps],
                "loss_lo90": np.percentile(loss, 5, axis=0).tolist(),
                "loss_hi90": np.percentile(loss, 95, axis=0).tolist(),
                "p_star_q05_50_95": q(pstar), "p_star_never_best_share": float(np.isnan(pstar).mean())}

    def to_dict(self) -> dict:
        return {"actual": self.actual, "p_data": self.p_data, "actions": self.actions,
                "flag_points": self.flag_points, "none_points": self.none_points,
                "flag_positions": self.flag_positions, "none_positions": self.none_positions,
                "se_flag": self.se_flag, "se_none": self.se_none,
                "actual_best_on": self.actual_best_on(), "breakpoints": self.breakpoints(),
                "loss_at_p_data": self.loss_at(self.p_data)}


def value_curve(dw: DecisionWorld, focal: str, model: str = "snapshot", continuation: str = "typ",
                n: int = 128, team: bool = False, key: str | None = None,
                rivals: str = "behaviour") -> ValueCurve:
    """Value curve over p for a decision under a precursor (`dw.flag` a PrecursorSpec)."""
    flag = dw.flag
    if not isinstance(flag, PrecursorSpec):
        raise ValueError("a value curve needs a precursor: the flag is uncertain only there")
    ctx = dw.ctx
    scored = ctx.team_of(focal) if team else [focal]
    idx = [ctx.ids.index(d) for d in scored]
    key = key or f"{ctx.year}_{ctx.rnd}_{focal}_{dw.lap}_curve"
    actual = action_of(ctx.real[focal], dw.lap)
    race = _focal_inventory(dw, dw.models[model], focal)
    car = next(c for c in race.cars if c.driver_id == focal)
    variants = own_variants(race, car, allocate_stop_ages(car, focal_real(ctx, focal, dw.lap), dw.lap)
                            or ctx.real[focal], dw.lap)
    # one variant per action: the real call where it is one, else the first edit
    pick: dict[str, Variant] = {}
    for v in variants:
        if v.action not in pick or v.note == "real call":
            pick[v.action] = v
    if actual not in pick:
        raise RuntimeError(f"{key}: real call not among variants")
    acts = sorted(pick, key=lambda a: (a != "STAY", a))
    halves = {}
    for name, p in (("flag", 1.0), ("none", 0.0)):
        ws = world_set(dw.models["snapshot"], n, key, dataclasses.replace(flag, p_flag=p), ctx.year)
        res = run_branches(dw, model, focal, [pick[a] for a in acts], continuation, ws, rivals)
        halves[name] = {a: values(fp, idx) for a, fp in zip(acts, res)}

    def mean(h, j):
        return {a: float(halves[h][a][j].mean()) for a in acts}

    def se(h):
        base = halves[h][actual][0]
        return {a: float((halves[h][a][0] - base).std(ddof=1) / np.sqrt(n)) for a in acts}

    def diff(h):
        return {a: halves[h][a][0] - halves[h][actual][0] for a in acts}

    return ValueCurve(actual, float(flag.p_flag), acts, mean("flag", 0), mean("none", 0),
                      mean("flag", 1), mean("none", 1), se("flag"), se("none"), diff("flag"), diff("none"))
