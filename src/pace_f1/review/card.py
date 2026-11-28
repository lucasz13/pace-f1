"""Evidence card v2: one reviewed in-race call, never a bare verdict (plan §2.7–2.8).

Built from a point's arms (`review.race`) plus two things computed here:

* **Hindsight view.** The same branches with the rivals' *real* plans and the
  season fit's pace (which saw the whole race). Shown beside the ex-ante
  verdict so a reader sees what was knowable and what was not. It never feeds
  the flag.
* **Decision vs luck** (§2.7). The ex-ante expected points of the real call and
  of the best alternative, against what really happened. Four quadrants:
  good call / good result, good call / bad luck, bad call / bailed out, bad
  call / punished.

Constraint screens (§2.6.5): race-control incidents naming the car (penalty,
spin, collision, damage flag) within two laps, a later retirement, and a
fastest-lap stop (late, 2019–2024, with a pit gap behind). A screen that fires
is shown and blocks the flag; the card says which.

**Simulator call and value curve** (D-78). The card states the call the
simulator would have made: the action most arms select or, under a precursor
or an incident, the best action at the data p. Under a precursor it also shows
each action's value as a function of p = P(neutralisation) and the team call's
break-even p* (`oracle.value_curve`), so a reader (and the agents) can see how
much the verdict hangs on p. Neither moves the flag.

Grades need evidence (D-93): best, fine (< δ/4), then without a flag an
alternative (another legitimate strategy the model prefers, with no evidence the
team's call was worse; the author's batch 2 reading), and only for a flagged call
mistake (< δ) or blunder (>= δ on the robust bound).
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from functools import lru_cache

import pandas as pd

from pace_f1.review.neutral import PrecursorSpec
from pace_f1.review.oracle import (DELTA_POINTS, DELTA_POSITIONS, POINTS, RaceContext,
                                   decision_world, evaluate_arm, value_curve, world_set)
from pace_f1.review.points import DecisionPoint
from pace_f1.settings import SILVER_DIR

CANNOT_SEE = (
    "team radio and driver feedback (tyre feel, damage, a car problem)",
    "tyre temperatures, blistering or graining beyond what lap times show",
    "the team's own pre-race plan, wear of retained used tyre sets and pit-crew readiness",
    "onboard and TV pictures: race-control messages lag what the pit wall sees",
    "weather radar and track evolution beyond the lap times so far",
)
FL_SEASONS = range(2019, 2025)
CONTINUATIONS = {"own": "the team's own later plan (own)", "typ": "a typical team's later plan (typ)",
                 "best": "the best later plan (best)"}


@lru_cache(maxsize=8)
def _results(year: int, rnd: int) -> pd.DataFrame:
    r = pd.read_parquet(SILVER_DIR / "results.parquet")
    return r[(r.year == year) & (r["round"] == rnd) & (r.session_id == "R")].set_index("driver_id")


def state_summary(ctx: RaceContext, p: DecisionPoint) -> dict:
    """What the pit wall saw at the end of lap k-1, from the real lap table."""
    from pace_f1.review.realstate import pit_wall_view
    from pace_f1.review.tyre_sets import DRY, inventory_source, published_race_sets, uniform_retained_used_age

    # cars on their in-lap are in the pit lane, on the new set (as the engine starts them)
    at = pit_wall_view(ctx.year, ctx.rnd, p.lap - 1, decision_pit_loss(ctx, p.lap)).set_index("driver_id")
    me = at.loc[p.driver_id]
    t = at.lap_end_session_s.dropna().sort_values()
    order = list(t.index)
    i = order.index(p.driver_id) if p.driver_id in order else None
    gap = lambda j: round(float(t.iloc[j] - t.iloc[i]), 1) if i is not None and 0 <= j < len(t) else None
    mates = [d for d in ctx.team_of(p.driver_id) if d != p.driver_id]
    sheet = published_race_sets(ctx.year, ctx.rnd, p.driver_id)
    known_used = {}
    if sheet is not None:
        for compound in DRY:
            age = uniform_retained_used_age(ctx.year, ctx.rnd, p.driver_id, compound, p.lap)
            if age is not None:
                known_used[compound] = {"sets": sheet["used"][compound], "prior_laps": age}
    return {
        "lap": p.lap, "laps_left": ctx.race.total_laps - p.lap + 1,
        "position": None if pd.isna(me.position) else int(me.position),
        "gap_ahead_s": -gap(i - 1) if i else None,
        "gap_behind_s": gap(i + 1) if i is not None else None,
        "compound": str(me.compound), "tyre_age": None if pd.isna(me.tyre_life) else int(me.tyre_life),
        "stops_so_far": sum(1 for l, _ in ctx.real[p.driver_id].stops if l < p.lap),
        "flag": None if p.flag is None else {"kind": p.flag.kind, "could_commit": p.flag.focal_can_commit,
                                             "known_for_s": round(p.flag.min_duration_s, 1)},
        "teammate_position": {m: (None if m not in at.index or pd.isna(at.at[m, "position"])
                                  else int(at.at[m, "position"])) for m in mates},
        "reasons": p.reasons,
        **_pit_facts(ctx, p, at),
        "incident": _incident_facts(ctx, p),
        "new_sets_left": _new_sets(ctx, p),
        "pre_race_tyre_source": (sheet or {}).get("source"),
        "tyre_inventory_basis": inventory_source(ctx.year, ctx.rnd, p.driver_id),
        "pre_race_used_sets": (sheet or {}).get("used"),
        "verified_used_sets_left": known_used,
    }


def _new_sets(ctx: RaceContext, p: DecisionPoint) -> dict | None:
    from pace_f1.review.tyre_sets import new_sets_left
    return new_sets_left(ctx.year, ctx.rnd, p.driver_id, p.lap - 1)


def _incident_facts(ctx: RaceContext, p: DecisionPoint) -> dict | None:
    """The telemetry incident behind an INCIDENT point, as the pit wall saw it at the review instant."""
    if p.flag is None or p.flag.kind != "INCIDENT":
        return None
    from pace_f1.review.incident_points import REVIEW_DELAY_S, _table
    from pace_f1.review.realstate import race_start_s
    inc, _ = _table()
    t_on = p.flag.onset_s + race_start_s(ctx.year, ctx.rnd)
    r = inc[(inc.year == ctx.year) & (inc["round"] == ctx.rnd) & (inc.delay_s == REVIEW_DELAY_S)
            & ((inc.onset_s - t_on).abs() < 0.5)]
    if r.empty:
        return None
    keep = ["onset_s", "since_onset_s", "speed_before", "speed_now", "stopped_now", "stopped_s",
            "offline_now", "max_offset_m", "to_pit_entry_m", "others_slow", "yellow_now"]
    out = {k: (v.item() if hasattr(v, "item") else v) for k, v in r.iloc[0][keep].items()}
    out["p_model"] = float(p.flag.p_flag)
    return out


def decision_pit_loss(ctx: RaceContext, lap: int) -> float:
    """Expected green stop cost at the start of `lap`: the circuit prior updated with this race's stops."""
    from pace_f1.review.snapshot_pace import PIT_PRIOR_BIAS_S, observed_pit_losses, pit_loss_posterior
    loss, _ = pit_loss_posterior(ctx.race.pit_loss_mean_s - PIT_PRIOR_BIAS_S,
                                 observed_pit_losses(ctx.year, ctx.rnd, lap - 1))
    return float(loss)


def _pit_facts(ctx: RaceContext, p: DecisionPoint, at: pd.DataFrame) -> dict:
    """Tyre sets left, the expected stop cost and where a stop now would rejoin (green running)."""
    from pace_f1.review.tyre_sets import new_sets_left
    sets = new_sets_left(ctx.year, ctx.rnd, p.driver_id, p.lap - 1)
    loss = decision_pit_loss(ctx, p.lap)
    t = at.lap_end_session_s.dropna().sort_values()
    rejoin = None
    if p.driver_id in t.index:
        me = float(t[p.driver_id])
        behind = (t - me)[lambda x: (x > 0) & (x < loss)]
        ahead_after = (t - me)[lambda x: x >= loss]
        rejoin = {"places_lost": int(len(behind)),
                  "gap_to_next_behind_after_s": round(float(ahead_after.iloc[0] - loss), 1) if len(ahead_after) else None}
    return {"tyre_sets": sets, "pit_loss_s": round(float(loss), 1), "rejoin_green": rejoin}


def screens(ctx: RaceContext, p: DecisionPoint) -> dict:
    from pace_f1.evaluation.evidence import _race_control_incidents

    out = {}
    inc = _race_control_incidents(f"{ctx.year}_{ctx.rnd}", p.driver_id)
    near = {k: v for k, v in inc.items() if any(abs(l - p.lap) <= 2 for l in v)}
    out["race-control incident within 2 laps"] = {"fires": bool(near), "detail": near or "none"}
    res = _results(ctx.year, ctx.rnd)
    status = str(res.status.get(p.driver_id, "")) if p.driver_id in res.index else ""
    retired = not any(s in status for s in ("Finished", "Lap"))
    out["car later retired"] = {"fires": retired, "detail": status or "unknown"}
    late = p.lap >= ctx.race.total_laps - 3
    out["fastest-lap stop"] = {"fires": bool(late and ctx.year in FL_SEASONS
                                            and ctx.real[p.driver_id].compound_after(p.lap)),
                               "detail": "late stop in a fastest-lap-point season" if late else "no"}
    return out


def model_view(ctx: RaceContext, p: DecisionPoint, arms: pd.DataFrame) -> dict:
    """Why the model prefers its call, for a reader after a verdict (blind batch 1c).

    The author asked for the race picture behind a call, not just its loss:
    when the preferred stop would come, the wear estimate behind it, the
    stint lengths the data supports, the stop cost and rejoin, which model
    judged it, and an abstention said as such.
    """
    from pace_f1.review.branches import exante_support
    from pace_f1.review.oracle import _focal_inventory

    use = arms[arms.stage == "full"] if (arms.stage == "full").any() else arms[arms.stage == "screen"]
    if (use.model == "abstain").all():
        return {"abstained": str(use.selected_note.iat[0]).removeprefix("abstained: ")}
    use = use[use.model != "abstain"]
    snap_own = (use.model == "snapshot") & (use.continuation == "own")
    base = (use[snap_own] if snap_own.any() else use).iloc[-1]
    opts = sorted(json.loads(base.table), key=lambda o: -o["points"])
    # The table's means come from the runs that choose the option, so they flatter
    # it; the loss and the grade come from independent scoring runs (blind batch 2:
    # a 0.00 table gap read "no option beats the team" beside a +1.26 loss).
    call, n = use.selected.mode().iat[0], len(use)
    agree = int((use.selected == call).sum())
    if call == use.actual.iat[0]:
        why = f"The team's call is the model's call ({agree} of {n} model variants agree)"
    else:
        src = use[use.selected == call]
        note = (src[snap_own[src.index]] if snap_own[src.index].any() else src).selected_note.iat[0]
        lp, lq = use.loss_points.min(), use.loss_positions.min()
        if max(lp, lq) <= 0:
            why = (f"{call} ({note}) edges it in the runs that pick the option ({agree} of {n} model "
                   f"variants), but separate scoring runs rate the team's call no worse: "
                   f"{lp:+.2f} points, {lq:+.2f} positions")
        else:
            why = (f"{call} ({note}), preferred in {agree} of {n} model variants. Loss of the team's call "
                   f"in the least damning variant: {lp:+.2f} points, {lq:+.2f} positions (this sets the grade)")
    dw = decision_world(ctx, p.lap, p.flag)
    snap = dw.models["snapshot"]
    race = _focal_inventory(dw, snap, p.driver_id)
    car = next(c for c in race.cars if c.driver_id == p.driver_id)
    s = state_summary(ctx, p)
    wear = {c: round(snap.ref_lap_s * v / 1000, 3) for c, v in snap.deg_mean.items()}   # s per lap of age
    soft_ref = min(snap.base_mean.values())
    return {
        "why": why,
        "options": [{"action": o["action"], "note": o["note"], "points": round(o["points"], 2),
                     "positions": round(o["positions"], 2), "team_call": o["is_real"]} for o in opts],
        "scored_cars": base.scored,
        "wear_s_per_lap": wear,
        "new_tyre_pace_s": {c: round(snap.ref_lap_s * (v - soft_ref) / 100, 2) for c, v in snap.base_mean.items()},
        "current_tyre": {"compound": s["compound"], "age": s["tyre_age"],
                         "slower_than_new_s_per_lap": (round(wear[s["compound"]] * s["tyre_age"], 2)
                                         if s["compound"] in wear and s["tyre_age"] is not None else None)},
        "supported_stint_laps": exante_support(race, ctx.real, p.lap),
        "tyre_sets": {"new": s.get("new_sets_left"),
                      "used_ages": {c: list(v) for c, v in car.used_set_ages.items()}},
        "pit_loss_s": s.get("pit_loss_s"), "rejoin_green": s.get("rejoin_green"),
        "gap_ahead_s": s.get("gap_ahead_s"), "gap_behind_s": s.get("gap_behind_s"),
        "basis": (f"Live view at the end of L{p.lap - 1}: pace and tyre wear fitted on this race's laps so far "
                  f"(snapshot model). The verdict is the smallest loss over {use.model.nunique()} model "
                  f"variant{'s' if use.model.nunique() > 1 else ''} "
                  f"({', '.join(sorted(use.model.unique()))}), continuing with "
                  + " and ".join(CONTINUATIONS[c] for c in sorted(use.continuation.unique())) + "."),
    }


FINE_SHARE = 0.25                      # a loss under this share of δ on both scales is "fine"


def losing_share(arm_losses: list[tuple[float, float]]) -> float:
    """Share of model versions whose loss is at least FINE_SHARE of δ (D-108)."""
    if not arm_losses:
        return 0.0
    hit = [max(p / DELTA_POINTS, q / DELTA_POSITIONS) >= FINE_SHARE for p, q in arm_losses]
    return sum(hit) / len(hit)


MISTAKE_POINTS = 1.0             # δ of a mistake flag, championship points (D-109, D-110)
BLUNDER_POINTS = 2.0             # δ of a blunder flag


def grade(loss_points: float, loss_positions: float, flagged: int, share_losing: float = 0.0) -> str:
    """Grade from the smallest loss over model versions (`share_losing`: see losing_share).

    `flagged` is the flag level of the e-value test (D-109, D-110): 0 no flag; 1
    the test shows a loss of at least MISTAKE_POINTS championship points in every
    model version, a mistake; 2 it shows BLUNDER_POINTS, a blunder. Places are
    reported but never make a flag. When most versions see a clear loss, the call
    is "alternative" even if the smallest loss is below it (D-108).
    """
    r = max(loss_points / DELTA_POINTS, loss_positions / DELTA_POSITIONS)
    if r < FINE_SHARE and share_losing > 0.5:
        return "alternative"
    if r <= 0:
        return "best"
    if r < FINE_SHARE:
        return "fine"
    if not flagged:                    # a loss estimate alone is not evidence (D-93)
        return "alternative"
    return "blunder" if int(flagged) >= 2 else "mistake"


@dataclass
class Card:
    key: str
    state: dict
    actual: str
    arms: list[dict]
    robust: dict
    hindsight: dict
    c_best: dict
    luck: dict
    screens: dict
    grade: str
    flagged: bool
    cannot_see: tuple = CANNOT_SEE
    notes: list[str] = field(default_factory=list)
    sim_call: str = ""
    curve: dict | None = None            # value curve over p (precursor and incident points)
    view: dict | None = None             # why the model prefers its call (`model_view`)

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=1, default=float)

    def to_markdown(self) -> str:
        s = self.state
        flag = f", {s['flag']['kind']} out" if s.get("flag") else ""
        lines = [
            f"### {self.key}: {self.actual} — grade **{self.grade}**{' (flagged)' if self.flagged else ''}",
            f"Lap {s['lap']} ({s['laps_left']} to go), P{s['position']}, {s['compound']} "
            f"{s['tyre_age']} laps old, {s['stops_so_far']} stop(s) so far{flag}. "
            f"Gap ahead {s['gap_ahead_s']}, behind {s['gap_behind_s']} s. Why reviewed: {', '.join(s['reasons'])}.",
            "",
            f"Ex-ante, robust over {self.robust['n_arms']} arms: loss "
            f"{self.robust['loss_points']:+.2f} points / {self.robust['loss_positions']:+.2f} positions, "
            f"e = {self.robust['e']:.2f}. Hindsight (real rival plans, full-race pace): "
            f"best {self.hindsight.get('selected')}, loss {self.hindsight.get('loss_points', 0):+.2f} points. "
            f"C-best (DP follow-up, context only): best {self.c_best.get('selected')}, "
            f"loss {self.c_best.get('loss_points', 0):+.2f} points.",
            "",
            "| model / continuation | best | loss points | loss positions | e |",
            "| --- | --- | --- | --- | --- |",
        ]
        for a in self.arms:
            lines.append(f"| {a['model']} / {a['continuation']} | {a['selected']} | "
                         f"{a['loss_points']:+.2f} ± {a.get('loss_points_se') or 0:.2f} | "
                         f"{a['loss_positions']:+.2f} | {a['e']:.2f} |")
        lines += ["", f"Simulator call: **{self.sim_call}** (team: {self.actual})."]
        v = self.view or {}
        if v.get("why"):
            fmt = lambda d: ", ".join(f"{k} {x}" for k, x in (d or {}).items())
            ct, rj = v["current_tyre"], v.get("rejoin_green") or {}
            lines += ["", f"Why: {v['why']}.", "", "| action | plan | points | position |", "| --- | --- | --- | --- |"]
            lines += [f"| {o['action']}{' (team)' if o['team_call'] else ''} | {o['note']} | {o['points']:.2f} | "
                      f"{o['positions']:.2f} |" for o in v["options"]]
            lines += ["", f"Tyre wear, s per lap of age: {fmt(v['wear_s_per_lap'])}; new-tyre pace vs softest, s: "
                          f"{fmt(v['new_tyre_pace_s'])}. Current: {ct['compound']}, {ct['age']} laps "
                          f"(about {ct['slower_than_new_s_per_lap']} s/lap slower than a new set). Longest supported stints: "
                          f"{fmt(v['supported_stint_laps'])}. A stop now costs {v['pit_loss_s']} s and rejoins "
                          f"{rj.get('places_lost')} places down, {rj.get('gap_to_next_behind_after_s')} s ahead of "
                          f"the next car.", "", v["basis"]]
        if self.curve:
            c, b = self.curve, self.curve["band"]
            lines += ["", f"Value over p = P(SC/VSC within 180 s); data p = {c['p_data']:.2f}.", "",
                      "| action | points if a flag comes | if none | at data p |", "| --- | --- | --- | --- |"]
            for a in c["actions"]:
                at = c["p_data"] * c["flag_points"][a] + (1 - c["p_data"]) * c["none_points"][a]
                mark = " (team)" if a == self.actual else ""
                lines.append(f"| {a}{mark} | {c['flag_points'][a]:.2f} | {c['none_points'][a]:.2f} | {at:.2f} |")
            lines += ["", "| p | " + " | ".join(f"{x:.1f}" for x in b["p"]) + " |",
                      "| --- |" + " --- |" * len(b["p"]),
                      "| team loss | " + " | ".join(f"{x:.2f}" for x in b["loss"]) + " |",
                      "| 90% band | " + " | ".join(f"{lo:.1f}–{hi:.1f}" for lo, hi in zip(b["loss_lo90"], b["loss_hi90"])) + " |"]
            ps = b["p_star_q05_50_95"]
            lines += ["", "Break-even p* for the team call: " + (
                f"{ps[1]:.2f} (90%: {ps[0]:.2f}–{ps[2]:.2f})" if ps else "none") +
                f"; in {b['p_star_never_best_share']:.0%} of resamples the team call is best at no p. "
                "The curve is a max over noisy means and leans high; the flag does not use it."]
        l = self.luck
        lines += ["", f"Decision vs luck: **{l['quadrant']}** (expected {l['expected_points_actual']:.1f} "
                      f"points for the real call, {l['expected_points_best']:.1f} for the best; "
                      f"real result P{l['real_position']}, {l['real_points']:.0f} points)."]
        fired = [k for k, v in self.screens.items() if v["fires"]]
        lines.append("Screens: " + (", ".join(fired) + " — the flag is withheld" if fired else "none fired") + ".")
        lines += ["", "The model cannot see: " + "; ".join(self.cannot_see) + "."]
        lines += [f"- {n}" for n in self.notes]
        return "\n".join(lines)


def build_card(ctx: RaceContext, p: DecisionPoint, arms: pd.DataFrame, flagged: int,
               n_hindsight: tuple[int, int] = (64, 128)) -> Card:
    """`arms`: this point's rows from `review_race` (full arms if any, else the screen).

    `flagged`: the flag level (`grade`), 0 when the call is not flagged.
    """
    full = arms[arms.stage == "full"]
    use = full if len(full) else arms[arms.stage == "screen"]
    scored = use.scored.iat[0].split("+")
    rob = {"loss_points": float(use.loss_points.min()), "loss_positions": float(use.loss_positions.min()),
           "e": float(use.e.min()), "n_arms": len(use)}

    # hindsight: real rival plans, season-fit pace
    dw = decision_world(ctx, p.lap, p.flag)
    from pace_f1.review.snapshot_pace import (ENGINE_REJOIN_CORRECTION_S, PIT_PRIOR_BIAS_S,
                                              observed_pit_losses, pit_loss_posterior)
    pit_all, _ = pit_loss_posterior(ctx.race.pit_loss_mean_s - PIT_PRIOR_BIAS_S,
                                    observed_pit_losses(ctx.year, ctx.rnd, ctx.race.total_laps))
    dw_h = dataclasses.replace(dw, models={"hindsight": dataclasses.replace(
        ctx.race, max_stint=dw.models["snapshot"].max_stint,
        pit_loss_mean_s=pit_all - ENGINE_REJOIN_CORRECTION_S)})
    sel = world_set(ctx.race, n_hindsight[0], p.key + "_hind_select", p.flag, ctx.year)
    sco = world_set(ctx.race, n_hindsight[1], p.key + "_hind_score", p.flag, ctx.year)
    h = evaluate_arm(dw_h, p.driver_id, "hindsight", "own", sel, sco, scored, rivals="real")
    # C-best (context only, never flags): the action, then the traffic-free DP optimum
    sel_b = world_set(dw.models["snapshot"], n_hindsight[0], p.key + "_best_select", p.flag, ctx.year)
    sco_b = world_set(dw.models["snapshot"], n_hindsight[1], p.key + "_best_score", p.flag, ctx.year)
    b = evaluate_arm(dw, p.driver_id, "snapshot", "best", sel_b, sco_b, scored)
    best_view = {"selected": b.selected, "note": b.selected_note,
                 "loss_points": b.loss_points.get("mean", 0.0),
                 "loss_positions": b.loss_positions.get("mean", 0.0)}
    hind = {"selected": h.selected, "note": h.selected_note,
            "loss_points": h.loss_points.get("mean", 0.0), "loss_positions": h.loss_positions.get("mean", 0.0)}

    # luck: expected points of the real call and of the best, ex-ante snapshot/own arm
    # the snapshot/own arm, else (a full review that stopped after its first arm) any snapshot arm
    base = use[(use.model == "snapshot") & (use.continuation == "own")]
    base = (base if len(base) else use[use.model == "snapshot"] if (use.model == "snapshot").any() else use).iloc[0]
    table = json.loads(base.table)
    e_act = next(r["points"] for r in table if r["is_real"])
    e_best = max(r["points"] for r in table)
    res = _results(ctx.year, ctx.rnd)
    real_pos = [int(res.finish_position.get(d, 20)) for d in scored]
    real_pts = float(sum(POINTS[x - 1] for x in real_pos))
    bad_call = bool(flagged)
    good_result = real_pts >= e_act
    quadrant = {(False, True): "good call / good result", (False, False): "good call / bad luck",
                (True, True): "bad call / bailed out", (True, False): "bad call / punished"}[(bad_call, good_result)]
    luck = {"expected_points_actual": e_act, "expected_points_best": e_best, "real_points": real_pts,
            "real_position": real_pos[0] if len(real_pos) == 1 else "+".join(map(str, real_pos)),
            "quadrant": quadrant}

    scr = screens(ctx, p)
    blocked = any(v["fires"] for v in scr.values())
    share = losing_share(list(zip(use.loss_points, use.loss_positions)))
    level = 0 if blocked else int(flagged)
    g = grade(rob["loss_points"], rob["loss_positions"], level, share)
    arm_rows = use[["model", "continuation", "selected", "selected_note", "loss_points", "loss_points_se",
                    "loss_positions", "e"]].to_dict("records")
    curve, sim_call = None, use.selected.mode().iat[0]
    if isinstance(p.flag, PrecursorSpec):
        vc = value_curve(dw, p.driver_id, n=n_hindsight[1], team=len(scored) > 1)
        curve = vc.to_dict() | {"band": vc.band()}
        sim_call = vc.best_at(vc.p_data)
    notes = []
    if hind["selected"] != use.selected.mode().iat[0]:
        notes.append("the hindsight best differs from the ex-ante best: knowing the rivals' real plans changes the call")
    return Card(p.key, state_summary(ctx, p), use.actual.iat[0], arm_rows, rob, hind, best_view, luck, scr, g,
                level > 0, notes=notes, sim_call=sim_call, curve=curve,
                view=model_view(ctx, p, arms))
