"""The agent's tools as plain functions (D-91, D-96); the MCP server wraps them.

Every tool works for one bound `Session`: a race and a mode. In "post_race" mode
the race result (`outcome`) opens only once that race's verdicts are locked, so
the grade can never be written after seeing it; in "live" mode nothing after the
session's lap is visible. Tools return plain dicts of JSON types. They read the
locked verdicts and the stored review; none of them re-runs the simulator, so
the same question always gets the same answer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from pace_f1.settings import SILVER_DIR

MODES = ("post_race", "live")


class FutureAccess(PermissionError):
    """A tool was asked for information after the moment being judged."""


@dataclass(frozen=True)
class Session:
    year: int
    rnd: int
    mode: str = "post_race"
    max_lap: int | None = None            # live mode: the current lap

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.mode == "live" and self.max_lap is None:
            raise ValueError("live mode needs the current lap")

    def check_lap(self, lap: int) -> None:
        if self.max_lap is not None and lap > self.max_lap:
            raise FutureAccess(f"lap {lap} is after the session's lap {self.max_lap}")


# ------------------------------------------------------------------ helpers
@lru_cache(maxsize=4)
def _context(year: int, rnd: int):
    from pace_f1.review.oracle import race_context
    from pace_f1.review.policy import load_policy

    return race_context(year, rnd, load_policy(year))


@lru_cache(maxsize=4)
def _points(year: int, rnd: int) -> dict:
    from pace_f1.review.points import decision_points

    ctx = _context(year, rnd)
    pts = decision_points(year, rnd, ctx.real, ctx.ids, ctx.race.total_laps, incidents=True)
    out = {}
    for p in pts:                         # a green point wins over an incident one at the same lap
        is_inc = p.flag is not None and getattr(p.flag, "kind", None) == "INCIDENT"
        out.setdefault((p.driver_id, p.lap, is_inc), p)
    return out


def _point(year: int, rnd: int, driver: str, lap: int, incident: bool = False):
    p = _points(year, rnd).get((driver, lap, incident))
    if p is None and not incident:       # a call reviewed on request at a lap the review did not select (D-117)
        from pace_f1.review.points import decision_points

        ctx = _context(year, rnd)
        p = next((q for q in decision_points(year, rnd, ctx.real, [driver], ctx.race.total_laps, every_lap=True)
                  if q.driver_id == driver and q.lap == lap), None)
    if p is None:
        raise ValueError(f"no decision point for {driver} at lap {lap} of {year} round {rnd}")
    return p


@lru_cache(maxsize=2)
def _verdicts(year: int) -> pd.DataFrame:
    from pace_f1.agent.verdict import with_overrides

    return with_overrides(year)


def _event(year: int, rnd: int) -> str:
    s = pd.read_parquet(SILVER_DIR / "sessions.parquet")
    return str(s[(s.year == year) & (s["round"] == rnd) & (s.session_id == "R")].event_name.iat[0])


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 4)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


# ------------------------------------------------------------------ tools
def list_decisions(s: Session, driver: str | None = None) -> dict:
    """The race's decision points with their locked grades, grouped by episode."""
    v = _verdicts(s.year)
    v = v[v["round"] == s.rnd]
    if driver:
        v = v[v.driver_id == driver]
    if s.max_lap is not None:
        v = v[v.lap <= s.max_lap]
    cols = ["driver_id", "lap", "src", "episode", "team_call", "simulator_call", "grade_final", "flagged",
            "withheld", "robust_loss_points", "e_robust", "reasons", "abstain_reason"]
    return _clean({"event": _event(s.year, s.rnd), "n": len(v),
                   "decisions": v[cols].rename(columns={"grade_final": "grade"}).to_dict("records")})


def get_decision(s: Session, driver: str, lap: int, incident: bool = False) -> dict:
    """What the pit wall knew at the start of `lap`, as a fact sheet and as fields."""
    from pace_f1.agents.factsheet import build
    from pace_f1.review.card import state_summary

    s.check_lap(lap)
    ctx = _context(s.year, s.rnd)
    p = _point(s.year, s.rnd, driver, lap, incident)
    state = state_summary(ctx, p)
    actual = next((c for l, c in ctx.real[driver].stops if l == lap), None)
    card = {"key": p.key, "state": state, "actual": f"PIT_{actual}" if actual else "STAY", "arms": []}
    sheet = build(s.year, s.rnd, card, with_sim=False, anon=False)
    return _clean({"event": ctx.event_name, "driver": driver, "lap": lap, "fact_sheet": sheet.text,
                   "state": state})


def _redact_future_stops(text: object, max_lap: int) -> object:
    """Strip future lap numbers (> max_lap) from simulator notes when a session is capped at max_lap."""
    if not isinstance(text, str) or not text:
        return text
    import re

    out = re.sub(
        r"\bnext real stop \(L(\d+),[^)]*\)",
        lambda m: "a later planned stop" if int(m.group(1)) > max_lap else m.group(0),
        text,
    )
    out = re.sub(
        r"\blater stops re-spaced to L\d+(?:/L\d+)*",
        "later stops re-spaced",
        out,
    )
    out = re.sub(
        r"\bfuture actual [A-Z]+ fit at L(\d+)",
        lambda m: "a later unverified tyre fit" if int(m.group(1)) > max_lap else m.group(0),
        out,
    )
    out = re.sub(
        r"\bL(\d+)\b",
        lambda m: "a later lap" if int(m.group(1)) > max_lap else m.group(0),
        out,
    )
    return out


def simulate(s: Session, driver: str, lap: int, incident: bool = False) -> dict:
    """The locked verdict and the simulator's evidence behind it (no new simulation)."""
    from pace_f1.review.card import model_view
    from pace_f1.settings import ARTIFACT_DIR

    s.check_lap(lap)
    src = "inc" if incident else "main"
    v = _verdicts(s.year)
    rec = v[(v["round"] == s.rnd) & (v.driver_id == driver) & (v.lap == lap) & (v.src == src)]
    if rec.empty:
        raise ValueError(f"no locked verdict for {driver} lap {lap}")
    pat = f"arms_inc_R{s.rnd:02d}.parquet" if incident else f"arms_R{s.rnd:02d}.parquet"
    arms = pd.read_parquet(ARTIFACT_DIR / "review" / str(s.year) / pat)
    g = arms[(arms.driver_id == driver) & (arms.lap == lap)]
    variants = g[["stage", "model", "continuation", "selected", "selected_note", "loss_points",
                  "loss_positions", "e"]].to_dict("records")
    view = model_view(_context(s.year, s.rnd), _point(s.year, s.rnd, driver, lap, incident), g)
    r = rec.iloc[0]
    verdict = {k: r[k] for k in ("grade", "grade_final", "flagged", "withheld", "team_call",
                                 "simulator_call", "robust_loss_points", "robust_loss_positions",
                                 "e_robust", "stage", "episode", "abstain_reason", "fingerprint")}
    if s.max_lap is not None:
        for var in variants:
            var["selected_note"] = _redact_future_stops(var.get("selected_note"), s.max_lap)
        verdict["abstain_reason"] = _redact_future_stops(verdict.get("abstain_reason"), s.max_lap)
    return _clean({"verdict": verdict,
                   "model_variants": variants, "view": view, "method": method(set(g.model), s.year),
                   "note": "The grade is locked. Explain it; do not change it. Use expert_note to send the case on."})


def method(models: set[str], year: int | None = None) -> dict:
    """What the simulator behind a verdict does and does not model, read from the code, so a card's
    claims about the method have a tool source. `models` are the model versions the verdict used;
    with `year`, the safety-car durations the runs draw from are quantified."""
    from pace_f1.agent.verdict import DELTA, DELTA_BLUNDER, Q
    from pace_f1.review.card import FINE_SHARE
    from pace_f1.review.oracle import DELTA_POINTS, DELTA_POSITIONS, REVIEW_SC_DISCOUNT
    from pace_f1.sim.state import RaceInputs, RivalRule

    default = lambda cls, f: cls.__dataclass_fields__[f].default
    covers = "rivals-react-x3" in models
    dur = ("each run draws how long a safety car or VSC still lasts from the durations of earlier seasons' "
           "ones, given how long it has already been out; the real end is never used")
    if year is not None:
        import numpy as np

        from pace_f1.review.neutral import duration_pool
        q = {k: np.percentile(duration_pool(k, year), [10, 50, 90]).round().astype(int) for k in ("SC", "VSC")}
        dur += "".join(f"; {k} pool before {year}: median {v[1]} s, 10-90% {v[0]}-{v[2]} s" for k, v in q.items())
    return {
        "stop_cost_under_sc_share_of_green": REVIEW_SC_DISCOUNT,
        "stop_cost_under_vsc_share_of_green": default(RaceInputs, "vsc_pit_discount"),
        "reviewed_car_safety_car_stop": (f"under its own and the best plan, the reviewed car takes a stop under a "
                                         f"safety car when its next planned stop is within "
                                         f"{default(RivalRule, 'sc_window_laps')} laps"),
        "rivals": ("rivals follow a behaviour model learned from real races, including how often teams stop on "
                   "the lap after a nearby car stopped"
                   + ("; one model version triples that reaction, so the verdict also holds if rivals cover hard"
                      if covers else "; no model version makes rivals cover harder than that, so a deliberate "
                      "cover of a specific undercut is only partly weighed")),
        "neutralisation_duration": dur,
        "wear": ("smooth: lap time grows with tyre age at a rate per compound fitted on this race's laps so far, "
                 "with softer compounds never wearing slower than harder ones; when those laps cannot tell two "
                 "compounds apart, the gap between them is the previous season's average gap, which is often "
                 "small (view.wear_s_per_lap). No sudden cliff."
                 + (" Model version prior-wear uses the previous season's rate per compound instead."
                    if "prior-wear" in models else "")),
        "stint_limits": ("an alternative never runs a tyre set longer than the longest stint the data at the "
                         "decision supports (view.supported_stint_laps), unless the team's own plan runs that "
                         "compound at least as long; the team's call is always judged as run"),
        "passing": "per-track passing model learned from earlier seasons (circuit_card().passing)",
        "random_vsc": "only at tracks with many neutralisations, or once rain has been seen in the race",
        "model_versions": sorted(models),
        "grading": {
            "loss": "robust loss: the smallest loss of the team's call over the model versions, from scoring "
                    "runs independent of the runs that chose the simulator's call",
            "best": "no loss: the team's call is the simulator's call",
            "fine": (f"loss under {FINE_SHARE * DELTA_POINTS:g} points and under "
                     f"{FINE_SHARE * DELTA_POSITIONS:g} positions"),
            "alternative": (f"a larger loss without a flag (including when a majority of model versions see a loss of "
                            f"at least {0.25 * DELTA_POINTS:g} points, D-108): a different, defensible strategy, not an error"),
            "mistake": (f"flagged: the test shows a loss of at least {DELTA:g} championship point "
                        "in every model version (places are reported, never flagged)"),
            "blunder": (f"flagged at the larger threshold: at least {DELTA_BLUNDER:g} championship points "
                        "in every model version"),
            "flag": (f"e_robust (e_robust_blunder for a blunder), the evidence that the call lost at least {DELTA:g} "
                     f"point, passes a test over the season's confirmed candidates that keeps false flags under "
                     f"{Q:.0%} (e-BH); e_robust of 1 or less is no evidence"),
        },
    }


def tyre_inventory(s: Session, driver: str, lap: int) -> dict:
    """New sets left at the start of `lap`, and where the count comes from. Used sets still usable
    are `verified_used_sets_left` in get_decision; the pre-race used sets may all be gone."""
    from pace_f1.review.tyre_sets import inventory_source, new_sets_left, published_race_sets

    s.check_lap(lap)
    sheet = published_race_sets(s.year, s.rnd, driver)
    return _clean({"driver": driver, "lap": lap, "new_sets_left": new_sets_left(s.year, s.rnd, driver, lap - 1),
                   "basis": inventory_source(s.year, s.rnd, driver),
                   "pre_race_used_sets": (sheet or {}).get("used"),
                   "note": "pre_race_used_sets were used before the race; not a count of sets left now"})


def circuit_card(s: Session) -> dict:
    """What earlier seasons say about this circuit (nothing from this season)."""
    from pace_f1.sim import pass_model as pm
    from pace_f1.sim.inputs import _pit_loss_prior, _sc_starts_by_race, circuit_sc_rate, circuit_vsc

    event = _event(s.year, s.rnd)
    out = {"event": event, "learned_from": f"seasons before {s.year}"}
    m = pm.load(s.year)
    if m is not None:
        z0 = m["intercept"] + m["circuits"].get(pm.circuit_key(event), 0.0) + m["prox"] * 0.5
        sig = lambda z: 1 / (1 + np.exp(-z))
        out["passing"] = {"pace_needed_for_20pct_per_lap_s": (np.log(0.25) - z0) / m["pace"],
                          "pass_chance_per_lap_from_1s_behind": {f"{d}s_faster": sig(z0 + m["pace"] * d)
                                                                 for d in (0.5, 1.0, 1.5, 2.0)}}
    t = _sc_starts_by_race()
    t = t[t["year"] < s.year]
    field = float(t["starts"].sum() / t["laps"].sum()) if len(t) else None
    sc = circuit_sc_rate(s.year, event)
    vsc, vsc_laps = circuit_vsc(s.year, event)
    here = t[t["event_name"].map(pm.circuit_key) == pm.circuit_key(event)]
    out["neutralisations"] = {"sc_per_lap": sc, "sc_vs_average_track": sc / field if field else None,
                              "random_vsc_simulated": vsc > 0, "vsc_per_lap": vsc, "vsc_mean_laps": vsc_laps,
                              "prior_races": int(len(here)),
                              "sc_periods_per_race_here": float(here["starts"].mean()) if len(here) else None}
    pit_mean, pit_sd = _pit_loss_prior(s.year, s.rnd)
    out["pit_stop_cost_prior_s"] = {"mean": pit_mean, "sd": pit_sd,
                                     "note": "earlier seasons; the review updates it with this race's stops"}
    st = pd.read_parquet(SILVER_DIR / "stints.parquet")
    sess = pd.read_parquet(SILVER_DIR / "sessions.parquet")
    ev = sess[sess.session_id == "R"][["year", "round", "event_name"]]
    st = st[(st.session_id == "R") & (st.year < s.year)].merge(ev, on=["year", "round"])
    st = st[st.event_name.map(pm.circuit_key) == pm.circuit_key(event)]
    wet = st[st.compound.isin(["INTERMEDIATE", "WET"])][["year", "round"]].drop_duplicates()
    st = st.merge(wet.assign(_w=1), on=["year", "round"], how="left")
    st = st[st._w.isna()].drop(columns="_w")             # dry races only
    if len(st):
        n_stints = st.groupby(["year", "round", "driver_id"]).stint_id.nunique()
        seqs = st.sort_values("stint_id").groupby(["year", "round", "driver_id"]).compound.agg(
            lambda c: "-".join(x if isinstance(x, str) else "UNKNOWN" for x in c))   # a few old stints lack a compound
        out["usual_strategies"] = {"stops_share": (n_stints - 1).value_counts(normalize=True).sort_index().to_dict(),
                                   "top_sequences": seqs.value_counts().head(4).to_dict()}
    return _clean(out)


def race_timeline(s: Session, until_lap: int) -> dict:
    """Stops, race control and the running order before `until_lap`."""
    s.check_lap(until_lap)
    pe = pd.read_parquet(SILVER_DIR / "pit_events.parquet")
    pe = pe[(pe.year == s.year) & (pe["round"] == s.rnd) & (pe.session_id == "R") & (pe.lap_number < until_lap)]
    rc = pd.read_parquet(SILVER_DIR / "race_control.parquet")
    rc = rc[(rc.year == s.year) & (rc["round"] == s.rnd) & (rc.session_id == "R") & (rc.lap < until_lap)]
    from pace_f1.review.card import decision_pit_loss
    from pace_f1.review.realstate import pit_wall_view

    # a car whose in-lap was the previous lap is in the pit lane: new set, placed where it rejoins
    at = pit_wall_view(s.year, s.rnd, until_lap - 1, decision_pit_loss(_context(s.year, s.rnd), until_lap))
    at = at.dropna(subset=["position", "lap_end_session_s"])
    lead = at.lap_end_session_s.min() if len(at) else np.nan
    order = [{"order": k + 1, "timing_pos": int(r.position), "driver": r.driver_id,
              "gap_to_leader_s": r.lap_end_session_s - lead, "compound": r.compound, "tyre_age": r.tyre_life,
              "in_pit_lane": bool(r.in_pit)} for k, r in enumerate(at.itertuples())]
    return _clean({"until_lap": until_lap,
                   "stops": pe[["driver_id", "lap_number", "compound_before", "compound_after"]].to_dict("records"),
                   "race_control": rc[["lap", "category", "flag", "message"]].tail(40).to_dict("records"),
                   "running_order_start_of_lap": order,
                   "note": ("stops list the in-lap; a car whose in-lap was the previous lap is in the pit lane at "
                            "the start of this lap, on its new set, placed where it will rejoin")})


def outcome(s: Session, driver: str) -> dict:
    """The race result. Post-race mode only, and only once this race's verdicts are locked."""
    if s.mode != "post_race":
        raise FutureAccess("the result is not available in live mode")
    if s.max_lap is not None:
        raise FutureAccess(f"the race outcome is blocked while the session is capped at lap {s.max_lap}")
    try:
        v = _verdicts(s.year)
    except FileNotFoundError:
        raise FutureAccess("this season's verdicts are not locked yet") from None
    if not (v["round"] == s.rnd).any():
        raise FutureAccess("this race's verdicts are not locked yet")
    res = pd.read_parquet(SILVER_DIR / "results.parquet")
    r = res[(res.year == s.year) & (res["round"] == s.rnd) & (res.session_id == "R") & (res.driver_id == driver)]
    pe = pd.read_parquet(SILVER_DIR / "pit_events.parquet")
    pe = pe[(pe.year == s.year) & (pe["round"] == s.rnd) & (pe.session_id == "R") & (pe.driver_id == driver)]
    row = r.iloc[0] if len(r) else None
    return _clean({"driver": driver,
                   "finish_position": None if row is None else row.finish_position,
                   "points": None if row is None else row.points,
                   "status": None if row is None else row.status,
                   "stops": pe[["lap_number", "compound_after"]].to_dict("records")})


def expert_note(s: Session, driver: str, lap: int, reason: str, incident: bool = False) -> dict:
    """Send a case to the expert with a written reason; the grade stays as locked."""
    from datetime import datetime, timezone

    from pace_f1.settings import ARTIFACT_DIR

    if len(reason.strip()) < 20:
        raise ValueError("give the expert a reason of at least a sentence")
    row = {"year": s.year, "round": s.rnd, "driver_id": driver, "lap": lap, "src": "inc" if incident else "main",
           "reason": reason.strip(), "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path = ARTIFACT_DIR / "review" / str(s.year) / "expert_notes.jsonl"
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {"saved": True, "note": "The case will reach the expert. The grade is unchanged."}


TOOLS = {f.__name__: f for f in (list_decisions, get_decision, simulate, tyre_inventory, circuit_card,
                                 race_timeline, outcome, expert_note)}
