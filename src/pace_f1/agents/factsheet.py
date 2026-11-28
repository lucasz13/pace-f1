"""The fact sheet an agent reads for one decision (D-78, plan §9.3, §9.6).

Built from tools only, every item with an id the agents must cite:

* S  state at the decision instant: laps to go, place, gaps, tyres, teammate;
* F  the field around the car: place, tyre and age, gap;
* N  the neutralisation picture: a published SC/VSC, a yellow precursor or a
     telemetry incident (its summarised features), and the data hazard p;
* R  race-control messages up to the instant;
* V  (with the simulator tool) each action's expected points with and without a
     neutralisation, the value at the data p, and the spread of the team call's
     loss over the review's model set.

Anonymised (§9.6): no event, date, driver, team or car number. Our car is
"OUR CAR", its teammate "TEAMMATE", every other car "CAR P<n>" by its place at
the instant; laps are given as laps to go. Never included: the real outcome, the
hindsight view, the luck quadrant, the screens (one reads a later retirement),
the e-value, the flag and the grade. The agents judge the call, not the result.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pandas as pd

from pace_f1.settings import SILVER_DIR

RC_WINDOW_S = 300.0
RC_LAG_S = 5.0                 # race-control messages trail the timing-feed onset by ~1 s
FIELD_SPAN = 4                 # cars either side of ours in the field table


@dataclass
class FactSheet:
    key: str
    text: str
    facts: dict[str, str] = field(default_factory=dict)     # id -> fact, for citation checks
    actions: list[str] = field(default_factory=list)
    team_call: str = ""
    has_incident: bool = False
    p_data: float | None = None


# circuits, so the sheet can describe the venue without naming it (D-82: a stopped
# car means something else between walls than beside a gravel trap)
CIRCUIT = {"Mexican Grand Prix": "Mexico City Grand Prix", "Brazilian Grand Prix": "São Paulo Grand Prix",
           "70th Anniversary Grand Prix": "British Grand Prix", "Styrian Grand Prix": "Austrian Grand Prix",
           "Sakhir Grand Prix": "Bahrain Grand Prix"}
STREET = {"Monaco Grand Prix", "Azerbaijan Grand Prix", "Singapore Grand Prix", "Saudi Arabian Grand Prix",
          "Las Vegas Grand Prix"}
TEMPORARY = {"Australian Grand Prix", "Canadian Grand Prix", "Miami Grand Prix"}


@lru_cache(maxsize=1)
def _neutral_history() -> pd.DataFrame:
    """Per race 2018+: circuit, number of SC/VSC/red periods."""
    from pace_f1.review.neutral import _events
    s = pd.read_parquet(SILVER_DIR / "sessions.parquet")
    s = s[s.session_id == "R"][["year", "round", "event_name"]].copy()
    s["circuit"] = s.event_name.map(lambda n: CIRCUIT.get(n, n))
    E = _events().drop_duplicates(["year", "round", "event_idx"])
    n = E.groupby(["year", "round"]).size().rename("periods")
    return s.merge(n, on=["year", "round"], how="left").fillna({"periods": 0})


def circuit_facts(year: int, rnd: int) -> tuple[str, str | None]:
    """Venue type and the SC/VSC record at this circuit in earlier seasons, without its name."""
    H = _neutral_history()
    me = H[(H.year == year) & (H["round"] == rnd)]
    if me.empty:
        return "Venue type unknown.", None
    c = me.circuit.iat[0]
    kind = ("a street circuit: walls close to the track, little run-off, slow recoveries" if c in STREET else
            "a temporary park circuit with walls in places" if c in TEMPORARY else
            "a permanent circuit with run-off areas")
    past = H[(H.circuit == c) & (H.year < year)]
    if past.empty:
        return f"This is {kind}.", None
    # coarse, and no count of races: the count would date the race (memorisation guard, §9.6)
    share = round(float((past.periods > 0).mean()) * 10) * 10
    return (f"This is {kind}.",
            f"At this circuit in earlier seasons, about {share}% of races had a SC, VSC or red flag, "
            f"about {past.periods.mean():.0f} such period(s) per race.")


@lru_cache(maxsize=4)
def _laps(year: int, rnd: int) -> pd.DataFrame:
    from pace_f1.review.realstate import _race_laps
    return _race_laps(year, rnd)


@lru_cache(maxsize=4)
def _rc(year: int, rnd: int) -> pd.DataFrame:
    """Race-control messages of the race with a session-clock time."""
    from pace_f1.analysis.precursor import rc_clock_offsets
    rc = pd.read_parquet(SILVER_DIR / "race_control.parquet")
    rc = rc[(rc.year == year) & (rc["round"] == rnd) & (rc.session_id == "R")].copy()
    st = pd.read_parquet(SILVER_DIR / "track_status_stream.parquet")
    st = st[(st.year == year) & (st["round"] == rnd)]
    laps = pd.read_parquet(SILVER_DIR / "laps.parquet", columns=[
        "year", "round", "session_id", "lap_number", "lap_start_session_s", "lap_end_session_s"])
    laps = laps[(laps.year == year) & (laps["round"] == rnd)]
    off = rc_clock_offsets(rc, st, laps)
    o = float(off.offset_s.iat[0]) if len(off) else np.nan
    rc["t_s"] = (rc.time_utc - pd.Timestamp("1970-01-01")).dt.total_seconds() + o
    return rc.sort_values("time_utc")


def decision_instant(year: int, rnd: int, driver: str, lap: int, kind: str | None,
                     incident_onset_s: float | None = None) -> float:
    """Session-clock instant of the call: the precursor or incident if any, else the end of lap k-1."""
    L = _laps(year, rnd)
    me = L[L.driver_id == driver].set_index("lap_number")
    end_prev = float(me.lap_end_session_s.get(lap - 1, np.nan))
    if kind == "INCIDENT" and incident_onset_s is not None:
        from pace_f1.review.incident_points import REVIEW_DELAY_S
        return incident_onset_s + REVIEW_DELAY_S
    if kind == "PRECURSOR":
        from pace_f1.review.neutral import precursor_onsets
        end = float(me.lap_end_session_s.get(lap, np.inf))
        on = [t for t in precursor_onsets(year, rnd) if end_prev <= t < end]
        if on:
            return on[0]
    return end_prev


def _names(year: int, rnd: int, driver: str, mates: list[str], at_lap: int,
           anon: bool = True) -> tuple[dict, dict]:
    """Name per driver code and per car number: anonymous, or the codes for a human reviewer."""
    L = _laps(year, rnd)
    at = L[L.lap_number == at_lap]
    names = {}
    for r in at.itertuples(index=False):
        tag = "" if anon else f" ({r.driver_id})"
        if r.driver_id == driver:
            names[r.driver_id] = "OUR CAR" + tag
        elif r.driver_id in mates:
            names[r.driver_id] = "TEAMMATE" + tag
        elif anon:
            names[r.driver_id] = f"CAR P{int(r.position)}" if pd.notna(r.position) else "CAR (unplaced)"
        else:
            names[r.driver_id] = f"{r.driver_id} (P{int(r.position)})" if pd.notna(r.position) else r.driver_id
    nums = {}
    if "driver_number" in L.columns:
        for d, n in L[["driver_id", "driver_number"]].drop_duplicates().itertuples(index=False):
            if d in names and pd.notna(n):
                nums[str(int(float(n)))] = names[d]
    return names, nums


def _anon(msg: str, names: dict, nums: dict | None = None) -> str:
    """Race-control text without car numbers, driver codes, clock times or lap numbers."""
    msg = re.sub(r"(?:CARS? )?\d+ \((\w{3})\)", lambda m: names.get(m.group(1), "A CAR"), msg)
    msg = re.sub(r"\bCARS? \d+\b", "A CAR", msg)
    msg = re.sub(r"\b\d{1,2}:\d{2}:\d{2}\b", "", msg)          # wall-clock times hint at the event
    msg = re.sub(r"\bLAP \d+\b", "", msg)
    for d, n in names.items():
        msg = re.sub(rf"\b{d}\b", n, msg)
    return re.sub(r"\s{2,}", " ", msg).replace(" TIMED AT", "").strip()


def build(year: int, rnd: int, card: dict, with_sim: bool = True,
          incident: dict | None = None, values: dict[str, float] | None = None,
          anon: bool = True, show_hazard: bool = True) -> FactSheet:
    """Fact sheet for the card's decision.

    `incident`: the `features_at` row of an incident point. `values`: expected
    points per action (snapshot model, the team's own plan otherwise) for points
    without a value curve. `anon=False` names the cars (for the author's blind review,
    which hides the model, not the race). `show_hazard=False` leaves out the data
    hazard (and values at it), to measure how much the agents anchor on it.
    """
    key = card["key"]
    _, _, driver, lap = key.split("_")
    lap = int(lap)
    s = card["state"]
    mates = list(s.get("teammate_position", {}).keys())
    kind = (s.get("flag") or {}).get("kind")
    incident = incident or s.get("incident")
    t = decision_instant(year, rnd, driver, lap, kind, incident and incident.get("onset_s"))
    names, nums = _names(year, rnd, driver, mates, lap - 1, anon)
    facts: dict[str, str] = {}
    lines = [f"Decision: box at the end of this lap, or stay out. {s['laps_left']} laps to go "
             "(this one included).", ""]

    def add(fid, text):
        facts[fid] = text
        lines.append(f"[{fid}] {text}")

    lines.append("STATE (at the start of this lap)")
    add("S1", f"OUR CAR is P{s['position']}, gap to the car ahead {s['gap_ahead_s']} s, "
              f"to the car behind {s['gap_behind_s']} s.")
    add("S2", f"OUR CAR runs {s['compound']} tyres, {s['tyre_age']} laps old; {s['stops_so_far']} stop(s) made.")
    if mates:
        tp = ", ".join(f"P{v}" if v else "not running" for v in s["teammate_position"].values())
        add("S3", f"TEAMMATE is {tp}.")
    # the engine's tyre inventory is the standard allocation raised to the sets the
    # real plan used (sim.inputs): partly hindsight, so the agents are not shown it
    ns = s.get("new_sets_left", "absent")
    if ns == "absent":                            # a card built before D-82
        from pace_f1.review.tyre_sets import new_sets_left
        ns = new_sets_left(year, rnd, driver, lap - 1)
    if ns:
        source = ("Pirelli's published pre-race inventory" if s.get("pre_race_tyre_source")
                  else "a reconstruction from weekend tyre use")
        used = s.get("pre_race_used_sets")
        known = s.get("verified_used_sets_left") or {}
        used_text = (" Pre-race retained used sets: " + ", ".join(f"{c} {n}" for c, n in used.items()) + "."
                     if used else " Used sets may also be available.")
        if known:
            used_text += (" Verified still available: "
                          + ", ".join(f"{c} {v['sets']} set(s), {v['prior_laps']} prior lap(s) each"
                                      for c, v in known.items()) + ".")
        if used and any(n > 0 and c not in known for c, n in used.items()):
            used_text += " Other retained used sets have unresolved wear or current availability."
        add("S4", f"{source}: new (unused) tyre sets in hand, not counting the set on the car: "
                  + ", ".join(f"{c} {n}" for c, n in ns.items()) + "." + used_text)
    else:
        add("S4", "Unused tyre sets left are not known; no compound-specific pit call can be verified.")
    if s.get("pit_loss_s") is not None:
        add("S5", f"A stop under green costs about {s['pit_loss_s']} s (this circuit, earlier seasons and this "
                  "race's stops so far); under a SC it costs much less, under a VSC somewhat less.")
    rj = s.get("rejoin_green")
    if rj:
        nxt = rj["gap_to_next_behind_after_s"]
        add("S6", f"Boxing now under green would drop OUR CAR {rj['places_lost']} place(s)"
                  + (f", rejoining about {abs(nxt)} s ahead of the next car" if nxt is not None else "")
                  + " (from the gaps at the start of this lap).")

    from pace_f1.review.realstate import pit_wall_view

    # a car on its in-lap is in the pit lane on its new set, with the rest of its stop still to come
    at = pit_wall_view(year, rnd, lap - 1, s.get("pit_loss_s") or 0.0).dropna(subset=["position", "lap_end_session_s"])
    me_end = at.loc[at.driver_id == driver, "lap_end_session_s"]
    lines += ["", ("FIELD (cars around OUR CAR; gap in s, + = behind us; a car in the pit lane is placed "
                   "where it will rejoin)")]
    if len(me_end):
        i = at.driver_id.tolist().index(driver)
        for j, r in enumerate(at.iloc[max(0, i - FIELD_SPAN):i + FIELD_SPAN + 1].itertuples(index=False)):
            if r.driver_id == driver:
                continue
            gap = r.lap_end_session_s - float(me_end.iat[0])
            age = "?" if pd.isna(r.tyre_life) else int(r.tyre_life)
            tyre = (f"in the pit lane, fitting new {r.compound}" if r.in_pit
                    else f"{r.compound}, {age} laps old")
            add(f"F{j + 1}", f"{names.get(r.driver_id, 'A CAR')}: {tyre}, gap {gap:+.1f} s.")

    lines += ["", "NEUTRALISATION"]
    venue, record = circuit_facts(year, rnd)
    add("C1", venue)
    if record:
        add("C2", record)
    p_data = None
    if kind in ("SC", "VSC"):
        add("N1", f"A {kind} is out" + ("" if s["flag"].get("could_commit", True)
                                        else " but OUR CAR was past the pit entry when it came") + ".")
    elif kind == "PRECURSOR":
        add("N1", "A yellow flag came on during this lap under green, before OUR CAR passed the "
                  "point where it must commit to the pit lane. No SC or VSC has been called yet.")
    elif kind == "INCIDENT" and incident:
        add("N1", "Telemetry shows a car slowing or stopped on track. No SC or VSC has been called yet.")
        add("N2", f"That car was doing {incident['speed_before']:.0f} km/h before; "
                  f"{incident['speed_now']:.0f} km/h now, {incident['since_onset_s']:.0f} s after it slowed. "
                  + ("It is stopped" + (f" (for {incident['stopped_s']:.0f} s)" if incident["stopped_s"] >= 1 else ", just now")
                     if incident["stopped_now"] else "It is still moving") + ".")
        add("N3", ("It is off the racing line" if incident["offline_now"] else "It is on the racing line")
                  + f"; {incident['to_pit_entry_m']:.0f} m before the pit entry; "
                  f"{incident['others_slow']} other car(s) slow at the same time; "
                  + ("a yellow is shown." if incident["yellow_now"] else "no yellow yet."))
    else:
        add("N1", "Green flag, no incident visible.")
    curve = card.get("curve")
    if curve:
        p_data = float(curve["p_data"])            # kept for scoring even when not shown
    if curve and kind in ("PRECURSOR", "INCIDENT") and show_hazard:
        p_data = float(curve["p_data"])
        src = "past yellows under green" if kind == "PRECURSOR" else "past incidents with these features"
        add("N9", f"Data hazard: in {src} (earlier seasons), a SC/VSC/red followed within 180 s "
                  f"{p_data:.0%} of the time.")

    rc = _rc(year, rnd)
    rc = rc[(rc.t_s <= t + RC_LAG_S) & (rc.t_s > t - RC_WINDOW_S)]
    rc = rc[~rc.message.str.contains("TRACK LIMITS|LAP DELETED|TIME .* DELETED|BLUE FLAG", na=False)]
    lines += ["", f"RACE CONTROL (last {RC_WINDOW_S / 60:.0f} min, oldest first)"]
    if len(rc):
        for j, m in enumerate(rc.message.tail(12)):
            add(f"R{j + 1}", _anon(str(m), names, nums))
    else:
        lines.append("(none)")

    actions = curve["actions"] if curve else (sorted(values) if values else
                                              sorted({a["selected"] for a in card["arms"]} | {card["actual"]}))
    if with_sim:
        lines += ["", "SIMULATOR (expected championship points for "
                  + ("OUR CAR + TEAMMATE" if mates and len(card['arms']) and _team_scored(card) else "OUR CAR")
                  + "; every number below is a tool output)"]
        if curve:
            for j, a in enumerate(curve["actions"]):
                at_p = p_data * curve["flag_points"][a] + (1 - p_data) * curve["none_points"][a]
                add(f"V{j + 1}", f"{_say(a)}: {curve['flag_points'][a]:.2f} if a SC/VSC comes, "
                                 f"{curve['none_points'][a]:.2f} if none"
                                 + (f"; {at_p:.2f} at the data hazard." if show_hazard else "."))
            b = curve["band"]
            add("V8", "If p is the chance of a SC/VSC within 180 s, the team call's loss against the best "
                      "action at p = " + ", ".join(f"{p:.1f}: {lo:.1f} to {hi:.1f}" for p, lo, hi in
                                                    zip(b["p"], b["loss_lo90"], b["loss_hi90"]))
                      + " points (90% ranges).")
        elif values:
            for j, (a, v) in enumerate(sorted(values.items(), key=lambda kv: (kv[0] != "STAY", kv[0]))):
                add(f"V{j + 1}", f"{_say(a)}: {v:.2f} expected points (base model; the rest of the plan as "
                                 "the team ran it, the stop moved or added).")
        losses = [a["loss_points"] for a in card["arms"]]
        picks = pd.Series([a["selected"] for a in card["arms"]]).value_counts()
        add("V9", f"Across {len(losses)} model variants (tyre wear, overtaking, pit loss), the best action "
                  "was " + ", ".join(f"{_say(a)} in {n}" for a, n in picks.items())
                  + f"; the team call's loss ranged {min(losses):+.2f} to {max(losses):+.2f} points.")
    lines += ["", f"THE TEAM'S CALL: {_say(card['actual'])}."]
    return FactSheet(key, "\n".join(lines), facts, actions, card["actual"], kind == "INCIDENT", p_data)


def _team_scored(card: dict) -> bool:
    return card["luck"].get("real_position", "") and "+" in str(card["luck"]["real_position"])


def _say(action: str) -> str:
    return "stay out" if action == "STAY" else f"box for {action.split('_')[1]}"
