"""Event-level neutralisation dataset (PACE-F1 v2, Aim A1 §2.5).

One row per (neutralisation event, car), at the moment the first relevant flag
is published. This is the instrument for A3 and the standalone dataset
contribution: no public table exists at this resolution for this decision.

**Clock.** The track-status stream and the lap table share the session-relative
second clock, verified empirically: of 1,329 pit entries within a five-minute
window of a safety-car deployment, 92% fall after it with a mode at 60–120 s,
which is one lap's travel to the pit entry. No UTC conversion is needed to align
a team's decision with the flag that prompted it.

**Instantaneous state.** Position and the gaps come from the live timing stream
(`pace_f1.data.timing`), not from the last completed lap. A lap-end position used
at the moment of a flag is simply the wrong quantity, and it let two cars on
different laps report the same value; the gaps had the same defect. Cars whose
last timing update is more than two minutes old are treated as out of the race
rather than forward-filled into the order.

**Leak rule (v2 plan §2.2).** Every car-state feature is computed from laps
*completed strictly before* the flag, and every stint statistic from stints that
*ended before* it. The one within-lap quantity, `lap_frac`, uses the in-progress
lap's start time only.

**Outcome freeze (D-28 item F).** This module deliberately computes no outcome:
no finishing position, no position relative to matched cars, no points. It
produces event context, car state and the team's decision — the columns item F
leaves unfrozen. Outcomes are joined in a separate step once the G1 addendum is
logged.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pace_f1.data.timing import order_at
from pace_f1.settings import SILVER_DIR

WET_COMPOUNDS = {"INTERMEDIATE", "WET"}
YELLOW_LOOKBACK_S = 300.0
DAMAGE_DURATION_MULT = 2.0      # a stop this much longer than the race median is repair, not strategy


def _laps() -> pd.DataFrame:
    cols = ["year", "round", "session_id", "driver_id", "driver_number", "lap_number", "compound", "tyre_life",
            "position", "lap_start_session_s", "lap_end_session_s", "pit_in_session_s",
            "pit_out_session_s", "stint_id"]
    df = pd.read_parquet(SILVER_DIR / "laps.parquet", columns=cols)
    return df[df["session_id"] == "R"].copy()


def _median_stint() -> dict[tuple[int, int, str], float]:
    """Median completed stint length per (year, round, compound), for `stop_due_proxy`.

    D-33 replaces the DP-window stop-due indicator, which is dry-only, with a
    timing-derived proxy defined in every race including wet ones.
    """
    st = pd.read_parquet(SILVER_DIR / "stints.parquet")
    st = st[st["session_id"] == "R"]
    st = st.assign(length=st["end_lap"] - st["start_lap"] + 1)
    g = st.groupby(["year", "round", "compound"])["length"].median()
    return {(int(y), int(r), str(c)): float(v) for (y, r, c), v in g.items()}


def _pit_durations() -> dict[tuple, float]:
    """Seconds in the pit lane for each stop, from pit-in to the next lap's pit-out."""
    lp = pd.read_parquet(SILVER_DIR / "laps.parquet",
                         columns=["year", "round", "session_id", "driver_id", "lap_number",
                                  "pit_in_session_s", "pit_out_session_s"])
    lp = lp[lp.session_id == "R"].sort_values(["year", "round", "driver_id", "lap_number"])
    lp["out_next"] = lp.groupby(["year", "round", "driver_id"])["pit_out_session_s"].shift(-1)
    lp = lp.dropna(subset=["pit_in_session_s"])
    return {(int(r.year), int(getattr(r, "round")), r.driver_id, float(r.pit_in_session_s)):
            (float(r.out_next) - float(r.pit_in_session_s)) if pd.notna(r.out_next) else np.nan
            for r in lp.itertuples()}


def _incident_drivers() -> dict[tuple[int, int], list[tuple[float, str]]]:
    """Drivers named in a race-control car event, with the lap it was published on.

    A car repairing damage from the incident that caused the neutralisation is not
    making a strategic call, and counting it as one biases the estimate negative.
    """
    rc = pd.read_parquet(SILVER_DIR / "race_control.parquet")
    rc = rc[(rc.session_id == "R") & rc.driver_number.notna()]
    out: dict[tuple[int, int], list] = {}
    for r in rc.itertuples():
        out.setdefault((int(r.year), int(getattr(r, "round"))), []).append(
            (float(r.lap) if pd.notna(r.lap) else np.nan, str(r.driver_number)))
    return out


def _wet_races() -> set[tuple[int, int]]:
    lc = pd.read_parquet(SILVER_DIR / "laps_clean.parquet",
                         columns=["year", "round", "session_id", "is_wet_session"]).drop_duplicates()
    lc = lc[(lc["session_id"] == "R") & (lc["is_wet_session"])]
    return {(int(y), int(r)) for y, r in lc[["year", "round"]].values}


def build(mid_race_only: bool = True) -> pd.DataFrame:
    """The event-level table. Kinds SC and VSC; RED is carried but flagged."""
    events = pd.read_parquet(SILVER_DIR / "neutralisations.parquet")
    events = events[events["session_id"] == "R"].copy()
    stream = pd.read_parquet(SILVER_DIR / "track_status_stream.parquet")
    stream = stream[stream["session_id"] == "R"]
    laps = _laps()
    med = _median_stint()
    wet = _wet_races()
    tpath = SILVER_DIR / "timing_position_stream.parquet"
    timing = pd.read_parquet(tpath) if tpath.exists() else None
    durations = _pit_durations()
    incidents = _incident_drivers()
    med_dur = {}
    for k, v in durations.items():
        if np.isfinite(v):
            med_dur.setdefault((k[0], k[1]), []).append(v)
    med_dur = {k: float(np.median(v)) for k, v in med_dur.items() if v}

    rows, n_not_running = [], 0
    for (y, r), evs in events.groupby(["year", "round"], sort=True):
        g = laps[(laps["year"] == y) & (laps["round"] == r)]
        if g.empty:
            continue                      # no lap data (e.g. 2018 Italian GP, D-34)
        last_lap = int(g["lap_number"].max())
        sflow = stream[(stream["year"] == y) & (stream["round"] == r)].sort_values("t_s")
        tflow = (timing[(timing["year"] == y) & (timing["round"] == r)]
                 if timing is not None else None)
        for ei, e in enumerate(evs.sort_values("start_s").itertuples()):
            t = float(e.start_s)
            if mid_race_only:
                # exclude the opening laps and the run to the flag, matching the
                # convention of the prior analysis disclosed in D-27
                in_prog = g[(g["lap_start_session_s"] <= t) & (g["lap_end_session_s"] >= t)]
                lead_lap = int(in_prog["lap_number"].min()) if len(in_prog) else np.nan
                if not np.isfinite(lead_lap) or lead_lap <= 2 or lead_lap > last_lap - 5:
                    continue

            prior_yellow = sflow[(sflow["status"] == "2") & (sflow["t_s"] < t)
                                 & (sflow["t_s"] >= t - YELLOW_LOOKBACK_S)]
            first_yellow = float(prior_yellow["t_s"].iloc[0]) if len(prior_yellow) else np.nan
            prior_vsc = sflow[(sflow["status"] == "6") & (sflow["t_s"] < t) & (sflow["t_s"] >= t - YELLOW_LOOKBACK_S)]

            # instantaneous order at the flag, from the timing feed
            order = order_at(tflow, t) if tflow is not None and len(tflow) else None
            by_drv = ({str(row.driver_id): row for row in order.itertuples()
                       if isinstance(row.driver_id, str)} if order is not None and len(order) else {})

            for drv, dg in g.groupby("driver_id"):
                # A car absent from the live order at the flag is not racing: 92% of
                # these have already taken their last lap. Carrying them with a stale
                # lap-end position is what let two cars share a position, and a
                # retired car cannot pit or stay out, so it is not a decision-maker.
                if by_drv and drv not in by_drv:
                    n_not_running += 1
                    continue
                done = dg[dg["lap_end_session_s"] < t]          # completed strictly before the flag
                prog = dg[(dg["lap_start_session_s"] <= t) & (dg["lap_end_session_s"] >= t)]
                if not len(prog) and not len(done):
                    continue
                cur = prog.iloc[0] if len(prog) else done.iloc[-1]
                last = done.iloc[-1] if len(done) else None

                lap_no = int(cur["lap_number"])
                start_s = float(cur["lap_start_session_s"])
                end_s = float(cur["lap_end_session_s"])
                lap_frac = float(np.clip((t - start_s) / max(end_s - start_s, 1e-6), 0, 1)) if len(prog) else np.nan

                compound = str(cur["compound"]) if pd.notna(cur["compound"]) else None
                tyre_age = float(cur["tyre_life"]) if pd.notna(cur["tyre_life"]) else np.nan
                stops = int(done["pit_in_session_s"].notna().sum()) if last is not None else 0
                pits_done = done[done["pit_in_session_s"].notna()]
                laps_since_stop = (lap_no - int(pits_done["lap_number"].iloc[-1])) if len(pits_done) else lap_no
                msl = med.get((int(y), int(r), compound)) if compound else None
                stop_due_proxy = float(tyre_age / msl) if (msl and np.isfinite(tyre_age) and msl > 0) else np.nan

                # the team's decision: the first pit entry after the flag, within the event
                after = dg[(dg["pit_in_session_s"].notna()) & (dg["pit_in_session_s"] >= t)]
                pit_t = float(after["pit_in_session_s"].iloc[0]) if len(after) else np.nan
                during = bool(np.isfinite(pit_t) and pit_t <= float(e.end_s))
                nxt = after.iloc[0] if len(after) else None
                new_comp = None
                if nxt is not None:
                    later = dg[dg["lap_number"] > int(nxt["lap_number"])]
                    new_comp = str(later.iloc[0]["compound"]) if len(later) and pd.notna(later.iloc[0]["compound"]) else None
                # Classify the stop. Weather first (a compound crossing the
                # slick/wet boundary), then damage, then strategic. The damage
                # signals are deliberately NOT outcome-based: an unusually long
                # stop is repair, and a driver named in a race-control car event
                # on these laps was in the incident. Retirement-after-stop is a
                # post-treatment variable and is reported as a sensitivity, not
                # used to classify.
                stop_kind = None
                if during and compound:
                    dur = durations.get((int(y), int(r), drv, pit_t), np.nan)
                    mref = med_dur.get((int(y), int(r)), np.nan)
                    long_stop = bool(np.isfinite(dur) and np.isfinite(mref)
                                     and dur > DAMAGE_DURATION_MULT * mref)
                    named = any(abs((lp_ - lap_no)) <= 2 and dn == str(cur.get("driver_number", ""))
                                for lp_, dn in incidents.get((int(y), int(r)), [])
                                if np.isfinite(lp_))
                    if new_comp and (new_comp in WET_COMPOUNDS) != (compound in WET_COMPOUNDS):
                        stop_kind = "weather"
                    elif long_stop or named:
                        stop_kind = "damage"
                    else:
                        stop_kind = "strategic"
                    pit_duration_s = dur

                rows.append({
                    "year": int(y), "round": int(r), "event_idx": ei, "kind": str(e.kind),
                    "event_start_s": t, "event_end_s": float(e.end_s), "duration_s": float(e.duration_s),
                    "ended_at_stream_end": bool(e.ended_at_stream_end),
                    "first_yellow_s": first_yellow,
                    "secs_yellow_to_declaration": (t - first_yellow) if np.isfinite(first_yellow) else np.nan,
                    "escalated_from_yellow": bool(np.isfinite(first_yellow)),
                    "preceded_by_vsc": bool(len(prior_vsc)) and str(e.kind) == "SC",
                    "driver_id": drv, "lap_number": lap_no, "lap_frac": lap_frac,
                    "position": (float(by_drv[drv].position) if drv in by_drv
                                 else (float(last["position"]) if last is not None and pd.notna(last["position"]) else np.nan)),
                    "position_source": "timing_stream" if drv in by_drv else "lap_end",
                    "gap_to_leader_s": float(by_drv[drv].gap_to_leader_s) if drv in by_drv else np.nan,
                    "gap_ahead_s": float(by_drv[drv].interval_ahead_s) if drv in by_drv else np.nan,
                    "laps_down": int(by_drv[drv].laps_down) if drv in by_drv else 0,
                    "timing_update_age_s": float(by_drv[drv].update_age_s) if drv in by_drv else np.nan,
                    "compound": compound, "tyre_age": tyre_age, "stops_taken": stops,
                    "laps_since_last_stop": laps_since_stop, "laps_remaining": last_lap - lap_no,
                    "stop_due_proxy": stop_due_proxy,
                    "pitted_during_event": during, "pit_in_s": pit_t,
                    "reaction_latency_s": (pit_t - first_yellow) if (during and np.isfinite(first_yellow)) else np.nan,
                    "secs_flag_to_pit": (pit_t - t) if during else np.nan,
                    "stop_kind": stop_kind,
                    "pit_duration_s": locals().get("pit_duration_s", np.nan) if during else np.nan,
                    "is_wet_race": (int(y), int(r)) in wet,
                })
    df = pd.DataFrame(rows)
    df.attrs["excluded_not_running"] = n_not_running
    return df


def write() -> dict:
    df = build()
    excluded = df.attrs.get("excluded_not_running", 0)
    out = SILVER_DIR / "neutralisation_events.parquet"
    df.to_parquet(out, index=False)
    return {"rows": len(df), "events": int(df.groupby(["year", "round", "event_idx"]).ngroups),
            "races": int(df.groupby(["year", "round"]).ngroups),
            "wet_rows": int(df.is_wet_race.sum()), "pitted_rows": int(df.pitted_during_event.sum()),
            "excluded_not_running": int(excluded)}
