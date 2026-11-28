"""Decision points of one race (v5 plan §2.1).

A decision point is (car, lap k): "pit at the end of lap k or not". It exists
when any of these holds, and each (car, lap) is reviewed once with every
reason attached:

* `stop`: the car really stopped at the end of lap k (the call itself);
* `window`: one or two laps before a real stop, which asks whether earlier was
  better. Later is covered by the deferral variants of STAY (`branches`);
* `neutral`: a SC or VSC was published and lap k is the first lap the car
  could still pit under it (`neutral.flag_decision`);
* `undercut`: a rival within `UNDERCUT_GAP_S`, ahead or behind at the end of lap
  k-2, pitted at the end of lap k-1, so lap k is the first chance to react;
* `precursor` (§2.1b): a yellow came on under green during lap k while the car
  was still short of its commit point. The car is placed by its previous
  lap's time, so this uses nothing after the onset. Only cars with tyres at
  least `PRECURSOR_MIN_AGE` laps old and `PRECURSOR_MIN_LEFT` laps to go: a
  car on new tyres has nothing to gain by boxing early. A point that already
  has a published flag keeps it.
* `incident` (D-78, opt-in): a car slowed or stopped in the telemetry and the
  car could still box this lap (`incident_points`).

Laps run under a red flag, laps 1 and the final lap, and wet laps are not
decision points. Penalty and damage stops are kept as points; the constraint
screens of the card (§2.6.5) deal with them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from pace_f1.review.neutral import (FlagSpec, PrecursorSpec, _geometry, flag_decision,
                                    precursor_onsets, precursor_pool, race_events)
from pace_f1.review.realstate import _race_laps, race_start_s
from pace_f1.sim.state import Strategy

UNDERCUT_GAP_S = 3.0
WINDOW_BEFORE = 2
PRECURSOR_MIN_AGE = 8
PRECURSOR_MIN_LEFT = 6


@dataclass
class DecisionPoint:
    year: int
    rnd: int
    driver_id: str
    lap: int
    reasons: list[str] = field(default_factory=list)
    flag: FlagSpec | PrecursorSpec | None = None

    @property
    def key(self) -> str:
        return f"{self.year}_{self.rnd}_{self.driver_id}_{self.lap}"


def decision_points(year: int, rnd: int, real: dict[str, Strategy], drivers: list[str],
                    total_laps: int, incidents: bool = False, every_lap: bool = False) -> list[DecisionPoint]:
    """The laps to review for each driver, each with the flag known at its decision instant.

    `every_lap` adds every lap 2..total-1 (live replay, D-112): no lap is then
    chosen with hindsight, and each still gets the flag that was out when the
    car finished the lap before (SC commit point or a flag still running).
    """
    L = _race_laps(year, rnd)
    pts: dict[tuple[str, int], DecisionPoint] = {}

    def add(d, k, why, flag=None):
        if not 2 <= k < total_laps:
            return
        p = pts.setdefault((d, k), DecisionPoint(year, rnd, d, k))
        if why not in p.reasons:
            p.reasons.append(why)
        if flag is not None and p.flag is None:
            p.flag = flag

    wet = set(L.loc[L.compound.isin(["INTERMEDIATE", "WET"]), "lap_number"].astype(int))
    red = set(L.loc[L.track_status.fillna("").astype(str).str.contains("5"), "lap_number"].astype(int))

    for d in drivers:
        if every_lap:
            for k in range(2, total_laps):
                add(d, k, "every lap")
        for lap, _ in real.get(d, Strategy(stops=())).stops:
            add(d, lap, "stop")
            for j in range(1, WINDOW_BEFORE + 1):
                add(d, lap - j, "window")

    E = race_events(year, rnd)
    if len(E):
        t0 = race_start_s(year, rnd)
        ends = {d: g.set_index("lap_number").lap_end_session_s.to_dict() for d, g in L.groupby("driver_id")}
        for ev in sorted(E.event_idx.unique()):
            for d in drivers:
                r = flag_decision(year, rnd, int(ev), d, t0, ends.get(d, {}))
                if r is not None:
                    add(d, r[0], "neutral", r[1])

    T = L.pivot_table(index="lap_number", columns="driver_id", values="lap_end_session_s")
    stops_at = {(d, lap) for d in drivers for lap, _ in real.get(d, Strategy(stops=())).stops}
    for d in drivers:
        if d not in T.columns:
            continue
        for k in range(3, total_laps):
            if k - 2 not in T.index:
                continue
            for j in T.columns:
                if j == d or (j, k - 1) not in stops_at:
                    continue
                g = T.at[k - 2, j] - T.at[k - 2, d]
                if np.isfinite(g) and abs(g) <= UNDERCUT_GAP_S:
                    add(d, k, "undercut")

    # a flag declared on an earlier lap and still out when the car finished lap
    # k-1 is part of every later point's state. The real end is used only to
    # know it is still out at the decision instant; its remaining length is drawn.
    if len(E):
        evs = E.drop_duplicates("event_idx")[["event_idx", "kind", "event_start_s", "duration_s"]]
        for p in pts.values():
            if p.flag is not None:
                continue
            end_prev = ends.get(p.driver_id, {}).get(p.lap - 1)
            if end_prev is None or not np.isfinite(end_prev):
                continue
            for ev in evs.itertuples(index=False):
                if ev.event_start_s < end_prev < ev.event_start_s + (ev.duration_s if np.isfinite(ev.duration_s) else 0):
                    p.flag = FlagSpec(str(ev.kind), float(ev.event_start_s) - t0,
                                      float(end_prev - ev.event_start_s), int(ev.event_idx), False, ())
                    if "neutral" not in p.reasons:
                        p.reasons.append("under-flag")
                    break

    onsets = precursor_onsets(year, rnd)
    if onsets:
        t0 = race_start_s(year, rnd)
        commit = _geometry(year, rnd)
        commit = commit if np.isfinite(commit) else 0.95
        prob, lags, kinds = precursor_pool(year)
        G = L.set_index(["driver_id", "lap_number"])
        for t_y in onsets:
            on = L[(L.lap_start_session_s <= t_y) & (L.lap_end_session_s > t_y)]
            for r in on.itertuples(index=False):
                d, k = r.driver_id, int(r.lap_number)
                if d not in drivers or not 2 <= k < total_laps - PRECURSOR_MIN_LEFT:
                    continue
                prev = G.lap_time_s.get((d, k - 1), np.nan)
                age = G.tyre_life.get((d, k - 1), np.nan)
                if not (np.isfinite(prev) and np.isfinite(age)) or age < PRECURSOR_MIN_AGE:
                    continue
                if (t_y - r.lap_start_session_s) / prev >= commit:
                    continue                     # already past the commit point
                spec = PrecursorSpec(onset_s=float(t_y - t0), p_flag=prob, lags=lags, kinds=kinds)
                if (d, k) in pts and pts[(d, k)].flag is not None:
                    pts[(d, k)].reasons.append("precursor")
                    continue
                add(d, k, "precursor", spec)

    if incidents:
        # telemetry incidents (D-78, `incident_points`): a point that already has a
        # flag (published, or a yellow precursor) keeps it and gains the reason
        from pace_f1.review.incident_points import incident_points
        for q in incident_points(year, rnd, drivers, total_laps):
            if (q.driver_id, q.lap) in pts:
                p = pts[(q.driver_id, q.lap)]
                p.reasons.append("incident")
                if p.flag is None:
                    p.flag = q.flag
            else:
                pts[(q.driver_id, q.lap)] = q

    out = [p for p in pts.values() if p.lap not in wet and p.lap not in red
           and p.lap + 1 not in wet]
    # a car must be running at the end of lap k-1 and still be running after
    # lap k: the last lap of a car that retired is not a strategy call
    alive = {(d, int(k)) for d, k in L[["driver_id", "lap_number"]].itertuples(index=False)}
    out = [p for p in out if (p.driver_id, p.lap - 1) in alive and (p.driver_id, p.lap + 1) in alive]
    return sorted(out, key=lambda p: (p.lap, p.driver_id))
