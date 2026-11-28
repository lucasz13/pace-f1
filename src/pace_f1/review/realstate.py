"""The real race at the end of lap L, as an engine state (v5 plan §2).

A reviewed call is judged from where the car really was, not from where a
simulated race happened to put it. The A2 leverage tables advanced a *simulated*
race to the decision lap among sampled rivals (D-52), so their gaps and
positions were not the pit wall's. This module generalises `sim.lap1` to any
lap: the engine resumes after lap L from the observed state.

Sources, each authoritative for one thing (the split `sim.lap1` already uses):

* the lap table (`laps.parquet`, session R) for order, gaps, tyre age and who
  is still running: `total_time` is each car's own lap-L end on the session
  clock, minus the race start, so lapped cars are consistent with the engine's
  "time to complete L laps";
* the stint-derived plan (`actual_strategies`) for stop bookkeeping: the
  compound on the car and the plan pointer past every stop at lap <= L, so a
  branch that keeps the real past never re-takes a stop.

A car whose stop is on lap L is still in the pit lane at the instant. FastF1
ends its in-lap at the pit-lane timing line, so the lap-L time holds only the
in-lap part of the loss and the out-lap part is still to come. The engine adds
the whole loss on the in-lap, so a state built from the raw time hands that car
the out-lap part for free: about 18 s for Hamilton at 2024 Hungary L40. The
residual `pit_loss_mean_s - (in-lap time - recent green lap)` is added. It uses
only times known at the end of lap L.

Track status is not imposed here. A neutralisation known at the decision
instant is added by the caller as `sc_until_s` drawn per world from the duration
distribution (plan §2.1a), never the real end time.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from pace_f1.settings import SILVER_DIR
from pace_f1.sim.state import RaceInputs, Strategy, VectorRaceState


@lru_cache(maxsize=4)
def _race_laps(year: int, rnd: int) -> pd.DataFrame:
    laps = pd.read_parquet(
        SILVER_DIR / "laps.parquet",
        columns=["year", "round", "session_id", "driver_id", "lap_number", "compound",
                 "tyre_life", "lap_start_session_s", "lap_end_session_s", "lap_time_s",
                 "pit_in", "pit_out", "position", "track_status"],
    )
    laps = laps[(laps["year"] == year) & (laps["round"] == rnd) & (laps["session_id"] == "R")]
    return laps.sort_values(["driver_id", "lap_number"]).reset_index(drop=True)


def race_start_s(year: int, rnd: int) -> float:
    """Session-clock time of the start: the earliest lap-1 start in the lap table."""
    L = _race_laps(year, rnd)
    t = L.loc[L["lap_number"] == 1, "lap_start_session_s"].min()
    if not np.isfinite(t):
        t = L.loc[L["lap_number"] == 1, "lap_end_session_s"].min() - 120.0
    return float(t)


def _event(race: RaceInputs) -> tuple[int, int]:
    y, r = race.event_id.split("_")
    return int(y), int(r)


def real_state(race: RaceInputs, strategies: dict[str, Strategy], lap: int) -> VectorRaceState:
    """One-scenario state after `lap` completed laps of the real race.

    `strategies` are the full-race plans the run will execute (real past plus
    any future). Their stops at laps <= `lap` must be the real ones; the plan
    pointer is set past them.
    """
    year, rnd = _event(race)
    L = _race_laps(year, rnd)
    if not 1 <= lap < race.total_laps:
        raise ValueError(f"lap {lap} outside 1..{race.total_laps - 1}")
    t0 = race_start_s(year, rnd)
    at = L[L["lap_number"] == lap].set_index("driver_id")
    nxt = set(L.loc[L["lap_number"] == lap + 1, "driver_id"])
    last = L.groupby("driver_id")["lap_number"].max()
    if at.empty:
        raise ValueError(f"no lap-{lap} rows for {race.event_id}")

    names = tuple(race.deg_mean.keys())
    codes = {c: k for k, c in enumerate(names)}
    n = len(race.cars)
    total_time = np.zeros((1, n))
    compound = np.zeros((1, n), dtype=np.int8)
    tyre_age = np.zeros((1, n))
    stops = np.zeros((1, n), dtype=np.int32)
    alive = np.ones((1, n), dtype=bool)
    retired_lap = np.full((1, n), -1, dtype=np.int32)
    pit_cooldown = np.zeros((1, n), dtype=np.int32)
    plan_ptr = np.zeros((1, n), dtype=np.int64)
    last_stop_lap = np.zeros((1, n), dtype=np.int32)
    pitted_prev_lap = np.zeros((1, n), dtype=bool)
    t_tail = float(at["lap_end_session_s"].max()) - t0

    for i, car in enumerate(race.cars):
        drv = car.driver_id
        plan = strategies.get(drv, Strategy(stops=()))
        past = [(pl, pc) for pl, pc in plan.stops if pl <= lap]
        plan_ptr[0, i] = len(past)
        stops[0, i] = len(past)
        comp = past[-1][1] if past else car.start_compound
        compound[0, i] = codes[comp] if comp in codes else codes[car.start_compound]
        if past:
            ls = past[-1][0]
            last_stop_lap[0, i] = ls
            pitted_prev_lap[0, i] = ls == lap
            # set to 3 on the in-lap and decremented at the end of every lap
            pit_cooldown[0, i] = max(0, 3 - (lap - ls) - 1)

        if drv in at.index and np.isfinite(at.at[drv, "lap_end_session_s"]):
            row = at.loc[drv]
            total_time[0, i] = float(row["lap_end_session_s"]) - t0
            if past and past[-1][0] == lap:
                tyre_age[0, i] = 0.0
                total_time[0, i] += _out_lap_residual(L, drv, lap, race.pit_loss_mean_s)
            elif np.isfinite(row["tyre_life"]):
                tyre_age[0, i] = float(row["tyre_life"])
            else:
                tyre_age[0, i] = float(lap - (past[-1][0] if past else 0))
            if drv not in nxt:
                alive[0, i] = False
                retired_lap[0, i] = lap
        else:
            # did not complete this lap: retired earlier (or never started)
            alive[0, i] = False
            retired_lap[0, i] = int(last.get(drv, 0))
            total_time[0, i] = t_tail + 60.0

    return VectorRaceState(
        lap=lap,
        compound_names=names,
        total_time=total_time,
        compound=compound,
        tyre_age=tyre_age,
        stops=stops,
        alive=alive,
        retired_lap=retired_lap,
        sc_remaining=np.zeros(1, dtype=np.int32),
        sc_total=np.zeros(1, dtype=np.int32),
        overtakes=np.zeros(1, dtype=np.int64),
        pit_cooldown=pit_cooldown,
        plan_ptr=plan_ptr,
        last_stop_lap=last_stop_lap,
        pitted_prev_lap=pitted_prev_lap,
        reactions=np.zeros(1, dtype=np.int64),
    )


def _out_lap_residual(L: pd.DataFrame, drv: str, lap: int, pit_loss_s: float) -> float:
    """Pit loss still to come for a car whose in-lap is `lap`."""
    g = L[(L["driver_id"] == drv) & (L["lap_number"] <= lap)].set_index("lap_number")
    inlap = g["lap_time_s"].get(lap, np.nan)
    prior = g.loc[(g.index < lap) & ~g["pit_in"].fillna(False).astype(bool)
                  & ~g["pit_out"].fillna(False).astype(bool), "lap_time_s"].dropna().tail(3)
    if not np.isfinite(inlap) or prior.empty:
        return float(pit_loss_s) * 0.85        # typical out-lap share when the in-lap is unusable
    return float(max(pit_loss_s - max(inlap - float(prior.median()), 0.0), 0.0))


def pit_wall_view(year: int, rnd: int, lap: int, pit_loss_s: float) -> pd.DataFrame:
    """The lap table at the end of `lap` as the pit wall reads it at that instant.

    A car whose in-lap is `lap` is in the pit lane: it is on the set being fitted
    (age 0) and still owes the rest of its stop, the residual `real_state` adds,
    so gaps and rejoin estimates match the engine's start. `in_pit` marks it.
    Rows are in order of the adjusted time.
    """
    L = _race_laps(year, rnd)
    at = L[L["lap_number"] == lap].copy()
    nxt = L[L["lap_number"] == lap + 1].set_index("driver_id")
    at["in_pit"] = at["pit_in"].fillna(False).astype(bool) & at["driver_id"].isin(nxt.index)
    for i in at.index[at["in_pit"]]:
        drv = at.at[i, "driver_id"]
        at.at[i, "lap_end_session_s"] += _out_lap_residual(L, drv, lap, pit_loss_s)
        at.at[i, "compound"] = nxt.at[drv, "compound"]
        at.at[i, "tyre_life"] = 0.0
    return at.sort_values("lap_end_session_s", na_position="last")


def real_positions(year: int, rnd: int, lap: int) -> pd.Series:
    """Official running position at the end of `lap`, by driver."""
    L = _race_laps(year, rnd)
    return L[L["lap_number"] == lap].set_index("driver_id")["position"]
