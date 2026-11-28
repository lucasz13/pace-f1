"""Real post-lap-1 race state, so episodes start after the opening-lap chaos.

Lap 1 is where a large share of race incidents happen (first-corner contact,
start-line retirements, early safety cars) and none of it is a strategy
decision. Starting every counterfactual from the *observed* end-of-lap-1
state means the reward measures strategy from the point where the pit wall
first has a choice, and the simulator no longer has to model the start.

The state is built from silver `laps.parquet` (session R, lap 1):

* `total_time`  – lap-1 finishing order and gaps (session clock, leader = 0);
* `compound`    – tyre on the car at the end of lap 1 (lap-2 compound for a car
                  that pitted on lap 1);
* `tyre_age`    – 1 lap, or 0 for a car that pitted on lap 1;
* `alive`       – cars with a lap-1 row that also started lap 2; starters with
                  no lap-1 row (DNS, first-corner retirement) are retired at lap 1;
* `sc_remaining`– if the lap ran under a safety car (FastF1 status code 4) the
                  race's mean SC length is applied.

The engine resumes from `lap=1`, so the first policy decision is the lap-2 stop.
Both the reference plan and the policy start from the identical state, so the
pace-adjusted value stays exactly zero for the reference.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from pace_f1.settings import SILVER_DIR
from pace_f1.sim.state import RaceInputs, Strategy, VectorRaceState


@lru_cache(maxsize=1)
def _lap12() -> pd.DataFrame:
    laps = pd.read_parquet(
        SILVER_DIR / "laps.parquet",
        columns=["year", "round", "session_id", "driver_id", "lap_number", "compound",
                 "lap_end_session_s", "track_status", "pit_in", "position"],
    )
    return laps[(laps["session_id"] == "R") & (laps["lap_number"] <= 2)].copy()


def _event(race: RaceInputs) -> tuple[int, int]:
    y, r = race.event_id.split("_")
    return int(y), int(r)


def lap1_state(race: RaceInputs, strategies: dict[str, Strategy]) -> VectorRaceState:
    """One-scenario `VectorRaceState` at `lap=1` from the real opening lap.

    `strategies` are the plans the run will execute; each car's plan pointer is
    advanced past stops at lap <= 1 so a real lap-1 stop is not taken twice.
    """
    year, rnd = _event(race)
    df = _lap12()
    df = df[(df["year"] == year) & (df["round"] == rnd)]
    l1 = df[df["lap_number"] == 1].set_index("driver_id")
    l2 = df[df["lap_number"] == 2].set_index("driver_id")
    if l1.empty:
        raise ValueError(f"no lap-1 rows for {race.event_id}")

    names = tuple(race.deg_mean.keys())
    codes = {c: k for k, c in enumerate(names)}
    n = len(race.cars)
    ids = [c.driver_id for c in race.cars]

    total_time = np.zeros((1, n))
    compound = np.zeros((1, n), dtype=np.int8)
    tyre_age = np.ones((1, n))
    stops = np.zeros((1, n), dtype=np.int32)
    alive = np.ones((1, n), dtype=bool)
    retired_lap = np.full((1, n), -1, dtype=np.int32)
    pit_cooldown = np.zeros((1, n), dtype=np.int32)
    plan_ptr = np.zeros((1, n), dtype=np.int64)
    last_stop_lap = np.zeros((1, n), dtype=np.int32)
    pitted_prev_lap = np.zeros((1, n), dtype=bool)

    t0 = float(l1["lap_end_session_s"].min())
    t_last = float(l1["lap_end_session_s"].max())
    for i, (drv, car) in enumerate(zip(ids, race.cars)):
        comp = car.start_compound
        _plan = strategies.get(drv)
        plan_stops = _plan.stops if _plan is not None else ()
        if drv not in l1.index:
            # never completed lap 1: retired on the opening lap (or DNS)
            alive[0, i] = False
            retired_lap[0, i] = 1
            total_time[0, i] = t_last - t0 + 60.0
        else:
            row = l1.loc[drv]
            total_time[0, i] = float(row["lap_end_session_s"]) - t0
            if drv not in l2.index:
                alive[0, i] = False
                retired_lap[0, i] = 1
            c1 = str(row["compound"])
            # The stint-derived plan is authoritative for strategy bookkeeping;
            # the lap table is authoritative for order, gaps and retirements. The
            # two disagree for a handful of 2018 cars, where a lap-1 pit-in is
            # recorded with a different compound from the one the plan fits (or
            # with no corresponding plan entry at all). Taking the lap table's
            # compound there desynchronises the car's tyre from its own plan: it
            # can burn an allocation it needs later, or run the whole race on one
            # compound and be forced to stop by the two-compound mask. Either way
            # the reference plan no longer reproduces the reference result.
            planned = next((pc for pl, pc in plan_stops if pl <= 1), None) if plan_stops else None
            if planned is not None:
                comp = planned if planned in codes else comp
                stops[0, i] = 1
                tyre_age[0, i] = 0.0
                last_stop_lap[0, i] = 1
                pitted_prev_lap[0, i] = True
                pit_cooldown[0, i] = 3
            elif bool(row["pit_in"]):
                # stopped at the end of lap 1: the car is on its lap-2 tyre
                c2 = str(l2.loc[drv, "compound"]) if drv in l2.index else c1
                comp = c2 if c2 in codes else comp
                stops[0, i] = 1
                tyre_age[0, i] = 0.0
                last_stop_lap[0, i] = 1
                pitted_prev_lap[0, i] = True
                pit_cooldown[0, i] = 3
            elif c1 in codes:
                comp = c1
        compound[0, i] = codes[comp]
        plan = strategies.get(drv)
        if plan is not None:
            plan_ptr[0, i] = sum(1 for pl, _ in plan.stops if pl <= 1)

    status = "".join(l1["track_status"].astype(str).unique())
    sc = "4" in status
    sc_len = int(round(race.sc_mean_laps)) if sc else 0

    return VectorRaceState(
        lap=1,
        compound_names=names,
        total_time=total_time,
        compound=compound,
        tyre_age=tyre_age,
        stops=stops,
        alive=alive,
        retired_lap=retired_lap,
        sc_remaining=np.array([sc_len], dtype=np.int32),
        sc_total=np.array([sc_len], dtype=np.int32),
        overtakes=np.zeros(1, dtype=np.int64),
        pit_cooldown=pit_cooldown,
        plan_ptr=plan_ptr,
        last_stop_lap=last_stop_lap,
        pitted_prev_lap=pitted_prev_lap,
        reactions=np.zeros(1, dtype=np.int64),
    )


def lap1_stops(race: RaceInputs, focal: str, state: VectorRaceState) -> list[tuple[int, str]]:
    """The focal car's already-executed stops implied by the lap-1 state."""
    i = [c.driver_id for c in race.cars].index(focal)
    if int(state.stops[0, i]) == 0:
        return []
    return [(1, state.compound_names[int(state.compound[0, i])])]
