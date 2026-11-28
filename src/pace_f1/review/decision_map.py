"""The decision map: what was the best decision for one car in one race, and when (D-120).

A grade at the lap of a criticised call cannot see an error made earlier: once the chance is gone,
the team's later call is often the best one left (Norris, Madrid 2026: the stop on lap 15 was right
because the stop on lap 14 had been missed). The map asks the race's own question instead.

* Best with hindsight. The race as it really went: the real safety cars and VSCs at their real
  times, no random ones, the real retirements, every rival on its real plan, and pace and tyre wear
  fitted on the whole race (`fit="race"`), so a tyre that faded late in the real race fades here. The car's stop is moved
  to every lap from the end of its last earlier stop, onto each tyre, then run to the finish with
  one stop or with two, or with no further stop. A race with several flags is run in pieces, each
  world taking the next real flag once the last one has ended (the engine holds one at a time). A stint may run as long as the longest stint on that tyre in this race.
  Each option starts from the real state at the end of the lap before it leaves the real race
  (before the real stop, for a later stop), and is valued against the team's real plan on the same
  worlds.
* Could it be known then? `live_check` asks live mode, lap by lap, with only what was known at the
  end of the lap before (no hindsight). The tyre limit there comes from earlier races of the
  same season (`season_tyre_limit`), not from this race's later stints.

Nothing here changes the review, its grades or the paper's results. Local simulator only, no AI.
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np
import pandas as pd

from pace_f1.review.branches import MIN_STINT, allocate_stop_ages, stint_support_gaps
from pace_f1.review.oracle import (
    _focal_inventory,
    _tile_ws,
    ambiguity_models,
    decision_world,
    focal_real,
    start_state,
    values,
    world_set,
)
from pace_f1.settings import SILVER_DIR
from pace_f1.sim.scalar_engine import legal_strategy
from pace_f1.sim.state import Strategy

N_WORLDS = 256
SPLITS = (1 / 3, 1 / 2, 2 / 3)       # where a second stop goes, as a share of the laps left after the first
COMPS = ("SOFT", "MEDIUM", "HARD")


# ------------------------------------------------------------------ the race as it went
def real_flags(year: int, rnd: int) -> list[tuple[str, float, float]]:
    """(kind, start, end) of each real SC and VSC, session clock."""
    t = pd.read_parquet(SILVER_DIR / "neutralisations.parquet")
    t = t[(t.year == year) & (t["round"] == rnd) & (t.session_id == "R") & t.kind.isin(["SC", "VSC"])]
    return [(str(r.kind), float(r.start_s), float(r.end_s)) for r in t.sort_values("start_s").itertuples()]


def real_retirements(year: int, rnd: int) -> dict[str, int]:
    """Driver -> the lap on which the car retired (the lap after its last completed one)."""
    r = pd.read_parquet(SILVER_DIR / "results.parquet")
    r = r[(r.year == year) & (r["round"] == rnd) & (r.session_id == "R")]
    out_ = set(r.loc[r.status.astype(str).str.lower().isin(["retired", "dnf", "disqualified"]), "driver_id"])
    L = pd.read_parquet(SILVER_DIR / "laps.parquet", columns=["year", "round", "session_id", "driver_id", "lap_number"])
    L = L[(L.year == year) & (L["round"] == rnd) & (L.session_id == "R")]
    last = L.groupby("driver_id").lap_number.max()
    return {d: int(last.get(d, 0)) + 1 for d in out_}


def engine_flags(year: int, rnd: int) -> list[tuple[float, float, bool]]:
    """(start, end, is_vsc) of each real SC and VSC, engine clock (session time minus the race start)."""
    from pace_f1.review.realstate import race_start_s

    clock = race_start_s(year, rnd)
    return [(on - clock, off - clock, kind == "VSC") for kind, on, off in real_flags(year, rnd)]


def flag_swap_laps(year: int, rnd: int) -> list[int]:
    """Laps after which the next real flag is loaded: the green laps between two flags.

    The engine holds one known flag per world. When a race had several, the run stops on
    these laps and each world takes the first flag that has not ended yet (`_load_flag`).
    """
    flags = real_flags(year, rnd)
    if len(flags) < 2:
        return []
    L = pd.read_parquet(SILVER_DIR / "laps.parquet", columns=["year", "round", "session_id", "lap_number",
                                                              "lap_end_session_s"])
    lead = L[(L.year == year) & (L["round"] == rnd) & (L.session_id == "R")].groupby("lap_number").lap_end_session_s.min()
    out = []
    for (_, _, off), (_, on, _) in zip(flags, flags[1:]):
        ended = int((lead < off).sum()) + 1          # the lap on which the earlier flag ends
        starts = int((lead < on).sum()) + 1          # the lap on which the next flag comes out
        out += list(range(ended, max(ended, min(ended + 2, starts - 1)) + 1))   # three tries are plenty
    return sorted(set(out))


def _load_flag(state, flags):
    """Each world takes the first real flag that has not ended by its leader's time."""
    alive = state.alive.astype(bool)
    lead = np.min(np.where(alive, state.total_time, np.inf), axis=1)
    offs = np.array([f[1] for f in flags])
    j = np.minimum((offs[None, :] <= lead[:, None]).sum(axis=1), len(flags) - 1)
    pick = lambda q: np.array([flags[i][q] for i in j])
    return dataclasses.replace(state, sc_from_s=pick(0).astype(float), sc_until_s=pick(1).astype(float),
                               sc_until_vsc=pick(2).astype(bool))


def as_it_went(race, ws, ctx, year: int, rnd: int):
    """The race inputs and worlds with only what really happened: real flags, real retirements.

    The worlds carry the first real flag; with several, `_run` loads the later ones in turn.
    """
    flags = engine_flags(year, rnd)
    race = dataclasses.replace(race, sc_prob_per_lap=0.0, vsc_prob_per_lap=0.0, retire_prob_per_lap=0.0)
    ret = real_retirements(year, rnd)
    scen = []
    for s in ws.scen:
        u = s.retirement_events.copy()
        for d, lap in ret.items():
            if d in ctx.ids and 1 <= lap <= u.shape[1]:
                u[ctx.ids.index(d), lap - 1] = -1.0      # below any probability: the car retires on that lap
        scen.append(dataclasses.replace(s, retirement_events=u))
    fa = None
    if flags:
        on, off, vsc = flags[0]
        n = ws.n
        fa = (np.full(n, on), np.full(n, off), np.full(n, vsc))
    return race, dataclasses.replace(ws, scen=scen, flag_arrays=fa)


_RACE_FIT: dict[tuple[int, int], object] = {}


def race_fit(ctx):
    """Pace, tyre wear, fuel and pit loss fitted on every lap of the race: hindsight."""
    from pace_f1.review.snapshot_pace import snapshot_inputs

    key = (ctx.year, ctx.rnd)
    if key not in _RACE_FIT:
        _RACE_FIT[key] = snapshot_inputs(ctx.race, ctx.race.total_laps)[0]
    return _RACE_FIT[key]


def map_world(ctx, lap: int, fit: str = "race", versions: bool = False):
    """The decision world at `lap`, with the race fit (hindsight) or the fit up to the lap before."""
    dw = decision_world(ctx, lap, None)
    base = race_fit(ctx) if fit == "race" else dw.models["snapshot"]
    if not versions:
        return dataclasses.replace(dw, models={"snapshot": base})
    from pace_f1.review.neutral import FlagSpec

    models = ambiguity_models(base, ctx.year, None)
    for kind in sorted({f[0] for f in real_flags(ctx.year, ctx.rnd)}):
        models.update(ambiguity_models(base, ctx.year, FlagSpec(kind, 0.0, 0.0, 0, True, ())))
    return dataclasses.replace(dw, models=models)


def real_points(year: int, rnd: int, driver: str) -> float:
    r = pd.read_parquet(SILVER_DIR / "results.parquet")
    r = r[(r.year == year) & (r["round"] == rnd) & (r.session_id == "R") & (r.driver_id == driver)]
    return float(r.points.iat[0]) if len(r) else float("nan")


# ------------------------------------------------------------------ tyre sets
USED_SETS: set[tuple[int, int, str]] = set()     # cars given their least-worn weekend sets (low confidence)
WEEKEND = ("FP1", "FP2", "FP3", "SQ", "SS", "S", "Q")


def weekend_used_sets(year: int, rnd: int, driver: str) -> dict[str, int]:
    """The least-worn set of each compound the car ran before the race, by following each set's tyre age."""
    L = pd.read_parquet(SILVER_DIR / "laps.parquet", columns=["year", "round", "session_id", "driver_id", "stint_id",
                                                              "compound", "tyre_life"])
    L = L[(L.year == year) & (L["round"] == rnd) & (L.driver_id == driver) & L.session_id.isin(WEEKEND)
          & L.compound.isin(list(COMPS))].dropna(subset=["tyre_life"])
    L = L.assign(order=L.session_id.map({x: i for i, x in enumerate(WEEKEND)}))
    st = L.groupby(["order", "stint_id", "compound"]).tyre_life.agg(["min", "max"]).reset_index().sort_values(
        ["order", "stint_id"])
    sets: list[list] = []
    for r in st.itertuples(index=False):
        open_set = next((x for x in sets if x[0] == r.compound and x[1] + 1 == int(r.min)), None)
        if open_set:
            open_set[1] = int(r.max)
        else:
            sets.append([r.compound, int(r.max)])
    return {c: min(a for k, a in sets if k == c) for c in {k for k, _ in sets}}


def _inventory(dw, race, driver):
    """The focal car's tyre sets at the decision; plus its least-worn weekend sets if it is in USED_SETS."""
    r = _focal_inventory(dw, race, driver)
    if (dw.ctx.year, dw.ctx.rnd, driver) not in USED_SETS:
        return r
    extra = weekend_used_sets(dw.ctx.year, dw.ctx.rnd, driver)
    cars = [c if c.driver_id != driver else dataclasses.replace(
        c, tyre_sets={k: v + (k in extra) for k, v in c.tyre_sets.items()},
        used_set_ages={**c.used_set_ages, **{k: (a,) for k, a in extra.items() if k in c.tyre_sets}}) for c in r.cars]
    return dataclasses.replace(r, cars=cars)


# ------------------------------------------------------------------ tyre limits
def race_tyre_limit(ctx) -> dict[str, int]:
    """Hindsight: the longest stint on each tyre in this race (D-63 support, real plans)."""
    from pace_f1.sim.inputs import tyre_support
    return tyre_support(ctx.race, ctx.real)


def season_tyre_limit(year: int, rnd: int, q: float = 0.95) -> dict[str, int]:
    """Live: the q-quantile of race stints on each tyre in this season's earlier dry races.

    Known before the race. Wet races are left out. The pooled pre-season limit is the floor.
    """
    from pace_f1.sim.inputs import UNOBSERVED_STINT_CAP

    S = pd.read_parquet(SILVER_DIR / "stints.parquet")
    L = pd.read_parquet(SILVER_DIR / "laps.parquet", columns=["year", "round", "session_id", "compound"])
    L = L[(L.year == year) & (L.session_id == "R") & (L["round"] < rnd)]
    wet = set(L[L.compound.isin(["INTERMEDIATE", "WET"])]["round"])
    S = S[(S.year == year) & (S.session_id == "R") & (S["round"] < rnd) & ~S["round"].isin(wet) & S.compound.isin(COMPS)]
    out = {c: int(UNOBSERVED_STINT_CAP[c]) for c in COMPS}
    for c, v in S.groupby("compound").n_laps.quantile(q).items():
        out[c] = max(out[c], int(np.floor(v)))
    return out


# ------------------------------------------------------------------ options
def _stints_ok(race, car, plan: Strategy, k: int, limit: dict[str, int]) -> bool:
    past = [s for s, _ in plan.stops if s < k]
    nxt = next((s for s, _ in plan.stops if s >= k), race.total_laps)
    cur = ([car.start_compound] + [c for s, c in plan.stops if s < k])[-1]
    if nxt - (past[-1] if past else 0) > limit.get(cur, race.total_laps):
        return False
    return not stint_support_gaps(race, plan, k, limit)


def options(dw, driver: str, laps: list[int], limit: dict[str, int],
            no_stop: bool = False) -> list[tuple[str, Strategy]]:
    """(label, plan) for a stop on each lap in `laps` onto each tyre, then one stop or two to the finish.

    `no_stop` adds running to the finish with no further stop, where the tyre limit allows it.
    """
    ctx, k = dw.ctx, dw.lap
    race = _inventory(dw, dw.models["snapshot"], driver)
    car = next(c for c in race.cars if c.driver_id == driver)
    T = race.total_laps
    past = [s for s in ctx.real[driver].stops if s[0] < k]
    comps = [c for c in COMPS if c in race.deg_mean]
    out, seen = [], set()
    if no_stop:
        plan = allocate_stop_ages(car, Strategy(stops=tuple(past)), k)
        if plan is not None and legal_strategy(race, car, plan) and _stints_ok(race, car, plan, k, limit):
            seen.add(plan.stops)
            out.append(("no further stop", plan))
    for L in laps:
        for c in comps:
            tries = [[(L, c)]] + [[(L, c), (L + round(f * (T - L)), c2)] for f in SPLITS for c2 in comps]
            for extra in tries:
                if any(b - a < MIN_STINT for (a, _), (b, _) in zip(extra, extra[1:])) or extra[-1][0] >= T - 1:
                    continue
                plan = allocate_stop_ages(car, Strategy(stops=tuple(past + extra)), k)
                if plan is None or plan.stops in seen or not legal_strategy(race, car, plan):
                    continue
                if not _stints_ok(race, car, plan, k, limit):
                    continue
                seen.add(plan.stops)
                out.append((", ".join(f"L{s} {cc.lower()}" for s, cc in extra), plan))
    return out


# ------------------------------------------------------------------ best with hindsight
def _run(dw, model: str, driver: str, plans: list[Strategy], n: int, key: str):
    """(V, n) points per plan on the same worlds, the race as it went, rivals on their real plans."""
    from pace_f1.sim.vector_engine import simulate_races

    race = _inventory(dw, dw.models[model], driver)
    ws = world_set(dw.models["snapshot"], n, key, None, dw.ctx.year)
    race, ws = as_it_went(race, ws, dw.ctx, dw.ctx.year, dw.ctx.rnd)
    big = _tile_ws(ws, len(plans))
    full = lambda p: Strategy(stops=tuple(p.stops), stop_ages=tuple(p.age_at_stop(j) for j in range(len(p.stops))))
    plan_sets = [{d: full(q) for d, q in {**dw.ctx.real, driver: plan}.items()} for plan in plans for _ in range(n)]
    flags = engine_flags(dw.ctx.year, dw.ctx.rnd)
    state = start_state(dw, big)
    T = race.total_laps
    if len(flags) > 1:
        state = _load_flag(state, flags)
        for b in flag_swap_laps(dw.ctx.year, dw.ctx.rnd):
            if dw.lap - 1 < b < T:
                state = _load_flag(simulate_races(race, plan_sets, big.scen, start_state=state, until_lap=b).end_state,
                                   flags)
    res = simulate_races(race, plan_sets, big.scen, start_state=state)
    idx = [dw.ctx.ids.index(driver)]
    fp = res.finish_position
    pts = np.array([values(fp[b * n:(b + 1) * n], idx)[0] for b in range(len(plans))])
    pos = np.array([fp[b * n:(b + 1) * n, idx[0]] for b in range(len(plans))])
    return pts, pos


def best_decision(ctx, driver: str, stop_lap: int | None, n: int = N_WORLDS, first_lap: int | None = None,
                  last_lap: int | None = None, fit: str = "race") -> dict:
    """Move the team's stop on `stop_lap` to every lap, and say which lap and tyre paid best.

    `stop_lap` None: the team made no further stop; every lap is tried for an extra one. Running to
    the finish with no further stop is always an option where the tyre limit allows it.
    """
    t0 = time.time()
    real = ctx.real[driver]
    T = ctx.race.total_laps
    before = [s for s, _ in real.stops if stop_lap is None or s < stop_lap]
    lo = max(2, (before[-1] + MIN_STINT) if before else 2) if first_lap is None else first_lap
    limit = race_tyre_limit(ctx)
    hi = last_lap or T - MIN_STINT
    key = f"{ctx.year}_{ctx.rnd}_{driver}_map"
    # an option leaves the real race at its stop lap, or at the real stop if it stops later
    if stop_lap is None:
        groups = {L: [L] for L in range(lo, hi + 1)}
    else:
        groups = {L: [L] for L in range(lo, stop_lap)}
        groups[stop_lap] = list(range(stop_lap, hi + 1))
    no_stop_at = lo if stop_lap is None else stop_lap
    rows, base_rows = [], []
    for k, laps in groups.items():
        dw = map_world(ctx, k, fit)
        team = allocate_stop_ages(next(c for c in _inventory(dw, dw.models["snapshot"], driver).cars
                                       if c.driver_id == driver), focal_real(ctx, driver, k), k) or real
        opts = [(lab, p) for lab, p in options(dw, driver, laps, limit, k == no_stop_at) if p.stops != team.stops]
        if not opts:
            continue
        pts, pos = _run(dw, "snapshot", driver, [team] + [p for _, p in opts], n, key)
        d = pts[1:] - pts[0]
        base_rows.append({"from_lap": k, "team_points": float(pts[0].mean()), "team_win": float((pos[0] == 1).mean())})
        for j, (lab, p) in enumerate(opts):
            first = next((s for s, _ in p.stops if s >= k), 0)          # 0: no further stop
            rows.append({"first_stop": int(first), "plan": lab, "stops": [list(s) for s in p.stops if s[0] >= k],
                         "from_lap": k, "gain": float(d[j].mean()), "se": float(d[j].std(ddof=1) / np.sqrt(n)),
                         "points": float(pts[j + 1].mean()), "win": float((pos[j + 1] == 1).mean())})
        print(f"  from L{k}: {len(opts)} options, best {max(d.mean(axis=1)):+.2f} pts", flush=True)
    if not rows:
        raise ValueError(f"{driver}: no option passes the tyre sets and limits (no set left?)")
    table = pd.DataFrame(rows).sort_values("gain", ascending=False)
    best = table.iloc[0].to_dict()
    by_lap = (table.sort_values("gain", ascending=False).groupby("first_stop").head(1)
              .sort_values("first_stop")[["first_stop", "plan", "gain", "se", "win"]].to_dict("records"))
    return {"driver": driver, "stop_lap": stop_lap, "limit": limit, "n_worlds": n, "fit": fit,
            "real_points": real_points(ctx.year, ctx.rnd, driver), "best": best,
            "team_baselines": base_rows, "best_by_stop_lap": by_lap,
            "top": table.head(8).to_dict("records"), "seconds": round(time.time() - t0, 1)}


def robustness(ctx, driver: str, best: dict, n: int = N_WORLDS, fit: str = "race") -> list[dict]:
    """The best option against the team's plan in every model version (wear, pit loss, passing, flag discount)."""
    k = int(best["from_lap"])
    dw = map_world(ctx, k, fit, versions=True)
    car = next(c for c in _inventory(dw, dw.models["snapshot"], driver).cars if c.driver_id == driver)
    team = allocate_stop_ages(car, focal_real(ctx, driver, k), k) or ctx.real[driver]
    past = [s for s in ctx.real[driver].stops if s[0] < k]
    alt = allocate_stop_ages(car, Strategy(stops=tuple(past + [tuple(s) for s in best["stops"]])), k)
    if alt is None:
        raise ValueError(f"best plan {best['plan']} cannot be rebuilt at L{k}")
    out = []
    for m in dw.models:
        pts, pos = _run(dw, m, driver, [team, alt], n, f"{ctx.year}_{ctx.rnd}_{driver}_map")
        d = pts[1] - pts[0]
        out.append({"model": m, "gain": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(n)),
                    "team_win": float((pos[0] == 1).mean()), "best_win": float((pos[1] == 1).mean())})
    return out


def real_gap_check(year: int, rnd: int, driver: str, rival: str, before_lap: int, after_lap: int) -> dict:
    """No simulator: the real gap to a rival who took the cheap stop, before the stops, after them, at the flag."""
    L = pd.read_parquet(SILVER_DIR / "laps.parquet", columns=["year", "round", "session_id", "driver_id",
                                                              "lap_number", "lap_end_session_s"])
    L = L[(L.year == year) & (L["round"] == rnd) & (L.session_id == "R")]
    t = L.pivot_table(index="lap_number", columns="driver_id", values="lap_end_session_s")
    last = int(min(t[driver].last_valid_index(), t[rival].last_valid_index()))
    g = lambda k: float(t.at[k, rival] - t.at[k, driver])       # > 0: the car is ahead of the rival
    return {"rival": rival, "gap_before_s": round(g(before_lap), 1), "gap_after_stops_s": round(g(after_lap), 1),
            "gap_at_finish_s": round(g(last), 1), "lost_in_the_stops_s": round(g(before_lap) - g(after_lap), 1),
            "gained_after_s": round(g(last) - g(after_lap), 1), "laps": [before_lap, after_lap, last]}


__all__ = ["best_decision", "robustness", "real_gap_check", "season_tyre_limit", "race_tyre_limit", "real_flags",
           "engine_flags", "flag_swap_laps", "real_retirements", "options"]
