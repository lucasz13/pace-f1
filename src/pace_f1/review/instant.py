"""The instant incident call: box or stay, seconds after a car slows or stops (D-119).

The lap-based modes decide at the end of a lap. An incident cannot wait for that, so this works in two parts.

1. **Before the incident (every lap, in the background).** For each car, simulate its options on this lap twice:
   if a SC/VSC comes after an incident around here, and if none comes. The two value tables are stored.
2. **When a car slows (milliseconds).** Telemetry shows a car far below its own normal speed at that place. The
   incident model gives P(SC/VSC within 180 s) from what is visible so far. For each car still short of its
   pit-commit point, value = p x (flag table) + (1 - p) x (no-flag table), and the best option is the call. No
   simulation and no language model run in this step. The call is updated on each new sample as p changes.

Only data up to the instant is used: a car's normal speed comes from its own earlier laps.
"""

from __future__ import annotations

import dataclasses
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pace_f1.analysis.incidents import BIN_M, MERGE_S, STOPPED_KMH, features_at
from pace_f1.data.geometry import XY_SCALE
from pace_f1.review.incident_points import REVIEW_DELAY_S, incident_p, incident_pool
from pace_f1.review.neutral import PRECURSOR_HORIZON_S, PrecursorSpec, _geometry
from pace_f1.review.oracle import decision_world, values, world_set
from pace_f1.review.realstate import race_start_s
from pace_f1.review.shortlist import _label, _pool, further_stops, kind_of
from pace_f1.review.window import _rollout

CRAWL_KMH = 40.0            # no racing corner is this slow for long: the car has stopped or nearly
ALERT_AFTER_S = 1.5         # seconds at a crawl before an alert
SLOW_RATIO = 0.5            # or a limping car: below half of its own normal speed at this place ...
LIMP_S = 8.0                # ... for this long (a short dip is a place-matching error, as at Hungary 2026)
PIT_GUARD_S = 45.0          # a car this close to its own pit-in or pit-out is at a pit stop
AFTER_RED_S = 240.0         # the restart after a red flag is not an incident
FEED_CHECK_S = 6.0          # seconds before the slowdown in which the position feed must look healthy
MAX_FROZEN = 0.34           # share of those samples allowed to repeat the same position
MAX_KMH = 420.0             # a faster implied speed is a jump in the feed
FIELD_CARS = 5              # this many cars alerting together ...
FIELD_WINDOW_S = 30.0       # ... within this many seconds is the whole field slowing
BASE_LAPS = 5               # earlier laps that set a car's own normal speed
MIN_BASE_LAPS = 2
ONSET_FRACS = (0.25, 0.5, 0.75)   # where on the lap the stored tables assume the incident happens
FIRM_SE = 2.0               # a call is firm when its gain is at least this many standard errors


def own_baseline(S: pd.DataFrame) -> pd.Series:
    """Each sample's normal speed: the median of the same car at the same place on its earlier green laps."""
    g = S[S.eligible].groupby(["driver_id", "lap", "bin"]).speed.median().rename("v").reset_index()
    out = []
    for d, x in g.groupby("driver_id"):
        wide = x.pivot(index="lap", columns="bin", values="v").sort_index()
        base = wide.rolling(BASE_LAPS, min_periods=MIN_BASE_LAPS).median().shift(1)
        out.append(base.stack().rename("own_normal").reset_index().assign(driver_id=d))
    if not out:
        return pd.Series(np.nan, index=S.index)
    b = pd.concat(out, ignore_index=True)
    return S[["driver_id", "lap", "bin"]].merge(b, how="left", on=["driver_id", "lap", "bin"]).own_normal.set_axis(S.index)


def _quiet(S: pd.DataFrame, year: int, rnd: int) -> pd.Series:
    """Samples that cannot be an incident: a car at a pit stop, or the field under or just after a red flag."""
    from pace_f1.analysis.incidents import _laps

    L = _laps(year)
    L = L[L["round"] == rnd]
    out = pd.Series(False, index=S.index)
    for d, x in L.groupby("driver_id"):
        at = np.concatenate([x.pit_in_session_s.dropna().to_numpy(), x.pit_out_session_s.dropna().to_numpy()])
        if len(at):
            m = S.driver_id == d
            t = S.loc[m, "t_s"].to_numpy()
            near = np.abs(t[:, None] - at[None, :]).min(axis=1) <= PIT_GUARD_S
            out.loc[m] = near
    red = np.sort(S.loc[S.status == "5", "t_s"].unique())
    if len(red):
        for block in np.split(red, np.flatnonzero(np.diff(red) > 60) + 1):
            out |= S.t_s.between(block[0], block[-1] + AFTER_RED_S)
    return out


def alerts(S: pd.DataFrame, year: int, rnd: int) -> pd.DataFrame:
    """Incidents as a live feed would see them: onset, the instant of the alert, the instant the car is stopped."""
    S = S.assign(own_normal=own_baseline(S))
    S["eligible"] = S.eligible & ~_quiet(S, year, rnd)
    # early in the race a car has no laps of its own yet: fall back on the field's speed at this place
    S["own_ratio"] = S.speed / S.own_normal.fillna(S.normal).clip(lower=30.0)
    rows = []
    for d, g in S.groupby("driver_id"):
        g = g.sort_values("t_s")
        t, v = g.t_s.to_numpy(), g.speed.to_numpy()
        # the speed channel can freeze or drop out while the car laps normally (Hungary 2026):
        # the car's position must show the same slowdown
        step = np.hypot(np.diff(g.x.to_numpy(float), prepend=g.x.iat[0]), np.diff(g.y.to_numpy(float), prepend=g.y.iat[0]))
        dt = np.maximum(np.diff(t, prepend=t[0] - 0.5), 0.1)
        moved = pd.Series(step * XY_SCALE / dt * 3.6, index=g.index).rolling(5, center=True, min_periods=1).median()
        crawl = ((g.speed < CRAWL_KMH) & (moved < CRAWL_KMH * 1.5) & g.eligible).to_numpy()
        limp = ((g.own_ratio < SLOW_RATIO) & (g.ratio < SLOW_RATIO) & (moved < SLOW_RATIO * 1.2 * g.normal)
                & g.eligible).to_numpy()
        found = sorted(_spells(t, crawl, ALERT_AFTER_S) + _spells(t, limp, LIMP_S))
        last_end = -np.inf
        for a, b, alert in found:
            if a - last_end >= MERGE_S and _feed_ok(t, step, dt, a):
                i, j = np.searchsorted(t, a), np.searchsorted(t, b)
                stop = np.flatnonzero(v[i:j + 1] < STOPPED_KMH)
                rows.append({"driver_id": d, "onset_s": float(a), "alert_s": float(alert),
                             "stopped_s": float(t[i + stop[0]]) if len(stop) else np.nan, "slow_end_s": float(b),
                             "lap": int(g.lap.iloc[i]), "s_m": float(g.s_m.iloc[i])})
            last_end = max(last_end, b)
    out = pd.DataFrame(rows, columns=["driver_id", "onset_s", "alert_s", "stopped_s", "slow_end_s", "lap", "s_m"])
    if out.empty:
        return out
    # many cars slow together is a formation or a restart, not one car in trouble
    near = [out[(out.alert_s - x).abs() <= FIELD_WINDOW_S].driver_id.nunique() for x in out.alert_s]
    return out[np.array(near) < FIELD_CARS].reset_index(drop=True)


def _feed_ok(t: np.ndarray, step: np.ndarray, dt: np.ndarray, onset: float) -> bool:
    """The position feed was healthy just before the slowdown: the car moved on each sample, with no jumps.

    At Hungary 2026 the feed repeats a position for seconds and then jumps hundreds of metres, while the
    timing shows the car lapping normally.
    """
    m = (t >= onset - FEED_CHECK_S) & (t < onset)
    if m.sum() < 4:
        return False
    return float((step[m] == 0).mean()) <= MAX_FROZEN and float((step[m] * XY_SCALE / dt[m] * 3.6).max()) <= MAX_KMH


def _spells(t: np.ndarray, on: np.ndarray, min_s: float) -> list[tuple[float, float, float]]:
    """(start, end, start + min_s) of each run of `on` lasting at least min_s."""
    out, i = [], 0
    while i < len(t):
        if not on[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(t) and on[j + 1] and t[j + 1] - t[j] < 2.0:
            j += 1
        if t[j] - t[i] >= min_s:
            out.append((float(t[i]), float(t[j]), float(t[i] + min_s)))
        i = j + 1
    return out


@dataclass
class CarTable:
    """One car's stored values for one lap, per simulated race."""

    driver: str
    lap: int
    labels: list[str]
    kinds: list[str]
    thin: list[bool]
    flag: np.ndarray            # (onsets, options, worlds): points if a flag comes
    none: np.ndarray            # (options, worlds): points if none comes
    seconds: float

    def call(self, p: float, lap_frac: float) -> dict:
        """BOX or STAY only when the gain clears twice its noise; otherwise WAIT for more evidence."""
        j = int(np.argmin([abs(lap_frac - f) for f in ONSET_FRACS]))
        F, Z = self.flag[j], self.none
        ev = p * F.mean(axis=1) + (1 - p) * Z.mean(axis=1)
        box = [i for i, k in enumerate(self.kinds) if k == "stop_now"]
        stay = [i for i, k in enumerate(self.kinds) if k != "stop_now"]
        if not box or not stay:
            only = box or stay
            b = max(only, key=lambda i: ev[i])
            return {"call": "NO CHOICE", "option": self.labels[b], "gain": None, "se": None, "thin": self.thin[b]}
        b, s = max(box, key=lambda i: ev[i]), max(stay, key=lambda i: ev[i])
        gain = float(ev[b] - ev[s])
        se = float(np.sqrt((p ** 2 * (F[b] - F[s]).var(ddof=1) + (1 - p) ** 2 * (Z[b] - Z[s]).var(ddof=1)) / F.shape[1]))
        call = "BOX" if gain >= FIRM_SE * se else "STAY" if gain <= -FIRM_SE * se else "WAIT"
        best = b if gain >= 0 else s
        return {"call": call, "option": self.labels[best], "box_option": self.labels[b], "stay_option": self.labels[s],
                "gain": round(gain, 2), "se": round(se, 2), "thin": self.thin[best]}


def precompute(ctx, driver: str, lap: int, n: int = 128, n_final: int = 512,
               tyre_limit: dict[str, int] | None = None) -> CarTable | None:
    """The background step for one car on one lap, from what is known at the end of lap-1.

    A quick pass keeps the best stop-now option and the best stay-out option; those two get more races.
    """
    from pace_f1.review.realstate import _race_laps

    t0 = time.time()
    L = _race_laps(ctx.year, ctx.rnd)
    prev = L[(L.driver_id == driver) & (L.lap_number == lap - 1)]
    if prev.empty or not np.isfinite(prev.lap_end_session_s.iat[0]):
        return None
    start, pace = float(prev.lap_end_session_s.iat[0]), float(prev.lap_time_s.iat[0])
    if not np.isfinite(pace):
        pace = float(L[L.driver_id == driver].lap_time_s.median())
    clock = race_start_s(ctx.year, ctx.rnd)
    lags, kinds = incident_pool(ctx.year)
    base = decision_world(ctx, lap, None)
    tl = None
    if tyre_limit:                       # D-120: a decision-time limit from earlier races, never below the race so far
        from pace_f1.review.branches import exante_support
        from pace_f1.review.oracle import _focal_inventory
        ex = exante_support(_focal_inventory(base, base.models["snapshot"], driver), ctx.real, lap)
        tl = {c: max(v, ex.get(c, 0)) for c, v in tyre_limit.items()}
    pool, past, _ = _pool(base, driver, False, tl)
    if not pool:
        return None
    idx = [ctx.ids.index(driver)]
    specs = [PrecursorSpec(onset_s=start - clock + f * pace, p_flag=1.0, lags=lags, kinds=kinds, kind="INCIDENT")
             for f in ONSET_FRACS]
    clear = dataclasses.replace(specs[1], p_flag=0.0)

    def run(spec, options, worlds) -> np.ndarray:
        dw = dataclasses.replace(base, flag=spec)
        ws = world_set(dw.models["snapshot"], worlds, f"{ctx.year}_{ctx.rnd}_{driver}_{lap}_instant", spec, ctx.year)
        res, _ = _rollout(dw, "snapshot", driver, options, ws, live=True)
        return np.array([values(fp, idx)[0] for fp in res])

    quick = 0.5 * run(specs[1], pool, n).mean(axis=1) + 0.5 * run(clear, pool, n).mean(axis=1)
    box = [i for i, v in enumerate(pool) if kind_of(v.plan, lap) == "stop_now"]
    stay = [i for i, v in enumerate(pool) if kind_of(v.plan, lap) != "stop_now"]
    keep = [max(g, key=lambda i: quick[i]) for g in (box, stay) if g]
    chosen = [pool[i] for i in keep]
    flag = np.array([run(sp, chosen, n_final) for sp in specs])
    none = run(clear, chosen, n_final)
    return CarTable(driver, lap, [_label(v.plan, lap) for v in chosen], [kind_of(v.plan, lap) for v in chosen],
                    [bool(past[v.plan.stops]) for v in chosen], flag, none, round(time.time() - t0, 1))


def commit_point(year: int, rnd: int, length: float) -> float:
    """Metres round the lap of the last point where a car can still be called in."""
    return float(_geometry(year, rnd)) * length


def replay(S: pd.DataFrame, cl, alert: pd.Series, tables: dict[str, CarTable], year: int, rnd: int,
           total_laps: int, entry_s_m: float, step_s: float = 0.5, until_s: float | None = None) -> pd.DataFrame:
    """Second by second from the alert: P(flag) and each car's call, until it passes its commit point."""
    commit = commit_point(year, rnd, cl.length)
    inc = pd.Series({"driver_id": alert.driver_id, "onset_s": alert.onset_s})
    end = until_s if until_s is not None else alert.alert_s + 60.0
    rows = []
    for t in np.arange(alert.alert_s, end + 1e-6, step_s):
        now = S[(S.t_s <= t) & (S.t_s > t - 1.0)].sort_values("t_s").groupby("driver_id").tail(1).set_index("driver_id")
        t1 = time.perf_counter()
        f = pd.DataFrame([features_at(S, inc, float(t), cl, entry_s_m, total_laps)])
        p = float(incident_p(f, horizon=int(PRECURSOR_HORIZON_S))[0])
        for d, tb in tables.items():
            if d not in now.index or bool(now.at[d, "in_pit"]) or int(now.at[d, "lap"]) != tb.lap:
                continue
            s = float(now.at[d, "s_m"])
            if s >= commit:
                continue
            c = tb.call(p, s / cl.length)
            rows.append({"t_s": float(t), "since_onset_s": float(t - alert.onset_s), "driver": d, "p_flag": round(p, 3),
                         "m_to_commit": round(commit - s, 0), **c, "decide_ms": round((time.perf_counter() - t1) * 1000, 2)})
    return pd.DataFrame(rows)


__all__ = ["alerts", "precompute", "replay", "own_baseline", "CarTable", "REVIEW_DELAY_S", "BIN_M", "further_stops"]
