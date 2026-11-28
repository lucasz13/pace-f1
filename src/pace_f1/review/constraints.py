"""Calls that are not strategy: forced stops and screened points (D-82).

From the author's blind review of 2024 (batch 1):

* **Penalty stops.** A stop that serves a stop-go or drive-through is ordered by
  the stewards; the team cannot choose it. The serving stop, and the laps
  between the announcement and it, are not decision points.
* **Screens** (plan §2.6.5, card v2). A flag is withheld when race control names
  the car in a collision, contact, spin or black-and-orange flag between the
  start of lap k-2 and the end of lap k (damage, repair, a penalty to come), or
  the car later retired. The card always showed these; the season summary now
  applies them before reporting a flag.

Race-control messages carry the *leader's* lap, which can be several laps from a
lapped or delayed car's own lap (2024 China: Stroll hit Ricciardo at the
leader's lap 28, Ricciardo's lap 23), so they are matched by session time, with
the race's race-control clock offset (`analysis.precursor.rc_clock_offsets`).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from pace_f1.settings import SILVER_DIR

SCREEN_PATTERNS = {"collision or contact": r"COLLISION|CONTACT|CAUSING",
                   "spin": r"SPUN", "damage flag": r"BLACK AND ORANGE"}
PENALTY_STOP = r"STOP/GO|STOP AND GO|DRIVE THROUGH|DRIVE-THROUGH"


@lru_cache(maxsize=8)
def race_control(year: int, rnd: int) -> pd.DataFrame:
    """The race's race-control messages with a session-clock time `t_s`."""
    from pace_f1.analysis.precursor import rc_clock_offsets
    rc = pd.read_parquet(SILVER_DIR / "race_control.parquet",
                         filters=[("year", "==", year), ("round", "==", rnd)])
    rc = rc[rc.session_id == "R"].copy()
    st = pd.read_parquet(SILVER_DIR / "track_status_stream.parquet",
                         filters=[("year", "==", year), ("round", "==", rnd)])
    laps = pd.read_parquet(SILVER_DIR / "laps.parquet", columns=[
        "year", "round", "session_id", "lap_number", "lap_start_session_s", "lap_end_session_s"],
        filters=[("year", "==", year), ("round", "==", rnd)])
    off = rc_clock_offsets(rc, st, laps)
    o = float(off.offset_s.iat[0]) if len(off) else np.nan
    rc["t_s"] = (rc.time_utc - pd.Timestamp("1970-01-01")).dt.total_seconds() + o
    return rc.sort_values("time_utc").reset_index(drop=True)


def _naming(rc: pd.DataFrame, driver: str) -> pd.DataFrame:
    return rc[rc.message.str.contains(rf"\({driver}\)", regex=True, na=False)]


@lru_cache(maxsize=8)
def penalty_laps(year: int, rnd: int) -> dict[str, set[int]]:
    """Per driver, the laps from a stop-go/drive-through announcement to the stop serving it."""
    from pace_f1.analysis.incidents import _laps
    rc = race_control(year, rnd)
    L = _laps(year)
    L = L[L["round"] == rnd]
    pen = rc[rc.message.str.contains(PENALTY_STOP, regex=True, na=False)
             & rc.message.str.contains("PENALTY FOR", na=False)
             & ~rc.message.str.contains("SERVED|NO FURTHER|AFTER THE RACE", na=False)]
    out: dict[str, set[int]] = {}
    for r in pen.itertuples(index=False):
        for d in set(pd.Series(r.message).str.findall(r"\((\w{3})\)").iat[0]):
            me = L[L.driver_id == d].sort_values("lap_number")
            if me.empty or not np.isfinite(r.t_s):
                continue
            at = me[me.lap_end_session_s >= r.t_s]
            if at.empty:
                continue
            k0 = int(at.lap_number.iat[0])
            pit = me[(me.lap_number >= k0) & me.pit_in_session_s.notna()]
            k1 = int(pit.lap_number.iat[0]) if len(pit) else k0 + 3
            out.setdefault(d, set()).update(range(k0, k1 + 1))
    return out


def screens(year: int, rnd: int, driver: str, lap: int) -> dict[str, dict]:
    """Screens that withhold a flag at (driver, lap), with what fired."""
    from pace_f1.review.realstate import _race_laps
    L = _race_laps(year, rnd)
    me = L[L.driver_id == driver].set_index("lap_number")
    lo = me.lap_start_session_s.get(lap - 2, me.lap_start_session_s.get(lap - 1, np.nan))
    hi = me.lap_end_session_s.get(lap, np.nan)
    x = _naming(race_control(year, rnd), driver)
    x = x[(x.t_s >= lo) & (x.t_s <= hi)] if np.isfinite(lo) and np.isfinite(hi) else x.iloc[:0]
    out = {}
    for k, pat in SCREEN_PATTERNS.items():
        h = x[x.message.str.contains(pat, regex=True, na=False)]
        out[k] = {"fires": bool(len(h)), "detail": h.message.tolist()[:3]}
    out["penalty stop"] = {"fires": lap in penalty_laps(year, rnd).get(driver, set()),
                           "detail": "serving a stop-go or drive-through"}
    res = pd.read_parquet(SILVER_DIR / "results.parquet",
                          filters=[("year", "==", year), ("round", "==", rnd)])
    res = res[res.session_id == "R"].set_index("driver_id")
    status = str(res.status.get(driver, "")) if driver in res.index else ""
    out["car later retired"] = {"fires": bool(status) and not any(s in status for s in ("Finished", "Lap")),
                                "detail": status or "unknown"}
    return out


def withheld(year: int, rnd: int, driver: str, lap: int) -> list[str]:
    """Names of the screens that fire (empty: the flag stands)."""
    return [k for k, v in screens(year, rnd, driver, lap).items() if v["fires"]]
