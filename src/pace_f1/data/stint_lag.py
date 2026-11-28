"""Tyre changes that the timing feed records laps after the stop (D-116).

In some races the feed's tyre data stops updating for several laps, then
catches up. 2025 Miami is the case that matters: no tyre data on laps 1-23,
frozen data on laps 24-32, so every stop on laps 25-29 shows its tyre change on
lap 33, with the tyre age counting on as if the car had not stopped. The pit
flags (pit-in and pit-out laps) are right, and OpenF1 reads the same feed, so
the compound check (D-89) cannot see this. The author found it in the 2025
triage (Hamilton "pitted lap 28", the review had lap 32).

A race session counts as lagged when at least `MIN_DRIVERS` drivers have a stop
whose tyre change comes `MIN_LAG` or more laps after the out-lap. For each
driver of such a race whose stops and tyre changes pair up one to one, the
stints are re-cut at the out-laps (the lap after each pit-in): stint k gets the
compound the feed gave its k-th stint, and the tyre age counts from the start
of the new stint. The feed's own values are kept in `stint_id_feed`,
`tyre_life_feed` and `compound_feed`; `stint_realigned` marks the rows. Drivers whose stops and
changes do not pair up are left alone and reported.

Only seasons from `FIRST_YEAR` on are repaired: the reviewed seasons and the
season their priors come from. Older lagged races (2018 China, 2020 Austria)
are training data only and are listed as a limitation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FIRST_YEAR = 2023
MIN_LAG = 2
MIN_DRIVERS = 3
RACE_SESSIONS = ("R", "S")
KEY = ["year", "round", "session_id"]


def _stops_and_changes(g: pd.DataFrame) -> tuple[list[int], list[int]]:
    """Pit-in laps (not the last lap: a retirement) and laps where the feed's stint id changes."""
    g = g.sort_values("lap_number")
    last = int(g.lap_number.max())
    pins = [int(x) for x in g.lap_number[g.pit_in.fillna(False).astype(bool)] if int(x) < last]
    sid = g.stint_id.to_numpy()
    laps = g.lap_number.to_numpy()
    changes = [int(laps[i]) for i in range(1, len(g))
               if not np.isnan(sid[i]) and not np.isnan(sid[i - 1]) and sid[i] != sid[i - 1]]
    return pins, changes


def find_lagged(laps: pd.DataFrame, first_year: int = FIRST_YEAR) -> pd.DataFrame:
    """One row per stop whose tyre change comes MIN_LAG+ laps after its out-lap."""
    r = laps[(laps.year >= first_year) & laps.session_id.isin(RACE_SESSIONS)]
    rows = []
    for (y, rnd, s, d), g in r.groupby(KEY + ["driver_id"]):
        pins, changes = _stops_and_changes(g)
        for p in pins:
            later = [c for c in changes if c >= p + 1]
            if later and later[0] - (p + 1) >= MIN_LAG and (p + 1) not in changes:
                rows.append({"year": y, "round": rnd, "session_id": s, "driver_id": d,
                             "pit_in_lap": p, "feed_change_lap": later[0], "lag": later[0] - (p + 1)})
    return pd.DataFrame(rows, columns=KEY + ["driver_id", "pit_in_lap", "feed_change_lap", "lag"])


def lagged_sessions(laps: pd.DataFrame, first_year: int = FIRST_YEAR) -> list[tuple]:
    f = find_lagged(laps, first_year)
    n = f.groupby(KEY).driver_id.nunique()
    return [k for k, v in n.items() if v >= MIN_DRIVERS]


def _realign_driver(g: pd.DataFrame) -> pd.DataFrame | None:
    """Re-cut one driver's stints at the out-laps; None when stops and changes do not pair up."""
    g = g.sort_values("lap_number").copy()
    pins, changes = _stops_and_changes(g)
    if len(pins) != len(changes):
        return None
    sid = g.stint_id_feed.to_numpy()
    life = g.tyre_life_feed.to_numpy()
    lap = g.lap_number.to_numpy()
    # the feed's stints in order: compound and start age of each
    order = [s for s in pd.unique(sid[~np.isnan(sid)])]
    comp, start_age = [], []
    for k, s in enumerate(order):
        m = sid == s
        comp.append(pd.Series(g.compound_feed.to_numpy()[m]).mode().iat[0])
        first_life = life[m][0] if m.any() else np.nan
        # stint 1 whose feed data begins late restarts its age at 1 there: an artefact
        late_first = k == 0 and lap[m][0] > 1
        start_age.append(1.0 if (late_first or np.isnan(first_life)) else float(first_life))
    if len(order) != len(pins) + 1:
        return None
    starts = [1] + [p + 1 for p in pins]
    new_sid = np.searchsorted(np.array(starts), lap, side="right")          # 1-based stint number
    g["stint_id"] = new_sid.astype(float)
    g["compound"] = [comp[k - 1] for k in new_sid]
    g["tyre_life"] = [start_age[k - 1] + (l - starts[k - 1]) for k, l in zip(new_sid, lap)]
    g["stint_realigned"] = True
    return g


def realign(laps: pd.DataFrame, first_year: int = FIRST_YEAR, log=print) -> tuple[pd.DataFrame, list[tuple]]:
    """Return laps with lagged race sessions re-cut at the out-laps, and the sessions touched."""
    laps = laps.copy()
    if "stint_id_feed" not in laps:
        laps["stint_id_feed"] = laps["stint_id"]
        laps["tyre_life_feed"] = laps["tyre_life"]
        laps["compound_feed"] = laps["compound"]
    if "stint_realigned" not in laps:
        laps["stint_realigned"] = False
    # idempotent: work from the feed's values
    base = laps.assign(stint_id=laps.stint_id_feed, tyre_life=laps.tyre_life_feed, compound=laps.compound_feed)
    sessions = lagged_sessions(base, first_year)
    for y, rnd, s in sessions:
        m = (laps.year == y) & (laps["round"] == rnd) & (laps.session_id == s)
        lagged = set(find_lagged(base[m], first_year).driver_id)
        for d in sorted(lagged):
            dm = m & (laps.driver_id == d)
            fixed = _realign_driver(base[dm])
            if fixed is None:
                log(f"  {y} R{rnd} {s} {d}: stops and tyre changes do not pair up; left as recorded")
                continue
            laps.loc[fixed.index, ["stint_id", "compound", "tyre_life", "stint_realigned"]] = \
                fixed[["stint_id", "compound", "tyre_life", "stint_realigned"]]
        log(f"stint lag: {y} R{rnd} {s}: {len(lagged)} drivers re-cut at their out-laps")
    return laps, sessions


def repair_silver_laps(log=print) -> list[tuple]:
    """Re-cut lagged stints in silver laps.parquet (run after the compound check, before cleaning)."""
    from pace_f1.settings import SILVER_DIR

    path = SILVER_DIR / "laps.parquet"
    laps = pd.read_parquet(path)
    fixed, sessions = realign(laps, log=log)
    if len(fixed) != len(laps):
        raise RuntimeError("stint lag repair changed the lap count")
    fixed.to_parquet(path, index=False)
    return sessions
