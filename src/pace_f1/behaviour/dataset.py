"""Real decision points for the descriptive (predict-the-team) mode.

One row per (race, car, lap k): the team's decision whether to pit at the end
of lap k, with features knowable while lap k is being run. Everything comes
from the real lap table, never from a simulated trajectory: the A2 leverage
tables replay the focal car's plan among *sampled* rivals (D-52), so their
positions and gaps are not the state the pit wall saw.

Timing convention. State is read at the end of lap k-1 (position, gaps, tyre
age, stops so far, rivals' pit calls on lap k-1). Track status is read for lap
k itself, because a safety car deployed during the lap is on the pit wall's
screen when the call is made. This admits a small leak when a flag falls after
the car has passed pit entry; `strict=True` drops the lap-k status columns for
a leak-free variant.

Rows removed, each for a stated reason:
* wet laps (intermediate/wet on lap k or k+1) — the dry pool only (D-01);
* laps under a red flag — tyre changes are free and not a strategic call;
* the car's last lap when it did not finish — a pit there is a retirement;
* stops longer than DAMAGE_S in the pit lane — damage, not strategy (D-55);
* penalty passes (pit-in without a tyre change) — not a strategy call.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pace_f1.settings import SILVER_DIR

DAMAGE_S = 120.0
DRY = ("SOFT", "MEDIUM", "HARD")
COMPOUND_IDX = {c: i for i, c in enumerate(DRY)}

FEATURES = [
    "lap_frac", "laps_remaining", "total_laps", "position", "gap_ahead_s",
    "gap_behind_s", "tyre_age", "compound_idx", "fresh_tyre", "stops_taken",
    "need_compound", "sc_now", "vsc_now", "sc_prev", "ahead_pitted_prev",
    "behind_pitted_prev", "teammate_pitted_prev", "near_pitted_prev",
    "field_pit_share_prev", "field_pit_share_prev2", "cars_running",
    "circuit_prior",
]
STRICT_DROP = ["sc_now", "vsc_now"]


def _status_has(s: pd.Series, code: str) -> pd.Series:
    return s.fillna("").astype(str).str.contains(code, regex=False)


def build_decisions(years: list[int], event_ids: set[str] | None = None,
                    strict: bool = False) -> pd.DataFrame:
    """Decision table for `years`; `event_ids` ("YYYY_R") restricts the races."""
    L = pd.read_parquet(SILVER_DIR / "laps_clean.parquet")
    L = L[(L.session_id == "R") & L.year.isin(years)].copy()
    L["event_id"] = L.year.astype(str) + "_" + L["round"].astype(str)
    if event_ids is not None:
        L = L[L.event_id.isin(event_ids)]
    L = L.sort_values(["event_id", "driver_id", "lap_number"]).reset_index(drop=True)

    res = pd.read_parquet(SILVER_DIR / "results.parquet")
    res = res[(res.session_id == "R") & res.year.isin(years)].copy()
    res["event_id"] = res.year.astype(str) + "_" + res["round"].astype(str)
    dnf = res.classified_position.astype(str).str.upper().isin(
        {"R", "D", "E", "W", "F", "N", "NAN", "NONE", ""})
    finished = set(zip(res.event_id[~dnf], res.driver_id[~dnf]))
    grid = res.set_index(["event_id", "driver_id"]).grid_position

    g = L.groupby(["event_id", "driver_id"], sort=False)
    L["next_compound"] = g.compound.shift(-1)
    L["next_stint"] = g.stint_id.shift(-1)
    L["pit_dur"] = g.pit_out_session_s.shift(-1) - L.pit_in_session_s
    L["last_lap"] = g.lap_number.transform("max") == L.lap_number
    L["pitted"] = L.pit_in.fillna(False).astype(bool)
    L["stops_taken"] = g.pitted.cumsum() - L.pitted           # before lap k's call

    # compounds used before lap k (for the two-compound rule)
    def need(sub):
        seen, out = set(), []
        for c in sub:
            out.append(int(len(seen | {c}) < 2 and c in DRY))
            seen.add(c)
        return pd.Series(out, index=sub.index)
    L["need_compound"] = g.compound.transform(need)

    total = L.groupby("event_id").lap_number.max().rename("total_laps")
    L = L.join(total, on="event_id")

    # field context per (event, lap): who pitted, order at the end of the lap
    L["end_rank"] = L.groupby(["event_id", "lap_number"]).lap_end_session_s.rank(method="first")
    pit_share = L.groupby(["event_id", "lap_number"]).pitted.mean()
    running = L.groupby(["event_id", "lap_number"]).size()

    out = []
    for ev, R in L.groupby("event_id", sort=False):
        by_lap = {k: v.set_index("driver_id") for k, v in R.groupby("lap_number")}
        team = R.drop_duplicates("driver_id").set_index("driver_id").team_id
        for k, cur in by_lap.items():
            if k >= R.total_laps.iat[0]:
                continue                      # no call on the final lap
            prev = by_lap.get(k - 1)
            prev2 = by_lap.get(k - 2)
            if prev is not None:
                order = prev.sort_values("lap_end_session_s")
                ids = order.index.tolist()
                t_end = order.lap_end_session_s.to_numpy(float)
            for d, r in cur.iterrows():
                if prev is not None and d in prev.index:
                    p = prev.loc[d]
                    i = ids.index(d)
                    pos = i + 1
                    gap_a = float(t_end[i] - t_end[i - 1]) if i > 0 else 30.0
                    gap_b = float(t_end[i + 1] - t_end[i]) if i + 1 < len(ids) else 30.0
                    a_id = ids[i - 1] if i > 0 else None
                    b_id = ids[i + 1] if i + 1 < len(ids) else None
                    age = float(p.tyre_life) if pd.notna(p.tyre_life) else np.nan
                    stops = int(r.stops_taken)
                    near = ids[max(0, i - 3): i] + ids[i + 1: i + 4]
                    ahead_p = bool(prev.loc[a_id].pitted) if a_id else False
                    behind_p = bool(prev.loc[b_id].pitted) if b_id else False
                    near_p = int(prev.loc[near].pitted.sum()) if near else 0
                    mate = [m for m in team.index[team == team.get(d)] if m != d]
                    mate_p = bool(any(m in prev.index and prev.loc[m].pitted for m in mate))
                    sc_prev = bool(_status_has(pd.Series([p.track_status]), "4").iat[0])
                    share2 = float(pit_share.get((ev, k - 2), 0.0)) if prev2 is not None else 0.0
                elif k == 1:
                    pos = int(grid.get((ev, d), 20) or 20)
                    gap_a = gap_b = 0.5
                    age, stops = float(r.tyre_life) - 1 if pd.notna(r.tyre_life) else np.nan, 0
                    ahead_p = behind_p = mate_p = sc_prev = False
                    near_p, share2 = 0, 0.0
                else:
                    continue
                ts = str(r.track_status) if pd.notna(r.track_status) else ""
                out.append({
                    "event_id": ev, "year": int(r.year), "round": int(r["round"]),
                    "event_name": r.event_name, "driver_id": d, "team_id": r.team_id,
                    "lap": int(k), "total_laps": int(r.total_laps),
                    "lap_frac": k / r.total_laps, "laps_remaining": int(r.total_laps - k),
                    "position": pos, "gap_ahead_s": min(gap_a, 30.0), "gap_behind_s": min(gap_b, 30.0),
                    "tyre_age": age + 1 if pd.notna(age) else np.nan,
                    "compound": r.compound, "compound_idx": COMPOUND_IDX.get(r.compound, -1),
                    "fresh_tyre": float(bool(r.fresh_tyre)), "stops_taken": stops,
                    "need_compound": int(r.need_compound),
                    "sc_now": int("4" in ts), "vsc_now": int("6" in ts or "7" in ts),
                    "red_now": int("5" in ts), "sc_prev": int(sc_prev),
                    "ahead_pitted_prev": int(ahead_p), "behind_pitted_prev": int(behind_p),
                    "teammate_pitted_prev": int(mate_p), "near_pitted_prev": near_p,
                    "field_pit_share_prev": float(pit_share.get((ev, k - 1), 0.0)),
                    "field_pit_share_prev2": share2,
                    "cars_running": int(running.get((ev, k), len(cur))),
                    "pit": int(r.pitted), "next_compound": r.next_compound,
                    "pit_dur": r.pit_dur, "changed_tyres": bool(pd.notna(r.next_stint) and pd.notna(r.stint_id) and r.next_stint != r.stint_id),
                    "last_lap": bool(r.last_lap),
                    "finished": (ev, d) in finished,
                })
    D = pd.DataFrame(out)

    wet = ~D.compound.isin(DRY) | (D.pit.astype(bool) & ~D.next_compound.isin(DRY))
    keep = ~wet & (D.red_now == 0)
    keep &= ~(D.last_lap & ~D.finished & D.pit.astype(bool))
    keep &= ~(D.pit.astype(bool) & (D.pit_dur > DAMAGE_S))
    keep &= ~(D.pit.astype(bool) & ~D.changed_tyres)
    D = D[keep].reset_index(drop=True)
    if strict:
        D = D.drop(columns=STRICT_DROP)
    return D


def add_circuit_prior(D: pd.DataFrame, history: pd.DataFrame, bins: int = 20,
                      alpha: float = 20.0) -> pd.Series:
    """P(pit | circuit, stops_taken, lap-fraction bin) from *earlier* seasons.

    Shrunk toward the pooled rate for that (stops, bin) with `alpha` pseudo-
    counts, so a circuit seen once contributes little. `history` must contain
    only seasons strictly before every row of `D`; the caller enforces that.
    """
    def key(x):
        return (x.lap_frac * bins).clip(upper=bins - 1).astype(int), x.stops_taken.clip(upper=3)
    hb, hs = key(history)
    H = history.assign(b=hb, s=hs)
    pooled = H.groupby(["s", "b"]).pit.mean()
    circ = H.groupby(["event_name", "s", "b"]).pit.agg(["sum", "count"])
    db, ds = key(D)
    base = pd.Series([pooled.get((s, b), H.pit.mean()) for s, b in zip(ds, db)], index=D.index)
    idx = list(zip(D.event_name, ds, db))
    ssum = pd.Series([circ["sum"].get(i, 0.0) for i in idx], index=D.index)
    cnt = pd.Series([circ["count"].get(i, 0.0) for i in idx], index=D.index)
    return (ssum + alpha * base) / (cnt + alpha)
