"""Neutralisation hazard conditioned on an observed precursor (v5 plan §2.1b, D-71).

The reviewer may not *predict* a safety car (D-70 item 2). It may ask how often
a neutralisation followed a precursor the pit wall could see: a yellow on the
track-status feed, a race-control "double yellow", or a "car stopped" message.
That is an empirical frequency over past races, computed here and nowhere else.
No agent produces it.

Why calibration, not discrimination. D-39 found that telling *which* yellows
escalate is weak (AUC 0.62-0.67). The review needs something easier: a calibrated
P(declared within t | precursor kind) for the decision instant. Kind-stratified
rates replace the pooled rate only if they lower the dev-season Brier score
(`choose_model`, a rule fixed before the dev season is scored).

Clocks. Track status and laps are on the session clock; race-control messages
are wall-clock. Each race gets its own offset from anchors present in both
streams: the chequered flag (always), plus each SC, VSC and red-flag
deployment. The spread of the anchors is reported, so a bad alignment shows.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

HORIZONS_S = (15, 30, 45, 60, 90, 120)
NEUTRALISING = {"4": "SC", "5": "RED", "6": "VSC"}
# race-control message -> track-status code it announces
RC_ANCHORS = {"SAFETY CAR DEPLOYED": "4", "VSC DEPLOYED": "6",
              "VIRTUAL SAFETY CAR DEPLOYED": "6", "RED FLAG": "5"}


# --------------------------------------------------------------------------- clocks
def rc_clock_offsets(rc: pd.DataFrame, status: pd.DataFrame, laps: pd.DataFrame,
                     session_id: str = "R") -> pd.DataFrame:
    """Per race: session_s = utc_s + offset_s, from anchors in both clocks."""
    rc = rc[rc.session_id == session_id]
    status = status[status.session_id == session_id]
    laps = laps[laps.session_id == session_id]
    rows = []
    for (y, r), g in rc.groupby(["year", "round"]):
        utc = (g["time_utc"] - pd.Timestamp("1970-01-01")).dt.total_seconds()
        st = status[(status.year == y) & (status["round"] == r)].sort_values("t_s")
        offs = []
        fin = g["message"].str.contains("CHEQUERED", na=False)
        L = laps[(laps.year == y) & (laps["round"] == r)]
        if fin.any() and len(L):
            last = L[L.lap_number == L.lap_number.max()]["lap_end_session_s"].min()
            if np.isfinite(last):
                offs.append(("chequered", last - utc[fin].min()))
        for msg, code in RC_ANCHORS.items():
            m = g["message"].str.upper().str.startswith(msg, na=False)
            ts = st.loc[st.status == code, "t_s"].to_numpy()
            for u in utc[m]:
                # the transition nearest to the message, if the first guess is sane
                if len(ts) and len(offs):
                    guess = u + offs[0][1]
                    j = int(np.argmin(np.abs(ts - guess)))
                    if abs(ts[j] - guess) < 30:
                        offs.append((msg, ts[j] - u))
        if offs:
            v = np.array([o for _, o in offs])
            rows.append({"year": y, "round": r, "offset_s": float(np.median(v)),
                         "n_anchors": len(v), "spread_s": float(v.max() - v.min())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- precursors
@dataclass(frozen=True)
class PrecursorConfig:
    cluster_s: float = 60.0      # a yellow within this of the last one is the same incident
    rc_before_s: float = 30.0    # race-control tags count from this long before the onset
    rc_after_s: float = 20.0     # ... to this long after (messages lag the feed)


def precursor_events(status: pd.DataFrame, rc: pd.DataFrame, offsets: pd.DataFrame,
                     laps: pd.DataFrame, cfg: PrecursorConfig = PrecursorConfig(),
                     session_id: str = "R") -> pd.DataFrame:
    """One row per yellow onset under green, tagged and with its outcome.

    Outcome columns: `secs_to_neutral` (to the next SC/VSC/red start, NaN if none
    before the race ends) and `censor_s` (seconds of race left after the onset).
    """
    status = status[status.session_id == session_id]
    rc = rc[rc.session_id == session_id]
    laps = laps[laps.session_id == session_id]
    off = {(int(a), int(b)): o for a, b, o in offsets[["year", "round", "offset_s"]].itertuples(index=False)}
    out = []
    for (y, r), st in status.groupby(["year", "round"]):
        st = st.sort_values("t_s").reset_index(drop=True)
        L = laps[(laps.year == y) & (laps["round"] == r)]
        if L.empty:
            continue
        race_end = float(L["lap_end_session_s"].max())
        race_start = float(L["lap_start_session_s"].min())
        neutral_starts = st.loc[st.status.isin(NEUTRALISING), "t_s"].to_numpy()
        g = rc[(rc.year == y) & (rc["round"] == r)]
        o = off.get((int(y), int(r)))
        rc_t = None
        if o is not None:
            rc_t = ((pd.to_datetime(g["time_utc"]) - pd.Timestamp("1970-01-01")).dt.total_seconds() + o).to_numpy()
        msg = g["message"].fillna("").str.upper().to_numpy()
        flag = g["flag"].fillna("").to_numpy()

        prev_code, last_onset = "1", -np.inf
        for t, code in zip(st["t_s"], st["status"]):
            # only from green: a yellow inside a neutralisation is not a precursor
            onset, prev_code = code == "2" and prev_code == "1", code
            if not onset or t < race_start or t > race_end or t - last_onset < cfg.cluster_s:
                continue
            last_onset = t
            nxt = neutral_starts[neutral_starts > t]
            row = {"year": int(y), "round": int(r), "t_s": float(t),
                   "secs_to_neutral": float(nxt[0] - t) if len(nxt) else np.nan,
                   "next_kind": NEUTRALISING[st.loc[st.t_s == nxt[0], "status"].iloc[0]] if len(nxt) else None,
                   "censor_s": race_end - t,
                   "rc_aligned": rc_t is not None}
            if rc_t is not None:
                w = (rc_t >= t - cfg.rc_before_s) & (rc_t <= t + cfg.rc_after_s)
                row["double_yellow"] = bool(((flag == "DOUBLE YELLOW") & w).any())
                row["car_stopped"] = bool((pd.Series(msg[w]).str.contains("STOPPED|STATIONARY|RECOVERY VEHICLE")).any())
            else:
                row["double_yellow"] = row["car_stopped"] = False
            out.append(row)
    ev = pd.DataFrame(out)
    if len(ev):
        ev["kind"] = np.select([ev.car_stopped, ev.double_yellow], ["car_stopped", "double_yellow"], "yellow")
    return ev


# -------------------------------------------------------------------------- hazards
def _declared_within(ev: pd.DataFrame, h: float) -> tuple[np.ndarray, np.ndarray]:
    """(declared within h, usable) — onsets with less than h of race left are censored out."""
    usable = ev["censor_s"].to_numpy() >= h
    hit = np.nan_to_num(ev["secs_to_neutral"].to_numpy(), nan=np.inf) <= h
    return hit, usable


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    hw = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - hw, c + hw)


def hazard_table(ev: pd.DataFrame, by: str | None = None,
                 horizons=HORIZONS_S) -> pd.DataFrame:
    groups = [("all", ev)] if by is None else list(ev.groupby(by))
    rows = []
    for name, g in groups:
        for h in horizons:
            hit, use = _declared_within(g, h)
            k, n = int(hit[use].sum()), int(use.sum())
            lo, hi = wilson(k, n)
            rows.append({"group": name, "horizon_s": h, "n": n, "k": k,
                         "p": k / n if n else np.nan, "lo": lo, "hi": hi})
    return pd.DataFrame(rows)


def base_rate(status: pd.DataFrame, laps: pd.DataFrame, horizons=HORIZONS_S,
              n_draws: int = 200, seed: int = 0, session_id: str = "R") -> pd.DataFrame:
    """P(neutralisation declared within h) at a uniformly random green-flag instant."""
    rng = np.random.default_rng(seed)
    status = status[status.session_id == session_id]
    laps = laps[laps.session_id == session_id]
    hits = {h: [0, 0] for h in horizons}
    for (y, r), st in status.groupby(["year", "round"]):
        L = laps[(laps.year == y) & (laps["round"] == r)]
        if L.empty:
            continue
        t0, t1 = float(L.lap_start_session_s.min()), float(L.lap_end_session_s.max())
        st = st.sort_values("t_s")
        ts, codes = st["t_s"].to_numpy(), st["status"].to_numpy()
        starts = ts[np.isin(codes, list(NEUTRALISING))]
        for t in rng.uniform(t0, t1, n_draws):
            i = np.searchsorted(ts, t, side="right") - 1
            if i >= 0 and codes[i] not in {"1"}:
                continue  # only green instants
            nxt = starts[starts > t]
            for h in horizons:
                if t1 - t < h:
                    continue
                hits[h][1] += 1
                hits[h][0] += int(len(nxt) > 0 and nxt[0] - t <= h)
    return pd.DataFrame([{"horizon_s": h, "n": n, "k": k, "p": k / n if n else np.nan}
                         for h, (k, n) in hits.items()])


# --------------------------------------------------------------- model choice (dev)
def brier(ev: pd.DataFrame, table: pd.DataFrame, h: float, by: str | None) -> float:
    hit, use = _declared_within(ev, h)
    t = table[table.horizon_s == h].set_index("group")["p"]
    p = np.full(len(ev), t.get("all", np.nan)) if by is None else ev[by].map(t).to_numpy(dtype=float)
    pooled = table[table.horizon_s == h]
    fallback = float((pooled.k.sum()) / max(pooled.n.sum(), 1))
    p = np.where(np.isfinite(p), p, fallback)
    return float(np.mean((p[use] - hit[use]) ** 2))


def choose_model(train: pd.DataFrame, dev: pd.DataFrame, h: float = 60.0) -> dict:
    """Pooled vs kind-stratified, decided on dev-season Brier only."""
    pooled, strat = hazard_table(train), hazard_table(train, by="kind")
    b_pool, b_strat = brier(dev, pooled, h, None), brier(dev, strat, h, "kind")
    return {"horizon_s": h, "brier_pooled": b_pool, "brier_by_kind": b_strat,
            "chosen": "by_kind" if b_strat < b_pool else "pooled"}
