"""Compound choice given a stop: features and model for the predict mode.

Built on the decision table from `dataset.build_decisions`. Every feature is
knowable when the call is made: what this car has used, what the field fitted
in the last few laps, the teammate's last fitted compound, and what teams chose
at this circuit in earlier seasons in the same situation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from pace_f1.behaviour.dataset import COMPOUND_IDX, DRY

RECENT = 5          # laps of field history for "what did the field just fit"

COMPOUND_FEATURES = [
    "compound_idx", "stops_taken", "need_compound", "lap_frac", "laps_remaining",
    "tyre_age", "sc_now", "vsc_now", "total_laps",
    "used_SOFT", "used_MEDIUM", "used_HARD",
    "field_recent_SOFT", "field_recent_MEDIUM", "field_recent_HARD", "field_recent_n",
    "mate_last_idx", "hist_SOFT", "hist_MEDIUM", "hist_HARD",
]


def add_compound_features(D: pd.DataFrame) -> pd.DataFrame:
    """Add the car/field/teammate context columns. `D` is the full decision table."""
    D = D.sort_values(["event_id", "driver_id", "lap"]).copy()
    # stints run so far on each compound, before this lap's call
    g = D.groupby(["event_id", "driver_id"], sort=False)
    new_stint = (g.stops_taken.diff().fillna(1) > 0).astype(int)   # first lap of each stint
    for c in DRY:
        D[f"used_{c}"] = (new_stint * (D.compound == c)).groupby(
            [D.event_id, D.driver_id]).cumsum()

    # what the field fitted in the previous RECENT laps (strictly before lap k)
    stops = D[D.pit == 1][["event_id", "lap", "next_compound"]]
    per_lap = (stops.assign(n=1).pivot_table(index=["event_id", "lap"], columns="next_compound",
                                              values="n", aggfunc="sum", fill_value=0))
    for c in DRY:
        if c not in per_lap:
            per_lap[c] = 0
    per_lap = per_lap[list(DRY)]
    rows = []
    for ev, P in per_lap.groupby(level=0):
        P = P.droplevel(0)
        full = P.reindex(range(1, int(P.index.max()) + RECENT + 2), fill_value=0)
        roll = full.rolling(RECENT, min_periods=1).sum().shift(1).fillna(0)   # laps k-5..k-1
        roll["event_id"] = ev
        rows.append(roll.reset_index().rename(columns={"index": "lap"}))
    R = pd.concat(rows, ignore_index=True)
    R.columns = ["lap"] + [f"field_recent_{c}" for c in DRY] + ["event_id"] \
        if list(R.columns)[0] == "lap" else R.columns
    D = D.merge(R, on=["event_id", "lap"], how="left")
    for c in DRY:
        D[f"field_recent_{c}"] = D[f"field_recent_{c}"].fillna(0)
    D["field_recent_n"] = sum(D[f"field_recent_{c}"] for c in DRY)

    # teammate's most recent fitted compound before lap k (-1 if none)
    mate = []
    fitted = D[D.pit == 1][["event_id", "team_id", "driver_id", "lap", "next_compound"]]
    idx = {(e, t): g.sort_values("lap") for (e, t), g in fitted.groupby(["event_id", "team_id"])}
    for r in D[["event_id", "team_id", "driver_id", "lap"]].itertuples(index=False):
        g = idx.get((r.event_id, r.team_id))
        v = -1
        if g is not None:
            m = g[(g.driver_id != r.driver_id) & (g.lap < r.lap)]
            if len(m):
                v = COMPOUND_IDX.get(m.next_compound.iat[-1], -1)
        mate.append(v)
    D["mate_last_idx"] = mate
    return D


def add_history_prior(E: pd.DataFrame, history: pd.DataFrame, alpha: float = 10.0) -> pd.DataFrame:
    """P(next compound | circuit, stops, laps-remaining bin) from earlier seasons,
    shrunk toward the pooled rate for (stops, bin)."""
    def key(x):
        return x.stops_taken.clip(upper=3), (x.laps_remaining // 10).clip(upper=6)
    H = history[history.pit == 1].copy()
    H["s"], H["b"] = key(H)
    E = E.copy()
    E["s"], E["b"] = key(E)
    for c in DRY:
        H[c] = (H.next_compound == c).astype(float)
    pooled = H.groupby(["s", "b"])[list(DRY)].mean()
    circ = H.groupby(["event_name", "s", "b"])[list(DRY)].agg(["sum", "count"])
    for c in DRY:
        base = np.array([pooled[c].get((s, b), H[c].mean()) for s, b in zip(E.s, E.b)])
        idx = list(zip(E.event_name, E.s, E.b))
        ssum = np.array([circ[(c, "sum")].get(i, 0.0) for i in idx])
        cnt = np.array([circ[(c, "count")].get(i, 0.0) for i in idx])
        E[f"hist_{c}"] = (ssum + alpha * base) / (cnt + alpha)
    return E.drop(columns=["s", "b"])


def fit_compound(train: pd.DataFrame, cols=COMPOUND_FEATURES, seed: int = 0):
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                       min_samples_leaf=40, l2_regularization=1.0,
                                       early_stopping=True, validation_fraction=0.15,
                                       random_state=seed)
    m.fit(train[cols], train.next_compound)
    return m
