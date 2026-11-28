"""Incident decision points: a car slows or stops, seen in telemetry (D-78).

A yellow precursor (`points`, §2.1b) is placed by lap times and the yellow's
timing-feed onset. An incident is seen earlier and more precisely: the pit
wall watches the car's speed live, and knows where every car is on the lap.
For each telemetry incident (`analysis.incidents`, `scripts/build_incidents.py`)
reviewed at onset + `REVIEW_DELAY_S`, with no SC/VSC/red yet out:

* the cars that can still box on this lap are those short of the pit entry by
  more than `MIN_TO_ENTRY_M` and not in the pit lane, from the field snapshot
  at that instant; each gets a point at its current lap;
* tyres at least `INCIDENT_MIN_AGE` laps old (lower than a yellow precursor's
  `PRECURSOR_MIN_AGE`: a stop under the SC an incident may bring is cheap, and
  early incidents matter most; Jeddah 2024, Stroll on lap 6, the field's tyres
  were 6 laps old) and at least `PRECURSOR_MIN_LEFT` laps to go; the incident
  car itself is left out (its call is about its own car, not a neutralisation);
* the flag is a `PrecursorSpec` whose onset is the incident onset. `p_flag` is
  the incident hazard model's P(SC/VSC/red within PRECURSOR_HORIZON_S) for these
  features, fitted on seasons before the reviewed one; the lag and kind pools are
  the escalated incidents of those seasons at the same delay.

The model's p feeds the worlds. Its uncertainty, and any agent's range, are
read off the value curve (`oracle.value_curve`), not put into the e-value.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from pace_f1.review.neutral import PRECURSOR_HORIZON_S, PrecursorSpec
from pace_f1.review.points import PRECURSOR_MIN_LEFT, DecisionPoint
from pace_f1.review.realstate import _race_laps, race_start_s
from pace_f1.settings import ARTIFACT_DIR, SILVER_DIR

REVIEW_DELAY_S = 5.0
MIN_TO_ENTRY_M = 300.0
INCIDENT_MIN_AGE = 3
NEUTRAL = ("SC", "VSC", "RED")


@lru_cache(maxsize=1)
def _table() -> tuple[pd.DataFrame, pd.DataFrame]:
    return (pd.read_parquet(SILVER_DIR / "incidents.parquet"),
            pd.read_parquet(SILVER_DIR / "incidents_field.parquet"))


@lru_cache(maxsize=1)
def _models() -> dict:
    import joblib
    return joblib.load(ARTIFACT_DIR / "incidents" / "models.joblib")


def incident_p(rows: pd.DataFrame, horizon: int = int(PRECURSOR_HORIZON_S), kind: str = "logistic") -> np.ndarray:
    """P(neutralisation within `horizon` s) for incident rows, from the fitted model.

    Logistic by default: on 2024 it is the steadier of the two at 120-180 s
    (Brier 0.088 vs 0.121 for the GBM at 180 s); the GBM overfits the long horizons.
    """
    from pace_f1.analysis.incidents import hazard_features
    m = _models()[horizon]
    X = hazard_features(rows)
    if kind == "logistic":
        X = X.fillna(m["fill"])
    return m[kind].predict_proba(X)[:, 1]


@lru_cache(maxsize=8)
def incident_pool(before_year: int, delay_s: float = REVIEW_DELAY_S) -> tuple[tuple[float, ...], tuple[str, ...]]:
    """Lags from onset and kinds of the incidents that escalated within the horizon."""
    inc, _ = _table()
    tr = inc[(inc.year < before_year) & (inc.delay_s == delay_s) & inc.next_flag.isin(NEUTRAL)
             & (inc.next_flag_s <= PRECURSOR_HORIZON_S)]
    lags = tuple(float(x) for x in tr.next_flag_s + delay_s)
    kinds = tuple("SC" if k == "RED" else str(k) for k in tr.next_flag)   # a red is valued as a SC
    return lags, kinds


def incident_points(year: int, rnd: int, drivers: list[str], total_laps: int,
                    p_fn=incident_p) -> list[DecisionPoint]:
    inc, fld = _table()
    rows = inc[(inc.year == year) & (inc["round"] == rnd) & (inc.delay_s == REVIEW_DELAY_S)]
    if rows.empty:
        return []
    fld = fld[(fld.year == year) & (fld["round"] == rnd) & (fld.delay_s == REVIEW_DELAY_S)]
    L = _race_laps(year, rnd)
    age = L.set_index(["driver_id", "lap_number"]).tyre_life
    t0 = race_start_s(year, rnd)
    lags, kinds = incident_pool(year)
    ps = p_fn(rows.reset_index(drop=True))
    out: dict[tuple[str, int], DecisionPoint] = {}
    for x, p in zip(rows.itertuples(index=False), ps):
        spec = PrecursorSpec(onset_s=float(x.onset_s - t0), p_flag=float(p), lags=lags, kinds=kinds,
                             kind="INCIDENT")
        f = fld[(fld.incident == x.incident) & ~fld.in_pit & (fld.to_pit_entry_m > MIN_TO_ENTRY_M)
                & (fld.driver_id != x.driver_id) & fld.driver_id.isin(drivers)]
        for r in f.itertuples(index=False):
            k = int(r.lap)
            a = age.get((r.driver_id, k - 1), np.nan)
            if not 2 <= k < total_laps - PRECURSOR_MIN_LEFT or not np.isfinite(a) or a < INCIDENT_MIN_AGE:
                continue
            if (r.driver_id, k) not in out:          # the first incident of a lap is the one reviewed
                out[(r.driver_id, k)] = DecisionPoint(year, rnd, r.driver_id, k, ["incident"], spec)
    return sorted(out.values(), key=lambda p: (p.lap, p.driver_id))
