"""Per-lap pass probability for a car close behind another, by circuit (D-94).

The v3 traffic model gave a pass probability linear in the pace gap, scaled by a
circuit multiplier (historical passes per race over the mean) and fitted to one
number, the mean pass count per race. Measured on 38,738 real close pairs
(2018-2024: car B within 2 s of A at the line on a green lap, neither in a pit
cycle) it was about a third of the real per-lap rate at every pace gap and too
flat: real passing has a threshold that depends on the track (from 1 s behind,
a 20% chance per lap needs about 0.9 s of pace at Austin, 1.4 s at Singapore and
Hungary, 2 s or more at Monaco). Slow cars staying stuck behind each other made
track position worth too much and tyre offsets too little.

This model is logistic in the pace gap in seconds (car pace, compound base pace
and wear by age, as the engines compute lap time), with a per-circuit offset
and a closeness term (1 right behind, 0 at the edge of the 2 s window):

    p = sigmoid(intercept + circuit + pace * gap_s + prox * closeness)

It is fitted per season on strictly earlier seasons only (`as_of`), so the 2024
review uses 2018-2023 and the 2025 review adds 2024. Circuits without history get
no offset (L2-shrunk towards the field).

`sim_level` shifts the intercept inside the simulator. The fit is per real lap,
but a simulated car held up settles 0.25-1.1 s behind and attacks every lap, so
the unshifted model gave 48 passes per race against a real 27 (16 dry races
2018-2023). The shift is bisected so the simulator's mean pass count matches
(`scripts/calibrate_pass_level.py`); the track thresholds and the pace slope stay
as measured.
"""

from __future__ import annotations

import json
import math
import warnings
from collections.abc import Iterable
from functools import lru_cache

import numpy as np
import pandas as pd

from pace_f1.settings import ARTIFACT_DIR, SILVER_DIR

WINDOW_S = 2.0                       # the engines' dirty-air window
GAP_CLIP_S = (-3.0, 4.0)             # pace gaps beyond this are extrapolation
MAX_P = 0.95
PAIRS_FILE = ARTIFACT_DIR / "simulator" / "close_pairs.parquet"
# the same track under a new event name
ALIASES = {"São Paulo Grand Prix": "Brazilian Grand Prix", "Mexico City Grand Prix": "Mexican Grand Prix"}


def circuit_key(event_name: str) -> str:
    return ALIASES.get(event_name, event_name)


def model_path(as_of: int):
    return ARTIFACT_DIR / "simulator" / f"pass_model_asof_{as_of}.json"


def pass_probability(logit_base: float, logit_pace: float, logit_prox: float,
                     gap_s: float, closeness: float) -> float:
    """The engines' formula, for one pair (0 outside the window)."""
    if closeness <= 0.0:
        return 0.0
    z = logit_base + logit_pace * min(max(gap_s, GAP_CLIP_S[0]), GAP_CLIP_S[1]) + logit_prox * closeness
    return min(1.0 / (1.0 + math.exp(-z)), MAX_P)


def close_pairs(years: Iterable[int], log=print) -> pd.DataFrame:
    """Real close pairs on green laps and whether the car behind passed next lap."""
    from pace_f1.sim.inputs import build_race_inputs

    warnings.simplefilter("ignore")
    laps = pd.read_parquet(SILVER_DIR / "laps.parquet",
                           columns=["year", "round", "session_id", "event_name", "driver_id", "lap_number",
                                    "position", "compound", "tyre_life", "track_status", "pit_in", "pit_out",
                                    "lap_end_session_s"])
    laps = laps[(laps.session_id == "R") & laps.year.isin(list(years))]
    rows = []
    for (year, rnd), df in laps.groupby(["year", "round"]):
        try:
            race = build_race_inputs(int(year), int(rnd), randomize_pace=False)
        except ValueError:                   # wet: not in the dry season model
            continue
        pace = {c.driver_id: c.pace_mean for c in race.cars}
        status = df.groupby("lap_number").track_status.agg(lambda x: "".join(x.fillna("").astype(str)))
        green = status.apply(lambda t: set(t) <= {"1"})
        pit = df.pit_in.fillna(False).astype(bool) | df.pit_out.fillna(False).astype(bool)
        in_pit = {int(l): set(g.driver_id[pit.loc[g.index]]) for l, g in df.groupby("lap_number")}
        by_lap = {int(l): g.dropna(subset=["position"]).set_index("driver_id") for l, g in df.groupby("lap_number")}
        for lap, g in by_lap.items():
            nxt = by_lap.get(lap + 1)
            if nxt is None or not (green.get(lap, False) and green.get(lap + 1, False)):
                continue
            skip = in_pit.get(lap, set()) | in_pit.get(lap + 1, set())
            order = g.sort_values("position")
            ids = list(order.index)
            for a, b in zip(ids, ids[1:]):
                if {a, b} & skip or a not in nxt.index or b not in nxt.index or a not in pace or b not in pace:
                    continue
                gap = order.at[b, "lap_end_session_s"] - order.at[a, "lap_end_session_s"]
                ca, cb = str(order.at[a, "compound"]), str(order.at[b, "compound"])
                age_a, age_b = order.at[a, "tyre_life"], order.at[b, "tyre_life"]
                if not (0 < gap < WINDOW_S) or ca not in race.deg_mean or cb not in race.deg_mean \
                        or pd.isna(age_a) or pd.isna(age_b):
                    continue
                ahead = pace[a] + race.base_mean.get(ca, 0.0) + race.deg_mean[ca] * float(age_a) / 10
                behind = pace[b] + race.base_mean.get(cb, 0.0) + race.deg_mean[cb] * float(age_b) / 10
                rows.append({"year": int(year), "round": int(rnd), "circuit": circuit_key(g.event_name.iat[0]),
                             "lap": lap, "a": a, "b": b, "gap": gap,
                             "pace_gap_s": (ahead - behind) * race.ref_lap_s / 100,
                             "passed": bool(nxt.at[b, "position"] < nxt.at[a, "position"])})
        log(f"  close pairs {year} R{rnd}: {len(rows)} so far")
    return pd.DataFrame(rows)


def _design(d: pd.DataFrame, circuits: list[str]) -> np.ndarray:
    cols = [d.pace_gap_s.clip(*GAP_CLIP_S).to_numpy(), (1 - d.gap / WINDOW_S).clip(0, 1).to_numpy()]
    cols += [(d.circuit == c).to_numpy(float) for c in circuits]
    return np.column_stack(cols)


def fit(pairs: pd.DataFrame, as_of: int, c_reg: float = 1.0) -> dict:
    """Fit on seasons before `as_of`; score on `as_of` itself when it is in `pairs`."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, log_loss

    tr = pairs[pairs.year < as_of]
    circuits = sorted(tr.circuit.unique())
    m = LogisticRegression(C=c_reg, max_iter=5000).fit(_design(tr, circuits), tr.passed.astype(int))
    coef = m.coef_[0]
    out = {"schema": "pace_pass_model/1", "as_of": as_of, "train_years": sorted(int(y) for y in tr.year.unique()),
           "n_pairs": int(len(tr)), "intercept": float(m.intercept_[0]), "pace": float(coef[0]),
           "prox": float(coef[1]), "circuits": {c: float(v) for c, v in zip(circuits, coef[2:])}}
    te = pairs[pairs.year == as_of]
    if len(te):
        p = m.predict_proba(_design(te, circuits))[:, 1]
        out["holdout"] = {"year": as_of, "n": int(len(te)), "real_rate": float(te.passed.mean()),
                          "mean_p": float(p.mean()), "log_loss": float(log_loss(te.passed, p)),
                          "brier": float(brier_score_loss(te.passed, p))}
    return out


@lru_cache(maxsize=None)
def load(as_of: int) -> dict | None:
    path = model_path(as_of)
    if not path.exists():
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != "pace_pass_model/1":
        raise ValueError(f"invalid pass model: {path}")
    return doc


def logit_terms(year: int, event_name: str) -> tuple[float, float, float] | None:
    """(base, pace, prox) logits for a race of `year`, from seasons before it."""
    m = load(year)
    if m is None:
        return None
    base = m["intercept"] + m.get("sim_level", 0.0) + m["circuits"].get(circuit_key(event_name), 0.0)
    return base, m["pace"], m["prox"]


def _main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Fit the per-circuit pass model for each review season.")
    ap.add_argument("--as-of", nargs="+", type=int, default=[2024, 2025])
    ap.add_argument("--refresh-pairs", action="store_true")
    ap.add_argument("--sim-level", type=float, default=None, help="intercept shift from calibrate_pass_level.py")
    a = ap.parse_args()
    if a.refresh_pairs or not PAIRS_FILE.exists():
        pairs = close_pairs(range(2018, max(a.as_of) + 1))
        PAIRS_FILE.parent.mkdir(parents=True, exist_ok=True)
        pairs.to_parquet(PAIRS_FILE, index=False)
    pairs = pd.read_parquet(PAIRS_FILE)
    for y in a.as_of:
        doc = fit(pairs, y)
        if a.sim_level is not None:
            doc["sim_level"] = a.sim_level
        model_path(y).write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"as_of {y}: trained on {doc['train_years']}, n={doc['n_pairs']}, "
              f"pace {doc['pace']:.2f}/s, prox {doc['prox']:.2f}, holdout {doc.get('holdout')}")
    load.cache_clear()


if __name__ == "__main__":
    _main()
