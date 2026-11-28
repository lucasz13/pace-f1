"""The behaviour policy the review engine uses for rivals and for C-typ (plan §2.3).

The pit-timing and compound models of D-62/D-67, trained on decision rows from
seasons strictly before the reviewed one. Same recipe as
`scripts/mimic_races.py`, moved here so the engine and that script cannot drift
apart, and cached per season because fitting takes about a minute.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from pace_f1.settings import ARTIFACT_DIR

DECISIONS = ARTIFACT_DIR / "reports" / "decisions_2018_2025.parquet"
CACHE = ARTIFACT_DIR / "review" / "policy"


def train_policy(year: int):
    from sklearn.ensemble import HistGradientBoostingClassifier

    from pace_f1.behaviour.compound import add_compound_features, add_history_prior, fit_compound
    from pace_f1.behaviour.dataset import DRY, FEATURES, add_circuit_prior
    from pace_f1.behaviour.rollout import BehaviourPolicy

    D = pd.read_parquet(DECISIONS)
    hist = D[D.year < year].copy()
    if hist.empty:
        raise ValueError(f"no decision history before {year}")
    parts = [add_circuit_prior(g, hist[hist.year < y]) if (hist.year < y).any()
             else pd.Series(g.pit.mean(), index=g.index) for y, g in hist.groupby("year")]
    hist["circuit_prior"] = pd.concat(parts)
    pit = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                         min_samples_leaf=100, l2_regularization=1.0,
                                         early_stopping=True, random_state=0)
    pit.fit(hist[FEATURES], hist.pit)
    F = add_compound_features(D[D.year < year])
    P = F[F.pit == 1].copy()
    P = pd.concat([add_history_prior(g, P[P.year < y]) if (P.year < y).any()
                   else g.assign(**{f"hist_{c}": np.nan for c in DRY})
                   for y, g in P.groupby("year")])
    comp = fit_compound(P)
    teams = {(e, d): t for e, d, t in
             D[["event_id", "driver_id", "team_id"]].drop_duplicates().itertuples(index=False)}
    return BehaviourPolicy(pit, comp, hist, teams)


@lru_cache(maxsize=4)
def load_policy(year: int):
    """Policy for reviewing season `year`, trained on seasons < `year` (cached on disk)."""
    import joblib

    path = CACHE / f"policy_{year}.joblib"
    if path.exists():
        return joblib.load(path)
    pol = train_policy(year)
    CACHE.mkdir(parents=True, exist_ok=True)
    joblib.dump(pol, path)
    return pol
