"""A3: the effect of committing to pit under a neutralisation (PACE-F1 v2 §4).

Outcomes and estimators are fixed in advance by D-28 as amended, and the
thresholds by its G1 addendum. Nothing here chooses a specification.

**Outcomes.** Positions gained between the flag that started the neutralisation
and (primary) the chequered flag, (secondary) five and ten laps after the restart.
Gained is positive, so a car that runs P10 at the yellow and finishes P6 scores +4.

The finishing position is `finish_position`, which gives a retired car a numeric
classification, **not** `classified_position`, which is the string "R" for 13.4%
of rows and silently drops them when coerced. Dropping retirees conditions on a
post-treatment variable. Both treatments are reported; the retained one is
primary. The restart+5 and restart+10 outcomes are the ones robust to a late
mechanical retirement unrelated to the stop.

**The "before" position is taken at the instant the flag is published** (D-36).
Taking it at the end of the preceding lap measures the car before the incident,
so every survivor is credited with the positions of cars the incident removed;
that convention alone moves the safety-car estimate from −0.11 to +0.81. Cars
already parked when the flag flew are excluded rather than left holding a live
position, or the same windfall leaks back in.

**Estimators, per test.** P1 and P4 use the raw within-period contrast, which is
the D-27 estimand and the only thing estimable at ten periods. P2 and P3 use a
doubly-robust (AIPW) estimator as primary, with raw and inverse-probability
weighting reported beside it. The propensity model is fixed by D-28 item C:
logistic, main effects only of tyre age, stops taken, `stop_due_proxy`, position
band, gap ahead, gap to leader and `time_to_commit`; no interactions.

**Treatment** is committing to pit during the neutralisation. Weather stops are
excluded from the primary estimate per D-33: fitting intermediates under a yellow
is a weather decision confounded with the neutralisation decision.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pace_f1.settings import SILVER_DIR

# Points for a finishing position, 2010-present scale. A car outside the points
# scores zero, which is why points must be reported beside positions and not
# instead of them: most of the field can gain places without gaining a point.
POINTS_SCALE = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10, 6: 8, 7: 6, 8: 4, 9: 2, 10: 1}

COVARIATES = ["tyre_age", "stops_taken", "stop_due_proxy", "position",
              "gap_ahead_s", "gap_to_leader_s", "time_to_commit_s"]
STOP_DUE_CUT = 0.9362          # frozen, D-28 G1 addendum
TIME_TO_COMMIT_SPLIT = 45.16   # frozen, D-28 G1 addendum


def attach_outcomes(ev: pd.DataFrame | None = None) -> pd.DataFrame:
    """Join the frozen outcome columns onto the event table."""
    if ev is None:
        ev = pd.read_parquet(SILVER_DIR / "neutralisation_events.parquet")
    res = pd.read_parquet(SILVER_DIR / "results.parquet")
    res = res[res.session_id == "R"][["year", "round", "driver_id",
                                      "finish_position", "classified_position", "points"]]
    res["finish_pos"] = pd.to_numeric(res["finish_position"], errors="coerce")
    res["finish_pos_survivors"] = pd.to_numeric(res["classified_position"], errors="coerce")

    laps = pd.read_parquet(SILVER_DIR / "laps.parquet",
                           columns=["year", "round", "session_id", "driver_id", "lap_number",
                                    "position", "lap_end_session_s"])
    laps = laps[laps.session_id == "R"]

    out = ev.merge(res[["year", "round", "driver_id", "finish_pos", "finish_pos_survivors", "points"]],
                   on=["year", "round", "driver_id"], how="left")
    # a car already parked when the flag flew is not a decision-maker and must not
    # carry a live position into the contrast
    lastlap = laps.groupby(["year", "round", "driver_id"]).lap_end_session_s.max().rename("last_lap_end")
    out = out.merge(lastlap, on=["year", "round", "driver_id"], how="left")
    out["parked_before_flag"] = out.last_lap_end < out.event_start_s

    # position five and ten laps after the restart, from the lap table
    p5, p10 = [], []
    for (y, r), g in out.groupby(["year", "round"], sort=False):
        lg = laps[(laps.year == y) & (laps["round"] == r)]
        for row in g.itertuples():
            after = lg[lg.lap_end_session_s > float(row.event_end_s)]
            if after.empty:
                p5.append(np.nan); p10.append(np.nan); continue
            restart_lap = int(after.lap_number.min())
            for k, acc in ((5, p5), (10, p10)):
                tgt = lg[(lg.driver_id == row.driver_id) & (lg.lap_number == restart_lap + k)]
                acc.append(float(tgt.position.iloc[0]) if len(tgt) and pd.notna(tgt.position.iloc[0]) else np.nan)
    out["pos_restart5"], out["pos_restart10"] = p5, p10

    # points gained relative to the position held when the flag flew, the direct
    # analogue of positions gained (plan §4.2.2)
    pts = lambda v: float(POINTS_SCALE.get(int(v), 0)) if pd.notna(v) else np.nan
    out["points_at_flag_position"] = out["position"].map(pts)
    out["points_gain"] = out["points"].fillna(0.0) - out["points_at_flag_position"]
    out.loc[out["position"].isna(), "points_gain"] = np.nan

    out["gain_flag"] = out["position"] - out["finish_pos"]
    out["gain_flag_survivors"] = out["position"] - out["finish_pos_survivors"]
    out["gain_restart5"] = out["position"] - out["pos_restart5"]
    out["gain_restart10"] = out["position"] - out["pos_restart10"]
    return out


def raw_contrast(df: pd.DataFrame, outcome: str = "gain_flag") -> dict:
    """Within-period mean difference, pitters minus stayers (the D-27 estimand)."""
    from scipy import stats

    per = (df.groupby(["year", "round", "event_idx", "pitted_during_event"])[outcome]
           .mean().unstack())
    if per.shape[1] < 2:
        return {"n_periods": 0}
    per = per.dropna()
    d = per[True] - per[False]
    if len(d) < 2:
        return {"n_periods": int(len(d))}
    t = stats.ttest_1samp(d, 0)
    se = float(d.std(ddof=1) / np.sqrt(len(d)))
    return {"estimator": "raw_within_period", "n_periods": int(len(d)),
            "effect": float(d.mean()), "se": se,
            "ci_lo": float(d.mean() - 1.96 * se), "ci_hi": float(d.mean() + 1.96 * se),
            "p": float(t.pvalue)}


def _design(df: pd.DataFrame):
    X = df[COVARIATES].copy()
    med = X.median()
    miss = X.isna()
    X = X.fillna(med)
    for c in COVARIATES:                      # missingness is itself information
        if miss[c].any():
            X[c + "_miss"] = miss[c].astype(float)
    return X


def aipw(df: pd.DataFrame, outcome: str = "gain_flag") -> dict:
    """Doubly-robust (AIPW) effect of pitting, main effects as fixed in D-28 item C."""
    import statsmodels.api as sm

    d = df.dropna(subset=[outcome]).copy()
    if d.pitted_during_event.nunique() < 2 or len(d) < 50:
        return {"estimator": "aipw", "n": len(d)}
    # D-28 item C fixes the propensity model as main effects of the listed
    # covariates with no interactions. An earlier run added per-event fixed
    # effects on top; with 59-126 events and few cars each that produces complete
    # separation and the logit does not converge. Period structure is carried by
    # the raw within-period estimator, which is reported alongside.
    Xf = sm.add_constant(_design(d), has_constant="add")
    A = d.pitted_during_event.astype(float).to_numpy()
    Y = d[outcome].to_numpy(float)

    try:
        ps = sm.Logit(A, Xf).fit(disp=0, maxiter=200).predict(Xf)
    except Exception:
        return {"estimator": "aipw", "n": len(d), "error": "propensity did not converge"}
    ps = np.clip(ps, 0.02, 0.98)

    mu = {}
    for a in (0, 1):
        m = A == a
        if m.sum() < 20:
            return {"estimator": "aipw", "n": len(d), "error": f"arm {a} too small"}
        fit = sm.OLS(Y[m], Xf[m]).fit()
        mu[a] = fit.predict(Xf)
    psi = (mu[1] - mu[0]) + A * (Y - mu[1]) / ps - (1 - A) * (Y - mu[0]) / (1 - ps)
    est = float(np.mean(psi))
    se = float(np.std(psi, ddof=1) / np.sqrt(len(psi)))
    from scipy import stats
    return {"estimator": "aipw", "n": int(len(d)), "n_pitted": int(A.sum()),
            "effect": est, "se": se, "ci_lo": est - 1.96 * se, "ci_hi": est + 1.96 * se,
            "p": float(2 * (1 - stats.norm.cdf(abs(est / se)))) if se > 0 else np.nan}


def ipw(df: pd.DataFrame, outcome: str = "gain_flag") -> dict:
    import statsmodels.api as sm
    from scipy import stats

    d = df.dropna(subset=[outcome]).copy()
    if d.pitted_during_event.nunique() < 2 or len(d) < 50:
        return {"estimator": "ipw", "n": len(d)}
    X = sm.add_constant(_design(d), has_constant="add")
    A = d.pitted_during_event.astype(float).to_numpy()
    Y = d[outcome].to_numpy(float)
    try:
        ps = np.clip(sm.Logit(A, X).fit(disp=0, maxiter=200).predict(X), 0.02, 0.98)
    except Exception:
        return {"estimator": "ipw", "n": len(d), "error": "propensity did not converge"}
    w = A / ps - (1 - A) / (1 - ps)
    psi = w * Y
    est, se = float(np.mean(psi)), float(np.std(psi, ddof=1) / np.sqrt(len(psi)))
    return {"estimator": "ipw", "n": int(len(d)), "effect": est, "se": se,
            "ci_lo": est - 1.96 * se, "ci_hi": est + 1.96 * se,
            "p": float(2 * (1 - stats.norm.cdf(abs(est / se)))) if se > 0 else np.nan}


def universe(out: pd.DataFrame, kinds=("SC", "VSC"), wet: bool | None = False,
             strategic_only: bool = True, drop_parked: bool = True) -> pd.DataFrame:
    """The analysis universe.

    `strategic_only` keeps stayers and only those pitters whose stop was
    strategic. A car repairing damage from the incident that caused the
    neutralisation, or changing to wets, is not making the call under study, and
    counting it as a treated unit biases the estimate negative: damage stops have
    a median pit-lane time of twenty minutes against twenty-four seconds.
    """
    d = out[out.kind.isin(kinds)]
    if wet is not None:
        d = d[d.is_wet_race == wet]
    if drop_parked and "parked_before_flag" in d.columns:
        d = d[~d.parked_before_flag.fillna(False)]
    if strategic_only:
        d = d[(~d.pitted_during_event) | (d.stop_kind == "strategic")]
    return d
