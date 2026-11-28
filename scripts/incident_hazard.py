"""Fit P(neutralisation within H s | incident features) from telemetry incidents (D-78).

    python scripts/incident_hazard.py

Input: data/silver/incidents.parquet (scripts/build_incidents.py), one row per
(incident, review delay). Target: a SC, VSC or red declared within H seconds of
the review instant, H in HORIZONS. Train 2018-2023, score on 2024 (dev). The
test seasons (2025, 2026 R1-11) are not scored here.

Models, all scored on the same 2024 rows:
* base: the green-flag base rate of a neutralisation within H (no incident seen);
* yellow (v5): the yellow-precursor hazard if a yellow is out at the instant,
  else the base rate. This is what the v5 engine assumes (at 180 s, its
  `precursor_pool` value);
* incident rate: the 2018-23 rate among detected incidents at the same delay;
* logistic: logistic regression on the incident features;
* gbm: LightGBM, small and shallow, on the same features.

Brier, log loss and AUC on 2024, with 95% intervals from a bootstrap over races
(incidents in one race are not independent). Writes
artifacts/incidents/{hazard.json, models.joblib, dev_predictions.parquet}.
"""

from __future__ import annotations

import json
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

from pace_f1.analysis.incidents import hazard_features as _X
from pace_f1.settings import ARTIFACT_DIR, SILVER_DIR

TRAIN, DEV = range(2018, 2024), (2024,)
HORIZONS = (30, 60, 120, 180)        # 180: the precursor horizon the review engine uses
NEUTRAL = {"SC", "VSC", "RED"}
B = 1000


def _target(df: pd.DataFrame, h: float) -> np.ndarray:
    return (df.next_flag.isin(NEUTRAL) & (df.next_flag_s <= h)).to_numpy(int)


def _scores(y, p) -> dict:
    from sklearn.metrics import roc_auc_score
    p = np.clip(p, 1e-4, 1 - 1e-4)
    out = {"brier": float(np.mean((p - y) ** 2)),
           "logloss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))}
    out["auc"] = float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan
    return out


def _boot(df: pd.DataFrame, y, preds: dict, rng) -> dict:
    """Race-cluster bootstrap: intervals for each model's scores and for gbm - yellow."""
    races = df.groupby(["year", "round"]).indices
    idx = list(races.values())
    draws = {m: [] for m in preds} | {"gbm_minus_yellow": [], "logistic_minus_yellow": []}
    for _ in range(B):
        sel = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        s = {m: _scores(y[sel], p[sel]) for m, p in preds.items()}
        for m in preds:
            draws[m].append([s[m]["brier"], s[m]["logloss"], s[m]["auc"]])
        draws["gbm_minus_yellow"].append(s["gbm"]["brier"] - s["yellow"]["brier"])
        draws["logistic_minus_yellow"].append(s["logistic"]["brier"] - s["yellow"]["brier"])
    out = {}
    for m, v in draws.items():
        a = np.asarray(v, float)
        q = np.nanpercentile(a, [2.5, 97.5], axis=0)
        out[m] = q.T.tolist() if a.ndim == 2 else q.tolist()
    return out


def main() -> None:
    warnings.simplefilter("ignore")
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    inc = pd.read_parquet(SILVER_DIR / "incidents.parquet")
    inc = inc[inc.year.isin([*TRAIN, *DEV])].reset_index(drop=True)
    train, dev = inc[inc.year.isin(TRAIN)].reset_index(drop=True), inc[inc.year.isin(DEV)].reset_index(drop=True)
    haz = json.loads((ARTIFACT_DIR / "precursor" / "hazard.json").read_text())
    yellow_p = {r["horizon_s"]: r["p"] for r in haz["pooled"] if r["group"] == "all"}
    base_p = {r["horizon_s"]: r["p"] for r in haz["base_rate"]}
    # 180 s is the review engine's precursor horizon: its yellow p is the one the
    # engine uses (`precursor_pool`); the green base rate is extrapolated from 120 s
    from pace_f1.review.neutral import precursor_pool
    yellow_p[180] = precursor_pool(DEV[0])[0]
    base_p[180] = 1 - (1 - base_p[120]) ** 1.5
    Xtr, Xdv = _X(train), _X(dev)
    rng = np.random.default_rng(78)

    n_inc = lambda d: int(d.groupby(["year", "round", "incident"]).ngroups)   # noqa: E731
    result = {"train_years": list(TRAIN), "dev_years": list(DEV), "features": list(Xtr.columns),
              "n": {"train_rows": len(train), "train_incidents": n_inc(train),
                    "dev_rows": len(dev), "dev_incidents": n_inc(dev),
                    "train_races": int(train.groupby(["year", "round"]).ngroups),
                    "dev_races": int(dev.groupby(["year", "round"]).ngroups)},
              "horizons": {}}
    models, dev_out = {}, dev[["year", "round", "incident", "driver_id", "lap", "delay_s",
                              "yellow_now", "stopped_now", "next_flag", "next_flag_s"]].copy()
    for h in HORIZONS:
        ytr, ydv = _target(train, h), _target(dev, h)
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
        lr.fit(Xtr.fillna(Xtr.median()), ytr)
        gbm = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=8, max_depth=3,
                                 min_child_samples=40, subsample=0.8, subsample_freq=1,
                                 colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)
        gbm.fit(Xtr, ytr)
        rate = train.assign(y=ytr).groupby("delay_s").y.mean()
        preds = {
            "base": np.full(len(dev), base_p.get(h, np.nan)),
            "yellow": np.where(dev.yellow_now, yellow_p[h], base_p.get(h, np.nan)),
            "incident_rate": dev.delay_s.map(rate).to_numpy(float),
            "logistic": lr.predict_proba(Xdv.fillna(Xtr.median()))[:, 1],
            "gbm": gbm.predict_proba(Xdv)[:, 1],
        }
        scores = {m: _scores(ydv, p) for m, p in preds.items()}
        ci = _boot(dev, ydv, preds, rng)
        by_delay = {}
        for dl, g in dev.groupby("delay_s"):
            ix = g.index.to_numpy()
            by_delay[float(dl)] = {"n": len(ix), "rate": float(ydv[ix].mean()),
                                   **{m: _scores(ydv[ix], p[ix]) for m, p in preds.items()}}
        bins = pd.cut(preds["gbm"], [0, .05, .1, .2, .4, .6, 1.0], include_lowest=True)
        rel = (pd.DataFrame({"bin": bins.astype(str), "p": preds["gbm"], "y": ydv})
               .groupby("bin", sort=False).agg(n=("y", "size"), mean_p=("p", "mean"), rate=("y", "mean"))
               .reset_index().to_dict("records"))
        imp = dict(sorted(zip(Xtr.columns, gbm.booster_.feature_importance("gain").round(1).tolist()),
                          key=lambda kv: -kv[1]))
        result["horizons"][h] = {"train_rate": float(ytr.mean()), "dev_rate": float(ydv.mean()),
                                 "scores": scores, "ci95": ci, "by_delay": by_delay,
                                 "gbm_reliability": rel, "gbm_gain": imp,
                                 "logistic_coef": dict(zip(Xtr.columns, lr[-1].coef_[0].round(3).tolist()))}
        models[h] = {"logistic": lr, "gbm": gbm, "fill": Xtr.median()}
        for m, p in preds.items():
            dev_out[f"p{h}_{m}"] = p
        dev_out[f"y{h}"] = ydv

    out = ARTIFACT_DIR / "incidents"
    out.mkdir(parents=True, exist_ok=True)
    (out / "hazard.json").write_text(json.dumps(result, indent=2, default=float))
    joblib.dump(models, out / "models.joblib")
    dev_out.to_parquet(out / "dev_predictions.parquet", index=False)

    print(f"train {result['n']['train_incidents']} incidents / {result['n']['train_races']} races; "
          f"dev {result['n']['dev_incidents']} / {result['n']['dev_races']}")
    for h, r in result["horizons"].items():
        print(f"\nH = {h} s: neutralisation rate train {r['train_rate']:.3f}, dev {r['dev_rate']:.3f}")
        print(f"  {'model':<14}{'Brier':>8}{'  95% CI':<18}{'logloss':>9}{'AUC':>7}")
        for m, s in r["scores"].items():
            lo, hi = r["ci95"][m][0]
            print(f"  {m:<14}{s['brier']:>8.4f}  [{lo:.4f}, {hi:.4f}]{s['logloss']:>9.4f}{s['auc']:>7.3f}")
        lo, hi = r["ci95"]["gbm_minus_yellow"]
        print(f"  gbm - yellow Brier: {r['scores']['gbm']['brier'] - r['scores']['yellow']['brier']:+.4f} "
              f"[{lo:+.4f}, {hi:+.4f}]")


if __name__ == "__main__":
    sys.exit(main())
