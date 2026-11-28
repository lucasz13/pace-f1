"""Weekend-prior model: pre-race pace predictive distribution (Gate B / H1).

Bayesian Student-t regression from weekend evidence (quali, FP long runs,
Sprint, grid) to race pace deficit. Three nested variants share the same
machinery so CRPS comparisons are apples-to-apples:

    grid_only   : grid position
    quali_only  : qualifying deficit
    full        : quali + SQ + Sprint + FP long runs + grid + format

Missing features are median-imputed (train medians) with missingness
indicators, so "no long run available" is itself information.

H1 test: fit on train years, score CRPS / 50-90% coverage / MAE / per-event
Spearman on a held-out year, with paired event-level bootstrap on CRPS.
Also supports leave-one-circuit-out over the training years.
"""

from __future__ import annotations

import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.infer import MCMC, NUTS, Predictive
from scipy.stats import spearmanr

from pace_f1.features.weekend import build_weekend_features
from pace_f1.settings import ARTIFACT_DIR

VARIANTS = {
    "grid_only": ["grid_position"],
    "quali_only": ["quali_deficit"],
    "full": [
        "quali_deficit",
        "sq_deficit",
        "sprint_deficit",
        "fp1_longrun",
        "fp2_longrun",
        "fp3_longrun",
        "fp_longrun_mean",
        "grid_position",
        "is_sprint_format",
    ],
}
TRAIN_YEARS = list(range(2018, 2024))
VAL_YEAR = 2024


def _design(df: pd.DataFrame, feats: list[str], medians: pd.Series) -> np.ndarray:
    x = df[feats].copy()
    miss = x.isna().astype(float)
    x = x.fillna(medians)
    cols = [x.to_numpy(dtype=np.float64)]
    # missingness indicators only for features that are ever missing in train
    for f in feats:
        if medians.get(f"__anymiss_{f}", 0) > 0:
            cols.append(miss[[f]].to_numpy(dtype=np.float64))
    out = np.hstack(cols)
    return out


def _train_medians(df: pd.DataFrame, feats: list[str]) -> pd.Series:
    med = df[feats].median()
    for f in feats:
        med[f"__anymiss_{f}"] = float(df[f].isna().any())
    return med


def _model(x, y=None):
    n_feat = x.shape[1]
    beta = numpyro.sample("beta", dist.Normal(0.0, 1.0).expand([n_feat]))
    intercept = numpyro.sample("intercept", dist.Normal(0.0, 2.0))
    sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))
    nu = numpyro.sample("nu", dist.Gamma(2.0, 0.1))
    mu = intercept + x @ beta
    numpyro.sample("obs", dist.StudentT(nu, mu, sigma), obs=y)


def _fit_predict(
    train: pd.DataFrame, test: pd.DataFrame, feats: list[str], seed: int = 0
) -> np.ndarray:
    """Return posterior-predictive samples (n_samples, n_test)."""
    med = _train_medians(train, feats)
    x_tr = jnp.asarray(_design(train, feats, med))
    y_tr = jnp.asarray(train["race_deficit"].to_numpy())
    x_te = jnp.asarray(_design(test, feats, med))

    mcmc = MCMC(
        NUTS(_model),
        num_warmup=500,
        num_samples=500,
        num_chains=2,
        chain_method="sequential",
        progress_bar=False,
    )
    mcmc.run(jax.random.PRNGKey(seed), x_tr, y=y_tr)
    pred = Predictive(_model, mcmc.get_samples())(
        jax.random.PRNGKey(seed + 1), x_te
    )["obs"]
    return np.asarray(pred)


def _crps(pred: np.ndarray, y: np.ndarray) -> np.ndarray:
    term1 = np.abs(pred - y[None, :]).mean(axis=0)
    idx = np.random.default_rng(0).permutation(pred.shape[0])
    term2 = 0.5 * np.abs(pred - pred[idx]).mean(axis=0)
    return term1 - term2


def _metrics(pred: np.ndarray, test: pd.DataFrame) -> dict:
    y = test["race_deficit"].to_numpy()
    lo90, hi90 = np.percentile(pred, [5, 95], axis=0)
    lo50, hi50 = np.percentile(pred, [25, 75], axis=0)
    med = np.median(pred, axis=0)
    per_event = test.assign(pred=med).groupby(["year", "round"])
    rhos = [
        spearmanr(g["pred"], g["race_deficit"]).statistic
        for _, g in per_event
        if len(g) >= 5 and g["pred"].nunique() > 1
    ]
    return {
        "n": len(y),
        "crps": float(_crps(pred, y).mean()),
        "mae": float(np.abs(med - y).mean()),
        "coverage50": float(((y >= lo50) & (y <= hi50)).mean()),
        "coverage90": float(((y >= lo90) & (y <= hi90)).mean()),
        "spearman_mean": float(np.nanmean(rhos)) if rhos else None,
    }


def _paired_event_bootstrap(
    test: pd.DataFrame, crps_a: np.ndarray, crps_b: np.ndarray, n_boot: int = 2000
) -> dict:
    d = test.assign(ca=crps_a, cb=crps_b)
    events = [g for _, g in d.groupby(["year", "round"])]
    rng = np.random.default_rng(123)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, len(events), len(events))
        s = pd.concat([events[j] for j in idx])
        diffs[i] = s["ca"].mean() - s["cb"].mean()
    return {
        "crps_diff_mean": float(diffs.mean()),
        "ci90": [float(np.percentile(diffs, 5)), float(np.percentile(diffs, 95))],
        "p_a_better": float((diffs < 0).mean()),
    }


def run_h1_evaluation(out_dir: Path) -> dict:
    df = build_weekend_features()
    df = df[~df["is_wet_session"].fillna(False)]  # dry-race core scope
    train = df[df["year"].isin(TRAIN_YEARS)]
    val = df[df["year"] == VAL_YEAR].reset_index(drop=True)

    results: dict = {"train_rows": len(train), "val_rows": len(val)}
    crps_rows: dict[str, np.ndarray] = {}
    for name, feats in VARIANTS.items():
        pred = _fit_predict(train, val, feats)
        results[name] = _metrics(pred, val)
        crps_rows[name] = _crps(pred, val["race_deficit"].to_numpy())

    results["h1_full_vs_quali"] = _paired_event_bootstrap(
        val, crps_rows["full"], crps_rows["quali_only"]
    )
    results["h1_full_vs_grid"] = _paired_event_bootstrap(
        val, crps_rows["full"], crps_rows["grid_only"]
    )

    # leave-one-circuit-out over training years (full variant)
    loco = []
    for circuit in sorted(train["event_name"].unique()):
        tr = train[train["event_name"] != circuit]
        te = train[train["event_name"] == circuit].reset_index(drop=True)
        if len(te) < 20:
            continue
        pred = _fit_predict(tr, te, VARIANTS["full"])
        m = _metrics(pred, te)
        m["circuit"] = circuit
        loco.append(m)
    results["loco_full"] = {
        "n_circuits": len(loco),
        "crps_mean": float(np.mean([m["crps"] for m in loco])),
        "coverage90_mean": float(np.mean([m["coverage90"] for m in loco])),
        "coverage90_min": float(np.min([m["coverage90"] for m in loco])),
        "per_circuit": loco,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "h1_evaluation.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    out = ARTIFACT_DIR / "pace_models" / "weekend_prior_v1"
    res = run_h1_evaluation(out)
    slim = {k: v for k, v in res.items() if k != "loco_full"}
    slim["loco_full"] = {
        k: v for k, v in res["loco_full"].items() if k != "per_circuit"
    }
    print(json.dumps(slim, indent=2))
