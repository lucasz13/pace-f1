"""Hierarchical Bayesian race-pace and tyre-degradation model (Stage 1, v1).

Observation: valid dry race laps, expressed as % delta to the event's median
clean lap (removes circuit scale). Structure:

    y = pace(event, driver) + base(event, compound) + deg(event, compound) * age
        + lapfrac(event) * race_fraction + StudentT noise

- MEDIUM is the reference compound (base = 0).
- deg and base are partially pooled toward global per-compound means, so
  sparse events borrow strength.
- lapfrac absorbs the net fuel-burn + track-evolution trend (fuel fraction and
  race fraction are perfectly collinear at lap granularity).
- Held-out evaluation: a random 20% of laps per event are masked during
  fitting; coverage/CRPS are computed on them from the posterior predictive.

v1 deliberately omits: weekend-prior integration, warm-up/cliff nonlinearity,
traffic and weather covariates, online filtering. Those extend this module.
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

from pace_f1.settings import ARTIFACT_DIR, SILVER_DIR

DRY = ["SOFT", "MEDIUM", "HARD"]
REF_COMPOUND = "MEDIUM"


def prepare_data(years: list[int], holdout_frac: float = 0.2, seed: int = 0) -> dict:
    laps = pd.read_parquet(SILVER_DIR / "laps_clean.parquet")
    sessions = pd.read_parquet(SILVER_DIR / "sessions.parquet")
    total = sessions[sessions["session_id"] == "R"].set_index(["year", "round"])[
        "total_laps"
    ]

    df = laps[
        (laps["session_id"] == "R")
        & laps["year"].isin(years)
        & laps["is_valid_for_pace"]
        & ~laps["is_wet_session"]
        & laps["compound"].isin(DRY)
        & laps["tyre_life"].notna()
    ].copy()

    df["event"] = df["year"].astype(str) + "_" + df["round"].astype(str)
    ev_median = df.groupby("event")["lap_time_s"].transform("median")
    df["y"] = (df["lap_time_s"] / ev_median - 1.0) * 100.0
    df["total_laps"] = df.set_index(["year", "round"]).index.map(total).values
    df = df[df["total_laps"].notna()]
    df["race_frac"] = (df["lap_number"] / df["total_laps"]).clip(0, 1)
    df["age10"] = (df["tyre_life"] - 1.0).clip(lower=0) / 10.0

    df["ev_idx"] = pd.factorize(df["event"])[0]
    df["drv_ev"] = df["event"] + "_" + df["driver_id"]
    df["de_idx"] = pd.factorize(df["drv_ev"])[0]
    df["c_idx"] = pd.Categorical(df["compound"], categories=DRY).codes
    df["ec_key"] = df["event"] + "_" + df["compound"]
    df["ec_idx"] = pd.factorize(df["ec_key"])[0]
    ec_rows = df.drop_duplicates("ec_idx").sort_values("ec_idx")
    ec_to_c = ec_rows["c_idx"].to_numpy()
    ec_to_ev = ec_rows["ev_idx"].to_numpy()

    rng = np.random.default_rng(seed)
    df["holdout"] = rng.random(len(df)) < holdout_frac

    return {
        "df": df,
        "n_event": df["ev_idx"].nunique(),
        "n_de": df["de_idx"].nunique(),
        "n_ec": df["ec_idx"].nunique(),
        "ec_to_c": ec_to_c,
        "ec_to_ev": ec_to_ev,
    }


def model(ev_idx, de_idx, ec_idx, ec_to_c, age10, race_frac, n_event, n_de, n_ec, y=None,
          ec_to_ev=None, monotone=False):
    """`monotone=True` (v3, D-65): wear is ordered SOFT >= MEDIUM >= HARD at every
    event. HARD's event rate is partially pooled as before; MEDIUM and SOFT add
    positive (log-normal, partially pooled) increments on top. The unconstrained
    form let each event-compound slope absorb stint placement and inverted the
    ordering in 73% of races."""
    ref = DRY.index(REF_COMPOUND)

    pace_de = numpyro.sample("pace_de", dist.Normal(0.0, 2.0).expand([n_de]))

    mu_base = numpyro.sample("mu_base", dist.Normal(0.0, 1.0).expand([len(DRY)]))
    sd_base = numpyro.sample("sd_base", dist.HalfNormal(0.5))
    z_base = numpyro.sample("z_base", dist.Normal(0.0, 1.0).expand([n_ec]))
    base_ec = mu_base[ec_to_c] + sd_base * z_base
    ref_mask = (ec_to_c == ref).astype(base_ec.dtype)
    # MEDIUM anchors the scale (traced-safe weighted mean, no boolean indexing)
    base_ec = base_ec - (base_ec * ref_mask).sum() / ref_mask.sum()

    if not monotone:
        mu_deg = numpyro.sample("mu_deg", dist.Normal(0.5, 0.5).expand([len(DRY)]))
        sd_deg = numpyro.sample("sd_deg", dist.HalfNormal(0.5))
        z_deg = numpyro.sample("z_deg", dist.Normal(0.0, 1.0).expand([n_ec]))
        deg_ec = mu_deg[ec_to_c] + sd_deg * z_deg
    else:
        hard, med, soft = DRY.index("HARD"), DRY.index("MEDIUM"), DRY.index("SOFT")
        mu_h = numpyro.sample("mu_deg_hard", dist.Normal(0.5, 0.5))
        sd_h = numpyro.sample("sd_deg", dist.HalfNormal(0.5))
        z_h = numpyro.sample("z_deg_hard", dist.Normal(0.0, 1.0).expand([n_event]))
        deg_h = mu_h + sd_h * z_h                                        # (n_event,)
        # log-increments: median step exp(-1.5) ~ 0.22 %/10 laps, wide enough
        # to reach zero or ~1 %/10 laps
        mu_li = numpyro.sample("mu_log_inc", dist.Normal(-1.5, 1.0).expand([2]))
        sd_li = numpyro.sample("sd_log_inc", dist.HalfNormal(0.7))
        z_li = numpyro.sample("z_log_inc", dist.Normal(0.0, 1.0).expand([n_event, 2]))
        inc = jnp.exp(mu_li[None, :] + sd_li * z_li)                     # (n_event, 2)
        deg_e = jnp.zeros((n_event, len(DRY)))
        deg_e = deg_e.at[:, hard].set(deg_h)
        deg_e = deg_e.at[:, med].set(deg_h + inc[:, 0])
        deg_e = deg_e.at[:, soft].set(deg_h + inc[:, 0] + inc[:, 1])
        deg_ec = deg_e[ec_to_ev, ec_to_c]
        # global per-compound means, the fallback for a compound an event lacks
        mu_inc = jnp.exp(mu_li + 0.5 * sd_li ** 2)
        mu_deg = jnp.zeros(len(DRY))
        mu_deg = mu_deg.at[hard].set(mu_h)
        mu_deg = mu_deg.at[med].set(mu_h + mu_inc[0])
        mu_deg = mu_deg.at[soft].set(mu_h + mu_inc[0] + mu_inc[1])
        numpyro.deterministic("mu_deg", mu_deg)

    mu_lf = numpyro.sample("mu_lf", dist.Normal(-1.0, 1.0))
    sd_lf = numpyro.sample("sd_lf", dist.HalfNormal(1.0))
    z_lf = numpyro.sample("z_lf", dist.Normal(0.0, 1.0).expand([n_event]))
    lapfrac_e = mu_lf + sd_lf * z_lf

    sigma_e = numpyro.sample("sigma_e", dist.HalfNormal(1.0).expand([n_event]))
    nu = numpyro.sample("nu", dist.Gamma(2.0, 0.1))

    mu = (
        pace_de[de_idx]
        + base_ec[ec_idx]
        + deg_ec[ec_idx] * age10
        + lapfrac_e[ev_idx] * race_frac
    )
    numpyro.deterministic("base_ec_c", base_ec)
    numpyro.deterministic("deg_ec_c", deg_ec)
    numpyro.sample("obs", dist.StudentT(nu, mu, sigma_e[ev_idx]), obs=y)


def _arrays(df: pd.DataFrame, mask: np.ndarray) -> dict:
    d = df[mask]
    return {
        "ev_idx": jnp.asarray(d["ev_idx"].to_numpy()),
        "de_idx": jnp.asarray(d["de_idx"].to_numpy()),
        "ec_idx": jnp.asarray(d["ec_idx"].to_numpy()),
        "age10": jnp.asarray(d["age10"].to_numpy(), dtype=jnp.float32),
        "race_frac": jnp.asarray(d["race_frac"].to_numpy(), dtype=jnp.float32),
    }


def fit_and_evaluate(
    years: list[int],
    num_warmup: int = 700,
    num_samples: int = 700,
    num_chains: int = 4,
    seed: int = 0,
    out_dir: Path | None = None,
    monotone: bool = False,
) -> dict:
    numpyro.set_host_device_count(num_chains)
    data = prepare_data(years, seed=seed)
    df = data["df"]
    train_mask = (~df["holdout"]).to_numpy()
    hold_mask = df["holdout"].to_numpy()

    static = {
        "ec_to_c": jnp.asarray(data["ec_to_c"]),
        "n_event": data["n_event"],
        "n_de": data["n_de"],
        "n_ec": data["n_ec"],
        "ec_to_ev": jnp.asarray(data["ec_to_ev"]),
        "monotone": monotone,
    }
    train = _arrays(df, train_mask)
    y_train = jnp.asarray(df.loc[train_mask, "y"].to_numpy(), dtype=jnp.float32)

    mcmc = MCMC(
        # depth cap bounds per-iteration cost; the 2018-2023 joint fit ran 27h+
        # without it (pathological tree depth), per-season fits take minutes
        NUTS(model, target_accept_prob=0.85, max_tree_depth=10),
        num_warmup=num_warmup,
        num_samples=num_samples,
        num_chains=num_chains,
        chain_method="sequential",
        progress_bar=False,
    )
    mcmc.run(jax.random.PRNGKey(seed), **train, **static, y=y_train)
    samples = mcmc.get_samples()

    # convergence diagnostics on core hyperparameters
    from numpyro.diagnostics import summary as nsummary

    grouped = mcmc.get_samples(group_by_chain=True)
    diag = nsummary(
        {k: grouped[k] for k in ("mu_base", "mu_deg", "mu_lf", "nu")}, prob=0.9
    )
    max_rhat = float(
        max(np.max(v["r_hat"]) for v in diag.values())
    )

    # posterior predictive on held-out laps
    hold = _arrays(df, hold_mask)
    y_hold = df.loc[hold_mask, "y"].to_numpy()
    pred = Predictive(model, samples)(
        jax.random.PRNGKey(seed + 1), **hold, **static, y=None
    )["obs"]
    pred = np.asarray(pred)

    lo90, hi90 = np.percentile(pred, [5, 95], axis=0)
    lo50, hi50 = np.percentile(pred, [25, 75], axis=0)
    coverage90 = float(((y_hold >= lo90) & (y_hold <= hi90)).mean())
    coverage50 = float(((y_hold >= lo50) & (y_hold <= hi50)).mean())
    mae = float(np.abs(np.median(pred, axis=0) - y_hold).mean())
    # sample-based CRPS
    n = pred.shape[0]
    term1 = np.abs(pred - y_hold[None, :]).mean(axis=0)
    idx = np.random.default_rng(0).permutation(n)
    term2 = 0.5 * np.abs(pred - pred[idx]).mean(axis=0)
    crps = float((term1 - term2).mean())

    result = {
        "years": years,
        "monotone": monotone,
        "n_laps_total": len(df),
        "n_train": int(train_mask.sum()),
        "n_holdout": int(hold_mask.sum()),
        "n_events": data["n_event"],
        "max_rhat_hyper": max_rhat,
        "holdout_mae_pct": mae,
        "holdout_crps_pct": crps,
        "holdout_coverage50": coverage50,
        "holdout_coverage90": coverage90,
        "mu_deg_mean_pct_per_10laps": {
            c: float(np.mean(samples["mu_deg"][:, i])) for i, c in enumerate(DRY)
        },
        "mu_base_mean_pct": {
            c: float(np.mean(samples["mu_base"][:, i])) for i, c in enumerate(DRY)
        },
        "mu_lapfrac_mean_pct": float(np.mean(samples["mu_lf"])),
        "nu_mean": float(np.mean(samples["nu"])),
    }

    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_dir / "posterior_samples.npz",
            **{k: np.asarray(v) for k, v in samples.items()},
        )
        df[["event", "driver_id", "de_idx", "ec_idx", "ev_idx"]].drop_duplicates().to_parquet(
            out_dir / "index_map.parquet", index=False
        )
        with open(out_dir / "metrics.json", "w") as f:
            json.dump(result, f, indent=2)
    return result


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--years", type=str, default="2023")
    p.add_argument("--warmup", type=int, default=700)
    p.add_argument("--samples", type=int, default=700)
    p.add_argument("--chains", type=int, default=4)
    p.add_argument("--out", type=str, default="")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--monotone", action="store_true",
                   help="v3: wear ordered SOFT >= MEDIUM >= HARD at every event (D-65)")
    args = p.parse_args()

    years = [int(y) for y in args.years.split(",")]
    out = Path(args.out) if args.out else ARTIFACT_DIR / "pace_models" / (
        "bayes_v1_" + "_".join(map(str, years))
    )
    res = fit_and_evaluate(
        years, num_warmup=args.warmup, num_samples=args.samples,
        num_chains=args.chains, seed=args.seed, out_dir=out, monotone=args.monotone,
    )
    print(json.dumps(res, indent=2))
