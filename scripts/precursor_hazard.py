"""Fit the precursor-conditioned neutralisation hazard (v5 plan §2.1b, D-71).

    python scripts/precursor_hazard.py

Train 2018-2023, choose pooled vs by-kind on 2024 (dev) Brier at 60 s. The test
seasons (2025, 2026 R1-11) are not scored here; their calibration check runs
with the S3 test pass. Writes artifacts/precursor/{events.parquet, hazard.json}.
"""

from __future__ import annotations

import json

import pandas as pd

from pace_f1.analysis import precursor as P
from pace_f1.data.sealed import assert_unsealed
from pace_f1.settings import ARTIFACT_DIR, SILVER_DIR

TRAIN, DEV = range(2018, 2024), (2024,)


def main() -> None:
    rc = pd.read_parquet(SILVER_DIR / "race_control.parquet")
    st = pd.read_parquet(SILVER_DIR / "track_status_stream.parquet")
    laps = pd.read_parquet(SILVER_DIR / "laps.parquet", columns=[
        "year", "round", "session_id", "lap_number", "lap_start_session_s", "lap_end_session_s"])
    for name, df in (("race_control", rc), ("track_status", st), ("laps", laps)):
        assert_unsealed(df, name)

    off = P.rc_clock_offsets(rc, st, laps)
    ev = P.precursor_events(st, rc, off, laps)
    train, dev = ev[ev.year.isin(TRAIN)], ev[ev.year.isin(DEV)]

    pooled = P.hazard_table(train)
    by_kind = P.hazard_table(train, by="kind")
    base = P.base_rate(st[st.year.isin(TRAIN)], laps)
    choice = P.choose_model(train, dev)
    dev_obs = P.hazard_table(dev)
    dev_kind = P.hazard_table(dev, by="kind")

    out_dir = ARTIFACT_DIR / "precursor"
    out_dir.mkdir(parents=True, exist_ok=True)
    ev.to_parquet(out_dir / "events.parquet", index=False)
    payload = {
        "train_years": list(TRAIN), "dev_years": list(DEV),
        "clock": {"races": len(off), "median_spread_s": float(off.spread_s.median()),
                  "races_spread_gt_5s": int((off.spread_s > 5).sum())},
        "n_events": {"train": len(train), "dev": len(dev)},
        "kinds_train": train.kind.value_counts().to_dict(),
        "pooled": pooled.to_dict("records"), "by_kind": by_kind.to_dict("records"),
        "base_rate": base.to_dict("records"), "choice": choice,
        "dev_observed": dev_obs.to_dict("records"),
        "next_kind_train": train.dropna(subset=["next_kind"]).query("secs_to_neutral <= 60")
                                .next_kind.value_counts().to_dict(),
        "lag_quantiles_train_s": train.query("secs_to_neutral <= 120").secs_to_neutral
                                      .quantile([.25, .5, .75]).round(1).tolist(),
    }
    (out_dir / "hazard.json").write_text(json.dumps(payload, indent=2, default=float))

    pd.set_option("display.width", 160)
    print(f"clock: {len(off)} races, median anchor spread {off.spread_s.median():.2f} s, "
          f"{(off.spread_s > 5).sum()} > 5 s")
    print(f"events: train {len(train)}, dev {len(dev)}; train kinds {payload['kinds_train']}")
    tab = pooled[["horizon_s", "n", "p", "lo", "hi"]].merge(
        base[["horizon_s", "p"]].rename(columns={"p": "base"}), on="horizon_s").merge(
        dev_obs[["horizon_s", "n", "p"]].rename(columns={"n": "dev_n", "p": "dev_p"}), on="horizon_s")
    tab["lift"] = tab.p / tab.base
    print("\npooled, train vs random green instant, and dev observed:")
    print(tab.round(3).to_string(index=False))
    print("\nby kind (train | dev), 60 s:")
    k = by_kind[by_kind.horizon_s == 60][["group", "n", "p", "lo", "hi"]].merge(
        dev_kind[dev_kind.horizon_s == 60][["group", "n", "p"]], on="group", suffixes=("", "_dev"))
    print(k.round(3).to_string(index=False))
    print(f"\nmodel choice on dev Brier @60 s: {choice}")
    print(f"next kind within 60 s (train): {payload['next_kind_train']}; "
          f"lag quartiles (<=120 s): {payload['lag_quantiles_train_s']}")


if __name__ == "__main__":
    main()
