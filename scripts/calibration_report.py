"""Calibration report card for the review's simulator (related-work gap G1).

    python scripts/calibration_report.py --year 2024 [--worlds 500]

For every dry race, at 25%, 50% and 75% of the distance, the live snapshot model
(fitted on laps before the decision, as the review uses it) replays the rest of
the race from the real state with every team's real strategy. Each car's
simulated finishing positions are scored against the real classification:

* Brier score and expected calibration error (ECE, 10 bins) for "wins",
  "podium" and "scores points";
* rank correlation of the median simulated order with the real order;
* mean absolute error of the median finishing position.

Real strategies are hindsight for the rivals' choices, so this measures the
simulator's race dynamics (pace, wear, passing, stops, neutralisations), not the
behaviour model. Writes artifacts/simulator/calibration_<year>.json and .md.
"""

from __future__ import annotations

import argparse
import json
import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from pace_f1.settings import ARTIFACT_DIR, SILVER_DIR

FRACTIONS = (0.25, 0.5, 0.75)
EVENTS = {"win": 1, "podium": 3, "points": 10}


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def main() -> None:
    from pace_f1.review.oracle import decision_world, race_context, start_state, world_set
    from pace_f1.review.policy import load_policy
    from pace_f1.sim.vector_engine import simulate_races

    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2024)
    ap.add_argument("--worlds", type=int, default=500)
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    pol = load_policy(a.year)
    sess = pd.read_parquet(SILVER_DIR / "sessions.parquet").query("session_id == 'R' and year == @a.year")
    res = pd.read_parquet(SILVER_DIR / "results.parquet").query("session_id == 'R' and year == @a.year")
    rows, per_race = [], []
    for rnd in sorted(sess["round"]):
        try:
            ctx = race_context(a.year, int(rnd), pol)
        except ValueError:                       # wet: no dry season model
            continue
        real = res[res["round"] == rnd].set_index("driver_id").finish_position
        T = ctx.race.total_laps
        for f in FRACTIONS:
            lap = max(2, int(round(f * T)))
            dw = decision_world(ctx, lap)
            snap = dw.models["snapshot"]
            ws = world_set(snap, a.worlds, f"calib_{a.year}_{rnd}_{lap}")
            out = simulate_races(snap, ctx.real, ws.scen, start_state=start_state(dw, ws))
            ids = list(out.drivers)
            pos = out.finish_position                                   # (S, N)
            common = [d for d in ids if d in real.index and pd.notna(real[d])]
            med = {d: float(np.median(pos[:, ids.index(d)])) for d in common}
            per_race.append({"round": int(rnd), "event": ctx.event_name, "fraction": f, "lap": lap,
                             "spearman": float(spearmanr([med[d] for d in common], [real[d] for d in common]).statistic),
                             "mae": float(np.mean([abs(med[d] - real[d]) for d in common]))})
            for d in common:
                k = ids.index(d)
                rows.append({"round": int(rnd), "fraction": f, "driver": d, "real": int(real[d]),
                             **{f"p_{e}": float((pos[:, k] <= cut).mean()) for e, cut in EVENTS.items()}})
        print(f"R{rnd:02d} {ctx.event_name[:22]:22} " + " ".join(
            f"{r['fraction']:.2f}: rho {r['spearman']:.2f}" for r in per_race if r["round"] == rnd), flush=True)
    df, pr = pd.DataFrame(rows), pd.DataFrame(per_race)
    summary = {"year": a.year, "worlds": a.worlds, "races": int(pr["round"].nunique()), "by_fraction": {}}
    md = [f"# Simulator calibration, {a.year} (live snapshot model, real strategies)", "",
          f"{summary['races']} dry races, {a.worlds} simulated worlds per decision point.", "",
          "| distance | Spearman | finish MAE | " + " | ".join(f"Brier {e} | ECE {e}" for e in EVENTS) + " |",
          "| --- | --- | --- | " + " | ".join("--- | ---" for _ in EVENTS) + " |"]
    for f in FRACTIONS:
        d, p = df[df.fraction == f], pr[pr.fraction == f]
        row = {"spearman": float(p.spearman.mean()), "mae": float(p.mae.mean())}
        for e, cut in EVENTS.items():
            y = (d.real <= cut).to_numpy(float)
            row[f"brier_{e}"] = float(np.mean((d[f"p_{e}"] - y) ** 2))
            row[f"ece_{e}"] = ece(d[f"p_{e}"].to_numpy(), y)
        summary["by_fraction"][str(f)] = row
        md.append(f"| {int(f * 100)}% | {row['spearman']:.3f} | {row['mae']:.2f} | " + " | ".join(
            f"{row[f'brier_{e}']:.4f} | {row[f'ece_{e}']:.3f}" for e in EVENTS) + " |")
    out = ARTIFACT_DIR / "simulator"
    (out / f"calibration_{a.year}.json").write_text(json.dumps(summary, indent=1))
    (out / f"calibration_{a.year}.md").write_text("\n".join(md), encoding="utf-8")
    df.to_parquet(out / f"calibration_{a.year}_cars.parquet", index=False)
    print("\n".join(md))


if __name__ == "__main__":
    main()
