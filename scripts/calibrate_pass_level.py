"""Bisect the pass model's in-simulator level (D-94) so the simulator reproduces real
pass counts on 16 dry races from 2018-2023 (real strategies replayed, 80 worlds each).

    python scripts/calibrate_pass_level.py artifacts/simulator/pass_level.json
"""
import dataclasses, warnings, json
import numpy as np, pandas as pd
from pace_f1.settings import SILVER_DIR
from pace_f1.sim.inputs import actual_strategies, build_race_inputs, _position_change_table
from pace_f1.sim.pass_model import load, circuit_key
from pace_f1.sim.rng import make_scenarios
from pace_f1.sim.vector_engine import simulate_races
warnings.simplefilter("ignore")
m = load(2024)
tab = _position_change_table(); tab = tab[(tab.year <= 2023) & ~tab.is_wet & tab.passes.notna()]
pick = tab.sample(16, random_state=7)
pre = []
for _, r in pick.iterrows():
    try:
        race = build_race_inputs(int(r.year), int(r["round"]))
    except Exception:
        continue
    race = dataclasses.replace(race, pass_logit_base=m["intercept"] + m["circuits"].get(circuit_key(r.event_name), 0.0),
                               pass_logit_pace=m["pace"], pass_logit_prox=m["prox"])
    strat = actual_strategies(int(r.year), int(r["round"]))
    for c in race.cars: strat.setdefault(c.driver_id, next(iter(strat.values())))
    pre.append((race, strat, make_scenarios(80, len(race.cars), race.total_laps, seed=int(r["round"])), float(r.passes)))
target = float(np.mean([x[3] for x in pre]))
def sim(shift):
    return float(np.mean([simulate_races(dataclasses.replace(rc, pass_logit_base=rc.pass_logit_base + shift), st, sc).n_overtakes.mean()
                          for rc, st, sc, _ in pre]))
lo, hi = -4.0, 0.0
print(f"{len(pre)} races, real mean passes {target:.1f}; unshifted sim {sim(0.0):.1f}", flush=True)
for _ in range(10):
    mid = (lo + hi) / 2; v = sim(mid); print(f"shift {mid:+.3f}: {v:.1f}", flush=True)
    lo, hi = (mid, hi) if v < target else (lo, mid)
shift = (lo + hi) / 2
json.dump({"level_shift": shift, "target_passes": target, "n_races": len(pre), "achieved": sim(shift)}, open(__import__("sys").argv[1], "w"), indent=1)
print("done", shift)
