"""Evidence cards: the honest-evaluation mode (FRAMEWORK_v4 §1.3, D-61…D-66).

A *claim* is "car D in race R would have finished better on plan P than on the
plan it ran". `evaluate_claim` runs every check this project has validated and
reports each one, so a reader sees what the claim survives and what it does not.
It never returns a bare verdict.

Checks, and the decision each came from:

* noise          paired loss on fresh CRN worlds, 95% interval vs margin m (D-61)
* parameters     sign under SC hazard / pit discount / overtaking / dirty air (D-61)
* tyre model     sign under both pace models, v2 and monotone v3 (D-66)
* tyre support   every alternative stint within the race's observed support (D-63)
* rules          fastest-lap stop, incident stops, early green-flag stop,
                 SC-reactive stop, degenerate alternative (D-64); race-control
                 penalties, spins, collisions, damage flags naming the car (D-68)
* behaviour      how typical each plan's first differing call was for a
                 professional team in that state (predict mode, D-62)

Verdicts, in priority order: ``explained`` (a rule identifies a confound),
``within noise``, ``model-dependent`` (flips with tyre model or parameters),
``beyond data`` (needs tyre wear the race never showed), ``supported``.
"""

from __future__ import annotations

import dataclasses
import json
import zlib
from dataclasses import dataclass, field

import numpy as np

from pace_f1.sim.state import Strategy

MARGIN = 0.39          # 95th pct |loss| between identical plans, 1,024 worlds (D-61)
FL_SEASONS = range(2019, 2025)

PARAM_VARIANTS = {
    "sc_hazard_x0.5": lambda r: dataclasses.replace(r, sc_prob_per_lap=r.sc_prob_per_lap * 0.5),
    "sc_hazard_x2": lambda r: dataclasses.replace(r, sc_prob_per_lap=min(r.sc_prob_per_lap * 2, 0.5)),
    "sc_discount_0.35": lambda r: dataclasses.replace(r, sc_pit_discount=0.35),
    "sc_discount_0.65": lambda r: dataclasses.replace(r, sc_pit_discount=0.65),
    "overtake_x0.5": lambda r: dataclasses.replace(r, overtake_base_prob=r.overtake_base_prob * 0.5),
    "overtake_x2": lambda r: dataclasses.replace(r, overtake_base_prob=r.overtake_base_prob * 2),
    "dirty_air_x0.5": lambda r: dataclasses.replace(r, dirty_air_penalty_s=r.dirty_air_penalty_s * 0.5),
    "dirty_air_x2": lambda r: dataclasses.replace(r, dirty_air_penalty_s=r.dirty_air_penalty_s * 2),
}


@dataclass
class EvidenceCard:
    event_id: str
    driver_id: str
    real_plan: list
    alt_plan: list
    verdict: str
    loss: float                      # positions the real plan lost vs the alternative
    ci95: tuple[float, float]
    checks: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=1, default=float)

    def to_markdown(self) -> str:
        ok = {True: "pass", False: "FAIL", None: "n/a"}
        lines = [f"### {self.event_id} {self.driver_id}: verdict **{self.verdict}**",
                 f"real plan {self.real_plan} vs alternative {self.alt_plan}",
                 f"real plan loses {self.loss:+.2f} positions "
                 f"(95% CI {self.ci95[0]:+.2f} to {self.ci95[1]:+.2f}; "
                 "positive = the alternative is better)", "",
                 "| check | result | detail |", "| --- | --- | --- |"]
        for k, v in self.checks.items():
            lines.append(f"| {k} | {ok.get(v.get('pass'), v.get('pass'))} | {v.get('detail', '')} |")
        lines += [""] + [f"- {n}" for n in self.notes]
        return "\n".join(lines)


def _plan(stops) -> Strategy:
    return Strategy(stops=tuple((int(l), c) for l, c in stops))


def _stints(race, car, plan: Strategy):
    laps = [0] + [l for l, _ in plan.stops] + [race.total_laps]
    comps = [car.start_compound] + [c for _, c in plan.stops]
    return [(c, laps[i + 1] - laps[i]) for i, c in enumerate(comps)]


def _paired(race, field_, focal, own, alt, scen):
    from pace_f1.sim.vector_engine import simulate_races
    i = [c.driver_id for c in race.cars].index(focal)
    a = simulate_races(race, {**field_, focal: own}, scen).finish_position[:, i].astype(float)
    b = simulate_races(race, {**field_, focal: alt}, scen).finish_position[:, i].astype(float)
    return a - b


def _race(year: int, rnd: int, version: str):
    from pace_f1.sim.inputs import actual_strategies, build_race_inputs
    race = build_race_inputs(year, rnd, version=version)
    strat = actual_strategies(year, rnd)
    for d in [c.driver_id for c in race.cars]:
        strat.setdefault(d, next(iter(strat.values())))
    return race, strat


def _neutralised_laps(event_id: str, driver_id: str) -> set[int]:
    import pandas as pd

    from pace_f1.settings import ARTIFACT_DIR
    X = pd.read_parquet(ARTIFACT_DIR / "reports" / "decisions_2018_2025.parquet",
                        columns=["event_id", "driver_id", "lap", "sc_now", "vsc_now"],
                        filters=[("event_id", "==", event_id), ("driver_id", "==", driver_id)])
    return set(X.lap[(X.sc_now + X.vsc_now) > 0])


RC_SERIOUS = {"stop-go or drive-through": r"STOP/GO|STOP AND GO|DRIVE THROUGH",
              "spin": r"SPUN", "collision": r"COLLISION|CONTACT|CAUSING",
              "damage flag": r"BLACK AND ORANGE"}


def _race_control_incidents(event_id: str, driver_id: str) -> dict[str, list[int]]:
    """Official race-control messages naming the car (D-68): penalties served in
    the pit lane, spins, collisions, black-and-orange flags, by lap."""
    import pandas as pd

    from pace_f1.settings import SILVER_DIR
    year, rnd = (int(x) for x in event_id.split("_"))
    rc = pd.read_parquet(SILVER_DIR / "race_control.parquet",
                         filters=[("year", "==", year), ("round", "==", rnd), ("session_id", "==", "R")])
    x = rc[rc.message.str.contains(rf"\({driver_id}\)", regex=True, na=False)]
    out = {}
    for k, pat in RC_SERIOUS.items():
        h = x[x.message.str.contains(pat, regex=True, na=False)]
        if len(h):
            out[k] = sorted(set(h.lap.dropna().astype(int)))
    return out


def _behaviour_check(event_id, driver_id, real: Strategy, alt: Strategy) -> dict:
    """P(team pits) at the first lap where the plans' pit calls differ, from a
    pit-timing model trained only on seasons before this race."""
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier

    from pace_f1.behaviour.dataset import FEATURES, add_circuit_prior
    from pace_f1.settings import ARTIFACT_DIR

    D = pd.read_parquet(ARTIFACT_DIR / "reports" / "decisions_2018_2025.parquet")
    year = int(event_id[:4])
    hist = D[D.year < year]
    if hist.year.nunique() < 2:
        return {"pass": None, "detail": "too few earlier seasons to train the behaviour model"}
    E = D[(D.event_id == event_id) & (D.driver_id == driver_id)].copy()
    rl, al = {l for l, _ in real.stops}, {l for l, _ in alt.stops}
    diff = sorted(rl ^ al)
    if not diff or E.empty:
        return {"pass": None, "detail": "plans do not differ in timing, or no decision rows"}
    k = diff[0]
    row = E[E.lap == k]
    if row.empty:
        return {"pass": None, "detail": f"no decision row at lap {k}"}
    train = hist.copy()
    parts = [add_circuit_prior(g, hist[hist.year < y]) if (hist.year < y).any()
             else pd.Series(g.pit.mean(), index=g.index) for y, g in train.groupby("year")]
    train["circuit_prior"] = pd.concat(parts)
    row = row.assign(circuit_prior=add_circuit_prior(row, hist).to_numpy())
    m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31,
                                       min_samples_leaf=100, l2_regularization=1.0,
                                       early_stopping=True, random_state=0)
    m.fit(train[FEATURES], train.pit)
    p = float(m.predict_proba(row[FEATURES])[0, 1])
    real_pits, alt_pits = k in rl, k in al
    return {"pass": None, "lap": k, "p_pit": p, "real_pits": real_pits, "alt_pits": alt_pits,
            "detail": (f"lap {k}: real plan {'pits' if real_pits else 'stays out'}, alternative "
                       f"{'pits' if alt_pits else 'stays out'}; a professional team pits here "
                       f"with probability {p:.2f}")}


def evaluate_claim(event_id: str, driver_id: str, alt_stops, worlds: int = 1024,
                   margin: float = MARGIN, behaviour: bool = True) -> EvidenceCard:
    """Run every check on the claim that `alt_stops` would have beaten the real plan."""
    from pace_f1.sim.inputs import tyre_support
    from pace_f1.sim.rng import make_scenarios

    year, rnd = (int(x) for x in event_id.split("_"))
    race, strat = _race(year, rnd, "v2")
    car = next((c for c in race.cars if c.driver_id == driver_id), None)
    if car is None:
        raise ValueError(f"{driver_id} not in {event_id}")
    real, alt = strat[driver_id], _plan(alt_stops)
    seed = zlib.crc32(f"{event_id}|{driver_id}|{alt.stops}".encode())
    scen = make_scenarios(worlds, len(race.cars), race.total_laps, seed=seed)
    checks, notes = {}, []

    # noise
    x = _paired(race, strat, driver_id, real, alt, scen)
    loss, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
    lo, hi = loss - 1.96 * se, loss + 1.96 * se
    checks["noise"] = {"pass": bool(lo > margin), "loss": loss, "se": se,
                       "detail": f"lower bound {lo:+.2f} vs margin {margin}"}

    # parameters
    par = {k: float(_paired(fn(race), strat, driver_id, real, alt, scen).mean())
           for k, fn in PARAM_VARIANTS.items()}
    flips = [k for k, v in par.items() if np.sign(v) != np.sign(loss)]
    checks["parameters"] = {"pass": not flips, "losses": par,
                            "detail": "sign stable" if not flips else f"flips under {flips}"}

    # tyre model
    tm = {"v2": loss}
    try:
        r3, s3 = _race(year, rnd, "v3")
        x3 = _paired(r3, s3, driver_id, s3[driver_id], alt, scen)
        tm["v3"] = float(x3.mean())
        lo3 = tm["v3"] - 1.96 * float(x3.std(ddof=1) / np.sqrt(len(x3)))
        # D-66: the claim must clear the noise margin under EVERY tyre model
        checks["tyre_model"] = {"pass": bool(lo3 > margin), "losses": tm,
                                "detail": f"v2 {tm['v2']:+.2f}, v3 {tm['v3']:+.2f} "
                                          f"(v3 lower bound {lo3:+.2f} vs margin {margin})"}
    except FileNotFoundError:
        checks["tyre_model"] = {"pass": None, "detail": "no v3 pace fit for this season"}

    # tyre support
    cap = tyre_support(race, strat)
    over = [(c, n, cap[c]) for c, n in _stints(race, car, alt) if n > cap[c]]
    checks["tyre_support"] = {"pass": not over,
                              "detail": "within observed stints" if not over else
                              "; ".join(f"{n} laps on {c} (race max {m})" for c, n, m in over)}

    # rules
    rl = [l for l, _ in real.stops]
    al = [0] + [l for l, _ in alt.stops] + [race.total_laps]
    neut = _neutralised_laps(event_id, driver_id)
    fired = []
    if year in FL_SEASONS and rl and race.total_laps - rl[-1] <= 5:
        fired.append("real final stop in the last 5 laps (fastest-lap point)")
    if any(b - a <= 2 for a, b in zip(rl, rl[1:])):
        fired.append("real stops <= 2 laps apart (incident or penalty)")
    if any(l <= 5 and l not in neut for l in rl):
        fired.append("real stop on lap <= 5 under green (likely damage)")
    if any(l in neut for l in rl):
        fired.append("real stop under SC/VSC: plan-level worlds randomise the safety car")
    if any(al[i + 1] - al[i] <= 2 for i in range(1, len(al) - 1)):
        fired.append("alternative has a stint of <= 2 laps")
    for k, laps in _race_control_incidents(event_id, driver_id).items():
        fired.append(f"race control: {k} (lap {', '.join(map(str, laps))})")
    checks["rules"] = {"pass": not fired, "fired": fired,
                       "detail": "none fired" if not fired else "; ".join(fired)}

    if behaviour:
        checks["behaviour"] = _behaviour_check(event_id, driver_id, real, alt)

    if fired:
        verdict = "explained"
    elif not checks["noise"]["pass"]:
        verdict = "within noise"
    elif checks["tyre_model"]["pass"] is False or not checks["parameters"]["pass"]:
        verdict = "model-dependent"
    elif not checks["tyre_support"]["pass"]:
        verdict = "beyond data"
    else:
        verdict = "supported"
    notes.append("All outcomes are simulated; 'supported' means the claim survives every "
                 "check here, not that it is true.")
    notes.append("Not checked: equilibrium fields (needs S1.2 profiles) and field consensus "
                 "(needs the race-level screen); see sentinel_gonogo.py.")
    return EvidenceCard(event_id, driver_id, [list(s) for s in real.stops],
                        [list(s) for s in alt.stops], verdict, loss, (lo, hi), checks, notes)
