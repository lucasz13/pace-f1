"""Monte-Carlo evaluation of candidate strategies under common random numbers.

Every planner in this package scores plans through `evaluate_plans`, which
simulates each candidate against the SAME set of `ScenarioRandomness` objects.
That is the whole point: with the latent world held fixed, the difference
between two plans is attributable to the plans themselves rather than to sampling
noise, which is what makes a strategy frontier — and later a decision regret —
mean anything (README §10.3).

Scores are reported as a distribution, never as a single number, per README §11.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pace_f1.sim.rng import ScenarioRandomness
from pace_f1.sim.scalar_engine import legal_strategy
from pace_f1.sim.state import RaceInputs, Strategy, points_for_position
from pace_f1.sim.vector_engine import simulate_races

PODIUM = 3
POINTS = 10


@dataclass
class PlanEvaluation:
    """Outcome distribution for one candidate plan, for one focal driver."""

    driver_id: str
    strategy: Strategy
    n_scenarios: int
    legal: bool
    mean_position: float
    median_position: float
    p10_position: float
    p90_position: float
    win_prob: float
    podium_prob: float
    points_prob: float
    mean_points: float
    downside_position: float  # worst decile over all scenarios (DNF-dominated)
    downside_finished: float  # worst decile among scenarios the car finished
    finish_rate: float
    mean_stops: float
    positions: np.ndarray = field(repr=False, default_factory=lambda: np.empty(0))

    @property
    def n_stops(self) -> int:
        return len(self.strategy.stops)

    def summary(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "positions"}
        d["stops"] = list(self.strategy.stops)
        d["strategy"] = self._label()
        d["n_stops"] = self.n_stops
        return d

    def _label(self) -> str:
        if not self.strategy.stops:
            return "no stop"
        return " ".join(f"L{lap}->{comp[0]}" for lap, comp in self.strategy.stops)


def evaluate_plans(
    race: RaceInputs,
    base_strategies: dict[str, Strategy],
    focal: str,
    plans: list[Strategy],
    scenarios: list[ScenarioRandomness],
) -> list[PlanEvaluation]:
    """Score each plan for `focal`, holding every rival's plan and the world fixed."""
    if focal not in [c.driver_id for c in race.cars]:
        raise ValueError(f"{focal} is not in this race")
    car = next(c for c in race.cars if c.driver_id == focal)
    idx = [c.driver_id for c in race.cars].index(focal)

    out: list[PlanEvaluation] = []
    for plan in plans:
        strategies = dict(base_strategies)
        strategies[focal] = plan
        res = simulate_races(race, strategies, scenarios)
        pos = res.finish_position[:, idx].astype(float)
        pts = np.array([points_for_position(int(p)) for p in pos])
        worst_decile = np.quantile(pos, 0.9)
        # A retired car is classified last, and the retirement hazard does not
        # depend on the plan — so the unconditional tail is ~P19 for EVERY plan
        # and is useless as a risk axis. Conditioning on finishing makes the
        # tail measure strategy risk (bad pit timing, traffic) instead.
        finished = ~res.retired[:, idx]
        if finished.any():
            fin = pos[finished]
            fq = np.quantile(fin, 0.9)
            downside_fin = float(fin[fin >= fq].mean())
        else:
            downside_fin = float("nan")
        out.append(
            PlanEvaluation(
                driver_id=focal,
                strategy=plan,
                n_scenarios=len(scenarios),
                legal=legal_strategy(race, car, plan),
                mean_position=float(pos.mean()),
                median_position=float(np.median(pos)),
                p10_position=float(np.quantile(pos, 0.1)),
                p90_position=float(worst_decile),
                win_prob=float((pos == 1).mean()),
                podium_prob=float((pos <= PODIUM).mean()),
                points_prob=float((pos <= POINTS).mean()),
                mean_points=float(pts.mean()),
                downside_position=float(pos[pos >= worst_decile].mean()),
                downside_finished=downside_fin,
                finish_rate=float(finished.mean()),
                mean_stops=float(res.n_stops[:, idx].mean()),
                positions=pos,
            )
        )
    return out


def pareto_frontier(
    evals: list[PlanEvaluation], upside: str = "risk"
) -> list[PlanEvaluation]:
    """Non-dominated plans on one of two genuine strategy trade-offs.

    `upside="risk"`: expected position against the worst-decile position AMONG
    FINISHES (both lower better) — how much a plan risks when it goes wrong.

    `upside="points"` / `"win"`: expected position against the probability of
    scoring / winning. These conflict in practice: the plan with the best mean
    is often not the plan that maximises the upside tail, because covering a
    rival costs expected position to buy a shot at a better result.

    Reporting only the best mean would hide exactly the choice a strategist is
    making, which is why the frontier is reported rather than a single plan.
    """
    live = [e for e in evals if e.legal]
    if upside == "risk":
        key = lambda e: (e.mean_position, e.downside_finished)
        better = lambda a, b: a <= b
    elif upside in ("points", "win"):
        prob = (lambda e: e.points_prob) if upside == "points" else (lambda e: e.win_prob)
        key = lambda e: (e.mean_position, -prob(e))
        better = lambda a, b: a <= b
    else:
        raise ValueError(f"unknown upside {upside!r}")

    front = []
    for e in live:
        ke = key(e)
        dominated = any(
            all(better(k, j) for k, j in zip(key(o), ke)) and key(o) != ke
            for o in live
        )
        if not dominated:
            front.append(e)
    return sorted(front, key=lambda e: e.mean_position)


def screen_and_refine(
    race: RaceInputs,
    base_strategies: dict[str, Strategy],
    focal: str,
    plans: list[Strategy],
    screen_scenarios: list[ScenarioRandomness],
    refine_scenarios: list[ScenarioRandomness],
    keep: int = 80,
) -> tuple[list[PlanEvaluation], dict]:
    """Cheap pass over every plan, then an accurate pass over the survivors.

    Evaluation cost is dominated by per-call overhead that does not scale with
    the scenario count (74 ms at 20 scenarios, 148 ms at 200), so extra
    scenarios are nearly free while extra plans are not. Screening the whole
    space coarsely and re-scoring only the leaders is therefore much cheaper
    than one accurate pass, at the cost of possibly dropping a plan whose true
    rank is better than its noisy screen rank. `keep` is deliberately generous
    for that reason, and the returned report records the bound.
    """
    screened = evaluate_plans(race, base_strategies, focal, plans, screen_scenarios)
    legal = [e for e in screened if e.legal]
    ranked = sorted(legal, key=lambda e: e.mean_position)
    survivors = [e.strategy for e in ranked[:keep]]
    refined = evaluate_plans(race, base_strategies, focal, survivors, refine_scenarios)
    report = {
        "plans_screened": len(plans),
        "legal_after_screen": len(legal),
        "screen_scenarios": len(screen_scenarios),
        "refined": len(refined),
        "refine_scenarios": len(refine_scenarios),
        "screen_rank_cutoff_mean_position": (
            float(ranked[keep - 1].mean_position) if len(ranked) >= keep else None
        ),
    }
    return sorted(refined, key=lambda e: e.mean_position), report
