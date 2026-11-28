"""MCTS over pit strategies (README §11, step 5).

The tree searches the space the DP in `dynamic_programming.py` solves exactly,
but scores leaves with the FULL stochastic simulator — traffic, rivals, safety
cars, retirements — instead of the separable traffic-free approximation. That is
the point of using search here rather than DP: the objective is no longer
separable once track position matters.

**Granularity.** A node is a plan prefix and an action chooses the next stop
(lap, compound) or declares the plan finished, so the tree is at most
`max_stops + 1` deep with a wide root. Searching lap-by-lap instead would make
the tree 60+ levels deep with a full race simulation at every leaf, which buys
nothing: no real strategist re-decides on every lap, and the value of a plan
depends only on where the stops fall.

**Action masking is enforced in `legal_actions`,** per README §10.2 — never by
scoring an illegal plan and discarding it later.

**What the output is.** Not one pit lap: `SearchResult` carries the root's visit
distribution over first actions (a genuine distribution over openings) and the
most-visited path through the tree, which is a plan contingent on the decisions
already taken.

**What it is not.** Contingency here is on the deterministic decision state
(laps elapsed, compound, stops used), not on a realised safety car. A plan that
says "pit now IF a safety car appears" needs the engine to accept a policy
rather than a fixed plan; that is the next increment and is what the Gymnasium
environment in Gate E requires anyway.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from pace_f1.sim.rng import ScenarioRandomness
from pace_f1.sim.scalar_engine import legal_strategy
from pace_f1.sim.state import COMPOUNDS, CarInputs, RaceInputs, Strategy
from pace_f1.sim.vector_engine import simulate_races

FINISH = ("finish", None)


@dataclass
class Node:
    prefix: tuple[tuple[int, str], ...]
    terminal: bool = False
    visits: int = 0
    total_value: float = 0.0
    children: dict = field(default_factory=dict)
    untried: list = field(default_factory=list)

    @property
    def mean_value(self) -> float:
        return self.total_value / self.visits if self.visits else 0.0


@dataclass
class SearchResult:
    driver_id: str
    best_plan: Strategy
    best_mean_position: float
    root_action_distribution: list[dict]
    principal_variation: list[dict]
    iterations: int
    scenarios_per_eval: int
    unique_plans_evaluated: int
    nodes: int
    refined_candidates: int = 0
    refine_scenarios: int = 0

    def summary(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if k != "best_plan"}
        d["best_plan"] = list(self.best_plan.stops)
        return d


class StrategyMCTS:
    """UCT over plan prefixes, scored by batched CRN simulation."""

    def __init__(
        self,
        race: RaceInputs,
        base_strategies: dict[str, Strategy],
        focal: str,
        scenarios: list[ScenarioRandomness],
        max_stops: int = 3,
        min_stint: int = 5,
        lap_step: int = 2,
        batch: int = 24,
        c_uct: float = 1.2,
        widening: float = 2.0,
        seed: int = 0,
    ) -> None:
        self.race = race
        self.base = base_strategies
        self.focal = focal
        self.car: CarInputs = next(c for c in race.cars if c.driver_id == focal)
        self.idx = [c.driver_id for c in race.cars].index(focal)
        self.pool = scenarios
        self.max_stops = max_stops
        self.min_stint = min_stint
        self.lap_step = lap_step
        self.batch = min(batch, len(scenarios))
        self.c_uct = c_uct
        self.widening = widening
        self.rng = np.random.default_rng(seed)
        self.dry = [c for c in COMPOUNDS if c in race.deg_mean]
        self._cache: dict[tuple, tuple[float, int]] = {}
        self.root = Node(prefix=())
        self.root.untried = self.legal_actions(())

    # ---- rules -----------------------------------------------------------
    def _is_legal(self, prefix) -> bool:
        return legal_strategy(self.race, self.car, Strategy(stops=prefix))

    def _raw_actions(self, prefix: tuple[tuple[int, str], ...]) -> list:
        """Candidate stops that respect stint length and tyre inventory."""
        laps = self.race.total_laps
        if len(prefix) >= self.max_stops:
            return []
        last = prefix[-1][0] if prefix else 0
        used = [self.car.start_compound] + [c for _, c in prefix]
        remaining = {c: self.car.tyre_sets.get(c, 0) - used.count(c) for c in self.dry}
        return [
            (lap, comp)
            for lap in range(last + self.min_stint, laps - self.min_stint + 1, self.lap_step)
            for comp in self.dry
            if remaining.get(comp, 0) > 0
        ]

    def _can_complete(self, prefix) -> bool:
        """Is some legal plan still reachable from this prefix?

        One level of look-ahead suffices: illegality can only be a missing
        second compound or an exhausted set, and one further stop fixes the
        former or is impossible.
        """
        if self._is_legal(prefix):
            return True
        return any(self._is_legal(prefix + (a,)) for a in self._raw_actions(prefix))

    def legal_actions(self, prefix: tuple[tuple[int, str], ...]) -> list:
        """Actions permitted from a prefix — masking, not post-hoc filtering.

        An action is masked out unless a legal plan is still reachable after
        taking it. Without that look-ahead the tree could walk into prefixes
        with no legal completion, and those were then scored anyway — about 14%
        of evaluations, quietly polluting the value estimates with plans that
        could never be raced.
        """
        acts: list = []
        if self._is_legal(prefix):
            acts.append(FINISH)
        acts.extend(
            a for a in self._raw_actions(prefix) if self._can_complete(prefix + (a,))
        )
        return acts

    # ---- evaluation ------------------------------------------------------
    def evaluate(self, prefix: tuple[tuple[int, str], ...]) -> float:
        """Mean finish position of the plan over a fresh batch of the CRN pool.

        Batches rather than single scenarios because per-call overhead dominates
        (see rollouts.screen_and_refine); results accumulate per plan so a plan
        revisited by the search is estimated more precisely, not re-estimated.
        """
        plan = Strategy(stops=prefix)
        pick = self.rng.choice(len(self.pool), size=self.batch, replace=False)
        scen = [self.pool[i] for i in pick]
        strategies = dict(self.base)
        strategies[self.focal] = plan
        res = simulate_races(self.race, strategies, scen)
        pos = float(res.finish_position[:, self.idx].mean())
        tot, n = self._cache.get(prefix, (0.0, 0))
        self._cache[prefix] = (tot + pos * self.batch, n + self.batch)
        return pos

    def plan_mean_position(self, prefix) -> float:
        tot, n = self._cache.get(prefix, (0.0, 0))
        return tot / n if n else float("nan")

    # ---- search ----------------------------------------------------------
    def _uct(self, parent: Node, child: Node) -> float:
        # values are negated positions, so larger is better
        if child.visits == 0:
            return math.inf  # standard UCT: try an unvisited child first
        return child.mean_value + self.c_uct * math.sqrt(
            math.log(parent.visits + 1) / child.visits
        )

    def _refine(self, candidates: list[tuple], scenarios: list) -> dict:
        """Re-score candidate plans on a common, larger scenario set.

        The search's own per-plan means come from one small batch each, so
        picking the minimum over hundreds of them selects for luck, not quality
        (a winner's curse worth several tenths of a position). The leaders are
        therefore re-evaluated together on the full CRN pool before anything is
        reported as best.
        """
        out = {}
        for prefix in candidates:
            strategies = dict(self.base)
            strategies[self.focal] = Strategy(stops=prefix)
            res = simulate_races(self.race, strategies, scenarios)
            out[prefix] = float(res.finish_position[:, self.idx].mean())
        return out

    def run(self, iterations: int = 300, refine: int = 12) -> SearchResult:
        for _ in range(iterations):
            path = [self.root]
            node = self.root
            # selection / expansion
            while True:
                if node.terminal:
                    break
                # Progressive widening: a root with ~70 legal openings would
                # otherwise consume the whole budget on first visits and never
                # revisit anything, leaving every estimate at one noisy batch.
                allowed = max(1, int(self.widening * math.sqrt(node.visits + 1)))
                if node.untried and len(node.children) < allowed:
                    action = node.untried.pop(
                        int(self.rng.integers(len(node.untried)))
                    )
                    prefix = node.prefix if action == FINISH else node.prefix + (action,)
                    child = Node(prefix=prefix, terminal=(action == FINISH))
                    if not child.terminal:
                        child.untried = self.legal_actions(prefix)
                        if not child.untried:
                            child.terminal = True
                    node.children[action] = child
                    path.append(child)
                    node = child
                    break
                if not node.children:
                    node.terminal = True
                    break
                action = max(
                    node.children,
                    key=lambda a: self._uct(node, node.children[a]),
                )
                node = node.children[action]
                path.append(node)

            # simulation: complete the prefix into a legal plan if needed
            prefix = self._complete(node.prefix)
            if prefix is None:
                # No legal completion: never score it. Masking should make this
                # unreachable, but if it ever fires the child must be REMOVED,
                # not just marked terminal — leaving a 0-visit node in the
                # parent's children put a zero in the UCT denominator on the
                # next selection.
                node.terminal = True
                if len(path) > 1:
                    parent = path[-2]
                    for a, ch in list(parent.children.items()):
                        if ch is node:
                            del parent.children[a]
                continue
            value = -self.evaluate(prefix)
            for n in path:
                n.visits += 1
                n.total_value += value

        return self._result(iterations, refine)

    def _complete(self, prefix) -> tuple | None:
        """Random legal completion. Returns None if the prefix cannot be raced.

        Masking makes that unreachable through the tree; the guard stays so a
        prefix supplied from outside is refused rather than silently scored.
        """
        cur = prefix
        for _ in range(self.max_stops + 1):
            if self._is_legal(cur):
                return cur
            acts = [a for a in self.legal_actions(cur) if a != FINISH]
            if not acts:
                return None
            cur = cur + (acts[int(self.rng.integers(len(acts)))],)
        return cur if self._is_legal(cur) else None

    def _result(self, iterations: int, refine: int) -> SearchResult:
        evaluated = {
            p: t / n
            for p, (t, n) in self._cache.items()
            if n > 0 and legal_strategy(self.race, self.car, Strategy(stops=p))
        }
        self.refined: dict = {}
        if evaluated:
            leaders = sorted(evaluated, key=evaluated.get)[: max(1, refine)]
            self.refined = self._refine(leaders, self.pool)
            best_prefix = min(self.refined, key=self.refined.get)
        else:
            best_prefix = ()
        total = sum(c.visits for c in self.root.children.values()) or 1
        dist = sorted(
            (
                {
                    "action": "finish" if a == FINISH else f"L{a[0]} {a[1]}",
                    "visits": c.visits,
                    "share": round(c.visits / total, 4),
                    "mean_position": round(-c.mean_value, 3),
                }
                for a, c in self.root.children.items()
            ),
            key=lambda d: -d["visits"],
        )
        # principal variation: most-visited child at each level
        pv, node = [], self.root
        while node.children:
            a, child = max(node.children.items(), key=lambda kv: kv[1].visits)
            pv.append(
                {
                    "action": "finish" if a == FINISH else f"L{a[0]} {a[1]}",
                    "visits": child.visits,
                    "mean_position": round(-child.mean_value, 3),
                }
            )
            node = child
        n_nodes = self._count(self.root)
        return SearchResult(
            driver_id=self.focal,
            best_plan=Strategy(stops=best_prefix),
            best_mean_position=float(self.refined.get(best_prefix, float("nan"))),
            root_action_distribution=dist,
            principal_variation=pv,
            iterations=iterations,
            scenarios_per_eval=self.batch,
            unique_plans_evaluated=len(self._cache),
            nodes=n_nodes,
            refined_candidates=len(self.refined),
            refine_scenarios=len(self.pool),
        )

    def _count(self, node: Node) -> int:
        return 1 + sum(self._count(c) for c in node.children.values())
