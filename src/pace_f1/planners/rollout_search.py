"""Closed-loop receding-horizon search: the strongest planning competitor.

The pre-race planners (templates, DP, MCTS) commit to a plan on the grid. This
one re-decides during the race, which is what a pit wall actually does. At each
decision lap it enumerates the legal actions, and scores each by simulating the
rest of the race from the *live* state under a batch of independent futures,
with the traffic-free DP optimum as the continuation policy after the action.
The action with the best mean finishing position is taken.

Two design points matter for fairness:

* **The futures are independent draws, not the world being played.** Re-using
  the episode's own `ScenarioRandomness` would hand the planner the safety-car
  timings and retirements before they happen. The rollouts instead branch from
  the realised state with fresh randomness, so the planner knows the past and
  only a distribution over the future — the same information a policy has.
* **What it is allowed to know about the rivals is a switch.** With
  `rival_knowledge="actual"` their nominal plans are carried into the rollouts
  as-is, which is more than the learned policy sees (positions and tyre ages
  only) and more than the DP sees (nothing): an upper bound on closed-loop
  planning. With `"belief"` the planner instead draws the rivals' remaining
  stops from the circuit's prior-season distribution, keeping only stops still
  in the future, which is the information a real pit wall has and makes the
  comparison with the learned policy like-for-like.

Search is triggered, not continuous: at every lap under a safety car, within
`window` laps of the DP's next planned stop, and whenever the legality mask has
removed an option. Elsewhere the DP action is taken unexamined. Scoring all
~57 laps changes the answer very little and costs an order of magnitude more.
"""

from __future__ import annotations

import numpy as np

from pace_f1.planners.dynamic_programming import DPReplanner
from pace_f1.sim.rng import make_scenarios
from pace_f1.sim.state import RaceInputs, RivalRule, Strategy
from pace_f1.sim.vector_engine import simulate_races

RIVAL_KNOWLEDGE = ("none", "prior", "belief", "revealed", "actual")


class RolloutSearchPlanner:
    """One focal car's closed-loop planner; call `act(env)` each lap."""

    def __init__(self, race: RaceInputs, base_strategies: dict[str, Strategy], focal: str,
                 n_rollouts: int = 8, window: int = 3, seed: int = 0,
                 rival_rule: RivalRule | None = None, rival_knowledge: str = "actual") -> None:
        self.race = race
        self.base = dict(base_strategies)
        self.focal = focal
        self.idx = [c.driver_id for c in race.cars].index(focal)
        self.car = race.cars[self.idx]
        self.n_rollouts = int(n_rollouts)
        self.window = int(window)
        self.rng = np.random.default_rng(seed)
        self.rival_rule = rival_rule
        self.dp = DPReplanner(race, self.car, sc_react=False)
        self.searched = 0
        if rival_knowledge not in RIVAL_KNOWLEDGE:
            raise ValueError(f"rival_knowledge must be one of {sorted(RIVAL_KNOWLEDGE)}, "
                             f"got {rival_knowledge!r}")
        self.rival_knowledge = rival_knowledge
        self._belief: dict[str, Strategy] | None = None

    def _rival_plans(self, env, lap: int) -> tuple[dict[str, Strategy], bool]:
        """Plans the rollouts give the rivals, and whether their pointers reset.

        The five rungs of the information ladder (NEXT_ICML2027.md §3.3):
        `none` treats rivals as static, `prior` draws plans and keeps only the
        stops still ahead without conditioning on what each car has done,
        `belief` conditions that draw on completed stops, `revealed` additionally
        hands over the true remaining plan of any rival that has already pitted —
        the realistic ceiling, since a stop is public — and `actual` supplies
        every rival's true plan, which is an oracle no pit wall has.
        """
        if self.rival_knowledge == "actual":
            return dict(env.episode_rivals), False
        if self.rival_knowledge == "none":
            return {d: Strategy(stops=()) for d in env.episode_rivals}, True
        if self._belief is None:
            from pace_f1.sim.inputs import sampled_strategies
            self._belief = sampled_strategies(self.race, seed=int(self.rng.integers(2**31 - 1)))
        st = env.state
        ids = [c.driver_id for c in self.race.cars]
        out = {}
        for i, d in enumerate(ids):
            made = int(st.stops[0, i]) if st is not None else 0
            if self.rival_knowledge == "revealed" and made > 0 and d != self.focal:
                # this car has pitted, which everyone saw; its remaining plan is
                # treated as known. Cars yet to stop keep the conditioned belief.
                true_plan = env.episode_rivals.get(d)
                if true_plan is not None:
                    out[d] = Strategy(stops=tuple((pl, c) for pl, c in true_plan.stops if pl > lap))
                    continue
            plan = self._belief.get(d)
            if self.rival_knowledge == "prior":
                # unconditioned: keep only the drawn stops that lie ahead. This is
                # the naive specification, and it is deliberately weak — by
                # mid-race it leaves about half the field with nothing left to do.
                rest = [(pl, c) for pl, c in (plan.stops if plan is not None else ()) if pl > lap]
                out[d] = Strategy(stops=tuple(rest))
                continue
            rest = list(plan.stops[made:]) if plan is not None else []
            # a rival behind its drawn schedule still has those stops to come:
            # bring anything already in the past forward to the next free laps
            nxt = lap + 1
            fixed = []
            for pl, c in rest:
                pl = max(int(pl), nxt)
                fixed.append((pl, c))
                nxt = pl + 1
            out[d] = Strategy(stops=tuple(fixed))
        return out, True

    # ------------------------------------------------------------------ state
    def _own_state(self, env):
        st = env.state
        i = self.idx
        if st is None:
            return self.car.start_compound, 0, False
        comp = st.compound_names[int(st.compound[0, i])]
        age = int(round(float(st.tyre_age[0, i])))
        return comp, age, int(st.sc_remaining[0]) > 0

    def _rollout(self, env, stops_after: list[tuple[int, str]], scen) -> float:
        """Mean finishing position if the focal follows `stops_after` then the DP optimum."""
        lap = env.lap
        comp, age, _ = self._own_state(env)
        if stops_after and stops_after[-1][0] == lap + 1:       # the candidate action pits
            comp, age = stops_after[-1][1], 0
        else:
            age += 1
        used = [self.car.start_compound] + [c for _, c in stops_after]
        plan = list(stops_after) + self.dp.remaining_plan(lap + 1, comp, age, len(stops_after), used)

        strategies, reset_ptr = self._rival_plans(env, lap)
        strategies[self.focal] = Strategy(stops=tuple(plan))
        state = env.state.tile(len(scen))
        if state.plan_ptr is not None:
            if reset_ptr:
                state.plan_ptr[:, :] = 0      # belief plans hold only future stops
            state.plan_ptr[:, self.idx] = sum(1 for pl, _ in plan if pl <= lap)
        res = simulate_races(self.race, strategies, scen, start_state=state,
                             rival_rule=self.rival_rule)
        return float(res.finish_position[:, self.idx].mean())

    # ----------------------------------------------------------------- policy
    def act(self, env) -> int:
        from pace_f1.envs.gym_env import ACTION_COMPOUND, STAY_OUT

        mask = env.action_masks()
        comp, age, sc = self._own_state(env)
        used = [self.car.start_compound] + [c for _, c in env.stops]
        dp_action = self.dp.act(env.lap, comp, age, len(env.stops), used, False, mask)

        nxt = self.dp.remaining_plan(env.lap, comp, age, len(env.stops), used)
        near = bool(nxt) and abs(nxt[0][0] - (env.lap + 1)) <= self.window
        forced = int(mask.sum()) < len(mask)
        if not (sc or near or forced) or env.lap + 1 >= self.race.total_laps:
            return dp_action

        legal = [a for a in range(len(mask)) if mask[a]]
        if len(legal) <= 1:
            return legal[0] if legal else STAY_OUT
        self.searched += 1
        # one fresh batch of futures, shared across the candidate actions so the
        # comparison between them is itself a common-random-numbers comparison
        scen = make_scenarios(self.n_rollouts, len(self.race.cars), self.race.total_laps,
                              seed=int(self.rng.integers(2**31 - 1)))
        best, best_a = np.inf, dp_action
        for a in legal:
            stops_after = list(env.stops)
            if a != STAY_OUT:
                stops_after.append((env.lap + 1, ACTION_COMPOUND[a]))
            pos = self._rollout(env, stops_after, scen)
            if pos < best:
                best, best_a = pos, a
        return best_a


def rollout_search(n_rollouts: int = 8, window: int = 3, seed: int = 0,
                   rival_knowledge: str = "actual"):
    """Plan-function factory for `pace_f1.rl.baselines.evaluate_state_policy`."""

    def _make(race, strat, focal):
        pl = RolloutSearchPlanner(race, strat, focal, n_rollouts=n_rollouts,
                                  window=window, seed=seed, rival_knowledge=rival_knowledge)

        def _act(env):
            pl.rival_rule = env.rival_rule
            return pl.act(env)
        return _act
    return _make
