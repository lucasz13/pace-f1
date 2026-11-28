"""Gymnasium environment for single-car pit strategy (Stage 4, README §10.2).

One focal driver races one scenario world from lap 1 (or a decision-time
snapshot) to the flag. Rivals replay fixed plans. Each `step` advances the
simulator exactly one lap via the engine's resume primitive, injecting the
focal driver's action for that lap — so the policy sees the race unfold and
decides lap by lap, while the world (safety cars, retirements, everyone's noise)
is a fixed `ScenarioRandomness` object. That is what makes the terminal reward
pace-adjusted: the reference plan is run on the SAME world at reset, and the
reward is how many positions the policy gained on it.

Action space (README §10.2): STAY_OUT, PIT_SOFT, PIT_MEDIUM, PIT_HARD, with
`action_masks()` exposing legality for MaskablePPO. Masking is mandatory: the
mask encodes tyre inventory, the minimum stint, the last-lap prohibition and
look-ahead feasibility of the two-compound rule, so an illegal action is never
executed. If a plain (non-maskable) policy nevertheless emits one, it is
executed as STAY_OUT and counted, so the illegal-action rate is observable.

Observation (study design Stage 4, compact v1): lap fraction, laps remaining,
own position, gaps to the car ahead and behind, own compound one-hot, tyre age,
stops used, remaining sets per compound, focal pace posterior mean and s.d.,
degradation means per compound, pit loss (normalised), SC flag, and the mean
tyre age of the cars within two positions. Nothing here is future information.
"""

from __future__ import annotations

from dataclasses import replace

from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from pace_f1.sim.rng import ScenarioRandomness, make_scenarios
from pace_f1.sim.scalar_engine import legal_strategy
from pace_f1.rewards.peers import peers_behind
from pace_f1.sim.state import COMPOUNDS, RaceInputs, RivalRule, Strategy, VectorRaceState
from pace_f1.sim.vector_engine import simulate_races

STAY_OUT = 0
ACTIONS = ["STAY_OUT", "PIT_SOFT", "PIT_MEDIUM", "PIT_HARD"]
ACTION_COMPOUND = {1: "SOFT", 2: "MEDIUM", 3: "HARD"}
OBS_DIM = 22
OBS_V2_EXTRA = 13   # obs='v2' appends these (see _obs)
# ablation groups over the v2 block (indices into the observation vector)
OBS_V2_GROUPS = {
    "self": [22, 23, 32, 33],          # laps since stop, two-compound flag, deg on tyre, SC laps
    "neighbours": [24, 25, 26, 27, 28, 29],   # undercut exposure, neighbours' age and stops
    "circuit_prior": [30, 31, 34],     # prior stop count, first-stop timing, stops vs norm
}


class PitStopEnv(gym.Env):
    metadata: ClassVar[dict] = {"render_modes": []}

    def __init__(
        self,
        race: RaceInputs,
        rival_strategies: dict[str, Strategy],
        focal: str,
        reference_strategy: Strategy | None = None,
        min_stint: int = 1,
        seed: int = 0,
        start_state: VectorRaceState | None = None,
        reward: str = "absolute",
        mask_in_obs: bool = False,
        illegal_penalty: float = 0.0,
        rival_plans: str = "actual",
        max_stops: int = 4,          # plausibility limit; see the mask comment
        rival_rule: RivalRule | None = None,
        start_from: str = "grid",
        loss_aversion: float = 2.0,
        peer_threshold_s: float = 0.080,
        peer_weight: float = 1.0,
        obs: str = "v1",
        obs_ablate: tuple[str, ...] = (),
        return_mode: str = "reference",
    ) -> None:
        """`mask_in_obs` appends the 4 legality bits to the observation and
        `illegal_penalty` charges each illegal action on the step it happens.
        Both exist for policies that cannot consume a hard mask (sb3-contrib's
        RecurrentPPO): the env still never EXECUTES an illegal action — it is
        run as STAY_OUT and counted — so these only shape learning."""
        super().__init__()
        ids = [c.driver_id for c in race.cars]
        if focal not in ids:
            raise ValueError(f"{focal} not in race {race.event_id}")
        self.race = race
        self.focal = focal
        self.idx = ids.index(focal)
        self._ids = ids
        self.car = race.cars[self.idx]
        self.rivals = dict(rival_strategies)
        self.max_stops = int(max_stops)
        # the reference is what the pace-adjusted reward is measured against;
        # by default the driver's actual plan, so reward 0 means "as good as
        # what was actually done in this world"
        self.reference = reference_strategy or rival_strategies[focal]
        self.min_stint = min_stint
        self.reward_mode = reward
        self.dry = [c for c in COMPOUNDS if c in race.deg_mean]
        self.start_state0 = start_state
        self._rng = np.random.default_rng(seed)
        self._seed = seed

        # Rival model. "actual": rivals replay their real plans (Gate C anchor).
        # "sampled": each episode draws every rival's nominal plan from the
        # circuit's prior-season strategy prior — leak-free — and `rival_rule`
        # (if given) lets them react to safety cars and undercuts. The focal car
        # is always excluded from the rule; its reference stays its actual plan.
        if rival_plans not in ("actual", "sampled"):
            raise ValueError(f"rival_plans must be 'actual' or 'sampled', got {rival_plans!r}")
        self.rival_plans = rival_plans
        self.rival_rule = (
            None if rival_rule is None
            else RivalRule(rival_rule.sc_window_laps, rival_rule.undercut_gap_s,
                           rival_rule.min_stint, frozenset(rival_rule.exclude) | {focal})
        )
        self.episode_rivals: dict[str, Strategy] = dict(self.rivals)
        self.mask_in_obs = bool(mask_in_obs)
        self.illegal_penalty = float(illegal_penalty)

        # Episode start. "grid": lap 0 from the grid, the simulator models lap 1.
        # "lap1": the REAL end-of-lap-1 state (order, gaps, lap-1 stops and
        # retirements, SC) so the reward measures strategy from the first lap
        # on which the pit wall actually has a choice, not the start.
        if start_from not in ("grid", "lap1"):
            raise ValueError(f"start_from must be 'grid' or 'lap1', got {start_from!r}")
        self.start_from = start_from
        if start_from == "lap1":
            if start_state is not None:
                raise ValueError("start_state and start_from='lap1' are exclusive")
            from pace_f1.sim.lap1 import lap1_state
            # Plan pointers are re-derived per episode (sampled rivals differ),
            # but the plans are needed here: they decide which compound a lap-1
            # stop fitted, which the lap table records inconsistently.
            _plans = dict(rival_strategies)
            _plans[focal] = self.reference
            self._lap1 = lap1_state(race, _plans)
        else:
            self._lap1 = None

        # Return definition. "reference": R = P_ref - P_policy, the logged plan's
        # result in the SAME world subtracted from the policy's, so the world's
        # own contribution is differenced out before learning ever sees it.
        # "raw": R = -P_policy, the unconditioned return. The pair isolates what
        # the logged reference is worth as a control variate, separately from any
        # baseline the learner subtracts afterwards.
        if return_mode not in ("reference", "raw"):
            raise ValueError(f"return_mode must be 'reference' or 'raw', got {return_mode!r}")
        self.return_mode = return_mode

        # Peer-relative reward (README §12.2): rivals of matched pre-race pace.
        # "lossaverse" (B4, decision D-14): the same pace-adjusted value, with
        # losses weighted more heavily than equal gains. A pit wall is not
        # risk-neutral in positions — one call that drops the car two places
        # costs more than a call that gains two places is worth — and the
        # measured distributions bear this out: the median A is exactly 0 for
        # every decision-maker, so the whole effect is in the tails. Evaluation
        # still reports the unweighted value, so arms stay comparable.
        if reward not in ("absolute", "peer", "lossaverse"):
            raise ValueError(f"reward must be 'absolute', 'peer' or 'lossaverse', got {reward!r}")
        from pace_f1.rewards.peers import match_peers
        self.peer_set = match_peers(race, focal, peer_threshold_s)
        self.peer_weight = float(peer_weight)
        self.loss_aversion = float(loss_aversion)
        self.ref_peers_behind: int | None = None
        # Observation version. v1: the 22 features of the first PPO study. v2 adds
        # what the 1M-step diagnosis said was missing: laps since the last stop
        # (over-pitting), undercut exposure (gaps in pit-loss units), the
        # neighbours' tyre age and stop count, the circuit's prior-season stop
        # count and first-stop timing, expected degradation on the current tyre,
        # and SC laps remaining.
        if obs not in ("v1", "v2"):
            raise ValueError(f"obs must be 'v1' or 'v2', got {obs!r}")
        self.obs_version = obs
        # v2 feature groups that can be zeroed for ablation studies
        self._ablate_idx: list[int] = []
        for grp in obs_ablate:
            if grp not in OBS_V2_GROUPS:
                raise ValueError(f"unknown obs group {grp!r}; choose from {sorted(OBS_V2_GROUPS)}")
            self._ablate_idx += OBS_V2_GROUPS[grp]
        self._base_dim = OBS_DIM + (OBS_V2_EXTRA if obs == "v2" else 0)
        if obs == "v2":
            from pace_f1.sim.inputs import strategy_pool
            y, rd = (int(v) for v in race.event_id.split("_"))
            prior = strategy_pool(y, rd)
            self._prior_stops = float(np.mean([len(pl) for pl in prior])) if prior else 1.5
            self._prior_first = float(np.mean([pl[0][0] for pl in prior])) if prior else 0.4
        self.obs_dim = self._base_dim + (len(ACTIONS) if self.mask_in_obs else 0)
        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(self.obs_dim,), dtype=np.float32)

        self.scenario: ScenarioRandomness | None = None
        self.state: VectorRaceState | None = None
        self.stops: list[tuple[int, str]] = []
        self.lap = 0
        self.illegal_actions = 0
        self.ref_position: float | None = None
        # D-04 applied to the opening lap. The allocation is raised to each car's
        # observed usage in the stint table; a stop recorded only in the lap table
        # (a lap-1 pit-in whose stint boundary is missing) is therefore unfunded,
        # and the mask then blocks a stop the team actually made. The car
        # demonstrably had the set, so it is granted.
        self._extra_sets: dict[str, int] = {}
        # regulatory hook: red flags / SC pit-closure windows will set this False
        self.pit_lane_open = True
        # how often each hard rule removed an action (diagnostic, README §14)
        self.mask_hits = {"inventory": 0, "two_compound": 0, "final_lap": 0,
                          "pit_closed": 0, "stop_bound": 0, "tyre_support": 0}

    # ------------------------------------------------------------------ rules
    def _sets_left(self) -> dict[str, int]:
        used = [self.car.start_compound] + [c for _, c in self.stops]
        return {c: self.car.tyre_sets.get(c, 0) + self._extra_sets.get(c, 0) - used.count(c)
                for c in self.dry}

    def _last_stop_lap(self) -> int:
        return self.stops[-1][0] if self.stops else 0

    def _can_finish_legally(self, stops: list[tuple[int, str]], from_lap: int) -> bool:
        """Is a legal completed plan still reachable, given the next possible stop
        can be no earlier than `from_lap`?"""
        plan = Strategy(stops=tuple(stops))
        if legal_strategy(self.race, self.car, plan):
            return True
        # one more stop later could still fix the two-compound rule
        last = stops[-1][0] if stops else 0
        earliest = max(last + self.min_stint, from_lap)
        if earliest >= self.race.total_laps:
            return False
        used = [self.car.start_compound] + [c for _, c in stops]
        for comp in self.dry:
            if self.car.tyre_sets.get(comp, 0) - used.count(comp) <= 0:
                continue
            if legal_strategy(self.race, self.car, Strategy(stops=tuple(stops + [(earliest, comp)]))):
                return True
        return False

    def _past_support(self, next_lap: int) -> bool:
        cap = (self.race.max_stint or {})
        if not cap:
            return False
        comp = (self.stops[-1][1] if self.stops else self.car.start_compound)
        # staying out means racing next_lap + 1 on this set too
        return next_lap + 1 - self._last_stop_lap() > cap.get(comp, self.race.total_laps)

    def action_masks(self) -> np.ndarray:
        """Legal actions for the lap about to be raced (MaskablePPO protocol).

        STAY_OUT is legal only if a legal completion is still reachable AFTER
        staying out — i.e. with the next possible stop at `next_lap + 1`. An
        earlier version also allowed it whenever the race was not on its last
        lap, which let a car drift past its final legal stop and finish on one
        compound: 20% of smoke-test episodes ended illegal with zero illegal
        actions executed. The mask must foreclose that path, not the reward.
        """
        mask = np.zeros(len(ACTIONS), dtype=bool)
        next_lap = self.lap + 1
        if next_lap >= self.race.total_laps:            # final lap: no stop possible
            mask[STAY_OUT] = True
            self.mask_hits["final_lap"] += 1
            return mask
        mask[STAY_OUT] = self._can_finish_legally(self.stops, from_lap=next_lap + 1)
        if not mask[STAY_OUT]:
            self.mask_hits["two_compound"] += 1
        elif self._past_support(next_lap):
            # D-63: staying out would run the tyre past the longest stint the
            # race observed on it. Re-opened below if no stop is possible.
            mask[STAY_OUT] = False
            self.mask_hits["tyre_support"] += 1
        if not self.pit_lane_open:
            self.mask_hits["pit_closed"] += 1
        elif len(self.stops) >= self.max_stops:
            # Plausibility limit on stop count. Real strategic plans are one to
            # three stops, occasionally four in changeable conditions or at
            # Monaco. This is NOT observed-maximum-plus-one: the observed dry
            # maximum of 7 is a single unusual race, and a bound there admits a
            # region no strategist would consider -- capping at 8 left 26 plans
            # above four stops with seven sitting exactly on the bound.
            #
            # The degeneracy it contains is an artefact of the best-response
            # ITERATION, not of the pit-cost model: the simulator prices the
            # second stop at +0.463 positions and every subsequent stop
            # negative, and a single best response against real plans uses one
            # or two stops. Degenerate plans track non-convergence instead
            # (correlation +0.49 to +0.63 with plans still moving at the final
            # sweep). The limit is enforced in the action space so the iteration
            # never leaves the plausible region; a plan sitting at the bound now
            # indicates a real problem rather than a tolerated artefact.
            self.mask_hits["stop_bound"] += 1
        elif next_lap - self._last_stop_lap() >= self.min_stint:
            left = self._sets_left()
            for a, comp in ACTION_COMPOUND.items():
                if left.get(comp, 0) <= 0:
                    self.mask_hits["inventory"] += 1
                    continue
                if self._can_finish_legally(self.stops + [(next_lap, comp)], from_lap=next_lap + self.min_stint):
                    mask[a] = True
                else:
                    self.mask_hits["two_compound"] += 1
        if not mask.any():
            # unreachable if the mask has been enforced from lap 1; kept so a
            # policy is never handed an empty mask, and counted as illegal
            mask[STAY_OUT] = True
        return mask

    # ------------------------------------------------------------ simulation
    def _strategies_with(self, focal_stops: list[tuple[int, str]]) -> dict[str, Strategy]:
        s = dict(self.episode_rivals)
        s[self.focal] = Strategy(stops=tuple(focal_stops))
        return s

    def _run(self, stops, start, until):
        """Simulate `stops` for the focal from `start`.

        The focal's plan pointer must be re-derived from the plan being passed,
        not inherited from the state. The engine fires a planned stop only on
        `p_lap == lap`, so a pointer left on an entry whose lap has already
        passed never fires and never advances: the rest of the plan is silently
        dropped. That happens whenever the focal's executed stop list and the
        reference plan disagree about lap 1 — a car recorded as pitting on the
        opening lap in the lap table whose stint-derived plan has no lap-1 stop.
        Fifteen of 4,132 training reference replays hit it (all 2018), five of
        them finishing a position away from a reference they should have
        reproduced exactly.
        """
        if start is not None and start.plan_ptr is not None:
            ptr = start.plan_ptr.copy()
            ptr[:, self.idx] = sum(1 for pl, _ in stops if pl <= start.lap)
            start = replace(start, plan_ptr=ptr)
        return simulate_races(
            self.race, self._strategies_with(stops), [self.scenario],
            start_state=start, until_lap=until, rival_rule=self.rival_rule,
        )

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        # a fresh world per episode, drawn from this env's own stream
        self.scenario = make_scenarios(
            1, len(self.race.cars), self.race.total_laps,
            seed=int(self._rng.integers(2**31 - 1)),
        )[0]
        if self.rival_plans == "sampled":
            from pace_f1.sim.inputs import sampled_strategies

            drawn = sampled_strategies(self.race, seed=int(self._rng.integers(2**31 - 1)))
            self.episode_rivals = {d: drawn[d] for d in drawn if d != self.focal}
            self.episode_rivals[self.focal] = self.rivals[self.focal]
        else:
            self.episode_rivals = dict(self.rivals)
        self.stops = []
        if self._lap1 is not None:
            from pace_f1.sim.lap1 import lap1_stops
            st = self._lap1
            ptr = np.zeros_like(st.plan_ptr)
            for i, c in enumerate(self.race.cars):
                plan = self.episode_rivals.get(c.driver_id)
                ptr[0, i] = 0 if plan is None else sum(1 for pl, _ in plan.stops if pl <= 1)
            self.state = replace(st, plan_ptr=ptr)
            # a real lap-1 stop by the focal is already on the record
            self.stops = lap1_stops(self.race, self.focal, st)
        else:
            self.state = self.start_state0
        self.lap = self.state.lap if self.state is not None else 0
        self.illegal_actions = 0
        self.mask_hits = dict.fromkeys(self.mask_hits, 0)
        self._extra_sets = {}
        for comp, short in self._sets_left().items():
            if short < 0:
                self._extra_sets[comp] = -short
        # reference plan on the identical world -> pace-adjusted baseline
        ref = self._run(list(self.reference.stops), self.state, None)
        self.ref_position = float(ref.finish_position[0, self.idx])
        self.ref_peers_behind = peers_behind(ref.finish_position[0], self._ids, self.focal, self.peer_set.peers)
        return self._obs(), {"action_mask": self.action_masks()}

    def step(self, action: int):
        assert self.scenario is not None, "call reset() first"
        action = int(action)
        mask = self.action_masks()
        penalty = 0.0
        if not mask[action]:
            self.illegal_actions += 1
            penalty = self.illegal_penalty
            # Substitute a LEGAL action, not STAY_OUT blindly: on the forced-stop
            # lap STAY_OUT is itself the illegal choice, and substituting it let
            # an unmasked policy finish on one compound (recurrent smoke test:
            # 100% illegal plans with exactly one illegal action per episode).
            action = STAY_OUT if mask[STAY_OUT] else int(np.flatnonzero(mask)[-1])
        next_lap = self.lap + 1
        if action != STAY_OUT:
            self.stops.append((next_lap, ACTION_COMPOUND[action]))
        res = self._run(self.stops, self.state, next_lap)
        self.state = res.end_state
        self.lap = next_lap
        done = self.lap >= self.race.total_laps
        reward = -penalty
        info: dict[str, Any] = {"action_mask": self.action_masks()}
        if done:
            pos = float(res.finish_position[0, self.idx])
            legal = legal_strategy(self.race, self.car, Strategy(stops=tuple(self.stops)))
            # README §12.1: A = E[P_ref] - E[P_policy]; lower position is better,
            # so gaining places on the reference is positive
            absolute = self.ref_position - pos
            pb = peers_behind(res.finish_position[0], self._ids, self.focal, self.peer_set.peers)
            peer_value = float(pb - self.ref_peers_behind)
            terminal = absolute if self.return_mode == "reference" else -pos
            if self.reward_mode == "lossaverse" and terminal < 0:
                terminal *= self.loss_aversion
            reward += terminal - (5.0 if not legal else 0.0)
            if self.reward_mode == "peer":
                reward += self.peer_weight * peer_value
            info.update(
                reference_return=float(-self.ref_position), raw_return=float(-pos),
                peer_value=peer_value, n_peers=len(self.peer_set.peers),
                peer_fallback=self.peer_set.fallback,
                mask_hits=dict(self.mask_hits),
                rival_reactions=int(res.n_reactions[0]) if res.n_reactions is not None else 0,
                finish_position=pos, reference_position=self.ref_position,
                absolute_value=absolute, legal=legal, n_stops=len(self.stops),
                illegal_actions=self.illegal_actions, stops=list(self.stops),
                retired=bool(res.retired[0, self.idx]),
                sc_total=int(res.end_state.sc_total[0]) if res.end_state is not None else -1,
            )
        return self._obs(), float(reward), done, False, info

    # ------------------------------------------------------------- observation
    def _obs(self) -> np.ndarray:
        r, n = self.race, len(self.race.cars)
        o = np.zeros(self.obs_dim, dtype=np.float32)
        laps = r.total_laps
        o[0] = self.lap / laps
        o[1] = (laps - self.lap) / laps
        if self.state is None:
            grid = sorted(range(n), key=lambda i: r.cars[i].grid_position)
            pos = grid.index(self.idx) + 1
            gap_ahead = gap_behind = 0.3
            comp = self.car.start_compound
            age = 0.0
            sc = 0.0
            near_age = 0.0
            sc_laps = 0
            ahead_age = behind_age = 0.0
            ahead_stops = behind_stops = 0
        else:
            st = self.state
            alive = st.alive[0]
            t = st.total_time[0]
            key = np.where(alive, t, np.inf)
            order = np.argsort(key, kind="stable")
            rank = int(np.where(order == self.idx)[0][0])
            pos = rank + 1
            gap_ahead = float(t[self.idx] - t[order[rank - 1]]) if rank > 0 else 30.0
            gap_behind = float(t[order[rank + 1]] - t[self.idx]) if rank + 1 < int(alive.sum()) else 30.0
            comp = st.compound_names[int(st.compound[0, self.idx])]
            age = float(st.tyre_age[0, self.idx])
            sc = 1.0 if st.sc_remaining[0] > 0 else 0.0
            near = [order[k] for k in range(max(0, rank - 2), min(int(alive.sum()), rank + 3)) if order[k] != self.idx]
            near_age = float(np.mean(st.tyre_age[0, near])) if near else 0.0
            sc_laps = int(st.sc_remaining[0])
            ia = order[rank - 1] if rank > 0 else None
            ib = order[rank + 1] if rank + 1 < int(alive.sum()) else None
            ahead_age = float(st.tyre_age[0, ia]) if ia is not None else 0.0
            behind_age = float(st.tyre_age[0, ib]) if ib is not None else 0.0
            ahead_stops = int(st.stops[0, ia]) if ia is not None else 0
            behind_stops = int(st.stops[0, ib]) if ib is not None else 0
        o[2] = pos / n
        o[3] = np.clip(gap_ahead / 30.0, 0, 1)
        o[4] = np.clip(gap_behind / 30.0, 0, 1)
        for k, c in enumerate(self.dry[:3]):
            o[5 + k] = 1.0 if comp == c else 0.0
        o[8] = age / 40.0
        o[9] = len(self.stops) / 3.0
        left = self._sets_left()
        for k, c in enumerate(self.dry[:3]):
            o[10 + k] = min(left.get(c, 0), 4) / 4.0
        o[13] = self.car.pace_mean / 2.0
        o[14] = self.car.pace_sd
        for k, c in enumerate(self.dry[:3]):
            o[15 + k] = r.deg_mean.get(c, 0.0)
        o[18] = r.pit_loss_mean_s / 30.0
        o[19] = sc
        o[20] = near_age / 40.0
        o[21] = self.car.grid_position / n
        if self.obs_version == "v2":
            since = (self.lap - self._last_stop_lap()) if self.stops else self.lap
            used = {self.car.start_compound} | {c for _, c in self.stops}
            pl = max(r.pit_loss_mean_s, 1.0)
            o[22] = min(since, 40) / 40.0
            o[23] = 1.0 if len(used) >= 2 else 0.0
            o[24] = np.clip(gap_ahead / pl, 0, 2) / 2.0     # < 0.5: undercut range
            o[25] = np.clip(gap_behind / pl, 0, 2) / 2.0
            o[26] = ahead_age / 40.0
            o[27] = behind_age / 40.0
            o[28] = ahead_stops / 3.0
            o[29] = behind_stops / 3.0
            o[30] = self._prior_stops / 3.0
            o[31] = self._prior_first
            o[32] = r.deg_mean.get(comp, 0.0) * age / 10.0 / 2.0   # % lost to age now
            o[33] = min(sc_laps, 10) / 10.0
            o[34] = min(len(self.stops), 3) / 3.0 - o[30]          # stops vs circuit norm
            if self._ablate_idx:
                o[self._ablate_idx] = 0.0
        if self.mask_in_obs:
            o[self._base_dim:] = self.action_masks().astype(np.float32)
        return o

    def render(self):  # pragma: no cover
        return None


def make_env_from_race(year: int, rnd: int, focal: str, **kw) -> PitStopEnv:
    """Convenience: build from silver tables with rivals on their actual plans."""
    from pace_f1.sim.inputs import actual_strategies, build_race_inputs

    race = build_race_inputs(year, rnd)
    strat = actual_strategies(year, rnd)
    for d in [c.driver_id for c in race.cars]:
        strat.setdefault(d, next(iter(strat.values())))
    return PitStopEnv(race, strat, focal, **kw)
