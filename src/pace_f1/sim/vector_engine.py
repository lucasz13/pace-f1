"""Vectorized race engine (Stage 2), scenario-parallel (README §10.4).

The scalar engine is the reference; this one must reproduce it. Note the
dependency structure that dictates the vectorization axis: within a lap the
scalar engine walks cars in running order and a follower's dirty-air gap is
measured against the car ahead's ALREADY-updated cumulative time. That chain
runs along track position, so positions cannot be collapsed. Scenarios,
however, are fully independent — so we vectorize across scenarios and keep the
lap and position loops.

Cost per batch is therefore L x N vector operations of width S, instead of
S x L x N scalar steps. With S in the hundreds-to-thousands that is where the
RL-scale rollout budget comes from, and because the semantics are preserved
step for step, parity with the scalar engine is exact rather than
distributional.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pace_f1.sim.pass_model import GAP_CLIP_S, MAX_P
from pace_f1.sim.rng import ScenarioRandomness
from pace_f1.sim.state import RaceInputs, RivalRule, SimResult, Strategy, VectorRaceState

_BIG = np.float64(1e18)


@dataclass
class VectorResult:
    """Batched outcome arrays, all shaped (n_scenarios, n_cars)."""

    drivers: list[str]
    total_time_s: np.ndarray     # (S, N) cumulative race time
    finish_position: np.ndarray  # (S, N) classified position, 1 = winner
    n_stops: np.ndarray          # (S, N)
    retired: np.ndarray          # (S, N) bool
    sc_laps: np.ndarray          # (S,)
    n_overtakes: np.ndarray      # (S,)
    end_state: VectorRaceState | None = None
    n_reactions: np.ndarray | None = None  # (S,) rival-rule stops brought forward  # state after the last simulated lap

    def to_sim_results(self) -> list[SimResult]:
        """Expand to per-scenario SimResult objects (for reuse of scalar tooling)."""
        out = []
        for s in range(self.total_time_s.shape[0]):
            order = np.argsort(self.finish_position[s])
            out.append(
                SimResult(
                    finish_order=[self.drivers[i] for i in order],
                    total_time_s={
                        self.drivers[i]: float(self.total_time_s[s, i])
                        for i in range(len(self.drivers))
                    },
                    n_stops={
                        self.drivers[i]: int(self.n_stops[s, i])
                        for i in range(len(self.drivers))
                    },
                    retired={
                        self.drivers[i]
                        for i in range(len(self.drivers))
                        if self.retired[s, i]
                    },
                    sc_laps=int(self.sc_laps[s]),
                    n_overtakes=int(self.n_overtakes[s]),
                    n_reactions=0 if self.n_reactions is None else int(self.n_reactions[s]),
                    end_state=self.end_state.scenario(s) if self.end_state else None,
                )
            )
        return out


def _compound_codes(race: RaceInputs) -> dict[str, int]:
    return {c: k for k, c in enumerate(race.deg_mean)}


def _pit_plan(
    race: RaceInputs, strategies: dict[str, Strategy], codes: dict[str, int]
) -> np.ndarray:
    """(N, L+1) compound code to fit at the END of each lap, -1 for no stop."""
    n, laps = len(race.cars), race.total_laps
    plan = np.full((n, laps + 1), -1, dtype=np.int8)
    for i, car in enumerate(race.cars):
        for pit_lap, comp in strategies[car.driver_id].stops:
            if 1 <= pit_lap <= laps:
                plan[i, pit_lap] = codes[comp]
    return plan


def simulate_races(
    race: RaceInputs,
    strategies: dict[str, Strategy] | list[dict[str, Strategy]],
    scenarios: list[ScenarioRandomness],
    start_state: VectorRaceState | None = None,
    until_lap: int | None = None,
    rival_rule: RivalRule | None = None,
) -> VectorResult:
    """Simulate a batch of scenarios for one race, vectorized over scenarios.

    `start_state` resumes every scenario after that state's completed lap;
    `until_lap` stops after completing it. See scalar_engine.simulate_race for
    the resume contract; parity with it is exact in both modes.

    `strategies` is one plan set for every scenario, or a list of one plan set
    per scenario. The list form is how the review engine (v5 plan §2.3) gives
    each world its own behaviour-model rival plans in one batched call; row s
    then equals the scalar engine run with `strategies[s]`.
    """
    cars = race.cars
    n, laps, S = len(cars), race.total_laps, len(scenarios)
    if S == 0:
        raise ValueError("no scenarios supplied")
    for sc in scenarios:
        if sc.n_cars != n or sc.n_laps < laps:
            raise ValueError("scenario randomness shape does not match the race")
    first_lap = 1 if start_state is None else start_state.lap + 1
    last_lap = laps if until_lap is None else until_lap
    if not (1 <= first_lap <= last_lap + 1 and last_lap <= laps):
        raise ValueError(
            f"bad lap range: resume after {first_lap - 1}, stop after {last_lap}, "
            f"race has {laps} laps"
        )
    if start_state is not None and start_state.n_scenarios != S:
        raise ValueError(
            f"start_state has {start_state.n_scenarios} scenarios, got {S} randomness objects"
        )

    codes = _compound_codes(race)
    per_world = isinstance(strategies, (list, tuple))
    if per_world and len(strategies) != S:
        raise ValueError(f"{len(strategies)} plan sets for {S} scenarios")
    plan_sets = list(strategies) if per_world else [strategies]
    K = max(1, max(len(ps[c.driver_id].stops) for ps in plan_sets for c in cars))
    # (S or 1, N, K); a single plan set broadcasts over scenarios
    plan_laps = np.full((len(plan_sets), n, K), 10**6, dtype=np.int64)
    plan_comps = np.full((len(plan_sets), n, K), -1, dtype=np.int8)
    plan_ages = np.zeros((len(plan_sets), n, K), dtype=np.float64)
    for w, ps in enumerate(plan_sets):
        for i, car in enumerate(cars):
            strategy = ps[car.driver_id]
            for k, (pl, pc) in enumerate(strategy.stops):
                plan_laps[w, i, k], plan_comps[w, i, k] = pl, codes[pc]
                plan_ages[w, i, k] = strategy.age_at_stop(k)
    wrow = np.arange(S) if per_world else np.zeros(S, dtype=np.int64)
    ruled = np.array(
        [rival_rule is not None and c.driver_id not in rival_rule.exclude for c in cars]
    )
    # shared pit box (state.RaceInputs.box_cycle_s); -1 = no team, never queued
    teams = sorted({c.team_id for c in cars if c.team_id is not None})
    team_idx = np.array([teams.index(c.team_id) if c.team_id is not None else -1 for c in cars])
    n_teams = max(len(teams), 1)
    use_box = race.box_cycle_s > 0 and len(teams) > 0

    # ---- stack scenario randomness into (S, ...) arrays -------------------
    lap_noise = np.stack([s.lap_noise[:, :laps] for s in scenarios])        # (S,N,L)
    pit_noise = np.stack([s.pit_noise[:, :laps] for s in scenarios])
    retire_u = np.stack([s.retirement_events[:, :laps] for s in scenarios])
    overtake_u = np.stack([s.overtake_uniforms[:, :laps] for s in scenarios])
    follow_u = np.stack([s.follow_uniforms[:, :laps] for s in scenarios])
    sc_events = np.stack([s.sc_events[:laps] for s in scenarios])           # (S,L)
    sc_duration = np.stack([s.sc_duration[:laps] for s in scenarios])
    use_vsc = race.vsc_prob_per_lap > 0.0
    if use_vsc:
        vsc_events = np.stack([s.vsc_events[:laps] for s in scenarios])     # (S,L)
        vsc_duration = np.stack([s.vsc_duration[:laps] for s in scenarios])
    pace_draw = np.stack([s.pace_draw for s in scenarios])                  # (S,N)
    deg_draw = np.stack([s.deg_draw for s in scenarios])

    # ---- per-scenario latent draws (matches scalar exactly) ---------------
    pace_mean = np.array([c.pace_mean for c in cars])
    pace_sd = np.array([c.pace_sd for c in cars])
    if race.randomize_pace:
        pace = pace_mean[None, :] + pace_sd[None, :] * pace_draw            # (S,N)
        deg = np.stack(
            [
                np.maximum(
                    race.deg_mean[comp] + race.deg_sd[comp] * deg_draw[:, k], 0.0
                )
                for k, comp in enumerate(race.deg_mean)
            ],
            axis=1,
        )                                                                   # (S,C)
    else:
        pace = np.repeat(pace_mean[None, :], S, axis=0)
        deg = np.repeat(
            np.array([max(race.deg_mean[c], 0.0) for c in race.deg_mean])[None, :],
            S,
            axis=0,
        )
    base_off = np.array([race.base_mean.get(c, 0.0) for c in race.deg_mean])  # (C,)

    # ---- state -----------------------------------------------------------
    if start_state is None:
        total_time = np.zeros((S, n))
        grid_rank = np.argsort([c.grid_position for c in cars])
        for rank, idx in enumerate(grid_rank):
            total_time[:, idx] = rank * 0.3
        compound = np.empty((S, n), dtype=np.int8)
        for i, car in enumerate(cars):
            compound[:, i] = codes[car.start_compound]
        tyre_age = np.zeros((S, n))
        stops = np.zeros((S, n), dtype=np.int32)
        alive = np.ones((S, n), dtype=bool)
        retired_lap = np.full((S, n), -1, dtype=np.int32)
        sc_remaining = np.zeros(S, dtype=np.int32)
        sc_total = np.zeros(S, dtype=np.int32)
        overtakes = np.zeros(S, dtype=np.int64)
        # laps for which a car is still excluded from the pass count after a stop
        pit_cooldown = np.zeros((S, n), dtype=np.int32)
        plan_ptr = np.zeros((S, n), dtype=np.int64)
        last_stop_lap = np.zeros((S, n), dtype=np.int32)
        pitted_prev_lap = np.zeros((S, n), dtype=bool)
        reactions = np.zeros(S, dtype=np.int64)
        resume_frac = None
        sc_until = None
        is_vsc = np.zeros(S, dtype=bool)
        sc_from = np.full(S, -np.inf)
    else:
        st = start_state
        # a state may come from a run whose compound ordering matched this race;
        # re-map by name so the engines never disagree on codes
        remap = np.array([codes[nm] for nm in st.compound_names], dtype=np.int8)
        total_time = st.total_time.astype(float).copy()
        compound = remap[st.compound.astype(np.int64)].astype(np.int8)
        tyre_age = st.tyre_age.astype(float).copy()
        stops = st.stops.astype(np.int32).copy()
        alive = st.alive.astype(bool).copy()
        retired_lap = st.retired_lap.astype(np.int32).copy()
        sc_remaining = st.sc_remaining.astype(np.int32).copy()
        sc_total = st.sc_total.astype(np.int32).copy()
        overtakes = st.overtakes.astype(np.int64).copy()
        pit_cooldown = st.pit_cooldown.astype(np.int32).copy()
        plan_ptr = (np.zeros((S, n), dtype=np.int64) if st.plan_ptr is None else st.plan_ptr.astype(np.int64).copy())
        last_stop_lap = (np.zeros((S, n), dtype=np.int32) if st.last_stop_lap is None else st.last_stop_lap.astype(np.int32).copy())
        pitted_prev_lap = (np.zeros((S, n), dtype=bool) if st.pitted_prev_lap is None else st.pitted_prev_lap.astype(bool).copy())
        reactions = (np.zeros(S, dtype=np.int64) if st.reactions is None else st.reactions.astype(np.int64).copy())
        resume_frac = (None if st.lap_frac is None
                       else np.clip(st.lap_frac.astype(float), 0.0, 1.0).copy())
        sc_until = (None if st.sc_until_s is None
                    else np.asarray(st.sc_until_s, dtype=float).reshape(S).copy())
        is_vsc = (np.zeros(S, dtype=bool) if st.sc_until_vsc is None
                  else np.asarray(st.sc_until_vsc, dtype=bool).reshape(S).copy())
        sc_from = (np.full(S, -np.inf) if st.sc_from_s is None
                   else np.asarray(st.sc_from_s, dtype=float).reshape(S).copy())

    if use_vsc and sc_until is None:
        # a random VSC runs through the timed-flag path; -inf means no flag
        sc_until = np.full(S, -np.inf)

    rows = np.arange(S)

    for lap in range(first_lap, last_lap + 1):
        li = lap - 1

        # ---- track status (same branch structure as the scalar engine) ----
        continuing = sc_remaining > 0
        fresh = (~continuing) & (sc_events[:, li] < race.sc_prob_per_lap)
        sc_active = continuing | fresh
        sc_remaining = np.where(continuing, sc_remaining - 1, sc_remaining)
        new_len = np.maximum(
            1, np.round(race.sc_mean_laps * (0.5 + sc_duration[:, li])).astype(np.int32)
        )
        sc_remaining = np.where(fresh, new_len - 1, sc_remaining)
        sc_stoch = sc_active.copy()
        known = np.zeros(S, dtype=bool)
        if sc_until is not None:
            # scenario-level flag, for bunching, reactions and dirty air. The
            # per-car blend below does NOT key off it: the flag lifts at one
            # wall-clock instant which cars reach at different times, so a
            # backmarker can still be under it after the leader is released.
            lead_t = np.min(np.where(alive, total_time, _BIG), axis=1)
            known = (sc_until > lead_t) & (sc_from < lead_t + race.ref_lap_s)   # see the scalar engine
            sc_active = sc_active | known
        if use_vsc:
            # random VSC (D-97): declared at the leader's line crossing, then
            # handled exactly like a published VSC (slow laps, gaps held,
            # cheaper stops), including the pit walls' reactions to it
            start = (~sc_active) & alive.any(axis=1) & (vsc_events[:, li] < race.vsc_prob_per_lap)
            if start.any():
                lead_t = np.min(np.where(alive, total_time, _BIG), axis=1)
                n_vsc = np.maximum(1.0, np.round(race.vsc_mean_laps * (0.5 + vsc_duration[:, li])))
                sc_from = np.where(start, lead_t, sc_from)
                sc_until = np.where(start, lead_t + n_vsc * race.ref_lap_s * race.vsc_lap_factor, sc_until)
                is_vsc = np.where(start, True, is_vsc)
                known = known | start
                sc_active = sc_active | start
        sc_total += sc_active
        bunch = sc_stoch | (known & ~is_vsc)          # a VSC holds the gaps (D-75)
        flag_disc = np.where(sc_stoch | ~is_vsc, race.sc_pit_discount, race.vsc_pit_discount)

        # ---- pre-lap running order: alive cars by cumulative time ---------
        sort_key = np.where(alive, total_time, _BIG)
        order = np.argsort(sort_key, axis=1, kind="stable")                 # (S,N)
        n_alive = alive.sum(axis=1)
        pre_order = order.copy()
        # see the scalar engine: the gap must compare two cars at the same point
        # in the race, so it is measured on times frozen at the start of the lap
        pre_time = total_time.copy()
        pitted_this_lap = np.zeros((S, n), dtype=bool)
        pit_add = np.zeros((S, n))   # pit-lane time added this lap (D-72)
        if use_box:
            box_arrive = np.full((S, n_teams), np.inf)    # first arrival this lap
            box_free = np.full((S, n_teams), -np.inf)     # release time for the next car

        for p in range(n):
            i = order[:, p]                                                # (S,)
            in_field = p < n_alive
            car_alive = alive[rows, i] & in_field
            if not car_alive.any():
                continue

            # ---- retirement, checked as the car is processed --------------
            retire_now = car_alive & (
                retire_u[rows, i, li] < race.retire_prob_per_lap
            )
            if retire_now.any():
                alive[rows[retire_now], i[retire_now]] = False
                retired_lap[rows[retire_now], i[retire_now]] = lap
            active = car_alive & ~retire_now
            if not active.any():
                continue

            # ---- intra-lap resume: how much of this lap is left ------------
            # Scales every distance-proportional term. The fixed pit loss and
            # the follow constraint below are deliberately NOT scaled: the
            # constraint says where the car may END the lap, so it is applied to
            # the scaled time and last of all. Scaling after it let a blocked
            # car drive through the car ahead. `rem` is 1.0 on ordinary laps.
            frac_i = np.zeros(S)
            if resume_frac is not None and lap == first_lap:
                frac_i = resume_frac[rows, i]
            rem = 1.0 - frac_i
            can_commit = frac_i < race.commit_frac

            comp = compound[rows, i]
            base = (
                pace[rows, i]
                + base_off[comp]
                + deg[rows, comp] * (tyre_age[rows, i] / 10.0)
                + race.fuel_effect_pct * (lap / laps)
            )
            lap_s = race.ref_lap_s * (1.0 + base / 100.0) * rem
            lap_s = lap_s + race.ref_lap_s * (race.noise_sd_pct / 100.0) * lap_noise[
                rows, i, li
            ] * rem
            lap_s_green = lap_s.copy()

            # ---- SC laps override pace entirely --------------------------
            sc_lap_s = race.ref_lap_s * race.sc_lap_factor * rem
            lap_s = np.where(sc_active, sc_lap_s, lap_s)
            # ---- timed neutralisation: blend across the lift ---------------
            # A flag that lifts part-way round leaves the car at safety-car pace
            # for the seconds it was out and at its own pace for the rest. With
            # no known flag this branch is skipped and the per-lap logic above
            # stands unchanged.
            under_flag = sc_active
            if sc_until is not None:
                # Applied to every car unconditionally. A car already past the
                # lift gets avail 0 and runs a full green lap; a car under it all
                # lap gets avail == sc_lap_s and runs a full safety-car lap. Both
                # fall out of one expression, so no branch can strand a car whose
                # own flag has not lifted yet.
                t0 = total_time[rows, i]
                fl_s = np.where(is_vsc, race.ref_lap_s * race.vsc_lap_factor * rem, sc_lap_s)
                green_s = np.where(sc_stoch, sc_lap_s, lap_s_green)
                # green until declared, neutralised until lifted, green again
                g1 = np.clip(sc_from - t0, 0.0, green_s)
                r = 1.0 - g1 / np.maximum(green_s, 1e-9)
                avail = np.clip(sc_until - (t0 + g1), 0.0, r * fl_s)
                frac_sc = avail / np.maximum(fl_s, 1e-9)
                lap_s = g1 + avail + (r - frac_sc) * green_s
                # the stop is taken at the END of the lap, so the discount turns
                # on the flag being out when the car reaches the pit
                end = t0 + lap_s
                under_flag = sc_stoch | ((end < sc_until) & (end > sc_from))

            # ---- dirty air / overtaking vs the car directly ahead ---------
            if p > 0:
                j = order[:, p - 1]
                gap = pre_time[rows, i] - pre_time[rows, j]
                behind = (~sc_active) & (gap >= 0)
                in_dirty = behind & (gap < race.dirty_air_gap_s)
                if behind.any():
                    # dirty air: a pace cost, gated on proximity
                    proximity = np.clip(1.0 - gap / race.dirty_air_gap_s, 0.0, 1.0)
                    lap_s = lap_s + np.where(
                        in_dirty, race.dirty_air_penalty_s * proximity * rem, 0.0
                    )

                    # track position: a separate constraint that applies at any
                    # starting gap (see the scalar engine for why)
                    ahead_pace = pace[rows, j] + deg[rows, compound[rows, j]] * (
                        tyre_age[rows, j] / 10.0
                    )
                    my_pace = pace[rows, i] + deg[rows, comp] * (
                        tyre_age[rows, i] / 10.0
                    )
                    if race.pass_logit_base is None:
                        p_pass = np.clip(
                            (
                                race.overtake_base_prob
                                + race.overtake_pace_gain * (ahead_pace - my_pace)
                            )
                            * race.overtake_difficulty
                            * proximity,
                            0.0,
                            0.95,
                        )
                    else:
                        # v4 (D-94): the full pace gap, compound base pace
                        # included, with a per-circuit threshold
                        gap_s = (ahead_pace - my_pace + base_off[compound[rows, j]]
                                 - base_off[comp]) * race.ref_lap_s / 100.0
                        z = (race.pass_logit_base
                             + race.pass_logit_pace * np.clip(gap_s, *GAP_CLIP_S)
                             + race.pass_logit_prox * proximity)
                        p_pass = np.where(proximity > 0.0,
                                          np.minimum(1.0 / (1.0 + np.exp(-z)), MAX_P), 0.0)
                    blocked = behind & (overtake_u[rows, i, li] >= p_pass)
                    follow_gap = (
                        race.follow_gap_min_s
                        + race.follow_gap_spread_s * follow_u[rows, i, li]
                    )
                    # where j left the track: without its pit-lane time (D-72)
                    ahead_t = total_time[rows, j]
                    if not race.legacy_pit_blocking:
                        ahead_t = ahead_t - pit_add[rows, j]
                    min_follow = ahead_t + follow_gap - total_time[rows, i]
                    lap_s = np.where(blocked, np.maximum(lap_s, min_follow), lap_s)

            # ---- pit stop at the end of this lap (nominal plan by pointer) --
            ptr = plan_ptr[rows, i]
            has_plan = ptr < K
            ptr_c = np.minimum(ptr, K - 1)
            p_lap = plan_laps[wrow, i, ptr_c]
            p_comp = plan_comps[wrow, i, ptr_c]
            p_age = plan_ages[wrow, i, ptr_c]
            # `<=`, not `==`: a stop the commit gate blocked is overdue, not
            # cancelled, and fires on the first lap the car can reach the entry.
            nominal = has_plan & (p_lap <= lap) & can_commit
            react = np.zeros(S, dtype=bool)
            if rival_rule is not None:
                eligible = (
                    active & has_plan & ruled[i] & can_commit & (p_lap > lap)
                    & (p_lap - lap <= rival_rule.sc_window_laps)
                    & (lap - last_stop_lap[rows, i] >= rival_rule.min_stint)
                )
                if eligible.any():
                    threat = sc_active.copy()
                    if p + 1 < n:
                        behind = order[:, p + 1]
                        in_field_b = (p + 1) < n_alive
                        undercut = (
                            in_field_b
                            & pitted_prev_lap[rows, behind]
                            & (pre_time[rows, behind] - pre_time[rows, i] <= rival_rule.undercut_gap_s)
                        )
                        threat = threat | undercut
                    react = eligible & threat
                    reactions += react
            pitting = active & (nominal | react)
            new_comp = np.where(pitting, p_comp, -1).astype(np.int8)
            if pitting.any():
                loss = np.maximum(
                    race.pit_loss_mean_s
                    + race.pit_loss_sd_s * pit_noise[rows, i, li],
                    12.0,
                )
                loss = np.where(under_flag, loss * flag_disc, loss)
                if use_box:
                    # shared box: see the scalar engine
                    tm = team_idx[i]
                    queued = pitting & (tm >= 0)
                    if queued.any():
                        tmc = np.maximum(tm, 0)
                        arrive = total_time[rows, i] + lap_s
                        first = box_arrive[rows, tmc]
                        wait = np.where(queued & (arrive >= first),
                                        np.maximum(box_free[rows, tmc] - arrive, 0.0), 0.0)
                        r, t = rows[queued], tmc[queued]
                        box_arrive[r, t] = np.where(np.isinf(first[queued]), arrive[queued], first[queued])
                        box_free[r, t] = np.maximum(box_free[r, t],
                                                    (arrive + wait + race.box_cycle_s)[queued])
                        lap_s = lap_s + wait
                        pit_add[rows, i] += wait
                lap_s = lap_s + np.where(pitting, loss, 0.0)
                pit_add[rows, i] += np.where(pitting, loss, 0.0)

            upd = active
            np.add.at(total_time, (rows[upd], i[upd]), lap_s[upd])
            pit_upd = pitting
            if pit_upd.any():
                compound[rows[pit_upd], i[pit_upd]] = new_comp[pit_upd]
                tyre_age[rows[pit_upd], i[pit_upd]] = p_age[pit_upd]
                stops[rows[pit_upd], i[pit_upd]] += 1
                # in-lap plus the next two laps, mirroring the real data where
                # FastF1 flags pit_in on the in-lap and pit_out on the out-lap
                pit_cooldown[rows[pit_upd], i[pit_upd]] = 3
                plan_ptr[rows[pit_upd], i[pit_upd]] += 1
                last_stop_lap[rows[pit_upd], i[pit_upd]] = lap
                pitted_this_lap[rows[pit_upd], i[pit_upd]] = True
            age_upd = active & (new_comp < 0)
            tyre_age[rows[age_upd], i[age_upd]] += 1.0

        # ---- on-track position changes on green laps ---------------------
        green = ~sc_active
        if green.any():
            post_key = np.where(alive, total_time, _BIG)
            post_order = np.argsort(post_key, axis=1, kind="stable")
            overtakes += np.where(
                green,
                _count_inversions(pre_order, post_order, alive & (pit_cooldown == 0)),
                0,
            )

        pit_cooldown = np.maximum(pit_cooldown - 1, 0)
        pitted_prev_lap = pitted_this_lap

        # ---- SC bunching: preserve order, compress gaps to ~1s ------------
        if bunch.any():
            live_key = np.where(alive, total_time, _BIG)
            live_order = np.argsort(live_key, axis=1, kind="stable")
            n_live = alive.sum(axis=1)
            leader = total_time[rows, live_order[:, 0]]
            for rank in range(1, n):
                idx = live_order[:, rank]
                apply = bunch & (rank < n_live)
                capped = np.minimum(total_time[rows, idx], leader + rank * 1.0)
                total_time[rows[apply], idx[apply]] = capped[apply]

    # ---- classification: living by time, then retirees latest-first -------
    # One sort key does both blocks: finishers keep their race time, retirees
    # are pushed past every finisher and ordered by descending retirement lap
    # (a later retirement classifies ahead), ties falling back to car index.
    # The offset is kept just above the slowest race time on purpose — at 1e18
    # the spacing of a float64 exceeds a lap count, which would silently
    # collapse every retirement lap to the same key.
    offset = float(np.max(total_time)) + laps + 1.0
    key = np.where(alive, total_time, offset - retired_lap.astype(np.float64))
    finish_position = (
        np.argsort(np.argsort(key, axis=1, kind="stable"), axis=1, kind="stable") + 1
    ).astype(np.int32)

    return VectorResult(
        drivers=[c.driver_id for c in cars],
        total_time_s=total_time,
        finish_position=finish_position,
        n_stops=stops,
        retired=~alive,
        sc_laps=sc_total,
        n_overtakes=overtakes,
        n_reactions=reactions,
        end_state=VectorRaceState(
            lap=last_lap,
            compound_names=tuple(race.deg_mean),
            total_time=total_time.copy(),
            compound=compound.copy(),
            tyre_age=tyre_age.copy(),
            stops=stops.copy(),
            alive=alive.copy(),
            retired_lap=retired_lap.copy(),
            sc_remaining=sc_remaining.copy(),
            sc_total=sc_total.copy(),
            overtakes=overtakes.copy(),
            pit_cooldown=pit_cooldown.copy(),
            plan_ptr=plan_ptr.copy(),
            last_stop_lap=last_stop_lap.copy(),
            pitted_prev_lap=pitted_prev_lap.copy(),
            reactions=reactions.copy(),
            lap_frac=None,      # a completed lap leaves every car back on the line
            sc_until_s=None if sc_until is None else sc_until.copy(),  # see the scalar engine
            sc_until_vsc=None if sc_until is None else is_vsc.copy(),
            sc_from_s=(None if (sc_until is None or not np.isfinite(sc_from).any())
                       else sc_from.copy()),
        ),
    )


def _count_inversions(
    pre_order: np.ndarray, post_order: np.ndarray, eligible: np.ndarray
) -> np.ndarray:
    """Per scenario, count order flips between pre- and post-lap running order.

    This is the Kendall tau distance between the two rankings, restricted to
    eligible cars — still running at the end of the lap and not serving a pit
    stop during it: a pair contributes when it is ordered one way before the lap
    and the other way after. Same definition as the scalar engine and as the real
    per-lap position column, so the counts are directly comparable.
    """
    rank_pre = np.argsort(pre_order, axis=1, kind="stable")
    rank_post = np.argsort(post_order, axis=1, kind="stable")
    before = rank_pre[:, :, None] < rank_pre[:, None, :]
    after = rank_post[:, :, None] < rank_post[:, None, :]
    both_alive = eligible[:, :, None] & eligible[:, None, :]
    # each discordant pair is seen twice, as (a,b) and (b,a)
    return ((before != after) & both_alive).sum(axis=(1, 2)) // 2
