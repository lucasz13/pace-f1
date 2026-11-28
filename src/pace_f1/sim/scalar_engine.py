"""Scalar reference race engine (Stage 2 v1).

One race, one scenario, lap by lap. Deliberately readable over fast: this is
the correctness reference the vectorized engine must match (README §10.4).

v1 models: posterior-sampled pace & degradation, compound bases, fuel/track
trend, pit loss (SC-discounted), SC deployment/duration, retirements,
dirty-air pace loss and probabilistic overtaking, mandatory two-compound rule
enforcement in legality checks. v1 omits: VSC as distinct from SC, warm-up
laps, wet transitions, lapped-traffic effects, red flags.
"""

from __future__ import annotations

import numpy as np

from pace_f1.sim.pass_model import pass_probability
from pace_f1.sim.rng import ScenarioRandomness
from pace_f1.sim.state import CarInputs, RaceInputs, RaceState, RivalRule, SimResult, Strategy


def legal_strategy(race: RaceInputs, car: CarInputs, strategy: Strategy) -> bool:
    """Tyre-rule legality: enough sets, and two distinct dry compounds if dry."""
    used = [car.start_compound] + [c for _, c in strategy.stops]
    sets = dict(car.tyre_sets)
    for compound in used:
        if sets.get(compound, 0) <= 0:
            return False
        sets[compound] -= 1
    if race.mandatory_two_compounds and len(set(used)) < 2:
        return False
    if any(not 1 <= lap < race.total_laps for lap, _ in strategy.stops):
        return False
    return True


def simulate_race(
    race: RaceInputs,
    strategies: dict[str, Strategy],
    rnd: ScenarioRandomness,
    start_state: RaceState | None = None,
    until_lap: int | None = None,
    rival_rule: RivalRule | None = None,
) -> SimResult:
    """Simulate one scenario, optionally resuming from / stopping at a lap.

    `start_state` resumes after that state's completed lap; `until_lap` stops
    after completing that lap (the result's classification is then provisional).
    With the same `rnd`, resume(run_until(L)) reproduces the straight-through
    run exactly — the foundation for decision-time planning and CRN branch
    regret. The passed state is never mutated.
    """
    cars = race.cars
    n = len(cars)
    assert rnd.n_cars == n and rnd.n_laps >= race.total_laps
    first_lap = 1 if start_state is None else start_state.lap + 1
    last_lap = race.total_laps if until_lap is None else until_lap
    if not (1 <= first_lap <= last_lap + 1 and last_lap <= race.total_laps):
        raise ValueError(
            f"bad lap range: resume after {first_lap - 1}, stop after {last_lap}, "
            f"race has {race.total_laps} laps"
        )

    # per-scenario latent draws (CRN: same object -> same latent world)
    if race.randomize_pace:
        pace = np.array(
            [c.pace_mean + c.pace_sd * rnd.pace_draw[i] for i, c in enumerate(cars)]
        )
        deg = {
            comp: max(
                race.deg_mean[comp] + race.deg_sd[comp] * float(rnd.deg_draw[k]),
                0.0,
            )
            for k, comp in enumerate(race.deg_mean)
        }
    else:
        pace = np.array([c.pace_mean for c in cars])
        deg = {c: max(v, 0.0) for c, v in race.deg_mean.items()}

    # nominal plans as (lap, compound) lists walked by a per-car pointer, so a
    # reactive rule can consume the next stop early without adding stops
    plans = [list(strategies[c.driver_id].stops) for c in cars]
    plan_ages = [strategies[c.driver_id].stop_ages for c in cars]
    ruled = np.array(
        [rival_rule is not None and c.driver_id not in rival_rule.exclude for c in cars]
    )

    if start_state is None:
        total_time = np.zeros(n)
        # grid spacing approximates lap-1 spread
        order0 = np.argsort([c.grid_position for c in cars])
        for rank, idx in enumerate(order0):
            total_time[idx] = rank * 0.3
        compound = [c.start_compound for c in cars]
        tyre_age = np.zeros(n)
        stops = np.zeros(n, dtype=int)
        alive = np.ones(n, dtype=bool)
        retired_lap = np.full(n, -1)
        sc_remaining = 0
        sc_total = 0
        overtakes = 0
        # laps for which a car is still excluded from the pass count after a stop
        pit_cooldown = np.zeros(n, dtype=int)
        plan_ptr = np.zeros(n, dtype=int)
        last_stop_lap = np.zeros(n, dtype=int)
        pitted_prev_lap = np.zeros(n, dtype=bool)
        reactions = 0
        resume_frac = None
        sc_until = None
        is_vsc = False
        sc_from = -np.inf
    else:
        st = start_state
        total_time = st.total_time.astype(float).copy()
        compound = list(st.compound)
        tyre_age = st.tyre_age.astype(float).copy()
        stops = st.stops.astype(int).copy()
        alive = st.alive.astype(bool).copy()
        retired_lap = st.retired_lap.astype(int).copy()
        sc_remaining = int(st.sc_remaining)
        sc_total = int(st.sc_total)
        overtakes = int(st.overtakes)
        pit_cooldown = st.pit_cooldown.astype(int).copy()
        plan_ptr = (np.zeros(n, dtype=int) if st.plan_ptr is None else st.plan_ptr.astype(int).copy())
        last_stop_lap = (np.zeros(n, dtype=int) if st.last_stop_lap is None else st.last_stop_lap.astype(int).copy())
        pitted_prev_lap = (np.zeros(n, dtype=bool) if st.pitted_prev_lap is None else st.pitted_prev_lap.astype(bool).copy())
        reactions = int(st.reactions)
        resume_frac = (None if st.lap_frac is None
                       else np.clip(st.lap_frac.astype(float), 0.0, 1.0).copy())
        sc_until = None if st.sc_until_s is None else float(st.sc_until_s)
        is_vsc = bool(st.sc_until_vsc) if st.sc_until_vsc is not None else False
        sc_from = -np.inf if st.sc_from_s is None else float(st.sc_from_s)

    if race.vsc_prob_per_lap > 0.0 and sc_until is None:
        sc_until = -np.inf          # random VSC via the timed-flag path; see the vector engine

    for lap in range(first_lap, last_lap + 1):
        li = lap - 1
        # --- track status ---
        if sc_remaining > 0:
            sc_remaining -= 1
            sc_active = True
        else:
            sc_active = rnd.sc_events[li] < race.sc_prob_per_lap
            if sc_active:
                sc_remaining = max(
                    1, int(round(race.sc_mean_laps * (0.5 + rnd.sc_duration[li])))
                )
                sc_remaining -= 1
        sc_stoch = sc_active
        known = False
        if sc_until is not None:
            # scenario-level flag only; see the vector engine
            lead_t = min((total_time[k] for k in range(n) if alive[k]), default=0.0)
            # out at some point of the leader's lap
            known = bool(sc_until > lead_t and sc_from < lead_t + race.ref_lap_s)
            sc_active = sc_active or known
        if (race.vsc_prob_per_lap > 0.0 and not sc_active and alive.any()
                and rnd.vsc_events[li] < race.vsc_prob_per_lap):
            # random VSC (D-97); see the vector engine
            lead_t = min((total_time[k] for k in range(n) if alive[k]), default=0.0)
            n_vsc = max(1.0, float(np.round(race.vsc_mean_laps * (0.5 + rnd.vsc_duration[li]))))
            sc_from = lead_t
            sc_until = lead_t + n_vsc * race.ref_lap_s * race.vsc_lap_factor
            is_vsc = True
            known = sc_active = True
        # a VSC holds the gaps: only a safety car bunches the field (D-75)
        bunch = sc_stoch or (known and not is_vsc)
        flag_disc = race.sc_pit_discount if (sc_stoch or not is_vsc) else race.vsc_pit_discount
        if sc_active:
            sc_total += 1

        # running order before this lap (by cumulative time)
        order = [i for i in np.argsort(total_time) if alive[i]]
        # Cumulative times frozen at the start of the lap. The on-track gap must
        # compare two cars at the SAME point in the race: cars ahead are handled
        # earlier in this loop and have already had this lap added, so comparing
        # live totals compares car i through lap L-1 against car j through lap L
        # — an offset of a full lap time, which silently disabled traffic
        # entirely (no gap ever fell inside the dirty-air window).
        pre_time = total_time.copy()

        lap_times = np.full(n, np.nan)
        pitted_this_lap = np.zeros(n, dtype=bool)
        box_arrive: dict[str, float] = {}   # first arrival at each team's box this lap
        box_free: dict[str, float] = {}     # when that box can release the next car
        pit_add = np.zeros(n)               # pit-lane time added this lap (D-72)
        for pos_idx, i in enumerate(order):
            car = cars[i]
            # --- retirement ---
            if rnd.retirement_events[i, li] < race.retire_prob_per_lap:
                alive[i] = False
                retired_lap[i] = lap
                continue

            comp = compound[i]
            # --- intra-lap resume: how much of this lap is left to cover -----
            # Every term below that is a cost of covering ground is scaled by
            # `rem`; the fixed pit loss and the follow constraint are not. The
            # follow constraint is a statement about where the car may END the
            # lap, so it must be applied to the already-scaled time and last of
            # all -- scaling after it let a blocked car drive straight through
            # the car ahead, which silently destroyed the traffic model on the
            # resume lap. `rem` is 1.0 on every ordinary lap.
            frac_i = 0.0
            if resume_frac is not None and lap == first_lap:
                frac_i = float(resume_frac[i])
            rem = 1.0 - frac_i

            base = (
                pace[i]
                + race.base_mean.get(comp, 0.0)
                + deg[comp] * (tyre_age[i] / 10.0)
                + race.fuel_effect_pct * (lap / race.total_laps)
            )
            lap_s = race.ref_lap_s * (1.0 + base / 100.0) * rem
            lap_s += race.ref_lap_s * (race.noise_sd_pct / 100.0) * rnd.lap_noise[i, li] * rem
            lap_s_green = lap_s

            sc_lap_s = race.ref_lap_s * race.sc_lap_factor * rem
            under_flag = sc_active
            if sc_active:
                lap_s = sc_lap_s
            if sc_until is not None:
                # applied to every car; see the vector engine for why there is no
                # branch on whether the leader has been released yet
                fl_s = race.ref_lap_s * race.vsc_lap_factor * rem if is_vsc else sc_lap_s
                green_s = sc_lap_s if sc_stoch else lap_s_green
                # green until the flag is declared, neutralised until it lifts,
                # green again: three pieces of one lap, by distance
                t0 = total_time[i]
                g1 = min(max(sc_from - t0, 0.0), green_s)
                r = 1.0 - (g1 / green_s if green_s > 0 else 0.0)
                avail = min(max(sc_until - (t0 + g1), 0.0), r * fl_s)
                frac_sc = avail / fl_s if fl_s > 0 else 0.0
                lap_s = g1 + avail + (r - frac_sc) * green_s
                end = t0 + lap_s
                under_flag = sc_stoch or (sc_from < end < sc_until)
            if not sc_active:
                # --- dirty air / overtaking against car directly ahead ---
                if pos_idx > 0:
                    j = order[pos_idx - 1]
                    gap = pre_time[i] - pre_time[j]
                    if gap >= 0:
                        # Dirty air is a PACE cost and is gated on proximity:
                        # full cost right behind, tapering to nothing at the edge
                        # of the wake.
                        if gap < race.dirty_air_gap_s:
                            proximity = 1.0 - gap / race.dirty_air_gap_s
                            lap_s += race.dirty_air_penalty_s * proximity * rem

                        # Track position is a SEPARATE constraint, and gating it
                        # on the same window was the bug: a car 2.1 s back with a
                        # 2.5 s pace advantage simply crossed over untouched, so
                        # 39 of every 43 simulated passes never consulted this
                        # model at all and driving the pass rate to zero left the
                        # count unchanged. A car may not finish the lap ahead of
                        # the car it started behind unless it earns the pass,
                        # whatever the starting gap. The constraint is inert for
                        # a car too far back to cross anyway.
                        ahead_pace = pace[j] + deg[compound[j]] * (tyre_age[j] / 10.0)
                        my_pace = pace[i] + deg[comp] * (tyre_age[i] / 10.0)
                        delta = ahead_pace - my_pace  # >0: we are faster
                        # being close is what puts a car in position to attack
                        closeness = max(0.0, 1.0 - gap / race.dirty_air_gap_s)
                        if race.pass_logit_base is None:
                            p_pass = np.clip(
                                (
                                    race.overtake_base_prob
                                    + race.overtake_pace_gain * delta
                                )
                                * race.overtake_difficulty
                                * closeness,
                                0.0,
                                0.95,
                            )
                        else:
                            # v4 (D-94): the full pace gap, compound base pace
                            # included, with a per-circuit threshold
                            gap_s = (delta + race.base_mean.get(compound[j], 0.0)
                                     - race.base_mean.get(comp, 0.0)) * race.ref_lap_s / 100.0
                            p_pass = pass_probability(race.pass_logit_base, race.pass_logit_pace,
                                                      race.pass_logit_prox, gap_s, closeness)
                        if rnd.overtake_uniforms[i, li] >= p_pass:
                            # Held up: settle at a stochastic station-keeping gap
                            # rather than a fixed one. A constant gap parked the
                            # field at identical spacing, so any perturbation
                            # flipped whole trains of cars at once.
                            follow_gap = (
                                race.follow_gap_min_s
                                + race.follow_gap_spread_s
                                * float(rnd.follow_uniforms[i, li])
                            )
                            # where j left the track: without its pit-lane time (D-72)
                            ahead_t = total_time[j] if race.legacy_pit_blocking else total_time[j] - pit_add[j]
                            min_follow = ahead_t + follow_gap - total_time[i]
                            lap_s = max(lap_s, min_follow)

            # --- pit stop at end of this lap? (nominal plan, walked by pointer) ---
            # A car past the commit point cannot reach the pit entry on this
            # lap (D-43). At commit_frac 1.0 the gate is at the line and this is
            # always true, which is the pre-intra-lap behaviour.
            can_commit = frac_i < race.commit_frac
            new_comp = None
            ptr = plan_ptr[i]
            if ptr < len(plans[i]):
                p_lap, p_comp = plans[i][ptr]
                # `<=`, not `==`: a stop the commit gate blocked is overdue,
                # not cancelled (see the vector engine).
                if p_lap <= lap and can_commit:
                    new_comp = p_comp
                elif (
                    can_commit
                    and ruled[i]
                    and 0 < p_lap - lap <= rival_rule.sc_window_laps
                    and lap - last_stop_lap[i] >= rival_rule.min_stint
                ):
                    # reactive rule: bring the next planned stop forward
                    threat = False
                    if sc_active:
                        threat = True
                    elif pos_idx + 1 < len(order):
                        behind = order[pos_idx + 1]
                        if pitted_prev_lap[behind] and (
                            pre_time[behind] - pre_time[i] <= rival_rule.undercut_gap_s
                        ):
                            threat = True
                    if threat:
                        new_comp = p_comp
                        reactions += 1
            if new_comp is not None:
                plan_ptr[i] = ptr + 1
                last_stop_lap[i] = lap
                pitted_this_lap[i] = True
                loss = race.pit_loss_mean_s + race.pit_loss_sd_s * rnd.pit_noise[i, li]
                loss = max(loss, 12.0)
                if under_flag:
                    loss *= flag_disc
                team = car.team_id
                if race.box_cycle_s > 0 and team is not None:
                    # the queue, identical to the vector engine. A car that
                    # arrives before its already-processed teammate (it passed
                    # them this lap) is not made to wait: an approximation.
                    arrive = total_time[i] + lap_s
                    wait = 0.0
                    if team in box_arrive and arrive >= box_arrive[team]:
                        wait = max(box_free[team] - arrive, 0.0)
                    box_arrive.setdefault(team, arrive)
                    box_free[team] = max(box_free.get(team, -np.inf), arrive + wait + race.box_cycle_s)
                    lap_s += wait
                    pit_add[i] += wait
                lap_s += loss
                pit_add[i] += loss
                compound[i] = new_comp
                tyre_age[i] = float(plan_ages[i][ptr]) if plan_ages[i] else 0.0
                stops[i] += 1
                # in-lap plus the next two laps, mirroring the real data where
                # FastF1 flags pit_in on the in-lap and pit_out on the out-lap
                pit_cooldown[i] = 3
            else:
                tyre_age[i] += 1.0

            lap_times[i] = lap_s
            total_time[i] += lap_s

        # On-track position changes this lap, counted as order inversions among
        # cars running at both ends of the lap. Cars inside a pit cycle are
        # excluded so a stop is not scored as a run of passes; the identical
        # window is excluded from the real per-lap position column, so the two
        # counts are measured the same way.
        if not sc_active:
            after = [i for i in np.argsort(total_time) if alive[i]]
            before_rank = {
                c: r
                for r, c in enumerate(order)
                if alive[c] and pit_cooldown[c] == 0
            }
            seq = [before_rank[c] for c in after if c in before_rank]
            overtakes += sum(
                1
                for a in range(len(seq))
                for b in range(a + 1, len(seq))
                if seq[a] > seq[b]
            )

        pit_cooldown = np.maximum(pit_cooldown - 1, 0)
        pitted_prev_lap = pitted_this_lap

        # SC bunches the field: running order is preserved, gaps compress to ~1s
        if bunch:
            live = [i for i in np.argsort(total_time) if alive[i]]
            leader_t = total_time[live[0]]
            for rank, i in enumerate(live[1:], start=1):
                total_time[i] = min(total_time[i], leader_t + rank * 1.0)

    live = [i for i in np.argsort(total_time) if alive[i]]
    dead = sorted(
        [i for i in range(n) if not alive[i]], key=lambda i: -retired_lap[i]
    )
    finish = [cars[i].driver_id for i in live] + [cars[i].driver_id for i in dead]
    return SimResult(
        finish_order=finish,
        total_time_s={cars[i].driver_id: float(total_time[i]) for i in range(n)},
        n_stops={cars[i].driver_id: int(stops[i]) for i in range(n)},
        retired={cars[i].driver_id for i in range(n) if not alive[i]},
        sc_laps=sc_total,
        n_overtakes=overtakes,
        n_reactions=reactions,
        end_state=RaceState(
            lap=last_lap,
            total_time=total_time.copy(),
            compound=tuple(compound),
            tyre_age=tyre_age.copy(),
            stops=stops.copy(),
            alive=alive.copy(),
            retired_lap=retired_lap.copy(),
            sc_remaining=int(sc_remaining),
            sc_total=int(sc_total),
            overtakes=int(overtakes),
            pit_cooldown=pit_cooldown.copy(),
            plan_ptr=plan_ptr.copy(),
            last_stop_lap=last_stop_lap.copy(),
            pitted_prev_lap=pitted_prev_lap.copy(),
            reactions=int(reactions),
            lap_frac=None,      # a completed lap leaves every car back on the line
            # a known flag is a wall-clock instant: it carries over, so a run
            # resumed lap by lap equals the straight-through run
            sc_until_s=sc_until,
            sc_until_vsc=None if sc_until is None else is_vsc,
            sc_from_s=None if (sc_until is None or not np.isfinite(sc_from)) else sc_from,
        ),
    )


def i_to_key(cars: list[CarInputs], i: int) -> str:
    return cars[i].driver_id
