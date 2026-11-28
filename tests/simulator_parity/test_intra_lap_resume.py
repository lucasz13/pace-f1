"""Intra-lap resume and the pit-commit mask (v2 plan §6, motivated by D-43).

A lap-indexed engine cannot represent a decision that resolves inside a lap, and
D-43 measured that 78.5% of neutralisation decisions do. These tests cover the
state and engine changes that let a race be frozen part-way round the lap:

* `RaceState.lap_frac` — per car, how far into the next lap it already is;
* `RaceInputs.commit_frac` — where the pit gate sits, as a fraction of the lap.

The guarantees asserted are the ones the rest of the study leans on. First, that
nothing changed for the lap-boundary case, bit for bit, so every result measured
before this existed still stands. Second, that the two engines agree exactly in
the new mode as well, because the scalar engine is the correctness reference.
"""

import dataclasses

import numpy as np
import pytest

from pace_f1.sim.rng import make_scenarios
from pace_f1.sim.scalar_engine import simulate_race
from pace_f1.sim.state import CarInputs, RaceInputs, Strategy
from pace_f1.sim.vector_engine import simulate_races

from test_scalar_vector_parity import _race, _staggered


def _split(race, strategies, scen, at_lap):
    """Run to `at_lap` and return the boundary state, scalar and vector."""
    v = simulate_races(race, strategies, scen, until_lap=at_lap)
    return v.end_state


# --------------------------------------------------------------------------
# 1. the lap-boundary case is untouched
# --------------------------------------------------------------------------

@pytest.mark.parametrize("n_scen", [8, 16])
def test_zero_lap_frac_is_bit_identical_to_none(n_scen):
    """An explicit all-zero lap_frac must change nothing at all.

    This is the guard that every leverage number measured before intra-lap state
    existed (D-40 through D-44) is unaffected by its introduction.
    """
    race = _race()
    strat = _staggered(race)
    scen = make_scenarios(n_scen, len(race.cars), race.total_laps, seed=11)
    st = _split(race, strat, scen, at_lap=10)

    a = simulate_races(race, strat, scen, start_state=st)
    zero = np.zeros((n_scen, len(race.cars)))
    st_zero = dataclasses.replace(st, lap_frac=zero)
    b = simulate_races(race, strat, scen, start_state=st_zero)

    np.testing.assert_array_equal(a.total_time_s, b.total_time_s)
    np.testing.assert_array_equal(a.finish_position, b.finish_position)


def test_commit_frac_default_never_blocks_a_stop():
    """At the default commit_frac the gate is at the line and nothing is blocked."""
    race = _race()
    strat = _staggered(race)
    scen = make_scenarios(8, len(race.cars), race.total_laps, seed=3)
    assert race.commit_frac == 1.0
    full = simulate_races(race, strat, scen)
    # every car's single planned stop was taken
    assert (full.n_stops >= 1).all()


# --------------------------------------------------------------------------
# 2. the engines agree in the new mode
# --------------------------------------------------------------------------

@pytest.mark.parametrize("frac", [0.25, 0.5, 0.9])
def test_scalar_vector_parity_under_intra_lap_resume(frac):
    race = _race(commit_frac=0.7)
    strat = _staggered(race)
    scen = make_scenarios(12, len(race.cars), race.total_laps, seed=5)
    st = _split(race, strat, scen, at_lap=12)
    # a spread of positions round the lap, which is the realistic case
    lf = (frac + 0.1 * np.arange(len(race.cars))[None, :]) % 1.0
    lf = np.repeat(lf, st.n_scenarios, axis=0)
    st_v = dataclasses.replace(st, lap_frac=lf)

    vec = simulate_races(race, strat, scen, start_state=st_v)
    for s in range(st.n_scenarios):
        sca = simulate_race(race, strat, scen[s], start_state=st_v.scenario(s))
        np.testing.assert_allclose(
            vec.total_time_s[s], np.array([sca.total_time_s[c.driver_id] for c in race.cars]),
            rtol=0, atol=0,
            err_msg=f"scenario {s} diverged at lap_frac {frac}",
        )


# --------------------------------------------------------------------------
# 3. the new behaviour is real
# --------------------------------------------------------------------------

def test_a_partial_lap_costs_less_than_a_whole_one():
    """Resuming half way round must not charge the car for the whole lap."""
    race = _race(sc_prob_per_lap=0.0, retire_prob_per_lap=0.0)
    strat = {c.driver_id: Strategy(stops=((25, "HARD"),)) for c in race.cars}
    scen = make_scenarios(4, len(race.cars), race.total_laps, seed=7)
    st = _split(race, strat, scen, at_lap=10)

    whole = simulate_races(race, strat, scen, start_state=st, until_lap=11)
    half = dataclasses.replace(st, lap_frac=np.full((4, len(race.cars)), 0.5))
    part = simulate_races(race, strat, scen, start_state=half, until_lap=11)

    gained = whole.total_time_s - part.total_time_s
    assert (gained > 0).all(), "a partial lap must take strictly less time"
    # half a lap of a 90 s reference, give or take pace and tyre state
    assert 30.0 < float(np.median(gained)) < 70.0


def test_a_car_past_the_commit_point_cannot_pit_this_lap():
    """The whole point of the mask: the cheap stop is gone for a full lap."""
    race = _race(commit_frac=0.5, sc_prob_per_lap=0.0, retire_prob_per_lap=0.0)
    # every car plans to stop at the end of the very lap we resume into
    strat = {c.driver_id: Strategy(stops=((11, "HARD"),)) for c in race.cars}
    scen = make_scenarios(4, len(race.cars), race.total_laps, seed=9)
    st = _split(race, strat, scen, at_lap=10)

    before = dataclasses.replace(st, lap_frac=np.full((4, len(race.cars)), 0.2))
    after = dataclasses.replace(st, lap_frac=np.full((4, len(race.cars)), 0.8))
    r_before = simulate_races(race, strat, scen, start_state=before, until_lap=11)
    r_after = simulate_races(race, strat, scen, start_state=after, until_lap=11)

    assert (r_before.n_stops == st.stops + 1).all(), "car short of the gate should pit"
    assert (r_after.n_stops == st.stops).all(), "car past the gate must not pit"


def test_the_blocked_stop_is_only_deferred_not_lost():
    """A car denied the gate keeps its plan and stops on a later lap."""
    race = _race(commit_frac=0.5, sc_prob_per_lap=0.0, retire_prob_per_lap=0.0)
    strat = {c.driver_id: Strategy(stops=((11, "HARD"),)) for c in race.cars}
    scen = make_scenarios(4, len(race.cars), race.total_laps, seed=9)
    st = _split(race, strat, scen, at_lap=10)
    after = dataclasses.replace(st, lap_frac=np.full((4, len(race.cars)), 0.8))
    full = simulate_races(race, strat, scen, start_state=after)
    assert (full.n_stops >= 1).all(), "the plan pointer must survive a blocked lap"


def test_traffic_still_holds_on_the_resume_lap():
    """A blocked car must not drive through the one ahead on a partial lap.

    The follow constraint says where a held-up car may END the lap. An earlier
    version scaled the lap time *after* applying it, so on the resume lap the
    scaled time fell below the constraint and blocked cars passed through the
    car ahead for free. Nothing failed: the traffic model simply stopped
    binding, and measured leverage nearly doubled as positions became fluid.
    """
    race = _race(
        n_cars=6, sc_prob_per_lap=0.0, retire_prob_per_lap=0.0, noise_sd_pct=0.0,
        # heavy traffic: wide dirty-air window, passing essentially impossible
        dirty_air_gap_s=8.0, overtake_base_prob=0.0, overtake_pace_gain=0.0,
        follow_gap_min_s=0.5, follow_gap_spread_s=0.0,
    )
    strat = {c.driver_id: Strategy(stops=((30, "HARD"),)) for c in race.cars}
    scen = make_scenarios(6, len(race.cars), race.total_laps, seed=17)
    st = _split(race, strat, scen, at_lap=8)

    # a UNIFORM fraction cannot expose this: if every car is scaled by the same
    # factor the order is preserved whatever the constraint does. The field must
    # be spread, which is the realistic case and the one the bug bit.
    n = len(race.cars)
    for spread in (0.0, 0.3, 0.6):
        lf = np.tile(np.linspace(0.0, spread, n), (6, 1))
        r = simulate_races(race, strat, scen,
                           start_state=dataclasses.replace(st, lap_frac=lf), until_lap=9)
        order_before = np.argsort(st.total_time, axis=1)
        order_after = np.argsort(r.total_time_s, axis=1)
        # with passing switched off entirely, a partial lap must not reorder the
        # field; any inversion means the follow constraint stopped binding
        np.testing.assert_array_equal(
            order_before, order_after,
            err_msg=f"field reordered on a partial lap, spread {spread}, passing disabled",
        )


def test_a_partial_lap_cannot_make_a_gap_grow_backwards():
    """Scaling must shrink the lap, never invert who is ahead."""
    race = _race(sc_prob_per_lap=0.0, retire_prob_per_lap=0.0)
    strat = {c.driver_id: Strategy(stops=((30, "HARD"),)) for c in race.cars}
    scen = make_scenarios(4, len(race.cars), race.total_laps, seed=21)
    st = _split(race, strat, scen, at_lap=8)
    prev = None
    for frac in (0.0, 0.3, 0.6, 0.9):
        lf = np.full((4, len(race.cars)), frac)
        r = simulate_races(race, strat, scen,
                           start_state=dataclasses.replace(st, lap_frac=lf), until_lap=9)
        cur = r.total_time_s.mean()
        if prev is not None:
            assert cur < prev, "a larger lap_frac must leave less lap to cover"
        prev = cur


# --------------------------------------------------------------------------
# 4. the timed neutralisation (the last piece of v2 plan §6)
# --------------------------------------------------------------------------

def test_no_known_flag_leaves_the_stochastic_safety_car_untouched():
    """sc_until_s of None must reproduce the per-lap draw exactly."""
    race = _race(sc_prob_per_lap=0.2)
    strat = _staggered(race)
    scen = make_scenarios(8, len(race.cars), race.total_laps, seed=31)
    st = _split(race, strat, scen, at_lap=10)
    a = simulate_races(race, strat, scen, start_state=st)
    b = simulate_races(race, strat, scen,
                       start_state=dataclasses.replace(st, sc_until_s=None))
    np.testing.assert_array_equal(a.total_time_s, b.total_time_s)


@pytest.mark.parametrize("horizon", [30.0, 150.0, 400.0])
def test_scalar_vector_parity_under_a_timed_flag(horizon):
    race = _race(sc_prob_per_lap=0.0, retire_prob_per_lap=0.0)
    strat = _staggered(race)
    scen = make_scenarios(10, len(race.cars), race.total_laps, seed=33)
    st = _split(race, strat, scen, at_lap=12)
    until = st.total_time.min(axis=1) + horizon
    st_v = dataclasses.replace(st, sc_until_s=until)

    vec = simulate_races(race, strat, scen, start_state=st_v)
    for s in range(st.n_scenarios):
        sca = simulate_race(race, strat, scen[s], start_state=st_v.scenario(s))
        np.testing.assert_allclose(
            vec.total_time_s[s],
            np.array([sca.total_time_s[c.driver_id] for c in race.cars]),
            rtol=0, atol=0, err_msg=f"scenario {s} diverged at horizon {horizon}",
        )


def test_a_flag_lifting_mid_lap_lands_between_green_and_full_safety_car():
    """The point of the whole exercise: the lap is neither one nor the other."""
    race = _race(sc_prob_per_lap=0.0, retire_prob_per_lap=0.0, noise_sd_pct=0.0)
    strat = {c.driver_id: Strategy(stops=((30, "HARD"),)) for c in race.cars}
    scen = make_scenarios(4, len(race.cars), race.total_laps, seed=37)
    st = _split(race, strat, scen, at_lap=10)
    lead = st.total_time.min(axis=1)

    green = simulate_races(race, strat, scen, start_state=st, until_lap=11)
    # a horizon far beyond the lap keeps the flag out for all of it
    full = simulate_races(race, strat, scen, until_lap=11,
                          start_state=dataclasses.replace(st, sc_until_s=lead + 10_000.0))
    half = simulate_races(race, strat, scen, until_lap=11,
                          start_state=dataclasses.replace(st, sc_until_s=lead + 60.0))

    g = green.total_time_s.mean(); f = full.total_time_s.mean(); h = half.total_time_s.mean()
    assert g < h < f, f"expected green {g:.1f} < partial {h:.1f} < full SC {f:.1f}"


def test_the_pit_discount_follows_the_flag_the_car_pits_under():
    """A car pitting after the lift pays the full stop, not the discounted one.

    Comparing one car's race time across the two flag states does not show this:
    a safety-car lap is slower than the discount is worth, so the car under the
    flag finishes the lap later either way. The discount has to be isolated as
    the *difference a stop makes* within each flag state.
    """
    race = _race(n_cars=4, sc_prob_per_lap=0.0, retire_prob_per_lap=0.0,
                 noise_sd_pct=0.0, pit_loss_sd_s=0.0, pit_loss_mean_s=22.0,
                 sc_pit_discount=0.25)
    scen = make_scenarios(2, len(race.cars), race.total_laps, seed=41)
    pit = {c.driver_id: Strategy(stops=((11, "HARD"),)) for c in race.cars}
    stay = {c.driver_id: Strategy(stops=((30, "HARD"),)) for c in race.cars}
    st = _split(race, pit, scen, at_lap=10)
    lead = st.total_time.min(axis=1)

    def cost_of_stopping(until):
        kw = dict(start_state=dataclasses.replace(st, sc_until_s=until), until_lap=11)
        a = simulate_races(race, pit, scen, **kw).total_time_s
        b = simulate_races(race, stay, scen, **kw).total_time_s
        return float((a - b).mean())

    under = cost_of_stopping(lead + 10_000.0)   # flag out for the whole lap
    after = cost_of_stopping(lead + 1.0)        # flag gone almost at once

    assert after > under, (
        f"a stop under the flag must cost less than one after it: "
        f"under {under:.1f}s vs after {after:.1f}s"
    )
    # 22 s nominal, quartered under the flag
    assert 20.0 < after < 24.0, f"undiscounted stop should be about 22 s, got {after:.1f}"
    assert 4.0 < under < 7.0, f"discounted stop should be about 5.5 s, got {under:.1f}"


def test_flag_exposure_is_per_car_and_falls_down_the_order():
    """How much of the lap a car spends behind the flag depends on the car.

    The flag lifts at one wall-clock instant. A car's cumulative race time is
    when it began the lap, so the leader -- which has the SMALLEST cumulative
    time -- began earliest and is behind the flag for the largest share of its
    lap. Cars further back began later and are released earlier in their own
    lap. (That is the opposite of the intuition that a backmarker is "still
    under it", which confuses track position with race time.)

    The leader is used for the assertion because safety-car bunching caps every
    car except the leader, so the leader's time is the one not confounded by it.
    """
    race = _race(n_cars=8, sc_prob_per_lap=0.0, retire_prob_per_lap=0.0,
                 noise_sd_pct=0.0, sc_lap_factor=1.6)
    strat = {c.driver_id: Strategy(stops=((30, "HARD"),)) for c in race.cars}
    scen = make_scenarios(3, len(race.cars), race.total_laps, seed=53)
    st = _split(race, strat, scen, at_lap=10)
    t = st.total_time
    lead = t.min(axis=1)
    assert float((t.max(axis=1) - lead).mean()) > 5.0, "fixture needs a spread field"
    sc_lap = race.ref_lap_s * race.sc_lap_factor
    lead_idx = np.argmin(t, axis=1)[:, None]

    def leader_time(until):
        kw = {} if until is None else dict(sc_until_s=until)
        r = simulate_races(race, strat, scen, until_lap=11,
                           start_state=dataclasses.replace(st, **kw)).total_time_s
        return float(np.take_along_axis(r, lead_idx, axis=1).mean())

    green = leader_time(None)
    none_out = leader_time(lead)                 # lifts as the leader starts
    half_out = leader_time(lead + 0.5 * sc_lap)  # half the leader's lap
    all_out = leader_time(lead + 10_000.0)       # the whole lap

    assert abs(none_out - green) < 1e-6, (
        f"a flag that lifts before the lap begins must cost nothing, got {none_out - green:.3f}s")
    assert green < half_out < all_out, (
        f"exposure must be monotone: green {green:.1f} < half {half_out:.1f} < full {all_out:.1f}")
    # half a lap of exposure should cost about half the full-lap penalty
    assert 0.35 < (half_out - green) / (all_out - green) < 0.65


def test_a_random_safety_car_still_binds_after_the_modelled_flag_lifts():
    """Two neutralisations can overlap, and the lift of one does not end the other.

    When a modelled flag lifts part-way round a lap, the car returns to *its own
    pace* only if nothing else is holding the field. If the simulator's own
    stochastic safety car is running as well, the car stays at safety-car pace
    for the rest of the lap. An earlier version returned it to green pace,
    silently releasing a car that was still behind a safety car.
    """
    race = _race(n_cars=6, sc_prob_per_lap=1.0, retire_prob_per_lap=0.0,
                 noise_sd_pct=0.0, sc_lap_factor=1.6)
    strat = {c.driver_id: Strategy(stops=((30, "HARD"),)) for c in race.cars}
    scen = make_scenarios(3, len(race.cars), race.total_laps, seed=71)
    st = _split(race, strat, scen, at_lap=10)
    lead = st.total_time.min(axis=1)
    lead_idx = np.argmin(st.total_time, axis=1)[:, None]

    def leader_time(**kw):
        r = simulate_races(race, strat, scen, until_lap=11,
                           start_state=dataclasses.replace(st, **kw)).total_time_s
        return float(np.take_along_axis(r, lead_idx, axis=1).mean())

    # the stochastic safety car is certain here, so every lap is an SC lap
    no_modelled = leader_time()
    # a modelled flag that lifts a third of the way in must change nothing:
    # the random safety car is still out for the rest of the lap
    lifts_early = leader_time(sc_until_s=lead + 0.3 * race.ref_lap_s * race.sc_lap_factor)

    assert abs(lifts_early - no_modelled) < 1e-6, (
        f"a car still behind the stochastic safety car must not be released: "
        f"{lifts_early:.3f}s vs {no_modelled:.3f}s"
    )


# --------------------------------------------------------------------------
# 5. the stop-count plausibility bound (v3 Task 2)
# --------------------------------------------------------------------------

def test_no_plan_can_exceed_the_stop_bound():
    """The search must not be able to reach a twelve-stop plan.

    A converged equilibrium profile was found to carry plans of 5 to 12 stops in
    6% of cars. No Formula One race has been run with more than seven. Those
    plans are the search exploiting a region where the pit-cost model is wrong,
    and because the profile is a joint object, every other car in such a race is
    best-responding to a race that could not occur. The bound is enforced in the
    action space so the iteration never leaves the valid region.
    """
    from pace_f1.envs.gym_env import PitStopEnv, STAY_OUT

    race = _race(n_cars=6, total_laps=60, sc_prob_per_lap=0.0,
                 retire_prob_per_lap=0.0, event_id="2024_1")
    strat = _staggered(race)
    env = PitStopEnv(race, strat, race.cars[0].driver_id, seed=5, max_stops=3)
    env.reset()
    done = False
    while not done:
        m = env.action_masks()
        # always pit when it is legal to, which is the worst case for the bound
        a = next((i for i in range(len(m)) if m[i] and i != STAY_OUT), STAY_OUT)
        _, _, done, _, info = env.step(a)
    assert info["n_stops"] <= 3, (
        f"a policy that always pits reached {info['n_stops']} stops against a bound of 3")
    assert env.mask_hits["stop_bound"] > 0, "the bound never bound; the test proves nothing"


def test_the_default_stop_bound_does_not_bind_on_a_normal_plan():
    """A two-stop plan must be unaffected by the plausibility limit of 4."""
    from pace_f1.envs.gym_env import PitStopEnv, STAY_OUT, ACTION_COMPOUND

    race = _race(sc_prob_per_lap=0.0, retire_prob_per_lap=0.0, event_id="2024_1")
    strat = {c.driver_id: Strategy(stops=((14, "HARD"), (28, "MEDIUM"))) for c in race.cars}
    env = PitStopEnv(race, strat, race.cars[0].driver_id, seed=5)
    env.reset()
    plan = dict(strat[race.cars[0].driver_id].stops)
    done = False
    while not done:
        a = STAY_OUT
        c = plan.get(env.lap + 1)
        if c is not None:
            a = next(k for k, v in ACTION_COMPOUND.items() if v == c)
        m = env.action_masks()
        _, _, done, _, info = env.step(a if m[a] else STAY_OUT)
    assert info["n_stops"] == 2
    assert env.mask_hits["stop_bound"] == 0, "the default bound must not bind on a 2-stop plan"


@pytest.mark.parametrize("horizon", [40.0, 250.0])
def test_a_timed_flag_survives_a_lap_by_lap_resume(horizon):
    """The batched behaviour rollout advances one lap per call; a known flag must
    carry over in the end state, or a chained run silently loses it."""
    race = _race(sc_prob_per_lap=0.0, retire_prob_per_lap=0.0)
    strat = _staggered(race)
    scen = make_scenarios(6, len(race.cars), race.total_laps, seed=41)
    st = _split(race, strat, scen, at_lap=12)
    st = dataclasses.replace(st, sc_until_s=st.total_time.min(axis=1) + horizon)
    straight = simulate_races(race, strat, scen, start_state=st)
    chained = st
    for lap in range(13, race.total_laps + 1):
        out = simulate_races(race, strat, scen, start_state=chained, until_lap=lap)
        chained = out.end_state
    np.testing.assert_array_equal(out.total_time_s, straight.total_time_s)
    for s in range(st.n_scenarios):
        sca = st.scenario(s)
        for lap in range(13, race.total_laps + 1):
            sca = simulate_race(race, strat, scen[s], start_state=sca, until_lap=lap).end_state
        np.testing.assert_array_equal(sca.total_time, straight.total_time_s[s])


# --------------------------------------------------------------------------
# virtual safety car mode of the known flag (D-75)
# --------------------------------------------------------------------------

def _vsc_state(race, strat, scen, horizon, vsc=True):
    st = _split(race, strat, scen, at_lap=12)
    return dataclasses.replace(st, sc_until_s=st.total_time.min(axis=1) + horizon,
                               sc_until_vsc=np.full(st.n_scenarios, vsc))


@pytest.mark.parametrize("horizon", [60.0, 300.0])
def test_scalar_vector_parity_under_a_vsc(horizon):
    race = _race(sc_prob_per_lap=0.05, retire_prob_per_lap=0.0)
    strat = _staggered(race)
    scen = make_scenarios(8, len(race.cars), race.total_laps, seed=51)
    st = _vsc_state(race, strat, scen, horizon)
    vec = simulate_races(race, strat, scen, start_state=st)
    for s in range(st.n_scenarios):
        sca = simulate_race(race, strat, scen[s], start_state=st.scenario(s))
        np.testing.assert_allclose(vec.total_time_s[s],
                                   [sca.total_time_s[c.driver_id] for c in race.cars], rtol=0, atol=0)


def test_a_vsc_holds_the_gaps_and_a_safety_car_bunches_them():
    race = _race(sc_prob_per_lap=0.0, retire_prob_per_lap=0.0, noise_sd_pct=0.0,
                 randomize_pace=False, pit_loss_sd_s=0.0)
    strat = {c.driver_id: Strategy(stops=((35, "HARD"),)) for c in race.cars}
    scen = make_scenarios(1, len(race.cars), race.total_laps, seed=2)
    spread = lambda st: float(np.ptp(st.total_time[0]))
    base = _split(race, strat, scen, at_lap=12)
    out = {}
    for vsc in (True, False):
        st = _vsc_state(race, strat, scen, 3 * race.ref_lap_s, vsc=vsc)
        out[vsc] = simulate_races(race, strat, scen, start_state=st, until_lap=14).end_state
    assert spread(out[False]) < 0.5 * spread(base)          # SC: field compressed
    assert spread(out[True]) > 0.8 * spread(base)           # VSC: gaps kept


def test_the_vsc_pit_discount_applies_under_a_vsc():
    race = _race(sc_prob_per_lap=0.0, retire_prob_per_lap=0.0, noise_sd_pct=0.0,
                 randomize_pace=False, pit_loss_sd_s=0.0, vsc_pit_discount=0.8, sc_pit_discount=0.3)
    stay = {c.driver_id: Strategy(stops=((35, "HARD"),)) for c in race.cars}
    pit = dict(stay)
    pit["D07"] = Strategy(stops=((13, "HARD"),))          # last car: nobody to bunch onto
    scen = make_scenarios(1, len(race.cars), race.total_laps, seed=2)
    st = _vsc_state(race, stay, scen, 3 * race.ref_lap_s)
    k = 7
    t = lambda s: simulate_races(race, s, scen, start_state=st, until_lap=13).end_state.total_time[0, k]
    assert t(pit) - t(stay) == pytest.approx(race.pit_loss_mean_s * 0.8, abs=1e-6)


# --------------------------------------------------------------------------
# a flag declared after the resume instant (sc_from_s, D-75)
# --------------------------------------------------------------------------

@pytest.mark.parametrize("vsc", [True, False])
def test_scalar_vector_parity_with_a_later_declaration(vsc):
    race = _race(sc_prob_per_lap=0.03, retire_prob_per_lap=0.0)
    strat = _staggered(race)
    scen = make_scenarios(8, len(race.cars), race.total_laps, seed=61)
    st = _split(race, strat, scen, at_lap=12)
    lead = st.total_time.min(axis=1)
    st = dataclasses.replace(st, sc_from_s=lead + 40.0, sc_until_s=lead + 40.0 + 150.0,
                             sc_until_vsc=np.full(8, vsc))
    vec = simulate_races(race, strat, scen, start_state=st)
    for s in range(8):
        sca = simulate_race(race, strat, scen[s], start_state=st.scenario(s))
        np.testing.assert_allclose(vec.total_time_s[s],
                                   [sca.total_time_s[c.driver_id] for c in race.cars], rtol=0, atol=0)


def test_declared_in_the_past_equals_no_declaration_time():
    race = _race(sc_prob_per_lap=0.0, retire_prob_per_lap=0.0)
    strat = _staggered(race)
    scen = make_scenarios(4, len(race.cars), race.total_laps, seed=62)
    st = _split(race, strat, scen, at_lap=12)
    until = st.total_time.min(axis=1) + 200.0
    a = simulate_races(race, strat, scen, start_state=dataclasses.replace(st, sc_until_s=until))
    b = simulate_races(race, strat, scen, start_state=dataclasses.replace(
        st, sc_until_s=until, sc_from_s=st.total_time.min(axis=1) - 5.0))
    np.testing.assert_array_equal(a.total_time_s, b.total_time_s)


def test_a_late_declaration_runs_green_first_and_only_then_slows():
    race = _race(sc_prob_per_lap=0.0, retire_prob_per_lap=0.0, noise_sd_pct=0.0, randomize_pace=False)
    strat = {c.driver_id: Strategy(stops=((35, "HARD"),)) for c in race.cars}
    scen = make_scenarios(1, len(race.cars), race.total_laps, seed=3)
    st = _split(race, strat, scen, at_lap=12)
    lead = st.total_time.min(axis=1)
    t = lambda **kw: simulate_races(race, strat, scen, start_state=dataclasses.replace(st, **kw),
                                    until_lap=13).end_state.total_time[0, 0]
    green = t()
    early = t(sc_until_s=lead + 1e4, sc_until_vsc=np.array([True]))
    late = t(sc_until_s=lead + 1e4, sc_from_s=lead + 60.0, sc_until_vsc=np.array([True]))
    assert green < late < early
    # 60 s green, the rest of the lap at VSC pace
    lap = green - st.total_time[0, 0]
    expect = st.total_time[0, 0] + 60.0 + (1 - 60.0 / lap) * race.ref_lap_s * race.vsc_lap_factor
    assert late == pytest.approx(expect, rel=1e-6)
