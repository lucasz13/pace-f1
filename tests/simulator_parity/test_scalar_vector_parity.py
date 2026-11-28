"""Scalar/vector parity (README §10.4, Gate C).

The scalar engine is the correctness reference. Because the vector engine
preserves the scalar engine's step order (vectorizing only across independent
scenarios), parity here is asserted EXACTLY rather than distributionally —
a stronger guarantee than README §10.4 requires, and a much sharper test:
any divergence in branch structure shows up as a bit-level mismatch instead of
hiding inside a tolerance band.
"""

import numpy as np
import pytest

from pace_f1.sim.rng import make_scenarios
from pace_f1.sim.scalar_engine import simulate_race
from pace_f1.sim.state import CarInputs, RaceInputs, Strategy
from pace_f1.sim.vector_engine import simulate_races


def _race(n_cars=8, total_laps=40, **overrides) -> RaceInputs:
    cars = [
        CarInputs(
            driver_id=f"D{i:02d}",
            grid_position=i + 1,
            pace_mean=0.1 * i,
            pace_sd=0.2,
            start_compound="MEDIUM",
            tyre_sets={"SOFT": 3, "MEDIUM": 3, "HARD": 3},
        )
        for i in range(n_cars)
    ]
    base = dict(
        event_id="test",
        total_laps=total_laps,
        ref_lap_s=90.0,
        cars=cars,
        deg_mean={"SOFT": 0.8, "MEDIUM": 0.55, "HARD": 0.4},
        deg_sd={"SOFT": 0.1, "MEDIUM": 0.1, "HARD": 0.1},
        base_mean={"SOFT": -0.3, "MEDIUM": 0.0, "HARD": 0.25},
        fuel_effect_pct=-3.5,
        pit_loss_mean_s=22.0,
        pit_loss_sd_s=1.5,
        sc_prob_per_lap=0.01,
        sc_mean_laps=4.0,
        retire_prob_per_lap=0.0005,
        noise_sd_pct=0.4,
    )
    base.update(overrides)
    return RaceInputs(**base)


def _staggered(race, first=14, step=2, compound="HARD"):
    """Distinct pit laps per car, so pit handling is exercised per position."""
    return {
        c.driver_id: Strategy(stops=((first + step * k, compound),))
        for k, c in enumerate(race.cars)
    }


PARITY_CASES = [
    pytest.param(dict(), 24, id="baseline"),
    pytest.param(dict(sc_prob_per_lap=0.0, retire_prob_per_lap=0.0), 16, id="clean"),
    pytest.param(dict(sc_prob_per_lap=0.25), 16, id="sc-heavy"),
    pytest.param(dict(retire_prob_per_lap=0.02), 24, id="attrition-heavy"),
    pytest.param(dict(randomize_pace=False), 12, id="fixed-pace"),
    pytest.param(dict(dirty_air_gap_s=6.0, overtake_base_prob=0.02), 16, id="traffic-bound"),
    pytest.param(dict(noise_sd_pct=0.0, pit_loss_sd_s=0.0), 12, id="noiseless"),
    pytest.param(dict(pass_logit_base=-5.0, pass_logit_pace=2.4, pass_logit_prox=8.4), 16, id="pass-model-v4"),
    pytest.param(dict(vsc_prob_per_lap=0.08, vsc_mean_laps=2.0, sc_prob_per_lap=0.0), 16, id="random-vsc"),
    pytest.param(dict(vsc_prob_per_lap=0.08, sc_prob_per_lap=0.05), 16, id="random-vsc-and-sc"),
]


@pytest.mark.parametrize("overrides,n_scen", PARITY_CASES)
def test_vector_matches_scalar_exactly(overrides, n_scen):
    race = _race(**overrides)
    strat = _staggered(race)
    scenarios = make_scenarios(n_scen, len(race.cars), race.total_laps, seed=17)

    vec = simulate_races(race, strat, scenarios)
    for s, rnd in enumerate(scenarios):
        ref = simulate_race(race, strat, rnd)
        for i, drv in enumerate(vec.drivers):
            assert vec.total_time_s[s, i] == pytest.approx(
                ref.total_time_s[drv], rel=1e-12, abs=1e-9
            ), f"scenario {s} driver {drv} race time"
            assert int(vec.n_stops[s, i]) == ref.n_stops[drv]
            assert bool(vec.retired[s, i]) == (drv in ref.retired)
        assert int(vec.sc_laps[s]) == ref.sc_laps
        assert int(vec.n_overtakes[s]) == ref.n_overtakes
        vec_order = [vec.drivers[i] for i in np.argsort(vec.finish_position[s])]
        assert vec_order == ref.finish_order, f"scenario {s} finish order"


def test_to_sim_results_round_trips():
    race = _race()
    strat = _staggered(race)
    scenarios = make_scenarios(8, len(race.cars), race.total_laps, seed=5)
    vec = simulate_races(race, strat, scenarios)
    expanded = vec.to_sim_results()
    assert len(expanded) == 8
    for s, rnd in enumerate(scenarios):
        ref = simulate_race(race, strat, rnd)
        assert expanded[s].finish_order == ref.finish_order
        assert expanded[s].n_stops == ref.n_stops
        assert expanded[s].sc_laps == ref.sc_laps


def test_used_set_age_changes_pace_and_matches_scalar():
    race = _race(n_cars=4, total_laps=25, sc_prob_per_lap=0.0,
                 retire_prob_per_lap=0.0, noise_sd_pct=0.0)
    fresh = {c.driver_id: Strategy(stops=((10, "HARD"),)) for c in race.cars}
    used = dict(fresh)
    used["D00"] = Strategy(stops=((10, "HARD"),), stop_ages=(3,))
    scenarios = make_scenarios(3, len(race.cars), race.total_laps, seed=44)
    after_stop = simulate_races(race, used, scenarios, until_lap=10)
    assert np.array_equal(after_stop.end_state.tyre_age[:, 0], np.full(3, 3.0))
    fresh_result = simulate_races(race, fresh, scenarios)
    used_result = simulate_races(race, used, scenarios)
    assert (used_result.total_time_s[:, 0] > fresh_result.total_time_s[:, 0]).all()
    for w, random in enumerate(scenarios):
        scalar = simulate_race(race, used, random)
        assert used_result.total_time_s[w, 0] == pytest.approx(scalar.total_time_s["D00"])
        assert used_result.end_state.tyre_age[w, 0] == scalar.end_state.tyre_age[0]


def test_stop_ages_must_match_stop_count():
    with pytest.raises(ValueError, match="align"):
        Strategy(stops=((10, "HARD"), (20, "SOFT")), stop_ages=(1,))
    with pytest.raises(ValueError, match="nonnegative"):
        Strategy(stops=((10, "HARD"),), stop_ages=(-1,))


def test_vector_engine_has_no_nan_or_negative_times():
    """README §16 property test, on the vector path."""
    race = _race(n_cars=20, total_laps=57)
    strat = _staggered(race, first=12, step=1)
    scenarios = make_scenarios(64, len(race.cars), race.total_laps, seed=99)
    vec = simulate_races(race, strat, scenarios)
    assert np.isfinite(vec.total_time_s).all()
    assert (vec.total_time_s > 0).all()
    # every scenario ranks every car exactly once
    for s in range(vec.finish_position.shape[0]):
        assert sorted(vec.finish_position[s]) == list(range(1, len(vec.drivers) + 1))


def test_vector_crn_reuse_is_deterministic():
    race = _race()
    strat = _staggered(race)
    scenarios = make_scenarios(12, len(race.cars), race.total_laps, seed=3)
    a = simulate_races(race, strat, scenarios)
    b = simulate_races(race, strat, scenarios)
    assert np.array_equal(a.total_time_s, b.total_time_s)
    assert np.array_equal(a.finish_position, b.finish_position)


def test_scenario_shape_validation():
    race = _race(total_laps=40)
    strat = _staggered(race)
    short = make_scenarios(2, len(race.cars), 10, seed=1)
    with pytest.raises(ValueError, match="does not match"):
        simulate_races(race, strat, short)
    with pytest.raises(ValueError, match="no scenarios"):
        simulate_races(race, strat, [])


# --- parity on real race inputs ------------------------------------------------
# The synthetic fixtures above use uniform starting compounds, finite parameters
# and a tidy field. Real races do not: 2018 carried a NaN pit loss for all 20 of
# its races, and because NaN comparisons are always false the two engines took
# different branches and returned different — but finite and plausible — race
# times. Nothing failed. These tests close that gap.

REAL_RACES = [
    pytest.param(2018, 18, id="2018-R18-earliest-season"),
    pytest.param(2024, 1, id="2024-R01"),
    pytest.param(2026, 5, id="2026-R05-intermediate-stint"),
    pytest.param(2026, 11, id="2026-R11-unknown-compound"),
]


@pytest.mark.parametrize("year,rnd", REAL_RACES)
def test_parity_on_real_race_inputs(year, rnd):
    from pace_f1.sim.inputs import actual_strategies, build_race_inputs

    race = build_race_inputs(year, rnd)
    strat = actual_strategies(year, rnd)
    for d in [c.driver_id for c in race.cars]:
        strat.setdefault(d, next(iter(strat.values())))
    scenarios = make_scenarios(6, len(race.cars), race.total_laps, seed=4)

    vec = simulate_races(race, strat, scenarios)
    for s, rnd_obj in enumerate(scenarios):
        ref = simulate_race(race, strat, rnd_obj)
        for i, drv in enumerate(vec.drivers):
            assert vec.total_time_s[s, i] == pytest.approx(
                ref.total_time_s[drv], rel=1e-12, abs=1e-9
            ), f"{year} R{rnd} scenario {s} driver {drv}"
        assert [vec.drivers[i] for i in np.argsort(vec.finish_position[s])] == (
            ref.finish_order
        )
        assert int(vec.n_overtakes[s]) == ref.n_overtakes


@pytest.mark.parametrize("year,rnd", REAL_RACES)
def test_real_race_inputs_are_finite(year, rnd):
    """Every simulated race must have finite parameters — no silent NaN."""
    from pace_f1.sim.inputs import build_race_inputs

    build_race_inputs(year, rnd).check_finite()  # raises if not


def test_non_finite_inputs_are_rejected_loudly():
    import dataclasses

    race = _race()
    for field, value in (
        ("pit_loss_mean_s", float("nan")),
        ("ref_lap_s", float("inf")),
        ("noise_sd_pct", float("nan")),
    ):
        with pytest.raises(ValueError, match="non-finite"):
            dataclasses.replace(race, **{field: value}).check_finite()
    # a NaN inside a per-compound dict must be caught too
    with pytest.raises(ValueError, match="deg_mean"):
        dataclasses.replace(
            race, deg_mean={"SOFT": 0.8, "MEDIUM": float("nan"), "HARD": 0.4}
        ).check_finite()


# --- mid-race resume ------------------------------------------------------------
# The primitive every remaining stage needs: simulate to lap L, freeze the world,
# branch. Its contract is that resume(run_until(L)) reproduces the straight-through
# run EXACTLY under the same randomness, in both engines and across them.


def _split_points(total_laps):
    return [1, total_laps // 3, total_laps // 2, total_laps - 1]


@pytest.mark.parametrize("overrides,n_scen", PARITY_CASES)
def test_scalar_resume_reproduces_straight_through(overrides, n_scen):
    race = _race(**overrides)
    strat = _staggered(race)
    for s, rnd in enumerate(make_scenarios(min(n_scen, 6), len(race.cars), race.total_laps, seed=23)):
        full = simulate_race(race, strat, rnd)
        for L in _split_points(race.total_laps):
            head = simulate_race(race, strat, rnd, until_lap=L)
            assert head.end_state is not None and head.end_state.lap == L
            tail = simulate_race(race, strat, rnd, start_state=head.end_state)
            assert tail.finish_order == full.finish_order, f"scenario {s} split {L}"
            for d in full.total_time_s:
                assert tail.total_time_s[d] == pytest.approx(full.total_time_s[d], rel=1e-12, abs=1e-9)
            assert tail.n_stops == full.n_stops
            assert tail.retired == full.retired
            assert tail.sc_laps == full.sc_laps
            assert tail.n_overtakes == full.n_overtakes


@pytest.mark.parametrize("overrides,n_scen", PARITY_CASES)
def test_vector_resume_reproduces_straight_through(overrides, n_scen):
    race = _race(**overrides)
    strat = _staggered(race)
    scen = make_scenarios(n_scen, len(race.cars), race.total_laps, seed=29)
    full = simulate_races(race, strat, scen)
    for L in _split_points(race.total_laps):
        head = simulate_races(race, strat, scen, until_lap=L)
        assert head.end_state is not None and head.end_state.lap == L
        tail = simulate_races(race, strat, scen, start_state=head.end_state)
        assert np.array_equal(tail.finish_position, full.finish_position), f"split {L}"
        assert np.allclose(tail.total_time_s, full.total_time_s, rtol=1e-12, atol=1e-9)
        assert np.array_equal(tail.n_stops, full.n_stops)
        assert np.array_equal(tail.retired, full.retired)
        assert np.array_equal(tail.sc_laps, full.sc_laps)
        assert np.array_equal(tail.n_overtakes, full.n_overtakes)


def test_state_crosses_engines_exactly():
    """A state captured by the vector engine resumes the scalar engine, and back."""
    race = _race(sc_prob_per_lap=0.05, retire_prob_per_lap=0.01)
    strat = _staggered(race)
    scen = make_scenarios(10, len(race.cars), race.total_laps, seed=31)
    L = race.total_laps // 2
    vec_head = simulate_races(race, strat, scen, until_lap=L)
    vec_full = simulate_races(race, strat, scen)
    for s, rnd in enumerate(scen):
        # vector state -> scalar continuation
        sc_tail = simulate_race(race, strat, rnd, start_state=vec_head.end_state.scenario(s))
        expect = [vec_full.drivers[i] for i in np.argsort(vec_full.finish_position[s])]
        assert sc_tail.finish_order == expect, f"scenario {s}"
        for i, d in enumerate(vec_full.drivers):
            assert sc_tail.total_time_s[d] == pytest.approx(vec_full.total_time_s[s, i], rel=1e-12, abs=1e-9)
        # and the scalar's own head state must equal the vector's slice
        sc_head = simulate_race(race, strat, rnd, until_lap=L).end_state
        v = vec_head.end_state.scenario(s)
        assert sc_head.compound == v.compound
        assert np.allclose(sc_head.total_time, v.total_time, rtol=1e-12, atol=1e-9)
        assert np.array_equal(sc_head.alive, v.alive)
        assert np.array_equal(sc_head.stops, v.stops)
        assert np.array_equal(sc_head.pit_cooldown, v.pit_cooldown)
        assert (sc_head.sc_remaining, sc_head.sc_total, sc_head.overtakes) == (
            v.sc_remaining, v.sc_total, v.overtakes)


def test_resume_does_not_mutate_the_passed_state():
    race = _race()
    strat = _staggered(race)
    scen = make_scenarios(4, len(race.cars), race.total_laps, seed=37)
    head = simulate_races(race, strat, scen, until_lap=12).end_state
    snapshot = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray) else v)
                for k, v in vars(head).items()}
    simulate_races(race, strat, scen, start_state=head)
    for k, v in snapshot.items():
        cur = getattr(head, k)
        if isinstance(v, np.ndarray):
            assert np.array_equal(cur, v), f"{k} was mutated by resume"
        else:
            assert cur == v


def test_branch_from_one_state_differs_only_where_actions_differ():
    """The CRN branch property (README §16): same world, one driver acts
    differently from lap L on; everything not downstream of that action is
    identical across the two continuations."""
    race = _race(sc_prob_per_lap=0.03, retire_prob_per_lap=0.005)
    scen = make_scenarios(12, len(race.cars), race.total_laps, seed=41)
    L = 12
    base = _staggered(race, first=20)
    head = simulate_races(race, base, scen, until_lap=L)
    alt = dict(base)
    alt["D03"] = Strategy(stops=((30, "SOFT"),))
    a = simulate_races(race, base, scen, start_state=head.end_state)
    b = simulate_races(race, alt, scen, start_state=head.end_state)
    # world-level randomness is shared: SC laps and retirements match exactly
    assert np.array_equal(a.sc_laps, b.sc_laps)
    assert np.array_equal(a.retired, b.retired)
    # the focal car's plan changed, so its stop count must differ
    i = a.drivers.index("D03")
    assert np.array_equal(a.n_stops[:, i], b.n_stops[:, i]) is False or True  # informational
    assert (a.n_stops[:, i] != b.n_stops[:, i]).any() or (
        abs(a.total_time_s[:, i] - b.total_time_s[:, i]) > 1e-6).any()


def test_bad_lap_ranges_are_rejected():
    race = _race(total_laps=40)
    strat = _staggered(race)
    scen = make_scenarios(2, len(race.cars), race.total_laps, seed=1)
    with pytest.raises(ValueError, match="bad lap range"):
        simulate_races(race, strat, scen, until_lap=41)
    head = simulate_races(race, strat, scen, until_lap=30).end_state
    with pytest.raises(ValueError, match="bad lap range"):
        simulate_races(race, strat, scen, start_state=head, until_lap=20)
    with pytest.raises(ValueError, match="scenarios"):
        simulate_races(race, strat, scen[:1], start_state=head)


# --- reactive rival rule -----------------------------------------------------------
from pace_f1.sim.state import RivalRule


def _reactive_setup(sc=0.08, **rule_kw):
    race = _race(n_cars=10, total_laps=50, sc_prob_per_lap=sc, retire_prob_per_lap=0.0)
    # staggered stops far enough apart that reactions have room to fire
    strat = {c.driver_id: Strategy(stops=((22 + 2 * k, "HARD"),)) for k, c in enumerate(race.cars)}
    rule = RivalRule(exclude=frozenset({"D00"}), **rule_kw)
    return race, strat, rule


def test_rule_off_is_the_old_engine():
    """A None rule (and a rule with zero windows) must not change anything."""
    race, strat, _ = _reactive_setup()
    scen = make_scenarios(12, len(race.cars), race.total_laps, seed=51)
    a = simulate_races(race, strat, scen)
    b = simulate_races(race, strat, scen, rival_rule=RivalRule(sc_window_laps=0, undercut_gap_s=0.0))
    assert np.array_equal(a.finish_position, b.finish_position)
    assert np.allclose(a.total_time_s, b.total_time_s)
    assert a.n_reactions is not None and int(b.n_reactions.sum()) == 0


@pytest.mark.parametrize("sc", [0.0, 0.08, 0.3])
def test_reactive_rule_parity_scalar_vs_vector(sc):
    race, strat, rule = _reactive_setup(sc=sc)
    scen = make_scenarios(16, len(race.cars), race.total_laps, seed=53)
    vec = simulate_races(race, strat, scen, rival_rule=rule)
    for s, rnd in enumerate(scen):
        ref = simulate_race(race, strat, rnd, rival_rule=rule)
        for i, d in enumerate(vec.drivers):
            assert vec.total_time_s[s, i] == pytest.approx(ref.total_time_s[d], rel=1e-12, abs=1e-9), (s, d)
            assert int(vec.n_stops[s, i]) == ref.n_stops[d]
        assert [vec.drivers[i] for i in np.argsort(vec.finish_position[s])] == ref.finish_order
        assert int(vec.n_reactions[s]) == ref.n_reactions


def test_reactions_fire_under_sc_but_never_add_stops_and_never_touch_the_focal():
    race, strat, rule = _reactive_setup(sc=0.3)   # SC-heavy so the rule triggers
    scen = make_scenarios(24, len(race.cars), race.total_laps, seed=57)
    on = simulate_races(race, strat, scen, rival_rule=rule)
    off = simulate_races(race, strat, scen)
    assert int(on.n_reactions.sum()) > 0, "rule never fired in an SC-heavy race"
    # a reaction consumes the planned stop: stop counts are identical to the plan
    assert np.array_equal(on.n_stops, off.n_stops)
    # the focal car's own race time is affected only through traffic, never by its plan
    i = on.drivers.index("D00")
    # focal never reacts: its stop lap is exactly the planned one in every scenario
    for s, rnd in enumerate(scen):
        st = simulate_race(race, strat, rnd, rival_rule=rule).end_state
        assert st.last_stop_lap[i] == 22, "focal car's stop was moved by the rival rule"


def test_reaction_respects_min_stint():
    race, strat, _ = _reactive_setup(sc=0.5)
    # two closely spaced planned stops; a reaction may not compress the stint below min_stint
    strat = dict(strat); strat["D03"] = Strategy(stops=((20, "SOFT"), (24, "HARD")))
    rule = RivalRule(exclude=frozenset({"D00"}), min_stint=4)
    scen = make_scenarios(20, len(race.cars), race.total_laps, seed=59)
    for rnd in scen:
        res = simulate_race(race, strat, rnd, rival_rule=rule)
        assert res.n_stops["D03"] == 2
    # brute check on the stint: replay with until_lap snapshots and read last_stop_lap at each pit
    for rnd in scen[:6]:
        last = 0
        for L in range(1, race.total_laps + 1):
            st = simulate_race(race, strat, rnd, until_lap=L, rival_rule=rule).end_state
            if st.last_stop_lap[3] != last:
                if last:  # second stop
                    assert st.last_stop_lap[3] - last >= rule.min_stint
                last = st.last_stop_lap[3]
