"""Review engine on real data (2024 Hungary, a dev race): state, leakage, CRN.

Skipped when the silver tables or the season pace fits are not on disk.
Tests that need the trained behaviour policy are marked slow.
"""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from pace_f1.settings import ARTIFACT_DIR, SILVER_DIR

pytestmark = pytest.mark.skipif(
    not (SILVER_DIR / "laps.parquet").exists()
    or not (ARTIFACT_DIR / "pace_models" / "bayes_v2_2023").exists(),
    reason="needs silver tables and season pace fits")

Y, R = 2024, 13


@pytest.fixture(scope="module")
def race_real():
    from pace_f1.sim.inputs import actual_strategies, build_race_inputs
    from pace_f1.sim.state import Strategy

    race = dataclasses.replace(build_race_inputs(Y, R), box_cycle_s=6.65)
    real = actual_strategies(Y, R)
    for c in race.cars:
        real.setdefault(c.driver_id, Strategy(stops=()))
    return race, real


@pytest.mark.parametrize("lap", [10, 20, 40, 60])
def test_real_state_order_matches_official_positions(race_real, lap):
    from pace_f1.review.realstate import real_positions, real_state

    race, real = race_real
    st = real_state(race, real, lap)
    ids = [c.driver_id for c in race.cars]
    order = np.argsort(np.where(st.alive[0], st.total_time[0], np.inf))
    pos = real_positions(Y, R, lap)
    # cars in the pit lane at the instant carry their out-lap loss already, so
    # compare the order of the others only
    mid_stop = {d for d in ids if real[d].compound_after(lap) is not None}
    on_track = [ids[k] for k in order if st.alive[0, k] and ids[k] not in mid_stop]
    official = [d for d in pos.dropna().sort_values().index if d in on_track]
    assert on_track == official, lap


def test_real_state_bookkeeping(race_real):
    from pace_f1.review.realstate import real_state

    race, real = race_real
    st = real_state(race, real, 40)
    ids = [c.driver_id for c in race.cars]
    ham = ids.index("HAM")            # in-lap 40: on new hards, still owes the out-lap
    assert st.tyre_age[0, ham] == 0 and st.stops[0, ham] == 2 and st.pitted_prev_lap[0, ham]
    assert st.compound_names[st.compound[0, ham]] == "HARD"
    ver = ids.index("VER")            # one stop so far (L21), next at L49
    assert st.stops[0, ver] == 1 and st.plan_ptr[0, ver] == 1 and st.tyre_age[0, ver] > 15


@pytest.mark.slow
def test_jeddah_review_uses_available_tyres_and_a_second_compound():
    from pace_f1.review.behaviour_vec import rollout
    from pace_f1.review.oracle import (
        _focal_inventory,
        decision_world,
        race_context,
        review_decision,
        start_state,
        world_set,
    )
    from pace_f1.review.policy import load_policy

    ctx = race_context(2024, 2, load_policy(2024))
    dw = decision_world(ctx, 7)
    race = _focal_inventory(dw, dw.models["snapshot"], "HAM")
    car = next(c for c in race.cars if c.driver_id == "HAM")
    # D-108: Hamilton's later real stint (L36) is on a used soft; the race timing records
    # its age at fitting (3 laps), so that set is in the inventory and the call is judged
    assert car.tyre_sets == {"SOFT": 1, "MEDIUM": 1, "HARD": 1}
    assert car.used_set_ages == {"SOFT": (3,)}
    rev = review_decision(ctx, "HAM", 7, n_select=4, n_score=4,
                          models=("snapshot",), continuations=("own",), dw=dw)
    assert rev.arms and rev.arms[0].actual == "STAY"
    ws = world_set(race, 2, "jeddah_inventory_rule")
    _, plans = rollout(race, [dict(ctx.real) for _ in range(2)], start_state(dw, ws),
                       ws.scen, ctx.policy, ctx.event_name, {"HAM"}, ws.noise, dw.history,
                       forced={"HAM": (7, None)})
    for plan in plans:
        fitted = [car.start_compound] + [compound for _, compound in plan["HAM"].stops]
        assert len(set(fitted)) >= 2
        assert all(fitted.count(compound) <= car.tyre_sets[compound] for compound in set(fitted))


def test_pit_lane_residual_restores_the_real_gap(race_real):
    """Resumed with the real plans, HAM's gap one lap later is the real one."""
    from pace_f1.review.realstate import _race_laps, race_start_s, real_state
    from pace_f1.sim.rng import make_scenarios
    from pace_f1.sim.vector_engine import simulate_races

    race, real = race_real
    ids = [c.driver_id for c in race.cars]
    st = real_state(race, real, 40)
    scen = make_scenarios(64, len(ids), race.total_laps, seed=1)
    out = simulate_races(race, real, scen, start_state=st.tile(64), until_lap=41)
    sim_gap = np.median(out.end_state.total_time[:, ids.index("HAM")]
                        - out.end_state.total_time[:, ids.index("PIA")])
    L = _race_laps(Y, R).set_index(["driver_id", "lap_number"])["lap_end_session_s"]
    real_gap = L[("HAM", 41)] - L[("PIA", 41)]
    assert abs(sim_gap - real_gap) < 3.0


def test_snapshot_fit_ignores_laps_after_the_cutoff(race_real, monkeypatch):
    from pace_f1.review import snapshot_pace as sp

    race, _ = race_real
    drivers = [c.driver_id for c in race.cars]
    a = sp.fit_snapshot(Y, R, race.total_laps, drivers, 25)
    clean = sp._clean_laps(Y, R)
    scrambled = clean.copy()
    late = scrambled["lap_number"] > 25
    scrambled.loc[late, "lap_time_s"] = scrambled.loc[late, "lap_time_s"].sample(
        frac=1.0, random_state=0).to_numpy() * 1.3
    monkeypatch.setattr(sp, "_clean_laps", lambda y, r: scrambled)
    b = sp.fit_snapshot(Y, R, race.total_laps, drivers, 25)
    assert a == b


def test_snapshot_wear_is_monotone_and_nonnegative(race_real):
    from pace_f1.review.snapshot_pace import fit_snapshot

    race, _ = race_real
    drivers = [c.driver_id for c in race.cars]
    for lap in (8, 20, 40):
        f = fit_snapshot(Y, R, race.total_laps, drivers, lap)
        assert f.deg["SOFT"][0] >= f.deg["MEDIUM"][0] - 1e-9 >= f.deg["HARD"][0] - 2e-9 >= -2e-9


@pytest.mark.slow
def test_rollout_crn_and_forced_call(race_real):
    from pace_f1.review.behaviour_vec import history_from_plans, make_behaviour_noise, rollout
    from pace_f1.review.policy import load_policy
    from pace_f1.review.realstate import real_state
    from pace_f1.sim.rng import make_scenarios
    from pace_f1.sim.vector_engine import simulate_races

    race, real = race_real
    ids = [c.driver_id for c in race.cars]
    pol = load_policy(Y)
    st = real_state(race, real, 30).tile(16)
    scen = make_scenarios(16, len(ids), race.total_laps, seed=4)
    noise = make_behaviour_noise(16, len(ids), race.total_laps, seed=5)
    hist = history_from_plans(race, real, 30)
    args = (race, [real] * 16, st, scen, pol, "Hungarian Grand Prix")
    r1, p1 = rollout(*args, set(ids) - {"VER"}, noise, hist)
    r2, p2 = rollout(*args, set(ids) - {"VER"}, noise, hist)
    np.testing.assert_array_equal(r1.total_time_s, r2.total_time_s)
    assert p1 == p2
    # nobody driven: identical to the plain engine run with the real plans
    r0, _ = rollout(*args, set(), noise, hist)
    ref = simulate_races(race, real, scen, start_state=st)
    np.testing.assert_array_equal(r0.total_time_s, ref.total_time_s)
    # a forced call is honoured in every world
    rf, pf = rollout(*args, set(ids), noise, hist, forced={"VER": (31, "SOFT")})
    assert all((31, "SOFT") in p["VER"].stops for p in pf)
    rs, ps = rollout(*args, set(ids), noise, hist, forced={"VER": (31, None)})
    assert all(all(l != 31 for l, _ in p["VER"].stops) for p in ps)


@pytest.mark.slow
def test_identical_branches_have_zero_loss(race_real):
    """Sign and CRN identity: the real call against itself is exactly 0 in every world."""
    from pace_f1.review.branches import own_variants
    from pace_f1.review.oracle import decision_world, race_context, run_branch, values, world_set
    from pace_f1.review.policy import load_policy

    ctx = race_context(Y, R, load_policy(Y))
    dw = decision_world(ctx, 41)
    car = next(c for c in dw.models["snapshot"].cars if c.driver_id == "VER")
    real_v = next(v for v in own_variants(dw.models["snapshot"], car, ctx.real["VER"], 41)
                  if v.note == "real call")
    ws = world_set(dw.models["snapshot"], 16, "t")
    idx = [ctx.ids.index("VER")]
    a = values(run_branch(dw, "snapshot", "VER", real_v, "own", ws), idx)
    b = values(run_branch(dw, "snapshot", "VER", real_v, "own", ws), idx)
    np.testing.assert_array_equal(a[0] - b[0], 0.0)


def test_sealed_race_is_refused():
    from pace_f1.review.oracle import race_context

    with pytest.raises(PermissionError):
        race_context(2026, 18, policy=None)


@pytest.mark.slow
@pytest.mark.parametrize("continuation", ["own", "typ"])
def test_batched_branches_equal_one_by_one(continuation):
    """Running branches as one batch must not change any branch's worlds."""
    from pace_f1.review.branches import own_variants
    from pace_f1.review.oracle import (_focal_inventory, decision_world, race_context, run_branches,
                                       world_set)
    from pace_f1.review.policy import load_policy

    ctx = race_context(Y, R, load_policy(Y))
    dw = decision_world(ctx, 41)
    race = _focal_inventory(dw, dw.models["snapshot"], "VER")     # variants only on sets the car has
    car = next(c for c in race.cars if c.driver_id == "VER")
    vs = own_variants(race, car, ctx.real["VER"], 41)[:3]
    ws = world_set(dw.models["snapshot"], 8, "batch")
    batched = run_branches(dw, "snapshot", "VER", vs, continuation, ws)
    for v, b in zip(vs, batched):
        one = run_branches(dw, "snapshot", "VER", [v], continuation, ws)[0]
        np.testing.assert_array_equal(b, one)


def test_decision_points_cover_every_real_stop_and_flags():
    from pace_f1.review.points import decision_points
    from pace_f1.sim.inputs import actual_strategies, build_race_inputs

    for rnd in (3, 7):
        race = build_race_inputs(Y, rnd)
        real = actual_strategies(Y, rnd)
        ids = [c.driver_id for c in race.cars]
        P = decision_points(Y, rnd, real, ids, race.total_laps)
        keys = {(p.driver_id, p.lap) for p in P}
        assert len(keys) == len(P)                                  # each point once
        assert all(2 <= p.lap < race.total_laps for p in P)
        stops = [(d, lap) for d in ids if d in real for lap, _ in real[d].stops
                 if 2 <= lap < race.total_laps]
        # only wet, red-flag and retirement laps may drop a real stop
        assert sum(s in keys for s in stops) >= 0.9 * len(stops)
        from pace_f1.review.neutral import FlagSpec, PrecursorSpec
        for p in P:
            published = "neutral" in p.reasons or "under-flag" in p.reasons
            assert published == isinstance(p.flag, FlagSpec)
            if isinstance(p.flag, PrecursorSpec):
                assert p.reasons == ["precursor"] and 0 < p.flag.p_flag < 1
    # Australia 2024 had a VSC and a safety car: some points carry a flag
    race = build_race_inputs(Y, 3)
    P = decision_points(Y, 3, actual_strategies(Y, 3), [c.driver_id for c in race.cars], race.total_laps)
    assert any(p.flag is not None for p in P)


def test_observed_pit_losses_use_only_laps_up_to_the_cutoff(monkeypatch):
    from pace_f1.review import snapshot_pace as sp

    a = sp.observed_pit_losses(Y, 7, 30)
    raw = sp._raw_laps(Y, 7).copy()
    late = raw.lap_number > 30
    raw.loc[late, "lap_time_s"] = raw.loc[late, "lap_time_s"] * 1.5
    raw.loc[late, "pit_in"] = ~raw.loc[late, "pit_in"].fillna(False).astype(bool)
    monkeypatch.setattr(sp, "_raw_laps", lambda y, r: raw)
    np.testing.assert_array_equal(a, sp.observed_pit_losses(Y, 7, 30))
    assert len(a) > 5 and np.all((a >= 8) & (a <= 45))


def test_pit_loss_posterior_moves_toward_the_race():
    from pace_f1.review.snapshot_pace import pit_loss_posterior

    assert pit_loss_posterior(25.0, np.array([]))[0] == 25.0
    m, sd = pit_loss_posterior(25.0, np.full(20, 21.0))
    assert 21.0 < m < 22.0 and sd < 1.0


def test_pit_wall_view_puts_in_lap_cars_in_the_pit_lane():
    """Singapore 2024: VER, HUL, COL, OCO pitted at the end of L29. At the start of L30
    they are on new hards and still owe the rest of their stop."""
    from pace_f1.review.realstate import _race_laps, pit_wall_view

    raw = _race_laps(2024, 18)
    raw = raw[raw.lap_number == 29].set_index("driver_id")
    v = pit_wall_view(2024, 18, 29, 27.4).set_index("driver_id")
    assert set(v.index[v.in_pit]) == {"VER", "HUL", "COL", "OCO"}
    assert (v.loc[["VER", "HUL"], "compound"] == "HARD").all()
    assert (v.loc[["VER", "HUL"], "tyre_life"] == 0).all()
    assert (v.loc["VER", "lap_end_session_s"] - raw.loc["VER", "lap_end_session_s"]) > 10
    assert v.loc["LEC", "lap_end_session_s"] == raw.loc["LEC", "lap_end_session_s"]
