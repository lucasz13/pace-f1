"""Forced stops, screens and new tyre sets on real 2024 data (D-82, author's blind review)."""

import pytest

from pace_f1.settings import SILVER_DIR

pytestmark = pytest.mark.skipif(not (SILVER_DIR / "race_control.parquet").exists(),
                                reason="needs silver tables")


def test_stop_go_penalty_is_not_a_decision():
    from pace_f1.review.constraints import penalty_laps, withheld
    assert 45 in penalty_laps(2024, 23)["NOR"]          # Qatar: 10 s stop-go, served at the end of lap 45
    assert "penalty stop" in withheld(2024, 23, "NOR", 45)


def test_retirement_withholds_a_flag():
    from pace_f1.review.constraints import withheld
    assert "car later retired" in withheld(2024, 5, "RIC", 23)
    assert withheld(2024, 2, "HAM", 7) == []


def test_new_sets_from_weekend_usage():
    from pace_f1.review.tyre_sets import new_sets_left
    assert new_sets_left(2024, 5, "ALO", 1) == {"SOFT": 1, "MEDIUM": 1, "HARD": 1}   # + the new medium fitted at the start
    assert new_sets_left(2022, 2, "HAM", 7) is None
    assert new_sets_left(2024, 5, "ALO", 0) == {"SOFT": 1, "MEDIUM": 2, "HARD": 1}
    # Pirelli's published pre-race sheet for 2024 Austria lists these new sets.
    # https://content.presspage.com/uploads/2363/a274599e-3672-48b3-8b50-0b72edd44840/24r11spi-tyresetsavailablefortherace.pdf
    assert new_sets_left(2024, 11, "ALO", 0) == {"SOFT": 1, "MEDIUM": 1, "HARD": 0}
    assert new_sets_left(2024, 11, "STR", 0) == {"SOFT": 3, "MEDIUM": 1, "HARD": 0}


def test_b1b_russell_l45_excludes_the_unavailable_medium():
    """The old B1b-13 reveal suggested PIT_MEDIUM with no new medium in hand."""
    from pace_f1.review.branches import own_variants
    from pace_f1.review.oracle import _focal_inventory, decision_world, race_context

    ctx = race_context(2024, 11, None)
    dw = decision_world(ctx, 45)
    race = _focal_inventory(dw, dw.models["snapshot"], "RUS")
    car = next(c for c in race.cars if c.driver_id == "RUS")
    variants = own_variants(race, car, ctx.real["RUS"], 45)
    assert {v.action for v in variants} == {"STAY", "PIT_HARD"}
    assert all({car.start_compound, *(c for _, c in v.plan.stops)} >= {"MEDIUM", "HARD"}
               for v in variants)


def test_b1b_published_inventories_and_used_set_abstention_screen():
    from pace_f1.review.tyre_sets import (
        new_sets_left,
        published_race_sets,
        unmodelled_future_used_stints,
    )

    assert published_race_sets(2024, 7, "NOR")["used"]["HARD"] == 2
    assert new_sets_left(2024, 7, "NOR", 0) == {"SOFT": 0, "MEDIUM": 1, "HARD": 0}
    assert new_sets_left(2024, 7, "NOR", 17) == {"SOFT": 0, "MEDIUM": 0, "HARD": 0}
    assert published_race_sets(2024, 7, "STR")["used"]["MEDIUM"] == 1
    assert new_sets_left(2024, 7, "STR", 0) == {"SOFT": 1, "MEDIUM": 0, "HARD": 0}
    assert new_sets_left(2024, 7, "STR", 16) == {"SOFT": 1, "MEDIUM": 0, "HARD": 0}
    assert published_race_sets(2024, 16, "ZHO")["used"]["MEDIUM"] == 1
    assert new_sets_left(2024, 16, "ZHO", 0) == {"SOFT": 1, "MEDIUM": 0, "HARD": 1}
    assert new_sets_left(2024, 16, "ZHO", 13) == {"SOFT": 1, "MEDIUM": 0, "HARD": 1}
    assert new_sets_left(2024, 18, "OCO", 0) == {"SOFT": 1, "MEDIUM": 1, "HARD": 1}
    assert new_sets_left(2024, 18, "OCO", 28) == {"SOFT": 1, "MEDIUM": 0, "HARD": 1}
    assert unmodelled_future_used_stints(2024, 7, "NOR", 18) == [(23, "HARD")]
    assert unmodelled_future_used_stints(2024, 7, "STR", 17) == [(38, "HARD")]
    assert unmodelled_future_used_stints(2024, 16, "ZHO", 14) == [(16, "HARD")]
    assert unmodelled_future_used_stints(2024, 18, "OCO", 29) == []
    assert unmodelled_future_used_stints(2024, 11, "RUS", 45) == []


def test_b1b_norris_reaches_screen_after_source_and_stint_checks(monkeypatch):
    from pace_f1.review import race as review_race
    from pace_f1.review.oracle import race_context
    from pace_f1.review.points import DecisionPoint

    ctx = race_context(2024, 7, None)
    def stop_before_simulation(*args):
        raise RuntimeError("source checks passed; scoring intentionally paused")

    monkeypatch.setattr(review_race, "world_set", stop_before_simulation)
    with pytest.raises(RuntimeError, match="scoring intentionally paused"):
        review_race.review_point(ctx, DecisionPoint(2024, 7, "NOR", 18))


def test_norris_used_hards_are_real_options_but_early_undercut_is_unsupported():
    from pace_f1.review.branches import allocate_stop_ages, exante_support, own_variants
    from pace_f1.review.oracle import _focal_inventory, decision_world, race_context

    ctx = race_context(2024, 7, None)
    dw = decision_world(ctx, 18)
    race = _focal_inventory(dw, dw.models["snapshot"], "NOR")
    car = next(c for c in race.cars if c.driver_id == "NOR")
    assert car.used_set_ages["HARD"] == (1, 1)
    assert car.tyre_sets == {"SOFT": 0, "MEDIUM": 1, "HARD": 2}
    real = allocate_stop_ages(car, ctx.real["NOR"], 18)
    assert real.stop_ages == (1,)
    unconstrained = own_variants(race, car, real, 18)
    assert {v.action for v in unconstrained} == {"STAY", "PIT_HARD"}
    early = next(v for v in unconstrained if v.action == "PIT_HARD")
    assert early.plan.stop_ages == (1,)
    supported = own_variants(race, car, real, 18,
                             support=exante_support(race, ctx.real, 18))
    assert {v.action for v in supported} == {"STAY"}


def test_norris_early_hard_requires_second_verified_set_in_c_best():
    from pace_f1.review.branches import allocate_stop_ages, best_variants, exante_support
    from pace_f1.review.oracle import _focal_inventory, decision_world, race_context
    from pace_f1.sim.scalar_engine import legal_strategy

    ctx = race_context(2024, 7, None)
    dw = decision_world(ctx, 18)
    race = _focal_inventory(dw, dw.models["snapshot"], "NOR")
    car = next(c for c in race.cars if c.driver_id == "NOR")
    real = allocate_stop_ages(car, ctx.real["NOR"], 18)
    support = exante_support(race, ctx.real, 18)
    variants = best_variants(race, car, real, 18, support,
                             current_age=int(dw.state.tyre_age[0, ctx.ids.index("NOR")]))
    early = next(v for v in variants if v.action == "PIT_HARD")
    assert len(early.plan.stops) == 2
    assert [c for _, c in early.plan.stops] == ["HARD", "HARD"]
    assert early.plan.stop_ages == (1, 1)
    assert legal_strategy(race, car, early.plan)  # starting MEDIUM supplies the second compound


def test_pre_race_used_set_age_is_verified_only_when_unambiguous():
    from pace_f1.review.tyre_sets import uniform_retained_used_age

    # Both Norris hards were fitted new for one FP3 lap, and Pirelli lists
    # exactly two retained used hards. The eventual race stint is not input.
    assert uniform_retained_used_age(2024, 7, "NOR", "HARD", 18) == 1
    # Stroll's hard was reused in FP3, and the sheet does not identify which
    # of his practice sets was retained. Zhou's medium is likewise unresolved.
    assert uniform_retained_used_age(2024, 7, "STR", "HARD", 17) is None
    assert uniform_retained_used_age(2024, 16, "ZHO", "MEDIUM", 14) is None


def test_norris_card_state_discloses_verified_retained_hards():
    from pace_f1.review.card import state_summary
    from pace_f1.review.oracle import race_context
    from pace_f1.review.points import DecisionPoint

    ctx = race_context(2024, 7, None)
    state = state_summary(ctx, DecisionPoint(2024, 7, "NOR", 18))
    assert state["new_sets_left"] == {"SOFT": 0, "MEDIUM": 0, "HARD": 0}
    assert state["verified_used_sets_left"]["HARD"] == {"sets": 2, "prior_laps": 1}


def test_impossible_policy_continuation_abstains_instead_of_scoring(monkeypatch):
    from pace_f1.review import race as review_race
    from pace_f1.review.behaviour_vec import TyreFeasibilityError
    from pace_f1.review.oracle import race_context
    from pace_f1.review.points import DecisionPoint

    ctx = race_context(2024, 11, None)
    monkeypatch.setattr(review_race, "world_set", lambda *args: None)

    def unavailable(*args):
        raise TyreFeasibilityError("no verified spare set")

    monkeypatch.setattr(review_race, "evaluate_arm", unavailable)
    row, = review_race.review_point(ctx, DecisionPoint(2024, 11, "RUS", 45))
    assert row["abstained"] and row["e"] == 1.0
    assert "no verified spare set" in row["selected_note"]


def test_imola_l18_used_hard_stint_lacks_decision_time_support():
    from pace_f1.review.branches import exante_support, stint_support_gaps
    from pace_f1.review.oracle import race_context
    from pace_f1.review.tyre_sets import uniform_retained_used_age
    from pace_f1.sim.state import Strategy

    ctx = race_context(2024, 7, None)
    age = uniform_retained_used_age(2024, 7, "NOR", "HARD", 18)
    plan = Strategy(stops=((18, "HARD"),), stop_ages=(age,))
    support = exante_support(ctx.race, ctx.real, 18)
    assert support["HARD"] == 42
    assert stint_support_gaps(ctx.race, plan, 18, support) == [("HARD", 46, 42)]


@pytest.mark.parametrize("rnd", [7, 11, 16, 18])
def test_published_sheet_covers_every_car_and_fresh_race_set(rnd):
    from pace_f1.review.tyre_sets import DRY, _weekend, published_race_sets
    from pace_f1.sim.inputs import build_race_inputs

    drivers = {car.driver_id for car in build_race_inputs(2024, rnd).cars}
    assert len(drivers) == 20
    W = _weekend(2024, rnd)
    for driver in drivers:
        sheet = published_race_sets(2024, rnd, driver)
        assert sheet is not None
        stints = W[(W.driver_id == driver) & (W.session_id == "R")]
        first = stints.sort_values("lap_number").drop_duplicates("stint_id")
        fresh = first[first.fresh_tyre.fillna(False).astype(bool)]
        assert all(int((fresh.compound == c).sum()) <= sheet["new"][c] for c in DRY)


def test_weekend_reconstruction_sources_and_quality_gate():
    from pace_f1.review.tyre_sets import fp1_stand_ins, inventory_source, weekend_data_ok

    assert not weekend_data_ok(2024, 7)          # Imola FP1 opens at 11-12 lap tyre ages
    assert weekend_data_ok(2024, 11) and weekend_data_ok(2024, 2)
    assert inventory_source(2024, 7, "NOR") == "pirelli_sheet"
    assert inventory_source(2024, 2, "HAM") == "weekend_reconstruction"
    assert inventory_source(2022, 2, "HAM") is None
    assert fp1_stand_ins(2024, 16) == {"RUS": "ANT"}


def test_unmatched_fp1_stand_ins_leave_practice_use_unknown(monkeypatch):
    import pandas as pd

    from pace_f1.review import tyre_sets

    rows = [("A1", "T", "R"), ("A2", "T", "R"), ("X1", "T", "FP1"), ("X2", "T", "FP1"),
            ("B1", "U", "R"), ("B2", "U", "R"), ("B1", "U", "FP1"), ("Y1", "U", "FP1")]
    weekend = pd.DataFrame(rows, columns=["driver_id", "team_id", "session_id"])
    monkeypatch.setattr(tyre_sets, "_weekend", lambda *args: weekend)
    # two stand-ins for two absent race drivers cannot be paired; B2 maps to Y1
    assert tyre_sets.fp1_stand_ins.__wrapped__(2099, 1) == {"A1": None, "A2": None, "B2": "Y1"}


def test_fp1_stand_in_running_counts_against_the_race_driver(monkeypatch):
    from pace_f1.review import tyre_sets

    monkeypatch.setattr(tyre_sets, "published_race_sets", lambda *args: None)
    monkeypatch.setattr(tyre_sets, "fp1_stand_ins", lambda *args: {})
    alone = tyre_sets.new_sets_left(2024, 16, "RUS", 0)
    monkeypatch.undo()
    monkeypatch.setattr(tyre_sets, "published_race_sets", lambda *args: None)
    with_ant = tyre_sets.new_sets_left(2024, 16, "RUS", 0)
    assert with_ant["SOFT"] == alone["SOFT"] - 1


def test_reconstruction_never_understates_published_sheets(monkeypatch):
    """D-88: on sound weekends the reconstruction matches Pirelli's new-set counts
    closely, and every miss over-states the sets left (unrecorded running)."""
    from pace_f1.review import tyre_sets

    sheets = {(rnd, d): tyre_sets.published_race_sets(2024, rnd, d)
              for rnd in (11, 16, 18) for d in tyre_sets._weekend(2024, rnd).driver_id.unique()}
    monkeypatch.setattr(tyre_sets, "published_race_sets", lambda *args: None)
    match = total = 0
    for (rnd, d), sheet in sheets.items():
        if sheet is None:
            continue
        rec = tyre_sets.new_sets_left(2024, rnd, d, 0)
        for c in tyre_sets.DRY:
            assert rec[c] >= sheet["new"][c], (rnd, d, c)
            match += rec[c] == sheet["new"][c]
            total += 1
    assert total == 180 and match >= 175


def test_disputed_compounds_are_corrected_only_with_a_source():
    """D-89: Spa 2024 Aston Martins carry the sourced HARD; the RBs stay disputed."""
    import pandas as pd

    from pace_f1.data.compound_check import CHECK_FILE, compound_conflicts
    from pace_f1.review.tyre_sets import inventory_source

    if not CHECK_FILE.exists():
        pytest.skip("compound check not run")
    L = pd.read_parquet(SILVER_DIR / "laps.parquet", columns=["driver_id", "lap_number", "compound", "compound_fastf1"],
                        filters=[("year", "==", 2024), ("round", "==", 14), ("session_id", "==", "R")])
    alo = L[(L.driver_id == "ALO") & L.lap_number.between(14, 44)]
    assert set(alo.compound) == {"HARD"} and set(alo.compound_fastf1) == {"MEDIUM"}
    assert compound_conflicts(2024, 14, ["RIC"], ["R"]) == ["R"]
    assert compound_conflicts(2024, 14, ["ALO", "STR", "VER"], ["R"]) == []
    assert inventory_source(2024, 22, "LEC") is None          # Las Vegas FP1 compound disputed, no sheet
    assert inventory_source(2024, 22, "VER") == "weekend_reconstruction"
