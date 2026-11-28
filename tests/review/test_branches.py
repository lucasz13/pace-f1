"""C-own variants (review/branches.py, plan §2.2–2.3)."""

from dataclasses import replace

from test_scalar_vector_parity import _race  # rootdir-relative (no package __init__)

from pace_f1.review.branches import MAX_DEFER, action_of, allocate_stop_ages, own_variants
from pace_f1.sim.scalar_engine import legal_strategy
from pace_f1.sim.state import Strategy


def _car(race):
    return race.cars[0]


def test_real_stop_variants():
    race = _race(total_laps=50)
    car = _car(race)
    other = "HARD" if car.start_compound != "HARD" else "MEDIUM"
    real = Strategy(stops=((20, other),))
    vs = own_variants(race, car, real, 20)
    reals = [v for v in vs if v.note == "real call"]
    assert len(reals) == 1 and reals[0].plan == real and reals[0].action == f"PIT_{other}"
    stays = [v for v in vs if v.action == "STAY"]
    assert [v.plan.stops[0][0] for v in stays] == list(range(21, 21 + MAX_DEFER))
    assert all(action_of(v.plan, 20) == "STAY" for v in stays)


def test_stay_out_pulls_the_next_stop_forward():
    race = _race(total_laps=50)
    car = _car(race)
    other = "HARD" if car.start_compound != "HARD" else "MEDIUM"
    real = Strategy(stops=((25, other), (40, "SOFT")))
    variants = own_variants(race, car, real, 18)
    vs = {v.action: v for v in variants}
    assert vs["STAY"].plan == real
    pits = [v.plan.stops for v in variants if v.action == f"PIT_{other}"]
    # as run, then with the later stop spread evenly from L18 to the finish (D-108)
    assert pits == [((18, other), (40, "SOFT")), ((18, other), (34, "SOFT"))]


def test_qatar_2025_safety_car_stop_then_one_more():
    """Stay out at L7 under a 25-lap limit: the re-spaced plan stops again at L32 (D-108)."""
    race = replace(_race(total_laps=57), max_stint={"SOFT": 25, "MEDIUM": 25, "HARD": 25})
    car = _car(race)
    first = car.start_compound
    second = "HARD" if first != "HARD" else "MEDIUM"
    car = replace(car, tyre_sets={**car.tyre_sets, first: max(2, car.tyre_sets.get(first, 0)),
                                  second: max(1, car.tyre_sets.get(second, 0))})
    real = Strategy(stops=((24, first), (42, second)))
    support = {"SOFT": 25, "MEDIUM": 25, "HARD": 25}
    plans = [v.plan.stops for v in own_variants(race, car, real, 7, compounds=[first], support=support)
             if v.action == f"PIT_{first}"]
    assert ((7, first), (32, second)) in plans          # 25 laps, then 25 laps
    assert ((7, first), (42, second)) not in plans      # 35 laps on one set: past the limit


def test_branch_edits_keep_the_age_of_the_set_they_move():
    race = _race(total_laps=50)
    car = _car(race)
    real = Strategy(stops=((25, "HARD"), (40, "SOFT")), stop_ages=(2, 0))
    variants = {v.action: v for v in own_variants(race, car, real, 18)}
    assert variants["STAY"].plan == real
    assert variants["PIT_HARD"].plan.stop_ages == (2, 0)
    assert variants["PIT_SOFT"].plan.age_at_stop(0) == 0
    deferred = [v for v in own_variants(race, car, real, 25) if v.action == "STAY"]
    assert deferred and all(v.plan.stop_ages[0] == 2 for v in deferred)


def test_verified_used_sets_are_reserved_once_and_still_need_two_compounds():
    race = _race(total_laps=50)
    car = replace(_car(race), tyre_sets={"SOFT": 0, "MEDIUM": 1, "HARD": 2},
                  used_set_ages={"HARD": (1, 2)})
    race = replace(race, cars=[car, *race.cars[1:]])
    plan = allocate_stop_ages(car, Strategy(stops=((15, "HARD"), (30, "HARD"))), 10)
    assert plan.stop_ages == (1, 2)
    assert legal_strategy(race, car, plan)
    assert allocate_stop_ages(car, Strategy(stops=((15, "HARD"), (25, "HARD"),
                                                  (35, "HARD"))), 10) is None
    hard_only = replace(car, start_compound="HARD", tyre_sets={"SOFT": 0, "MEDIUM": 0, "HARD": 2})
    assert not legal_strategy(race, hard_only, Strategy(stops=((20, "HARD"),)))


def test_illegal_variant_is_repaired_or_dropped():
    race = _race(total_laps=50)
    car = _car(race)
    real = Strategy(stops=((25, "HARD" if car.start_compound != "HARD" else "MEDIUM"),))
    for v in own_variants(race, car, real, 18):
        used = {car.start_compound} | {c for _, c in v.plan.stops}
        assert len(used) >= 2, v


def test_no_stop_right_after_a_stop():
    race = _race(total_laps=50)
    car = _car(race)
    other = "HARD" if car.start_compound != "HARD" else "MEDIUM"
    real = Strategy(stops=((20, other), (35, "SOFT")))
    vs = own_variants(race, car, real, 21)
    assert all(v.action == "STAY" for v in vs)


def test_unavailable_tyre_is_not_a_review_action():
    race = _race(total_laps=50)
    car = replace(_car(race), tyre_sets={"MEDIUM": 1, "HARD": 1, "SOFT": 0})
    race = replace(race, cars=[car, *race.cars[1:]])
    real = Strategy(stops=((35, "HARD"),))
    actions = {v.action for v in own_variants(race, car, real, 20)}
    assert actions == {"STAY", "PIT_HARD"}


def test_repair_never_changes_the_compound_under_review():
    race = _race(total_laps=50)
    car = _car(race)  # starts on MEDIUM
    real = Strategy(stops=((35, "HARD"),))
    variants = own_variants(race, car, real, 20)
    assert all(action_of(v.plan, 20) == v.action for v in variants)
    # A lone MEDIUM stop would finish on one compound. It must not be renamed
    # PIT_MEDIUM while the repair silently fits HARD instead.
    assert "PIT_MEDIUM" not in {v.action for v in variants}
