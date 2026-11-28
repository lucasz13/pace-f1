"""D-115: a stop under a flag is free when it needs no more stops to the finish than staying out."""

from types import SimpleNamespace

import numpy as np

from pace_f1.review.behaviour_vec import FREE_STOP_TAKEN, PAID_STOP_TAKEN, _free_stop

NAMES = ["SOFT", "MEDIUM", "HARD"]


def _free(age, compound, k, total, support):
    race = SimpleNamespace(max_stint=support)
    state = SimpleNamespace(tyre_age=np.array([[age]]), compound=np.array([[NAMES.index(compound)]]))
    return bool(_free_stop(race, state, np.array([0]), np.array([0]), k, total, NAMES)[0])


def test_qatar_2025_lap_7_is_free_under_a_25_lap_limit():
    # 50 laps left: staying out runs the medium to 25 and needs 2 more stops; stopping now needs 2 too
    assert _free(7, "MEDIUM", 7, 57, {"MEDIUM": 25, "HARD": 25})


def test_a_late_flag_on_tyres_that_reach_the_end_is_not_free():
    assert not _free(20, "HARD", 55, 66, {"MEDIUM": 30, "HARD": 40})


def test_a_one_stop_race_early_flag_is_not_free_when_nothing_lasts_to_the_end():
    # 50 laps left, hard lasts 35: stay = one stop later; now = one stop now + one more
    assert not _free(5, "MEDIUM", 7, 57, {"MEDIUM": 25, "HARD": 35})


def test_a_car_that_just_stopped_never_takes_it():
    assert not _free(1, "MEDIUM", 7, 57, {"MEDIUM": 25, "HARD": 25})


def test_the_rates_come_from_earlier_seasons_and_free_is_taken_more_often():
    assert FREE_STOP_TAKEN["SC"] > PAID_STOP_TAKEN["SC"] and FREE_STOP_TAKEN["VSC"] > PAID_STOP_TAKEN["VSC"]
