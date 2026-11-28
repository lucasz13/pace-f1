"""The pit-wall shortlist (D-118): at most two calls, and thin data never leads."""

from pace_f1.review.shortlist import further_stops, kind_of, pick
from pace_f1.sim.state import Strategy


def row(further, points, beyond=()):
    return {"further": further, "points": points, "beyond": list(beyond)}


THIN = [("HARD", 40, 35)]


def test_kind_of_call():
    assert kind_of(Strategy(stops=((13, "HARD"),)), 56) == "no_stop"
    assert kind_of(Strategy(stops=((13, "HARD"), (56, "SOFT"))), 56) == "stop_now"
    assert kind_of(Strategy(stops=((13, "HARD"), (59, "SOFT"))), 56) == "wait"


def test_further_stops_ignore_the_past():
    assert further_stops(Strategy(stops=((13, "HARD"), (30, "HARD"), (56, "SOFT"))), 56) == 1
    assert further_stops(Strategy(stops=((13, "HARD"), (30, "HARD"))), 56) == 0


def test_thin_data_is_second_even_when_it_scores_more():
    main, second = pick([row(1, 12.0), row(1, 11.5), row(0, 15.0, THIN)])
    assert main["further"] == 1 and main["points"] == 12.0
    assert second["further"] == 0


def test_a_later_lap_of_the_same_plan_is_not_a_second_call():
    a, b = row(1, 10.0), row(1, 9.9)
    main, second = pick([a, b])
    assert main is a and second is None


def test_a_clearly_worse_call_is_not_shown():
    main, second = pick([row(1, 12.0), row(0, 10.9)])
    assert main["further"] == 1 and second is None


def test_a_close_call_is_shown():
    _, second = pick([row(1, 12.0), row(0, 11.1)])
    assert second["further"] == 0


def test_only_thin_data_options_still_give_a_call():
    main, _ = pick([row(0, 8.0, THIN), row(1, 9.0, [("HARD", 31, 27)])])
    assert main["further"] == 1


def test_no_options_no_call():
    assert pick([]) == (None, None)
