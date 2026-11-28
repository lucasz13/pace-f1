"""Live mode's laps (D-112): every lap, each with the flag known at its decision instant.

Real data (2025 Qatar: SC from lap 7 to lap 10). Skipped when the silver tables are missing.
"""

import pytest

from pace_f1.settings import SILVER_DIR

pytestmark = pytest.mark.skipif(not (SILVER_DIR / "laps.parquet").exists(), reason="needs silver tables")


@pytest.fixture(scope="module")
def qatar():
    from pace_f1.review.points import decision_points
    from pace_f1.sim.inputs import actual_strategies

    real = actual_strategies(2025, 23)
    every = decision_points(2025, 23, real, ["NOR"], 57, every_lap=True)
    usual = decision_points(2025, 23, real, ["NOR"], 57)
    return {p.lap: p for p in every}, {p.lap: p for p in usual}


def test_every_lap_is_advised(qatar):
    every, usual = qatar
    assert set(usual) <= set(every)
    assert set(range(2, 56)) - set(every) <= {56}         # no gaps on a dry race without a retirement


def test_the_flag_follows_the_safety_car_on_every_lap_it_runs(qatar):
    every, _ = qatar
    flagged = {k for k, p in every.items() if getattr(p.flag, "kind", None) == "SC"}
    assert {7, 8, 9, 10} <= flagged
    assert not flagged & {5, 6, 11, 12}


def test_every_lap_does_not_change_the_review_points_flags(qatar):
    every, usual = qatar
    for k, p in usual.items():
        assert getattr(every[k].flag, "kind", None) == getattr(p.flag, "kind", None)
