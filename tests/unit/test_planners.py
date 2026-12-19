"""Tests for the baseline planners (README §11, Gate D)."""

from dataclasses import replace
from itertools import pairwise

import numpy as np
import pytest

from pace_f1.planners import dynamic_programming as dp
from pace_f1.planners.enumerate import enumerate_plans
from pace_f1.planners.mcts import FINISH, StrategyMCTS
from pace_f1.planners.rollouts import evaluate_plans, pareto_frontier
from pace_f1.planners.rules import rule_templates
from pace_f1.sim.rng import make_scenarios
from pace_f1.sim.scalar_engine import legal_strategy
from pace_f1.sim.state import CarInputs, RaceInputs, Strategy


def _race(n_cars=8, total_laps=44, **over) -> RaceInputs:
    cars = [
        CarInputs(
            driver_id=f"D{i:02d}",
            grid_position=i + 1,
            pace_mean=0.15 * i,
            pace_sd=0.2,
            start_compound=["SOFT", "MEDIUM", "HARD"][i % 3],
            tyre_sets={"SOFT": 8, "MEDIUM": 3, "HARD": 2},
        )
        for i in range(n_cars)
    ]
    base = dict(
        event_id="2024_1",
        total_laps=total_laps,
        ref_lap_s=92.0,
        cars=cars,
        deg_mean={"SOFT": 0.9, "MEDIUM": 0.6, "HARD": 0.4},
        deg_sd={"SOFT": 0.1, "MEDIUM": 0.1, "HARD": 0.1},
        base_mean={"SOFT": -0.35, "MEDIUM": 0.0, "HARD": 0.3},
        fuel_effect_pct=-3.5,
        pit_loss_mean_s=22.0,
        pit_loss_sd_s=1.5,
        sc_prob_per_lap=0.01,
        sc_mean_laps=4.0,
        retire_prob_per_lap=0.0005,
        noise_sd_pct=0.4,
    )
    base.update(over)
    return RaceInputs(**base)


def _base_strategies(race):
    return {c.driver_id: Strategy(stops=((20, "HARD"),)) for c in race.cars}


def test_dp_reserves_used_set_at_its_prior_age():
    race = _race(n_cars=1, total_laps=30)
    car = replace(race.cars[0], start_compound="MEDIUM",
                  tyre_sets={"SOFT": 0, "MEDIUM": 1, "HARD": 1},
                  used_set_ages={"HARD": (3,)})
    race = replace(race, cars=[car])
    result = dp.solve(race, car)
    assert result.strategy.stops and result.strategy.stops[0][1] == "HARD"
    assert result.strategy.stop_ages == (3,)
    assert result.total_time_s == pytest.approx(dp.plan_time(race, car, result.strategy))


# --- rule templates -----------------------------------------------------------


def test_templates_are_legal_and_inside_race_distance():
    race = _race()
    for car in race.cars:
        for name, strat in rule_templates(race, car).items():
            assert legal_strategy(race, car, strat), f"{car.driver_id} {name}"
            laps = [lap for lap, _ in strat.stops]
            assert laps == sorted(set(laps)), f"{name} pit laps not strictly increasing"
            assert all(1 <= lap < race.total_laps for lap in laps)


def test_templates_scale_with_race_distance():
    """A template is defined by fractions, so it must move with the distance."""
    short, long = _race(total_laps=44), _race(total_laps=78)
    car_s, car_l = short.cars[0], long.cars[0]
    a = rule_templates(short, car_s)["1-stop balanced hard"].stops[0][0]
    b = rule_templates(long, car_l)["1-stop balanced hard"].stops[0][0]
    assert b > a
    assert a / 44 == pytest.approx(b / 78, abs=0.02)


# --- enumeration --------------------------------------------------------------


def test_enumeration_yields_only_legal_plans():
    race = _race()
    car = race.cars[0]
    plans, rep = enumerate_plans(race, car, stops_range=(1, 2))
    assert plans and rep.kept == len(plans)
    for p in plans:
        assert legal_strategy(race, car, p)
        laps = [lap for lap, _ in p.stops]
        assert laps == sorted(set(laps))


def test_enumeration_respects_minimum_stint():
    race = _race(total_laps=44)
    car = race.cars[0]
    min_stint = 8
    plans, _ = enumerate_plans(race, car, stops_range=(1, 2, 3), min_stint=min_stint)
    for p in plans:
        bounds = [0] + [lap for lap, _ in p.stops] + [race.total_laps]
        assert all(b - a >= min_stint for a, b in pairwise(bounds)), p.stops


def test_enumeration_report_accounts_for_every_candidate():
    race = _race()
    _plans, rep = enumerate_plans(race, race.cars[0], stops_range=(1, 2), cap=None)
    assert rep.generated == rep.kept + rep.rejected_short_stint + rep.rejected_illegal
    assert not rep.capped


def test_enumeration_cap_is_reported_not_silent():
    # an explicit grid bypasses the adaptive fit, so the cap binds and must be
    # reported rather than silently truncating
    race = _race()
    plans, rep = enumerate_plans(race, race.cars[0], cap=50, grid={1: 1, 2: 2, 3: 4})
    assert len(plans) == 50
    assert rep.capped
    text = rep.describe()
    assert "EVALUATED" in text and "were not scored" in text


def test_fitted_grid_reaches_the_cap_by_design_not_by_truncation():
    """The default grid is chosen so the enumeration fits its own budget.

    A fixed lap grid spends the same resolution per lap everywhere, so long races
    generated several times the cap and were then subsampled -- 78% of Monaco's
    legal space went unscored. The step now coarsens with the space, so coverage
    is high and comparable across race distances instead of the resolution being
    comparable and the coverage collapsing.
    """
    for laps in (44, 57, 78):
        race = _race(total_laps=laps)
        plans, rep = enumerate_plans(race, race.cars[0])
        coverage = len(plans) / max(1, rep.generated)
        assert coverage > 0.6, f"{laps} laps: only {coverage:.2f} of the grid scored"
        assert rep.grid_by_stops[3] >= rep.grid_by_stops[2] >= rep.grid_by_stops[1]
    # the long race must coarsen relative to the short one, not keep the same step
    _, short = enumerate_plans(_race(total_laps=44), _race(total_laps=44).cars[0])
    _, long_ = enumerate_plans(_race(total_laps=78), _race(total_laps=78).cars[0])
    assert long_.grid_by_stops[3] > short.grid_by_stops[3]


# --- dynamic programming ------------------------------------------------------


def test_dp_optimum_is_legal():
    race = _race()
    for car in race.cars[:3]:
        res = dp.solve(race, car)
        assert legal_strategy(race, car, res.strategy)


def test_dp_is_a_lower_bound_on_every_enumerated_plan():
    """The DP solves its own relaxation exactly, so nothing may beat it."""
    race = _race(total_laps=40)
    car = race.cars[0]
    res = dp.solve(race, car)
    plans, _ = enumerate_plans(race, car, stops_range=(1, 2), min_stint=5, cap=400)
    assert plans
    times = [dp.plan_time(race, car, p) for p in plans]
    assert res.total_time_s <= min(times) + 1e-6
    # and the DP's own plan must reproduce its reported value
    assert dp.plan_time(race, car, res.strategy) == pytest.approx(
        res.total_time_s, abs=1e-6
    )


# --- rollouts -----------------------------------------------------------------


def test_evaluation_is_deterministic_under_the_same_scenarios():
    race = _race()
    base = _base_strategies(race)
    scen = make_scenarios(12, len(race.cars), race.total_laps, seed=3)
    plan = Strategy(stops=((18, "HARD"),))
    a = evaluate_plans(race, base, "D00", [plan], scen)[0]
    b = evaluate_plans(race, base, "D00", [plan], scen)[0]
    assert a.mean_position == b.mean_position
    assert np.array_equal(a.positions, b.positions)


def test_evaluation_reports_a_distribution_not_a_point():
    race = _race()
    scen = make_scenarios(40, len(race.cars), race.total_laps, seed=3)
    e = evaluate_plans(race, _base_strategies(race), "D00",
                       [Strategy(stops=((18, "HARD"),))], scen)[0]
    assert e.p10_position <= e.median_position <= e.p90_position
    assert 0.0 <= e.win_prob <= e.podium_prob <= e.points_prob <= 1.0
    assert e.downside_position >= e.mean_position
    assert len(e.positions) == 40


@pytest.mark.parametrize("upside", ["risk", "points", "win"])
def test_pareto_frontier_is_non_dominated_and_excludes_illegal(upside):
    race = _race()
    base = _base_strategies(race)
    scen = make_scenarios(30, len(race.cars), race.total_laps, seed=9)
    plans, _ = enumerate_plans(race, race.cars[0], stops_range=(1, 2), cap=40)
    evals = evaluate_plans(race, base, "D00", plans, scen)
    front = pareto_frontier(evals, upside=upside)
    assert front
    assert all(e.legal for e in front)

    def key(e):
        if upside == "risk":
            return (e.mean_position, e.downside_finished)
        p = e.points_prob if upside == "points" else e.win_prob
        return (e.mean_position, -p)

    for a in front:
        for b in front:
            if a is b or key(a) == key(b):
                continue
            ka, kb = key(a), key(b)
            assert not all(x <= y for x, y in zip(kb, ka))


def test_unknown_frontier_axis_is_rejected():
    race = _race()
    scen = make_scenarios(6, len(race.cars), race.total_laps, seed=9)
    evals = evaluate_plans(race, _base_strategies(race), "D00",
                           [Strategy(stops=((18, "HARD"),))], scen)
    with pytest.raises(ValueError, match="unknown upside"):
        pareto_frontier(evals, upside="nonsense")


def test_tail_risk_conditions_on_finishing():
    """The unconditional tail is the DNF hazard, so it must be reported apart.

    A retired car is classified last regardless of plan, so an unconditional
    worst-decile is ~last place for every candidate and cannot separate them.
    """
    race = _race(retire_prob_per_lap=0.01)  # high attrition
    scen = make_scenarios(80, len(race.cars), race.total_laps, seed=2)
    plans = [
        Strategy(stops=((8, "HARD"),)),
        Strategy(stops=((18, "HARD"),)),
        Strategy(stops=((32, "HARD"),)),
        Strategy(stops=((10, "SOFT"), (26, "HARD"))),
    ]
    # a midfield car, where plan choice can actually move the outcome
    evals = evaluate_plans(race, _base_strategies(race), "D04", plans, scen)
    for e in evals:
        assert 0.0 < e.finish_rate < 1.0
        assert e.downside_finished <= e.downside_position
        assert e.downside_finished >= 1.0

    # the motivating property: the unconditional tail is the DNF hazard and
    # barely separates plans, while the conditioned tail does
    uncond = {round(e.downside_position, 4) for e in evals}
    cond = {round(e.downside_finished, 4) for e in evals}
    assert len(cond) > len(uncond) or len(uncond) == 1


def test_unknown_focal_driver_is_rejected():
    race = _race()
    scen = make_scenarios(4, len(race.cars), race.total_laps, seed=1)
    with pytest.raises(ValueError, match="not in this race"):
        evaluate_plans(race, _base_strategies(race), "NOPE", [], scen)


# --- MCTS ---------------------------------------------------------------------


def _mcts(race, seed=0, **kw):
    scen = make_scenarios(24, len(race.cars), race.total_laps, seed=5)
    return StrategyMCTS(race, _base_strategies(race), "D00", scen,
                        batch=8, seed=seed, **kw)


def test_mcts_action_masking_never_offers_an_unavailable_compound():
    """A car with 2 HARD sets may not be offered a third."""
    race = _race()
    m = _mcts(race)
    m.car = next(c for c in race.cars if c.driver_id == "D00")
    prefix = ((10, "HARD"), (20, "HARD"))
    for action in m.legal_actions(prefix):
        assert action == FINISH or action[1] != "HARD"


def test_mcts_finish_only_offered_when_the_plan_is_legal():
    race = _race()
    m = _mcts(race)
    # D00 starts on SOFT; a bare no-stop plan breaks the two-compound rule
    assert FINISH not in m.legal_actions(())
    assert FINISH in m.legal_actions(((20, "HARD"),))


def test_mcts_returns_a_legal_plan_and_a_distribution():
    race = _race()
    m = _mcts(race)
    res = m.run(iterations=40, refine=4)
    car = next(c for c in race.cars if c.driver_id == "D00")
    assert legal_strategy(race, car, res.best_plan)
    assert np.isfinite(res.best_mean_position)
    assert res.root_action_distribution
    shares = sum(d["share"] for d in res.root_action_distribution)
    assert shares == pytest.approx(1.0, abs=1e-6)
    assert res.principal_variation


def test_mcts_is_reproducible_for_a_seed():
    race = _race()
    a = _mcts(race, seed=4).run(iterations=40, refine=4)
    b = _mcts(race, seed=4).run(iterations=40, refine=4)
    assert a.best_plan.stops == b.best_plan.stops
    assert a.best_mean_position == pytest.approx(b.best_mean_position)
    assert [d["visits"] for d in a.root_action_distribution] == [
        d["visits"] for d in b.root_action_distribution
    ]


def test_mcts_only_ever_scores_legal_plans():
    race = _race()
    m = _mcts(race)
    m.run(iterations=60, refine=4)
    car = next(c for c in race.cars if c.driver_id == "D00")
    scored = list(m._cache)
    assert scored
    # look-ahead masking means a prefix with no legal completion is never
    # reachable, so every plan the search scored must be raceable
    assert all(legal_strategy(race, car, Strategy(stops=p)) for p in scored)


# --- regression tests for bugs found auditing Gate D --------------------------


def _scarce_race(sets, laps=60):
    """HARD is the quickest tyre but wears enough that two stints beat one."""
    car = CarInputs(
        driver_id="X", grid_position=1, pace_mean=0.0, pace_sd=0.1,
        start_compound="MEDIUM", tyre_sets=dict(sets),
    )
    race = RaceInputs(
        event_id="2024_1", total_laps=laps, ref_lap_s=92.0, cars=[car],
        deg_mean={"SOFT": 4.0, "MEDIUM": 4.0, "HARD": 0.9},
        deg_sd={"SOFT": 0.1, "MEDIUM": 0.1, "HARD": 0.1},
        base_mean={"SOFT": 1.5, "MEDIUM": 1.2, "HARD": -1.2},
        fuel_effect_pct=-3.5, pit_loss_mean_s=10.0, pit_loss_sd_s=1.0,
        sc_prob_per_lap=0.01, sc_mean_laps=4.0, retire_prob_per_lap=0.0005,
        noise_sd_pct=0.4,
    )
    return race, car


@pytest.mark.parametrize("sets", [
    {"SOFT": 1, "MEDIUM": 1, "HARD": 1},
    {"SOFT": 1, "MEDIUM": 1, "HARD": 2},
    {"SOFT": 0, "MEDIUM": 1, "HARD": 1},
])
def test_dp_never_uses_more_sets_than_the_car_has(sets):
    """Regression: the DP once carried a bitmask of compounds, not set counts.

    With one HARD set and HARD the quickest tyre it returned
    ((1,'HARD'),(20,'HARD'),(40,'HARD')) — three HARD stints out of one set.
    """
    race, car = _scarce_race(sets)
    res = dp.solve(race, car, max_stops=3)
    used = [car.start_compound] + [c for _, c in res.strategy.stops]
    for comp in set(used):
        assert used.count(comp) <= sets.get(comp, 0), (
            f"used {used.count(comp)}x {comp} with {sets.get(comp, 0)} sets: {res.strategy.stops}"
        )
    assert legal_strategy(race, car, res.strategy)


def test_dp_raises_when_no_legal_plan_exists():
    """A car that cannot satisfy the tyre rules must fail loudly, not silently."""
    race, car = _scarce_race({"SOFT": 0, "MEDIUM": 1, "HARD": 0})
    with pytest.raises(ValueError, match="no legal stint plan"):
        dp.solve(race, car, max_stops=3)


def test_enumeration_report_separates_plans_that_exist_from_plans_scored():
    """Regression: the report said "N legal plans" using the POST-cap count.

    With 4944 legal plans capped to 4000 it read "4000 legal plans", which is
    both wrong and self-contradictory next to the truncation notice.
    """
    race = _race(total_laps=57)
    car = race.cars[0]
    grid = {1: 1, 2: 2, 3: 4}
    _p, uncapped = enumerate_plans(race, car, cap=None, grid=grid)
    _plans2, capped = enumerate_plans(race, car, cap=100, grid=grid)
    assert uncapped.legal == uncapped.kept  # nothing dropped
    assert capped.legal == uncapped.legal   # the same plans exist either way
    assert capped.kept == 100 < capped.legal
    text = capped.describe()
    assert f"{capped.legal} legal plans" in text
    assert "100 EVALUATED" in text
    assert str(capped.legal - capped.kept) in text


def test_uct_prefers_an_unvisited_child_instead_of_dividing_by_zero():
    """Regression: a 0-visit child put a zero in the UCT denominator."""
    from pace_f1.planners.mcts import Node

    race = _race()
    m = _mcts(race)
    parent = Node(prefix=(), visits=5)
    child = Node(prefix=((10, "HARD"),), visits=0)
    parent.children[(10, "HARD")] = child
    assert m._uct(parent, child) == float("inf")


def test_usable_focals_excludes_cars_whose_actual_plan_is_illegal():
    pytest.importorskip("gymnasium")
    from pace_f1.rl.sampler import usable_focals

    race = _race()
    strat = _base_strategies(race)
    strat["D01"] = Strategy(stops=())                       # retired before stopping: one compound
    strat["D02"] = Strategy(stops=((10, "HARD"), (20, "HARD"), (30, "HARD")))  # 3 HARD, 2 sets
    ids = [c.driver_id for c in usable_focals(race, strat)]
    assert "D01" not in ids and "D02" not in ids and "D00" in ids
