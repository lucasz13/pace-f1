"""Exhaustive legal strategy enumeration (README §11, step 2).

Enumerates every plan that is legal under the tyre rules and physically sensible
(strictly increasing pit laps, a minimum stint length), on a configurable lap
grid. The space grows fast — three stops on a 2-lap grid over 57 laps is tens of
thousands of plans — so the grid coarsens with stop count and every bound is
reported rather than applied silently: `EnumerationReport` carries what was
generated, what survived each filter, and whether a cap truncated the set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations, pairwise, product

from pace_f1.sim.scalar_engine import legal_strategy
from pace_f1.sim.state import COMPOUNDS, CarInputs, RaceInputs, Strategy


@dataclass
class EnumerationReport:
    """What the enumeration actually covered — no silent truncation."""

    total_laps: int
    grid_by_stops: dict[int, int] = field(default_factory=dict)
    generated: int = 0
    rejected_short_stint: int = 0
    rejected_illegal: int = 0
    legal: int = 0   # how many legal plans EXIST
    kept: int = 0    # how many were returned (== legal unless capped)
    capped: bool = False
    cap: int | None = None

    def describe(self) -> str:
        grids = ", ".join(f"{k}-stop every {v} laps" for k, v in sorted(self.grid_by_stops.items()))
        s = (
            f"{self.legal} legal plans from {self.generated} candidates "
            f"({grids}); rejected {self.rejected_short_stint} for stint length, "
            f"{self.rejected_illegal} for tyre rules"
        )
        if self.capped:
            s += (
                f"; only {self.kept} EVALUATED after an even subsample to the "
                f"cap of {self.cap}, so {self.legal - self.kept} legal plans "
                "were not scored"
            )
        return s


def _fit_grid(laps: int, stops_range, min_stint: int, n_comp: int, cap: int | None) -> dict[int, int]:
    """Choose a lap step per stop count so the enumeration fits its own cap.

    A fixed grid spends the same resolution per lap at every circuit, so the long
    races generate several times the cap and are then subsampled: Monaco was 78%
    unscored at a fixed 2/4-lap grid, and simply scaling the step with distance
    does not fix it because the cap, not the grid, is what binds. Coarsening each
    stop count until the plan count fits means the cap is reached by design
    rather than by truncation, and coverage is comparable across circuits.
    """
    from math import comb

    base = {1: 1, 2: 2, 3: 4}
    if cap is None:
        return {n: base.get(n, 3) for n in stops_range}
    share = cap / max(1, len(stops_range))
    out = {}
    for n in stops_range:
        step = base.get(n, 3)
        while True:
            k = len(range(min_stint, laps - min_stint + 1, step))
            if comb(k, n) * n_comp ** n <= share or step > laps:
                break
            step += 1
        out[n] = step
    return out


def enumerate_plans(
    race: RaceInputs,
    car: CarInputs,
    stops_range: tuple[int, ...] = (1, 2, 3),
    min_stint: int = 5,
    grid: dict[int, int] | None = None,
    cap: int | None = 4000,
) -> tuple[list[Strategy], EnumerationReport]:
    """All legal plans for one car. Returns the plans and a coverage report."""
    laps = race.total_laps
    # A finer grid is affordable for fewer stops; three stops would otherwise
    # dominate the whole enumeration. The step also scales with race distance:
    # a fixed grid spends the same budget per lap everywhere, so the long races
    # that need it most were the ones left unscored (78% of Monaco's legal space
    # at a fixed 2/4-lap grid). Scaling by laps/60 keeps the plan count roughly
    # constant across circuits instead of the resolution.
    if grid is None:
        grid = _fit_grid(laps, stops_range, min_stint, len(COMPOUNDS), cap)
    rep = EnumerationReport(total_laps=laps, cap=cap)
    dry = [c for c in COMPOUNDS if c in race.deg_mean]

    plans: list[Strategy] = []
    for n in stops_range:
        step = grid.get(n, 3)
        rep.grid_by_stops[n] = step
        candidate_laps = list(range(min_stint, laps - min_stint + 1, step))
        for lap_combo in combinations(candidate_laps, n):
            # stint lengths: start->first stop, between stops, last stop->finish
            bounds = (0,) + lap_combo + (laps,)
            if any(b - a < min_stint for a, b in pairwise(bounds)):
                rep.generated += 1
                rep.rejected_short_stint += 1
                continue
            for comps in product(dry, repeat=n):
                rep.generated += 1
                strat = Strategy(stops=tuple(zip(lap_combo, comps)))
                if not legal_strategy(race, car, strat):
                    rep.rejected_illegal += 1
                    continue
                plans.append(strat)

    rep.legal = len(plans)
    if cap is not None and len(plans) > cap:
        # even subsampling keeps the shape of the space rather than its first slice
        stride = len(plans) / cap
        plans = [plans[int(i * stride)] for i in range(cap)]
        rep.capped = True
    rep.kept = len(plans)
    return plans, rep
