"""Exact stint-plan DP for the traffic-free relaxation (README §11, step 3).

Dynamic programming applies exactly when the objective is separable over
stints, which is true once traffic and rivals are removed: total race time is
then a sum of per-lap times that depend only on (compound, tyre age) plus a pit
loss per stop. That relaxation is solvable to optimality in milliseconds and is
useful for two things:

- a lower bound on achievable race time, so a search planner that cannot get
  near it is failing at search rather than at racing;
- a seed set of plans, since the DP optimum and its near-optima are excellent
  starting points for the full stochastic evaluation.

It is NOT a strategy recommendation: it ignores exactly the things that make
strategy interesting (track position, rivals, safety cars).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pace_f1.sim.state import COMPOUNDS, CarInputs, RaceInputs, Strategy


@dataclass
class DPResult:
    total_time_s: float
    strategy: Strategy
    start_compound: str
    n_stops: int


def _lap_time(race: RaceInputs, comp: str, age: int, lap: int) -> float:
    base = (
        race.base_mean.get(comp, 0.0)
        + max(race.deg_mean.get(comp, 0.0), 0.0) * (age / 10.0)
        + race.fuel_effect_pct * (lap / race.total_laps)
    )
    return race.ref_lap_s * (1.0 + base / 100.0)


@dataclass
class DPTables:
    """Backward-induction value/action tables over the car's own state.

    `val[lap, c, age, st, k]` is the minimum remaining time after `lap` laps on
    compound `c` at tyre age `age` with `st` stops made and inventory code `k`;
    `act` is 0 (stay out) or 1 + index of the compound to fit at the end of the
    lap. Because the tables cover EVERY reachable own-state, they double as a
    closed-loop policy: `DPReplanner` reads them lap by lap from the live race
    state, which is how the planner gets to react to safety cars.
    """

    val: np.ndarray
    act: np.ndarray
    dry: list[str]
    powers: np.ndarray
    next_k: np.ndarray
    next_age: np.ndarray
    can_fit: np.ndarray
    counts: np.ndarray
    max_age: int
    max_stops: int
    loss: float


def solve(race: RaceInputs, car: CarInputs, max_stops: int = 3) -> DPResult:
    """Minimum-time legal stint plan ignoring traffic, by backward induction.

    State is (lap, current compound, tyre age, stops used, compounds-used
    counts). The counts matter: an earlier version carried only a BITMASK of
    which compounds had been used, which is enough for the mandatory
    two-compound rule but cannot tell one HARD set from three. Given a car with
    a single HARD set and HARD as the quickest tyre, it returned
    ((1,'HARD'),(20,'HARD'),(40,'HARD')) — an illegal plan, and one that
    `legal_strategy` rejects. Counting sets makes the tyre inventory part of the
    state, so the DP optimum is legal by construction rather than by luck.

    The counts multiply the state space by ~15, so the recurrence is vectorised
    over tyre age and inventory state; only lap, compound and stop count are
    looped.
    """
    t = tables(race, car, max_stops)
    laps = race.total_laps
    dry, powers, next_k, max_age = t.dry, t.powers, t.next_k, t.max_age
    val, act = t.val, t.act
    ci = {c: i for i, c in enumerate(dry)}
    c0 = ci.get(car.start_compound, ci[dry[0]])
    k0 = int(powers[c0])  # the starting tyre is one used set
    if not np.isfinite(val[0, c0, 0, 0, k0]):
        raise ValueError(
            f"{race.event_id}: no legal stint plan exists for {car.driver_id} "
            f"with sets {car.tyre_sets} and max_stops={max_stops}"
        )

    stops: list[tuple[int, str]] = []
    stop_ages: list[int] = []
    c, age, st, k = c0, 0, 0, k0
    for lap in range(laps):
        a = int(act[lap, c, age, st, k])
        if a == 0:
            age = min(age + 1, max_age)
        else:
            c2 = a - 1
            stops.append((lap + 1, dry[c2]))
            stop_ages.append(int(t.next_age[c2, k]))
            c, age, st, k = c2, int(t.next_age[c2, k]), st + 1, int(next_k[c2][k])
    return DPResult(
        total_time_s=float(val[0, c0, 0, 0, k0]),
        strategy=Strategy(stops=tuple(stops), stop_ages=tuple(stop_ages) if any(stop_ages) else ()),
        start_compound=car.start_compound,
        n_stops=len(stops),
    )


def tables(race: RaceInputs, car: CarInputs, max_stops: int = 3) -> DPTables:
    """Build the DP value/action tables (see `DPTables`)."""
    laps = race.total_laps
    dry = [c for c in COMPOUNDS if c in race.deg_mean]
    n_c = len(dry)
    max_age = laps + 1
    n_a, n_s = max_age + 1, max_stops + 1

    # inventory state: usage count per compound (including the starting tyre),
    # packed base-(max_stops+2) since a plan has at most max_stops+1 stints
    base = max_stops + 2
    n_k = base ** n_c
    powers = np.array([base ** i for i in range(n_c)])
    counts = np.stack(
        [(np.arange(n_k) // powers[i]) % base for i in range(n_c)], axis=1
    )  # (n_k, n_c)
    sets = np.array([car.tyre_sets.get(c, 0) for c in dry])
    within_sets = (counts <= sets[None, :]).all(axis=1)
    distinct = (counts > 0).sum(axis=1)
    need = 2 if race.mandatory_two_compounds else 1
    terminal_ok = within_sets & (distinct >= need)

    # next inventory code after fitting compound c2
    next_k = np.empty((n_c, n_k), dtype=np.int64)
    next_age = np.zeros((n_c, n_k), dtype=np.int64)
    can_fit = np.zeros((n_c, n_k), dtype=bool)
    for c2 in range(n_c):
        nxt = np.arange(n_k) + powers[c2]
        room = counts[:, c2] < np.minimum(sets[c2], base - 1)
        next_k[c2] = np.where(room, nxt, 0)
        can_fit[c2] = room & within_sets
        next_age[c2] = [min(car.next_set_age(dry[c2], int(n)) or 0, max_age)
                        for n in counts[:, c2]]

    INF = np.inf
    val = np.full((laps + 1, n_c, n_a, n_s, n_k), INF)
    act = np.zeros((laps + 1, n_c, n_a, n_s, n_k), dtype=np.int8)
    val[laps, :, :, :, terminal_ok] = 0.0
    # tyre support (D-63): ages past a compound's cap are unreachable, so no
    # plan read off these tables runs a stint longer than the race observed
    # (a lap run from age a makes the stint a+1 laps long whether the car then
    # stays or pits, so a lap may only START from ages below the cap; only the
    # finish may sit exactly on it)
    cap = np.array([(race.max_stint or {}).get(c, max_age + 1) for c in dry])
    over_end = np.arange(n_a)[None, :] > cap[:, None]               # (n_c, n_a)
    over = np.arange(n_a)[None, :] >= cap[:, None]
    val[laps][over_end] = INF

    ages = np.arange(n_a)
    age_next = np.minimum(ages + 1, max_age)
    loss = max(race.pit_loss_mean_s, 12.0)

    for lap in range(laps - 1, -1, -1):
        nxt_val = val[lap + 1]
        for c, comp in enumerate(dry):
            lt = np.array([_lap_time(race, comp, int(a), lap + 1) for a in ages])
            for st in range(n_s):
                best = lt[:, None] + nxt_val[c, age_next, st, :]      # (n_a, n_k)
                arg = np.zeros_like(best, dtype=np.int8)
                if st < max_stops and lap + 1 < laps:
                    for c2 in range(n_c):
                        if sets[c2] <= 0:
                            continue
                        tgt = nxt_val[c2, next_age[c2], st + 1, next_k[c2]]
                        cand = lt[:, None] + loss + tgt[None, :]
                        cand = np.where(can_fit[c2][None, :], cand, INF)
                        better = cand < best
                        best = np.where(better, cand, best)
                        arg = np.where(better, np.int8(1 + c2), arg)
                best[over[c]] = INF
                val[lap, c, :, st, :] = best
                act[lap, c, :, st, :] = arg

    return DPTables(val=val, act=act, dry=dry, powers=powers, next_k=next_k,
                    next_age=next_age, can_fit=can_fit,
                    counts=counts, max_age=max_age, max_stops=max_stops, loss=loss)


class DPReplanner:
    """Closed-loop DP: the same traffic-free model as `solve`, re-decided every lap
    from the live own-state, with the safety-car pit-loss discount applied when
    an SC is running. It sees exactly the own-car information the DP uses plus
    the SC flag — nothing about rivals — so beating it isolates the value of
    rival-aware decisions; matching it shows a learned policy has at least
    absorbed the degradation model.
    """

    def __init__(self, race: RaceInputs, car: CarInputs, max_stops: int = 3, sc_react: bool = True):
        self.race, self.car = race, car
        self.sc_react = sc_react      # False: pure table read-out (lap-1-aware open-loop DP)
        self.t = tables(race, car, max_stops)
        self.ci = {c: i for i, c in enumerate(self.t.dry)}

    def _inventory_code(self, used: list[str]) -> int:
        k = 0
        for comp in used:
            if comp in self.ci:
                k += int(self.t.powers[self.ci[comp]])
        return k

    def remaining_plan(self, lap: int, compound: str, age: int, stops_made: int,
                       used: list[str]) -> list[tuple[int, str]]:
        """Optimal remaining stops from this own-state, read off the tables.

        Used as the continuation policy inside the closed-loop rollout search:
        each candidate action is scored by simulating it followed by this plan.
        """
        t = self.t
        c = self.ci.get(compound, 0)
        age = min(int(age), t.max_age)
        st = min(int(stops_made), t.max_stops)
        k = self._inventory_code(used)
        if k >= t.val.shape[-1]:
            return []
        out: list[tuple[int, str]] = []
        for L in range(int(lap), self.race.total_laps):
            a = int(t.act[L, c, age, st, k])
            if a == 0:
                age = min(age + 1, t.max_age)
            else:
                c2 = a - 1
                out.append((L + 1, t.dry[c2]))
                c, age, st, k = c2, int(t.next_age[c2, k]), st + 1, int(t.next_k[c2][k])
        return out

    def act(self, lap: int, compound: str, age: int, stops_made: int, used: list[str],
            sc_active: bool, legal: np.ndarray) -> int:
        """Action code for the env: 0 stay, 1 + compound index (S/M/H order of the env)."""
        t = self.t
        c = self.ci.get(compound, 0)
        age = min(int(age), t.max_age)
        st = min(int(stops_made), t.max_stops)
        k = self._inventory_code(used)
        if lap >= self.race.total_laps or k >= t.val.shape[-1]:
            return 0
        a = int(t.act[lap, c, age, st, k])
        if self.sc_react and sc_active and st < t.max_stops and lap + 1 < self.race.total_laps:
            # re-decide with the discounted pit loss: stay vs pit onto each compound
            nxt = t.val[lap + 1]
            lt = _lap_time(self.race, t.dry[c], age, lap + 1) * self.race.sc_lap_factor
            best, a = lt + nxt[c, min(age + 1, t.max_age), st, k], 0
            for c2 in range(len(t.dry)):
                if not t.can_fit[c2][k]:
                    continue
                cand = (lt + t.loss * self.race.sc_pit_discount
                        + nxt[c2, t.next_age[c2, k], st + 1, int(t.next_k[c2][k])])
                if cand < best:
                    best, a = cand, 1 + c2
        if a == 0:
            return 0
        from pace_f1.envs.gym_env import ACTION_COMPOUND
        comp = t.dry[a - 1]
        code = next(k_ for k_, v in ACTION_COMPOUND.items() if v == comp)
        return code if legal[code] else 0


def plan_time(race: RaceInputs, car: CarInputs, strategy: Strategy) -> float:
    """Deterministic traffic-free race time of a plan, in the DP's own objective.

    Exists so the DP can be checked rather than trusted: its optimum must be a
    lower bound on this quantity for every legal plan.
    """
    comp = car.start_compound
    age = 0
    total = 0.0
    next_stop = 0
    for lap in range(1, race.total_laps + 1):
        total += _lap_time(race, comp, age, lap)
        new = strategy.compound_after(lap)
        if new is not None:
            total += max(race.pit_loss_mean_s, 12.0)
            comp, age = new, strategy.age_at_stop(next_stop)
            next_stop += 1
        else:
            age += 1
    return total
