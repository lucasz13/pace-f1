"""Local action set and the C-own continuation (v5 plan §2.2, §2.3).

A decision is "pit at the end of lap k or not", seen from the end of lap k-1.
Actions: STAY, and PIT onto each legal dry compound. "Pit a few laps later" is
not a separate action. It is how STAY is valued under C-own, as below.

**C-own: the same team, one call changed.** The team's real plan is edited as
little as possible:
* real stop at k, branch PIT c: same lap, compound c, later stops kept.
* real stop at k, branch STAY: the stop moves to k + j for j in 1..`MAX_DEFER`
  (each j a variant), later stops pushed back only if they would collide.
  Which j the team would have chosen is not known. The best j on the
  selection worlds is the STAY value, and select-then-score keeps that choice
  from inflating the loss.
* no real stop at k, branch PIT c: the team's next real stop is pulled forward
  to k with compound c, later stops kept. If there is no later stop, PIT adds
  one.
* no real stop at k, branch STAY: the real plan.

A variant that breaks the tyre rules (two dry compounds, sets available) is
repaired once by moving the last stop onto an unused compound. If that fails
too, the variant is dropped. Every variant is labelled with its edit for the
evidence card.
"""

from __future__ import annotations

from dataclasses import dataclass

from pace_f1.sim.scalar_engine import legal_strategy
from pace_f1.sim.state import CarInputs, RaceInputs, Strategy

MAX_DEFER = 5
MIN_STINT = 2


@dataclass(frozen=True)
class Variant:
    action: str            # "STAY" or "PIT_<COMPOUND>"
    plan: Strategy         # the focal car's full-race plan under C-own
    note: str              # the edit, in words


def action_of(plan: Strategy, lap: int) -> str:
    c = plan.compound_after(lap)
    return "STAY" if c is None else f"PIT_{c}"


def allocate_stop_ages(car: CarInputs, plan: Strategy, decision_lap: int) -> Strategy | None:
    """Reserve distinct fresh sets first, then verified retained used sets.

    Counts include the starting tyre and all already fitted race stints. A
    future used set is assigned its *pre-race* wear, never the observed future
    tyre life. A missing set makes the plan unavailable.
    """
    pool = {c: list(car.used_set_ages.get(c, ())) for c in car.tyre_sets}
    fresh = {c: car.tyre_sets[c] - len(pool[c]) for c in car.tyre_sets}

    def take(compound: str, want: int) -> int | None:
        used = pool.get(compound, [])
        if want > 0 and want in used:          # the used set the plan names (D-108)
            used.remove(want)
            return want
        if fresh.get(compound, 0) > 0:
            fresh[compound] -= 1
            return want if want > 0 and not car.used_set_ages.get(compound) else 0
        return used.pop(0) if used else None

    take(car.start_compound, 0)
    ages = []
    for j, (lap, compound) in enumerate(plan.stops):
        if lap < decision_lap:
            take(compound, 0)
            ages.append(plan.age_at_stop(j))
        else:
            age = take(compound, plan.age_at_stop(j))
            if age is None:
                return None
            ages.append(age)
    if not any(ages) and not plan.stop_ages:
        return plan
    return Strategy(stops=plan.stops, stop_ages=tuple(ages))


def _repair(race: RaceInputs, car: CarInputs, stops: list[tuple[int, str]],
            protected_lap: int) -> list[tuple[int, str]] | None:
    st = Strategy(stops=tuple(stops))
    if legal_strategy(race, car, st):
        return stops
    if not stops:
        return None
    # Changing the stop under review would silently turn PIT_MEDIUM into a
    # different action while keeping its label and e-value.
    if stops[-1][0] == protected_lap:
        return None
    used = {car.start_compound} | {c for _, c in stops[:-1]}
    for c in ("HARD", "MEDIUM", "SOFT"):
        if c in race.deg_mean and c not in used:
            fixed = stops[:-1] + [(stops[-1][0], c)]
            if legal_strategy(race, car, Strategy(stops=tuple(fixed))):
                return fixed
    return None


def _push(stops: list[tuple[int, str]], total_laps: int) -> list[tuple[int, str]] | None:
    """Keep laps increasing with at least MIN_STINT between stops."""
    out = []
    for lap, c in stops:
        if out and lap < out[-1][0] + MIN_STINT:
            lap = out[-1][0] + MIN_STINT
        if lap >= total_laps:
            return None
        out.append((lap, c))
    return out


def _respace(rest: list[tuple[int, str]], lap: int, total_laps: int) -> list[tuple[int, str]] | None:
    """The later stops, same compounds in order, spread evenly from `lap` to the finish."""
    if not rest:
        return None
    n = len(rest)
    return [(lap + round((k + 1) * (total_laps - lap) / (n + 1)), c) for k, (_, c) in enumerate(rest)]


def own_variants(race: RaceInputs, car: CarInputs, real: Strategy, lap: int,
                 compounds: list[str] | None = None,
                 support: dict[str, int] | None = None) -> list[Variant]:
    """C-own variants of the focal car's plan for the decision at `lap`."""
    comps = compounds or [c for c in ("SOFT", "MEDIUM", "HARD") if c in race.deg_mean]
    past_idx = [j for j, s in enumerate(real.stops) if s[0] < lap]
    past = [real.stops[j] for j in past_idx]
    past_ages = [real.age_at_stop(j) for j in past_idx]
    at = real.compound_after(lap)
    at_idx = next((j for j, s in enumerate(real.stops) if s[0] == lap), None)
    at_age = real.age_at_stop(at_idx) if at_idx is not None else 0
    future_idx = [j for j, s in enumerate(real.stops) if s[0] > lap]
    future = [real.stops[j] for j in future_idx]
    future_ages = [real.age_at_stop(j) for j in future_idx]
    if past and lap - past[-1][0] < MIN_STINT:
        comps = [at] if at else []       # too soon after the last stop: only the real call
    out: list[Variant] = []
    # longest stint per compound the team's own plan runs from this lap on: a
    # variant may run a compound that long even past the ex-ante support (D-103)
    real_len: dict[str, int] = {}
    for c, age, _ in (stint_support_gaps(race, real, lap, {}) if support else []):
        real_len[c] = max(real_len.get(c, 0), age)

    def beyond_support(plan: Strategy) -> bool:
        """A future stint past what the data at the decision supports (D-85, D-103).

        A used set past its support was always pruned. A new set is pruned too
        (D-103): with equal snapshot wear the fastest new compound looked best
        for any length (2024 Singapore OCO L29: soft for 34 laps, supported 17),
        unless the team's own plan runs that compound at least as long.
        """
        if not support:
            return False
        gaps = stint_support_gaps(race, plan, lap, support)
        used = any(plan.age_at_stop(j) > 0 for j, (stop, _) in enumerate(plan.stops) if stop >= lap)
        return bool(gaps) and (used or any(age > real_len.get(c, 0) for c, age, _ in gaps))

    def add(action, stops, ages, note):
        if note == "real call":
            # the team's own plan, as run, even where it breaks the tyre rules
            # (a retirement, a red-flag change): it is what is being judged
            plan = real if tuple(stops) == real.stops else Strategy(stops=tuple(stops), stop_ages=tuple(ages))
            plan = allocate_stop_ages(car, plan, lap) or plan
            out.append(Variant(action, plan, note))
            return
        stops = _push(stops, race.total_laps)
        if stops is None:
            return
        before_repair = stops
        stops = _repair(race, car, stops, lap)
        if stops is not None and stops[-1][1] != before_repair[-1][1]:
            ages[-1] = 0  # repaired compound is a fresh set, not the original tyre
        if stops is not None and action_of(Strategy(stops=tuple(stops)), lap) == action:
            plan = Strategy(stops=tuple(stops), stop_ages=tuple(ages) if any(ages) else ())
            plan = allocate_stop_ages(car, plan, lap)
            if plan is not None and not beyond_support(plan):
                out.append(Variant(action, plan, note))

    for c in comps:
        if at is not None:
            add(f"PIT_{c}", past + [(lap, c)] + future,
                past_ages + [at_age if c == at else 0] + future_ages,
                "real call" if c == at else f"same lap, {c} instead of {at}")
        elif future:
            nxt = future[0]
            ages = past_ages + [future_ages[0] if c == nxt[1] else 0] + future_ages[1:]
            note = f"next real stop (L{nxt[0]}, {nxt[1]}) brought forward to L{lap} on {c}"
            add(f"PIT_{c}", past + [(lap, c)] + future[1:], list(ages), note)
            later = _respace(future[1:], lap, race.total_laps)
            if later is not None and later != future[1:]:
                # the later stops spread evenly from here, as a pit wall would replan (D-108)
                add(f"PIT_{c}", past + [(lap, c)] + later, list(ages),
                    note + ", later stops re-spaced to " + ", ".join(f"L{s}" for s, _ in later))
        else:
            add(f"PIT_{c}", past + [(lap, c)], past_ages + [0],
                f"extra stop at L{lap} on {c}")
    if at is None:
        add("STAY", list(real.stops), [real.age_at_stop(j) for j in range(len(real.stops))],
            "real call")
    else:
        for j in range(1, MAX_DEFER + 1):
            if lap + j >= race.total_laps:
                break
            add("STAY", past + [(lap + j, at)] + future,
                past_ages + [at_age] + future_ages, f"real stop deferred to L{lap + j}")
    return out


# ------------------------------------------------------------------ C-best
def exante_support(race: RaceInputs, real: dict[str, Strategy], lap: int) -> dict[str, int]:
    """Longest stint per compound seen by the end of lap-1, floored and capped.

    `sim.inputs.tyre_support` reads every real stint of the race, which is
    hindsight at a mid-race decision. This counts completed stints and the
    stints still running at lap-1 only, floors them at the pooled medians
    (D-63) and applies a mandated limit (D-72), which is then the support (D-108).
    """
    from pace_f1.review.stint_support import published_support
    from pace_f1.sim.inputs import UNOBSERVED_STINT_CAP, regulatory_stint_cap

    cap: dict[str, int] = {}
    for car in race.cars:
        plan = real.get(car.driver_id, Strategy(stops=()))
        laps = [0] + [l for l, _ in plan.stops if l < lap]
        comps = [car.start_compound] + [c for l, c in plan.stops if l < lap]
        ends = laps[1:] + [lap - 1]
        for c, a, b in zip(comps, laps, ends):
            cap[c] = max(cap.get(c, 0), b - a)
    for c in race.deg_mean:
        cap[c] = max(cap.get(c, 0), UNOBSERVED_STINT_CAP.get(c, race.total_laps))
    for c, supported_age in published_support(race.event_id, race.total_laps).items():
        cap[c] = max(cap.get(c, 0), supported_age)
    reg = regulatory_stint_cap(race.event_id)
    if reg is not None:
        # the tyre maker declared every set safe up to the mandated limit (D-108)
        cap = {c: reg for c in cap}
    return cap


def stint_support_gaps(race: RaceInputs, plan: Strategy, decision_lap: int,
                       support: dict[str, int]) -> list[tuple[str, int, int]]:
    """Future stints beyond lengths supported by information at the decision.

    A gap means unverified, not physically impossible. For a used set the age
    includes laps completed before the race; the projected duration includes
    all race laps from its stop to the next stop or the finish.
    """
    gaps = []
    for j, (stop_lap, compound) in enumerate(plan.stops):
        if stop_lap < decision_lap:
            continue
        end = plan.stops[j + 1][0] if j + 1 < len(plan.stops) else race.total_laps
        projected_age = plan.age_at_stop(j) + end - stop_lap
        bound = support.get(compound, 0)
        if projected_age > bound:
            gaps.append((compound, projected_age, bound))
    return gaps


def best_variants(race: RaceInputs, car: CarInputs, real: Strategy, lap: int,
                  support: dict[str, int], current_age: int | None = None) -> list[Variant]:
    """C-best: each action at `lap`, then the traffic-free DP optimum from there.

    An optimistic upper bound, shown on the card and never used alone to flag
    (plan §2.3). The DP sees the car's own tyres and the ex-ante support only.
    """
    import dataclasses

    from pace_f1.planners.dynamic_programming import DPReplanner

    past = [s for s in real.stops if s[0] < lap]
    comp = past[-1][1] if past else car.start_compound
    age_before = (lap - 1) - (past[-1][0] if past else 0)
    if current_age is not None:
        age_before = current_age
    used = [car.start_compound] + [c for _, c in past]
    dp = DPReplanner(dataclasses.replace(race, max_stint=support), car, max_stops=max(3, len(past) + 2))
    out: list[Variant] = []
    if not (past and lap - past[-1][0] < MIN_STINT):
        for c in ("SOFT", "MEDIUM", "HARD"):
            if c not in race.deg_mean or used.count(c) >= car.tyre_sets.get(c, 0):
                continue
            fit_age = car.next_set_age(c, used.count(c))
            if fit_age is None:
                continue
            rest = dp.remaining_plan(lap, c, fit_age, len(past) + 1, used + [c])
            plan = allocate_stop_ages(car, Strategy(stops=tuple(past + [(lap, c)] + rest)), lap)
            if plan is not None and legal_strategy(race, car, plan) and not stint_support_gaps(race, plan, lap, support):
                out.append(Variant(f"PIT_{c}", plan, f"L{lap} on {c}, then the DP optimum {rest}"))
    rest = dp.remaining_plan(lap, comp, age_before + 1, len(past), used)
    plan = allocate_stop_ages(car, Strategy(stops=tuple(past + rest)), lap)
    if plan is not None and legal_strategy(race, car, plan) and not stint_support_gaps(race, plan, lap, support):
        out.append(Variant("STAY", plan, f"stay out, then the DP optimum {rest}"))
    actual = action_of(real, lap)
    if actual not in {v.action for v in out}:
        # A real call may have fitted a used set; we can score what happened,
        # but cannot invent a fresh alternative that was not in the garage.
        out.append(Variant(actual, real, "real call; no verified fresh-set DP continuation"))
    return out
