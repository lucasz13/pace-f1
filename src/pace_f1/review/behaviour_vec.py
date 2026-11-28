"""Behaviour-model rollout, batched over worlds, from any race state (plan §2.3).

`behaviour.rollout.mimic_race` runs worlds one at a time from the start, because
the vector engine took one plan set for every scenario. With per-world plan
sets (`vector_engine.simulate_races`, list form) all worlds advance together.
Each lap:
* the features are rebuilt for every (world, driven car);
* one `predict_proba` call per model covers them all;
* the engine runs one lap.

Two uses:
* **Ex-ante rivals.** Every car except the focal one is driven, so rivals react
  to the branch (a stop ahead, an undercut behind, a neutralisation). Their
  real future plans are hindsight and are used only for the hindsight view.
* **C-typ.** The focal car is driven too after its branch: what a typical team
  does next from that state.

**Common random numbers.** Pit and compound draws come from `BehaviourNoise`,
uniforms fixed per (world, car, lap) and shared by every branch. Two branches
in one world differ in a rival's behaviour only where the race state they see
differs. Same contract as the engine's `ScenarioRandomness`.

Feature construction follows `mimic_race` term for term, with one change.
`sc_now` and `vsc_now` are the flags out at some point of the leader's lap k,
split by kind for a known timed flag (`sc_until_vsc`), as in the real table,
which reads lap k's track status. The engine's own random safety car counts as
SC. `sc_prev` is approximated by `sc_now`, as in `mimic_race`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from pace_f1.behaviour.compound import COMPOUND_FEATURES, RECENT
from pace_f1.behaviour.dataset import COMPOUND_IDX, DRY, FEATURES
from pace_f1.sim.rng import ScenarioRandomness
from pace_f1.sim.state import RaceInputs, RivalRule, Strategy, VectorRaceState
from pace_f1.sim.vector_engine import VectorResult, simulate_races


class TyreFeasibilityError(ValueError):
    """A rollout has no source-backed legal tyre continuation."""


@dataclass(frozen=True)
class BehaviourNoise:
    """Uniforms for pit and compound draws, (S, N, L+1), indexed by lap."""

    pit_u: np.ndarray
    comp_u: np.ndarray


def make_behaviour_noise(n_worlds: int, n_cars: int, n_laps: int, seed: int) -> BehaviourNoise:
    rng = np.random.default_rng(seed)
    return BehaviourNoise(rng.random((n_worlds, n_cars, n_laps + 1)),
                          rng.random((n_worlds, n_cars, n_laps + 1)))


@dataclass(frozen=True)
class History:
    """What the features need from before the start lap (from real data)."""

    pitted_prev2: np.ndarray            # (N,) bool: stopped on lap L0-1
    fitted_recent: list[list[str]]      # compounds fitted on each of the last RECENT laps
    mate_last: np.ndarray               # (N,) teammate's last fitted compound idx, -1 if none


def history_from_plans(race: RaceInputs, plans: dict[str, Strategy], lap0: int) -> History:
    ids = [c.driver_id for c in race.cars]
    team = [c.team_id or c.driver_id for c in race.cars]
    prev2 = np.array([any(pl == lap0 - 1 for pl, _ in plans[d].stops) for d in ids])
    recent = [[pc for d in ids for pl, pc in plans[d].stops if pl == k]
              for k in range(lap0 - RECENT + 1, lap0 + 1)]
    mate_last = np.full(len(ids), -1)
    for i in range(len(ids)):
        best = -1
        for j in range(len(ids)):
            if j != i and team[j] == team[i]:
                done = [(pl, pc) for pl, pc in plans[ids[j]].stops if pl <= lap0]
                if done:
                    best = COMPOUND_IDX.get(done[-1][1], -1)
        mate_last[i] = best
    return History(prev2, recent, mate_last)


def _ranks(state: VectorRaceState):
    """Per world: running order, position (1 = leader) and capped gaps."""
    key = np.where(state.alive, state.total_time, np.inf)
    order = np.argsort(key, axis=1, kind="stable")
    S, n = key.shape
    rows = np.arange(S)[:, None]
    pos = np.empty((S, n), dtype=np.int64)
    pos[rows, order] = np.arange(1, n + 1)[None, :]
    srt = np.take_along_axis(key, order, axis=1)
    ga = np.full((S, n), 30.0)
    gb = np.full((S, n), 30.0)
    with np.errstate(invalid="ignore"):                       # inf - inf behind the retirees
        d = np.diff(srt, axis=1)                             # gap from rank r to r+1
    d = np.where(np.isfinite(d), np.minimum(d, 30.0), 30.0)
    ga[rows, order[:, 1:]] = d
    gb[rows, order[:, :-1]] = d
    return order, pos, ga, gb


# Share of cars that stopped under a flag when the stop was free (needed no more stops
# than staying out, stints capped at the race's longest on each compound), dry races,
# cars on the lead lap, 2018-24: SC 0.64 (n=483; 0.24 when not free, n=559), VSC 0.35
# (n=296; 0.05). Held-out 2025: SC 0.85 (n=53), VSC 0.36 (n=50); not free 0.35, 0.09. D-115.
# These are floors on the behaviour model's own probability, on the same uniform draw.
FREE_STOP_TAKEN = {"SC": 0.64, "VSC": 0.35}
PAID_STOP_TAKEN = {"SC": 0.24, "VSC": 0.05}     # the same, when the stop is not free


def _free_stop(race, state, w_idx, c_idx, k, T, names) -> np.ndarray:
    """Whether stopping at the end of lap k needs no more stops to the flag than staying out (D-115).

    Counted with each compound's supported stint (`race.max_stint`): staying out
    runs the current set to its limit and then uses the longest-lived compound;
    stopping now fits that compound now. A car on a set younger than 2 laps never
    takes it (it has just stopped).
    """
    import math

    sup = {c: int(v) for c, v in (race.max_stint or {}).items() if v}
    if not sup:
        return np.zeros(len(w_idx), dtype=bool)
    longest = max(sup.values())
    remaining = T - k
    out = np.zeros(len(w_idx), dtype=bool)
    for j, (w, i) in enumerate(zip(w_idx, c_idx)):
        age = int(state.tyre_age[w, i])
        if age < 2:
            continue
        cur = names[int(state.compound[w, i])]
        left = max(0, sup.get(cur, longest) - age)
        stay = 0 if left >= remaining else math.ceil((remaining - left) / longest)
        now = 1 + (0 if longest >= remaining else math.ceil((remaining - longest) / longest))
        out[j] = now <= stay
    return out


def rollout(race: RaceInputs, plans: list[dict[str, Strategy]], state: VectorRaceState,
            scenarios: list[ScenarioRandomness], policy, event_name: str, driven: set[str],
            noise: BehaviourNoise, history: History,
            rival_rule: RivalRule | None = None,
            forced: dict[str, tuple[int, str | None]] | None = None,
            ) -> tuple[VectorResult, list[dict[str, Strategy]]]:
    """Run every world from `state` to the flag, driving `driven` cars by the policy.

    `plans` is one plan set per world, holding each car's real past and, for cars
    not driven, its whole future. The plans of driven cars are cut to stops at
    laps <= state.lap and then grown lap by lap. Returns the final result and
    the plan sets each world actually ran.

    `forced` fixes one decision of a driven car: {driver: (lap, compound or None)}
    pits it at the end of that lap onto that compound (None: it stays out). This
    is the reviewed branch under C-typ; the policy decides every other lap. The
    compound may also be a sequence with one entry per world, so several
    branches can run as one batch.
    """
    S, n, T = state.n_scenarios, len(race.cars), race.total_laps
    ids = [c.driver_id for c in race.cars]
    lap0 = state.lap
    drv = np.array([d in driven for d in ids])
    team = [c.team_id or c.driver_id for c in race.cars]
    mates = [[j for j in range(n) if j != i and team[j] == team[i]] for i in range(n)]
    pit_prior, comp_prior = policy.race_tables(event_name)
    classes = list(policy.comp.classes_)
    dry = [c for c in DRY if c in race.deg_mean]
    names = state.compound_names
    to_dry = np.array([COMPOUND_IDX.get(nm, -1) for nm in names])

    stops = [{d: [s for s in plans[w][d].stops if (not drv[k]) or s[0] <= lap0]
              for k, d in enumerate(ids)} for w in range(S)]
    stop_ages = [{d: [plans[w][d].age_at_stop(j)
                      for j, s in enumerate(plans[w][d].stops)
                      if (not drv[k]) or s[0] <= lap0]
                  for k, d in enumerate(ids)} for w in range(S)]
    n_stops = np.array([[sum(1 for pl, _ in stops[w][d] if pl <= lap0) for d in ids] for w in range(S)])
    last_stop = (np.zeros((S, n)) if state.last_stop_lap is None else state.last_stop_lap)
    fresh_on_car = state.tyre_age <= (lap0 - last_stop + 0.5)
    used = np.zeros((S, n, len(DRY)), dtype=np.int64)        # stints run on each compound
    for w in range(S):
        for k, d in enumerate(ids):
            seq = [race.cars[k].start_compound] + [pc for pl, pc in stops[w][d] if pl <= lap0]
            for c in seq:
                if c in COMPOUND_IDX:
                    used[w, k, COMPOUND_IDX[c]] += 1
    prev = state.pitted_prev_lap.astype(bool) if state.pitted_prev_lap is not None else np.zeros((S, n), bool)
    prev2 = np.repeat(history.pitted_prev2[None, :], S, axis=0)
    recent = [[list(f) for f in history.fitted_recent] for _ in range(S)]
    mate_last = np.repeat(history.mate_last[None, :], S, axis=0)

    res = None
    for k in range(lap0 + 1, T + 1):
        if k < T and drv.any():
            alive = state.alive.astype(bool)
            order, pos, ga, gb = _ranks(state)
            lead_t = np.min(np.where(alive, state.total_time, np.inf), axis=1)
            stoch = state.sc_remaining > 0
            known = np.zeros(S, dtype=bool)
            if state.sc_until_s is not None:
                frm = (np.full(S, -np.inf) if state.sc_from_s is None
                       else np.asarray(state.sc_from_s, dtype=float))
                known = (np.asarray(state.sc_until_s) > lead_t) & (frm < lead_t + race.ref_lap_s)
            kv = (np.zeros(S, dtype=bool) if state.sc_until_vsc is None
                  else np.asarray(state.sc_until_vsc, dtype=bool))
            sc = (stoch | (known & ~kv)).astype(int)
            vsc = (known & kv & ~stoch).astype(int)
            running = alive.sum(axis=1)
            # neighbours by position: prev-lap pits of the cars at rank r-1, r+1, r-3..r+3
            prev_sorted = np.take_along_axis(prev, order, axis=1).astype(int)
            pad = np.pad(prev_sorted, ((0, 0), (3, 3)))
            r_ = pos - 1
            ahead_p = np.where(r_ > 0, np.take_along_axis(pad, r_ + 2, axis=1), 0)
            behind_p = np.take_along_axis(pad, r_ + 4, axis=1)
            near_p = sum(np.take_along_axis(pad, r_ + 3 + o, axis=1) for o in (-3, -2, -1, 1, 2, 3))
            mate_p = np.zeros((S, n), dtype=int)
            for i in range(n):
                for j in mates[i]:
                    mate_p[:, i] |= prev[:, j].astype(int)
            share = prev.sum(axis=1) / np.maximum(running, 1)
            share2 = prev2.sum(axis=1) / np.maximum(running, 1)
            comp_idx = to_dry[state.compound]
            need = (((used > 0).sum(axis=2) < 2) if race.mandatory_two_compounds
                    else np.zeros((S, n), dtype=bool)).astype(int)
            lap_frac = k / T
            bin_ = min(int(lap_frac * 20), 19)
            cp = np.vectorize(lambda s_, b=bin_: pit_prior[(min(int(s_), 3), b)])(n_stops)

            m = alive & drv[None, :]
            w_idx, c_idx = np.nonzero(m)
            if len(w_idx):
                X = pd.DataFrame({
                    "lap_frac": lap_frac, "laps_remaining": T - k, "total_laps": T,
                    "position": pos[w_idx, c_idx].astype(float),
                    "gap_ahead_s": ga[w_idx, c_idx], "gap_behind_s": gb[w_idx, c_idx],
                    "tyre_age": state.tyre_age[w_idx, c_idx] + 1, "compound_idx": comp_idx[w_idx, c_idx],
                    "fresh_tyre": fresh_on_car[w_idx, c_idx].astype(float),
                    "stops_taken": n_stops[w_idx, c_idx],
                    "need_compound": need[w_idx, c_idx], "sc_now": sc[w_idx], "vsc_now": vsc[w_idx],
                    "sc_prev": sc[w_idx], "ahead_pitted_prev": ahead_p[w_idx, c_idx],
                    "behind_pitted_prev": behind_p[w_idx, c_idx],
                    "teammate_pitted_prev": mate_p[w_idx, c_idx],
                    "near_pitted_prev": near_p[w_idx, c_idx],
                    "field_pit_share_prev": share[w_idx], "field_pit_share_prev2": share2[w_idx],
                    "cars_running": running[w_idx], "circuit_prior": cp[w_idx, c_idx],
                    "tyre_age_raw": state.tyre_age[w_idx, c_idx],
                })
                p = policy.pit.predict_proba(X[FEATURES])[:, 1]
                if race.rival_react_odds != 1.0:
                    # D-98: rivals react more strongly to a stop around them
                    near = near_p[w_idx, c_idx] > 0
                    odds = p / np.maximum(1.0 - p, 1e-9) * race.rival_react_odds
                    p = np.where(near, odds / (1.0 + odds), p)
                pit_now = noise.pit_u[w_idx, c_idx, k] < p
                if race.sc_free_stop and race.max_stint:
                    # D-115: a stop under a SC/VSC that costs no extra stop is taken at least
                    # as often as in 2018-24 (same uniform draw, so the worlds stay paired)
                    flagged = (sc[w_idx] + vsc[w_idx]) > 0
                    if flagged.any():
                        free = _free_stop(race, state, w_idx, c_idx, k, T, names)
                        is_sc = sc[w_idx] > 0
                        q = np.where(free, np.where(is_sc, FREE_STOP_TAKEN["SC"], FREE_STOP_TAKEN["VSC"]),
                                     np.where(is_sc, PAID_STOP_TAKEN["SC"], PAID_STOP_TAKEN["VSC"]))
                        ok_age = state.tyre_age[w_idx, c_idx] >= 2
                        pit_now |= flagged & ok_age & (noise.pit_u[w_idx, c_idx, k] < q)
                # A verified used set cannot run past decision-time stint
                # support. Stop at the end of the last supported lap.
                if race.max_stint:
                    at_limit = np.array([
                        bool(race.cars[i].used_set_ages)
                        and not fresh_on_car[w, i]
                        and state.tyre_age[w, i] >= race.max_stint.get(
                            names[int(state.compound[w, i])], T + 1) - 1
                        for w, i in zip(w_idx, c_idx)
                    ])
                    pit_now |= at_limit
                else:
                    at_limit = np.zeros(len(w_idx), dtype=bool)
                if k == T - 1:
                    pit_now |= need[w_idx, c_idx].astype(bool)
                force_c = {}
                for d, (fl, fc) in (forced or {}).items():
                    if fl == k and d in ids:
                        sel = c_idx == ids.index(d)
                        if isinstance(fc, (list, tuple, np.ndarray)):
                            fw = [fc[w] for w in w_idx[sel]]
                            pit_now[sel] = np.array([c is not None for c in fw], dtype=bool)
                            force_c[ids.index(d)] = dict(zip(w_idx[sel].tolist(), fw))
                        else:
                            pit_now[sel] = fc is not None
                            force_c[ids.index(d)] = fc
                if (at_limit & ~pit_now).any():
                    raise TyreFeasibilityError("forced stay exceeds used-set stint support")
                # A modelled stop needs a set that was actually in hand at the
                # decision. The old policy could repeatedly draw the same
                # compound after its allocation was exhausted.
                remaining = np.stack([
                    np.array([max(0, race.cars[i].tyre_sets.get(c, 0) - used[w, i, COMPOUND_IDX[c]])
                              for w, i in zip(w_idx, c_idx)]) for c in dry], axis=1)
                forced_row = np.array([ids[i] in (forced or {}) and (forced or {})[ids[i]][0] == k
                                       for i in c_idx], dtype=bool)
                if k == T - 1:
                    if (need[w_idx, c_idx].astype(bool) & forced_row & ~pit_now).any():
                        raise TyreFeasibilityError("staying out would violate the two-compound race rule")
                    distinct = np.stack([used[w_idx, c_idx, COMPOUND_IDX[c]] == 0
                                         for c in dry], axis=1)
                    impossible = (need[w_idx, c_idx].astype(bool) & ~(forced_row & pit_now)
                                  & ~((remaining > 0) & distinct).any(axis=1))
                    if impossible.any():
                        raise TyreFeasibilityError("no available set can satisfy the two-compound race rule")
                pit_now &= (remaining > 0).any(axis=1) | forced_row
            else:
                pit_now = np.zeros(0, bool)

            this = np.zeros((S, n), dtype=bool)
            if pit_now.any():
                C = X[pit_now].copy()
                pw, pc_ = w_idx[pit_now], c_idx[pit_now]
                for q, c in enumerate(DRY):
                    C[f"used_{c}"] = used[pw, pc_, q]
                    C[f"field_recent_{c}"] = [sum(f.count(c) for f in recent[w][-RECENT:]) for w in pw]
                C["field_recent_n"] = sum(C[f"field_recent_{c}"] for c in DRY)
                C["mate_last_idx"] = mate_last[pw, pc_]
                for q, c in enumerate(DRY):
                    C[f"hist_{c}"] = [comp_prior[(min(int(s_), 3), min(int((T - k) // 10), 6))][q]
                                      for s_ in C.stops_taken]
                C["vsc_now"] = vsc[pw]
                probs = policy.comp.predict_proba(C[COMPOUND_FEATURES])
                pr = np.stack([probs[:, classes.index(c)] if c in classes else np.zeros(len(C))
                               for c in dry], axis=1)
                available = np.stack([
                    np.array([race.cars[i].tyre_sets.get(c, 0) > used[w, i, COMPOUND_IDX[c]]
                              for w, i in zip(pw, pc_)]) for c in dry], axis=1)
                legal_available = available.copy()
                if k == T - 1:
                    must = need[pw, pc_].astype(bool)
                    for q, c in enumerate(dry):
                        legal_available[must, q] &= used[pw[must], pc_[must], COMPOUND_IDX[c]] == 0
                pr *= legal_available
                bad = pr.sum(axis=1) <= 0
                if bad.any():
                    pr[bad] = legal_available[bad].astype(float)
                    # A forced observed call can use a previously fitted set;
                    # it is the baseline, not a model-proposed alternative.
                    still_bad = pr.sum(axis=1) <= 0
                    if still_bad.any():
                        if any(ids[i] not in force_c for i in pc_[still_bad]):
                            raise TyreFeasibilityError("modelled stop has no legal available compound")
                        pr[still_bad] = 1.0
                cdf = np.cumsum(pr / pr.sum(axis=1, keepdims=True), axis=1)
                pick = (noise.comp_u[pw, pc_, k][:, None] > cdf).sum(axis=1).clip(max=len(dry) - 1)
                fits = [[] for _ in range(S)]
                for w, i, q in zip(pw, pc_, pick):
                    c = force_c.get(i)
                    if isinstance(c, dict):
                        c = c.get(int(w))
                    c = c or dry[q]
                    stops[w][ids[i]].append((k, c))
                    source = plans[w][ids[i]]
                    forced_stop = next((j for j, (pl, _) in enumerate(source.stops) if pl == k), None)
                    age = race.cars[i].next_set_age(c, int(used[w, i, COMPOUND_IDX[c]]))
                    if ids[i] in force_c and forced_stop is not None:
                        age = source.age_at_stop(forced_stop)
                    if age is None:
                        raise TyreFeasibilityError(f"{ids[i]} has no remaining {c} set at L{k}")
                    stop_ages[w][ids[i]].append(age)
                    fresh_on_car[w, i] = age == 0
                    used[w, i, COMPOUND_IDX[c]] += 1
                    n_stops[w, i] += 1
                    mate_last[w, [j for j in mates[i]]] = COMPOUND_IDX[c]
                    this[w, i] = True
                    fits[w].append(c)
                for w in range(S):
                    recent[w].append(fits[w])
            else:
                for w in range(S):
                    recent[w].append([])
            # the fixed cars' stops this lap count for the field features too
            for w in range(S):
                for i in np.flatnonzero(~drv):
                    if any(pl == k for pl, _ in stops[w][ids[i]]):
                        this[w, i] = True
                        recent[w][-1] += [pc for pl, pc in stops[w][ids[i]] if pl == k]
            prev2, prev = prev, this

        plan_sets = [{d: Strategy(stops=tuple(stops[w][d]), stop_ages=tuple(stop_ages[w][d]))
                      for d in ids} for w in range(S)]
        if k < T and drv.any():
            res = simulate_races(race, plan_sets, scenarios, start_state=state, until_lap=k,
                                 rival_rule=rival_rule)
            state = res.end_state
        else:
            # nothing left to decide: one call runs to the flag
            res = simulate_races(race, plan_sets, scenarios, start_state=state, rival_rule=rival_rule)
            break
    if race.mandatory_two_compounds:
        for w, plan in enumerate(plan_sets):
            for i, driver in enumerate(ids):
                if driver in driven and not res.retired[w, i]:
                    fitted = {race.cars[i].start_compound}
                    fitted.update(c for _, c in plan[driver].stops)
                    if len(fitted) < 2:
                        raise TyreFeasibilityError(f"{driver} finishes a dry race without two compounds")
    return res, plan_sets
