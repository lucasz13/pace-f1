"""Mimic rollouts: race every car with the behaviour models (predict mode, D-67).

Each simulated world is run lap by lap. At the end of lap k-1 every running car's
decision for lap k is sampled from the pit-timing model, and, if it stops, its
compound from the compound model; the stop is appended to the car's plan and the
engine resumes one lap. Plans differ per world, so worlds run one at a time.

Features are rebuilt from simulated state to match `dataset.FEATURES` and
`compound.COMPOUND_FEATURES`. Two are approximations, stated here: `sc_now` is
the safety car still running at the start of lap k (the real table also sees one
deployed during lap k), and the simulator has no VSC, so `vsc_now` is 0.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pace_f1.behaviour.compound import COMPOUND_FEATURES
from pace_f1.behaviour.dataset import COMPOUND_IDX, DRY, FEATURES
from pace_f1.sim.state import Strategy


class BehaviourPolicy:
    """Pit-timing and compound models plus the per-race lookup tables they need."""

    def __init__(self, pit_model, compound_model, history: pd.DataFrame, teams: dict):
        self.pit, self.comp = pit_model, compound_model
        self.history = history            # decision rows from seasons before the race
        self.teams = teams                # (event_id, driver_id) -> team_id

    def race_tables(self, event_name: str):
        """Circuit pit prior by (stops, lap bin) and compound prior by (stops, laps-left bin)."""
        from pace_f1.behaviour.compound import add_history_prior
        from pace_f1.behaviour.dataset import add_circuit_prior
        g1 = pd.DataFrame([(s, b) for s in range(4) for b in range(20)],
                          columns=["stops_taken", "b"])
        g1 = g1.assign(lap_frac=(g1.b + 0.5) / 20, event_name=event_name)
        g1["p"] = add_circuit_prior(g1, self.history).to_numpy()
        pit_prior = {(r.stops_taken, r.b): r.p for r in g1.itertuples()}
        g2 = pd.DataFrame([(s, b) for s in range(4) for b in range(7)],
                          columns=["stops_taken", "lr_bin"])     # not "b": the prior uses it
        g2 = g2.assign(laps_remaining=g2.lr_bin * 10 + 5, event_name=event_name)
        g2 = add_history_prior(g2, self.history)
        comp_prior = {(r.stops_taken, r.lr_bin): [getattr(r, f"hist_{c}") for c in DRY]
                      for r in g2.itertuples()}
        return pit_prior, comp_prior


def _order(state, alive):
    key = np.where(alive, state.total_time[0], np.inf)
    return np.argsort(key, kind="stable"), key


def mimic_race(race, strat: dict[str, Strategy], policy: BehaviourPolicy, event_name: str,
               n_worlds: int, seed: int) -> list[dict[str, list]]:
    """Return one {driver: [[lap, compound], ...]} plan set per simulated world."""
    from pace_f1.sim.rng import make_scenarios
    from pace_f1.sim.vector_engine import simulate_races

    rng = np.random.default_rng(seed)
    ids = [c.driver_id for c in race.cars]
    n, T = len(ids), race.total_laps
    team = [policy.teams.get((race.event_id, d), d) for d in ids]
    mates = [[j for j in range(n) if j != i and team[j] == team[i]] for i in range(n)]
    pit_prior, comp_prior = policy.race_tables(event_name)
    classes = list(policy.comp.classes_)
    dry = [c for c in DRY if c in race.deg_mean]
    worlds = []
    for w in range(n_worlds):
        scen = make_scenarios(1, n, T, seed=int(rng.integers(2**31 - 1)))
        plans = {d: [] for d in ids}
        used = [[race.cars[i].start_compound] for i in range(n)]
        pit_hist: list[np.ndarray] = []          # per lap: which cars pitted
        fitted_hist: list[list] = []             # per lap: compounds fitted
        mate_last = [-1] * n
        state = None
        for k in range(1, T):                    # decision: pit at the end of lap k
            if state is None:
                alive = np.ones(n, bool)
                age = np.zeros(n)
                comp_now = [race.cars[i].start_compound for i in range(n)]
                pos = np.array([c.grid_position for c in race.cars], float)
                gap_a = gap_b = np.full(n, 0.5)
                sc = 0
            else:
                alive = state.alive[0].astype(bool)
                age = state.tyre_age[0].astype(float)
                comp_now = [state.compound_names[int(c)] for c in state.compound[0]]
                order, key = _order(state, alive)
                pos = np.empty(n)
                pos[order] = np.arange(1, n + 1)
                srt = key[order]
                gap_a = np.full(n, 30.0)
                gap_b = np.full(n, 30.0)
                for r_, i in enumerate(order):
                    if not np.isfinite(key[i]):
                        continue
                    if r_ > 0:
                        gap_a[i] = min(key[i] - srt[r_ - 1], 30.0)
                    if r_ + 1 < n and np.isfinite(srt[r_ + 1]):
                        gap_b[i] = min(srt[r_ + 1] - key[i], 30.0)
                sc = int(state.sc_remaining[0] > 0)
            prev = pit_hist[-1] if pit_hist else np.zeros(n, bool)
            prev2 = pit_hist[-2] if len(pit_hist) > 1 else np.zeros(n, bool)
            running = int(alive.sum())
            # neighbours by position at the end of lap k-1
            by_pos = np.argsort(pos)
            rank = {int(i): r_ for r_, i in enumerate(by_pos)}
            rows, idx = [], []
            for i in range(n):
                if not alive[i]:
                    continue
                r_ = rank[i]
                ahead = by_pos[r_ - 1] if r_ > 0 else None
                behind = by_pos[r_ + 1] if r_ + 1 < n else None
                near = list(by_pos[max(0, r_ - 3): r_]) + list(by_pos[r_ + 1: r_ + 4])
                stops = len(plans[ids[i]])
                lap_frac = k / T
                rows.append({
                    "lap_frac": lap_frac, "laps_remaining": T - k, "total_laps": T,
                    "position": pos[i], "gap_ahead_s": gap_a[i], "gap_behind_s": gap_b[i],
                    "tyre_age": age[i] + 1, "compound_idx": COMPOUND_IDX.get(comp_now[i], -1),
                    "fresh_tyre": 1.0, "stops_taken": stops,
                    "need_compound": int(len(set(used[i])) < 2),
                    "sc_now": sc, "vsc_now": 0, "sc_prev": sc,
                    "ahead_pitted_prev": int(ahead is not None and prev[ahead]),
                    "behind_pitted_prev": int(behind is not None and prev[behind]),
                    "teammate_pitted_prev": int(any(prev[j] for j in mates[i])),
                    "near_pitted_prev": int(sum(prev[j] for j in near)),
                    "field_pit_share_prev": float(prev.sum() / max(running, 1)),
                    "field_pit_share_prev2": float(prev2.sum() / max(running, 1)),
                    "cars_running": running,
                    "circuit_prior": pit_prior[(min(stops, 3), min(int(lap_frac * 20), 19))],
                    "tyre_age_raw": age[i],
                })
                idx.append(i)
            X = pd.DataFrame(rows)
            p = policy.pit.predict_proba(X[FEATURES])[:, 1]
            pit_now = rng.random(len(p)) < p
            # the two-compound rule: a car on one compound pits on its last chance
            for m, i in enumerate(idx):
                if k == T - 1 and len(set(used[i])) < 2:
                    pit_now[m] = True
            this_pit = np.zeros(n, bool)
            this_fit = []
            if pit_now.any():
                recent = fitted_hist[-5:]
                cnt = {c: sum(f.count(c) for f in recent) for c in DRY}
                C = X[pit_now].copy()
                for c in DRY:
                    C[f"used_{c}"] = [used[idx[m]].count(c) for m in np.flatnonzero(pit_now)]
                    C[f"field_recent_{c}"] = cnt[c]
                C["field_recent_n"] = sum(cnt.values())
                C["mate_last_idx"] = [max((mate_last[j] for j in mates[idx[m]]), default=-1)
                                      for m in np.flatnonzero(pit_now)]
                bins = [(min(int(s), 3), min(int(lr // 10), 6))
                        for s, lr in zip(C.stops_taken, C.laps_remaining)]
                for q, c in enumerate(DRY):
                    C[f"hist_{c}"] = [comp_prior[b][q] for b in bins]
                probs = policy.comp.predict_proba(C[COMPOUND_FEATURES])
                for m_row, m in enumerate(np.flatnonzero(pit_now)):
                    i = idx[m]
                    pr = np.array([probs[m_row][classes.index(c)] if c in classes else 0.0
                                   for c in dry])
                    if k == T - 1 and len(set(used[i])) < 2:     # must add a new compound
                        pr = np.array([0.0 if c in used[i] else v for c, v in zip(dry, pr)])
                    if pr.sum() <= 0:
                        pr = np.array([0.0 if c in used[i] else 1.0 for c in dry])
                    c = dry[int(rng.choice(len(dry), p=pr / pr.sum()))]
                    plans[ids[i]].append([k, c])
                    used[i].append(c)
                    this_pit[i] = True
                    this_fit.append(c)
                    mate_last[i] = COMPOUND_IDX[c]
            pit_hist.append(this_pit)
            fitted_hist.append(this_fit)
            strategies = {d: Strategy(stops=tuple((l, c) for l, c in plans[d])) for d in ids}
            res = simulate_races(race, strategies, scen, start_state=state, until_lap=k)
            state = res.end_state
        worlds.append(plans)
    return worlds
