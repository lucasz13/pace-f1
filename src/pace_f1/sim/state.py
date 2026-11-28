"""Simulation input structures for one race."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

COMPOUNDS = ["SOFT", "MEDIUM", "HARD"]


@dataclass(frozen=True)
class CarInputs:
    driver_id: str
    grid_position: int
    pace_mean: float          # % deficit to circuit reference, posterior mean
    pace_sd: float            # posterior sd
    start_compound: str
    tyre_sets: dict[str, int]  # total sets per compound (normally fresh-only allocation)
    team_id: str | None = None  # teammates share one pit box (box_cycle_s)
    used_set_ages: dict[str, tuple[int, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        for compound, ages in self.used_set_ages.items():
            if len(ages) > self.tyre_sets.get(compound, 0):
                raise ValueError(f"more used {compound} sets than total available")
            if any(not isinstance(age, (int, np.integer)) or age <= 0 for age in ages):
                raise ValueError(f"used {compound} ages must be positive whole laps")

    def next_set_age(self, compound: str, fitted: int) -> int | None:
        """Age of the next distinct set after ``fitted`` fits of this compound."""
        total = self.tyre_sets.get(compound, 0)
        if fitted >= total:
            return None
        used = self.used_set_ages.get(compound, ())
        fresh = total - len(used)
        return 0 if fitted < fresh else used[fitted - fresh]


@dataclass(frozen=True)
class Strategy:
    """Pit plan: lap -> compound fitted at lap end; prior age is in completed laps.

    ``stop_ages`` aligns with ``stops``. An empty tuple keeps older fresh-set
    plans compatible; a used set must carry its age explicitly.
    """

    stops: tuple[tuple[int, str], ...]
    stop_ages: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.stop_ages and len(self.stop_ages) != len(self.stops):
            raise ValueError("stop_ages must align with stops")
        if any(not isinstance(age, (int, np.integer)) or age < 0 for age in self.stop_ages):
            raise ValueError("stop_ages must be nonnegative whole laps")

    def age_at_stop(self, index: int) -> int:
        return self.stop_ages[index] if self.stop_ages else 0

    def compound_after(self, lap: int) -> str | None:
        for pit_lap, compound in self.stops:
            if pit_lap == lap:
                return compound
        return None


@dataclass(frozen=True)
class RaceInputs:
    event_id: str
    total_laps: int
    ref_lap_s: float                   # circuit reference lap time (green, clean)
    cars: list[CarInputs]
    deg_mean: dict[str, float]         # % per 10 laps tyre age, per compound
    deg_sd: dict[str, float]
    base_mean: dict[str, float]        # fresh-compound base offset %, per compound
    fuel_effect_pct: float             # net % gain over full distance (negative)
    pit_loss_mean_s: float
    pit_loss_sd_s: float
    sc_prob_per_lap: float
    sc_mean_laps: float
    retire_prob_per_lap: float
    noise_sd_pct: float                # lap-to-lap noise, % of ref lap
    # --- traffic v2 (see scalar_engine.simulate_race) --------------------
    dirty_air_gap_s: float = 2.0       # following closer than this costs pace
    dirty_air_penalty_s: float = 0.5   # cost right behind; tapers to 0 at the edge
    overtake_base_prob: float = 0.030  # per-lap pass prob at zero pace delta
    overtake_pace_gain: float = 0.12   # prob gain per 1% pace advantage
    overtake_difficulty: float = 1.0   # circuit multiplier on pass prob; <1 harder
    follow_gap_min_s: float = 0.25     # closest a blocked car settles behind
    follow_gap_spread_s: float = 0.85  # width of the held-station gap band
    # --- pass model v4 (D-94, `sim.pass_model`): logistic in the pace gap in s,
    # compound base pace included, per circuit. None keeps the v3 linear model.
    pass_logit_base: float | None = None   # intercept + this circuit's offset
    pass_logit_pace: float = 0.0           # per s/lap of pace advantage
    pass_logit_prox: float = 0.0           # per unit closeness (1 right behind)
    sc_lap_factor: float = 1.35        # SC lap time multiplier
    sc_pit_discount: float = 0.5       # pit loss factor under SC
    # --- virtual safety car, for a KNOWN timed flag only (D-75) -------------
    # A VSC holds the gaps (no bunching), slows every lap by this factor (1.34
    # on fully-VSC laps 2018-2023) and cuts the pit loss to about this share of
    # green (0.79, in-lap plus out-lap against non-stoppers). Used only when
    # the state says the known flag is a VSC (`sc_until_vsc`).
    vsc_lap_factor: float = 1.34
    vsc_pit_discount: float = 0.80
    # random VSC (D-97): only at circuits with a high SC+VSC history, or after
    # rain in the race; 0 elsewhere, where a VSC appears only when declared
    vsc_prob_per_lap: float = 0.0
    vsc_mean_laps: float = 2.0
    # behaviour-model rivals only (`review.behaviour_vec`), not the engines: the
    # odds of a rival stopping are multiplied by this on a lap after a car within
    # three places stopped (D-98, the "rivals cover" model version)
    rival_react_odds: float = 1.0
    # behaviour-model rivals only: under a SC/VSC a rival also stops when the stop
    # is free, i.e. it needs no more stops to the flag than staying out, given each
    # compound's supported stint (`max_stint`, mandated limits included) (D-115).
    # Off by default: the locked review never sets it; live advice does.
    sc_free_stop: bool = False
    mandatory_two_compounds: bool = True
    randomize_pace: bool = True        # draw pace/deg from posterior per scenario
    # --- intra-lap resolution (v2 plan §6) -------------------------------
    # Where the pit-commit point sits as a fraction of the lap, from A1
    # geometry. A car already past it when the race is frozen cannot pit at the
    # end of the current lap however much it would like to. The default 1.0
    # means the commit point is at the line, so every car is always still able
    # to pit and the engine behaves exactly as it did before intra-lap state
    # existed.
    commit_frac: float = 1.0
    # --- tyre-support constraint (D-63) ------------------------------------
    # Longest stint, in laps, the planners may run on each compound. The
    # degradation posteriors are fitted on this race's own laps, so wear is
    # only observed up to the longest stint teams actually ran; a plan beyond
    # it prices the tyre by linear extrapolation into a region selection has
    # censored. None (the default) leaves every planner exactly as before.
    max_stint: dict[str, int] | None = None
    # --- shared pit box (D-71, plan §2.1c) ----------------------------------
    # Teammates stopping on the same lap use one box: the second car cannot
    # leave until `box_cycle_s` after the first arrived, so it waits
    # max(0, box_cycle_s - arrival gap). Real same-team stops 2018-2023 leave
    # max(in_gap, 6.65 s) apart (fit in D-72). 0.0, the default, disables the
    # queue, and the engine behaves exactly as before.
    box_cycle_s: float = 0.0
    # --- pit lane is not track (D-72) ---------------------------------------
    # A car that stops is in the pit lane from the entry on, so the follow
    # constraint holds the car behind only to where the stopper LEFT the track,
    # not to its end-of-lap time with the pit loss in it. Before D-72 it did
    # the latter: a stopping car dragged the train behind it through its own
    # stop, and only ~22% of cars 3-15 s behind got through (real 2022-24:
    # 97.7%). True reproduces the archived pre-D-72 numbers exactly.
    legacy_pit_blocking: bool = False


    def check_finite(self) -> None:
        """Reject non-finite parameters at construction rather than at use.

        A NaN parameter does not crash the engines — it propagates into lap
        times, and because NaN comparisons are always false the scalar and
        vector paths then take different branches and produce different but
        equally plausible-looking finite results. That is how all 20 races of
        2018 were simulated with a NaN pit loss without anything failing.
        """
        import math

        bad: list[str] = []
        for name in (
            "total_laps", "ref_lap_s", "fuel_effect_pct", "pit_loss_mean_s",
            "pit_loss_sd_s", "sc_prob_per_lap", "sc_mean_laps",
            "retire_prob_per_lap", "noise_sd_pct", "dirty_air_gap_s",
            "dirty_air_penalty_s", "overtake_base_prob", "overtake_pace_gain",
            "overtake_difficulty", "follow_gap_min_s", "follow_gap_spread_s",
        ):
            v = getattr(self, name)
            if v is None or not math.isfinite(float(v)):
                bad.append(f"{name}={v}")
        if self.pass_logit_base is not None:
            for name in ("pass_logit_base", "pass_logit_pace", "pass_logit_prox"):
                if not math.isfinite(float(getattr(self, name))):
                    bad.append(f"{name}={getattr(self, name)}")
        for label, d in (
            ("deg_mean", self.deg_mean),
            ("deg_sd", self.deg_sd),
            ("base_mean", self.base_mean),
        ):
            for k, v in d.items():
                if not math.isfinite(float(v)):
                    bad.append(f"{label}[{k}]={v}")
        for c in self.cars:
            if not (math.isfinite(c.pace_mean) and math.isfinite(c.pace_sd)):
                bad.append(f"car {c.driver_id} pace={c.pace_mean}+-{c.pace_sd}")
        if bad:
            raise ValueError(
                f"{self.event_id}: non-finite simulator inputs: " + ", ".join(bad)
            )


@dataclass(frozen=True)
class RivalRule:
    """Fixed reactive rule for non-focal cars (rival-model baseline).

    Each car still carries a nominal plan; the rule may bring the NEXT planned
    stop forward — never add one — when (a) a safety car is active, or (b) the
    car directly behind pitted on the previous lap within `undercut_gap_s`, and
    the planned stop was due within `sc_window_laps`. Consuming a planned stop
    early preserves the compound sequence, so the two-compound rule cannot be
    broken by a reaction; only `min_stint` is guarded. The one-lap information
    delay on the undercut trigger is deliberate: it keeps the position loop
    well-defined and is roughly how long a pit wall takes to react anyway.
    """

    sc_window_laps: int = 8
    undercut_gap_s: float = 2.5
    min_stint: int = 2
    exclude: frozenset[str] = frozenset()   # cars the rule never drives (the focal)


@dataclass(frozen=True)
class RaceState:
    """Engine state after `lap` completed laps, for one scenario.

    Everything the lap loop mutates, and nothing it derives: the per-scenario
    latent pace and degradation draws are NOT stored because they are a pure
    function of the ScenarioRandomness, so resuming from this state with the
    same randomness reproduces the straight-through run exactly. That is the
    property CRN branch comparison rests on — two continuations from one state
    under one world differ only where their actions differ.
    """

    lap: int
    total_time: np.ndarray       # (N,)
    compound: tuple[str, ...]    # per car
    tyre_age: np.ndarray         # (N,)
    stops: np.ndarray            # (N,) int
    alive: np.ndarray            # (N,) bool
    retired_lap: np.ndarray      # (N,) int, -1 if running
    sc_remaining: int
    sc_total: int
    overtakes: int
    pit_cooldown: np.ndarray     # (N,) int
    plan_ptr: np.ndarray | None = None        # (N,) index of each car's next planned stop
    last_stop_lap: np.ndarray | None = None   # (N,)
    pitted_prev_lap: np.ndarray | None = None  # (N,) bool
    reactions: int = 0
    # Fraction of the NEXT lap each car has already travelled at the freeze
    # instant, (N,) in [0, 1). None or all-zero is a lap-boundary state and the
    # engines then reproduce their pre-intra-lap behaviour exactly. It is
    # per-car and not per-scenario on purpose: at the instant a flag flies the
    # field is spread around the circuit, and collapsing that to one number is
    # the lap-resolution assumption this exists to escape (D-43).
    lap_frac: np.ndarray | None = None
    # Wall-clock session time until which a KNOWN neutralisation is out, (N,)
    # broadcast or scalar. None means no known flag and the stochastic per-lap
    # safety-car draw governs, exactly as before. Set from a real event, it lets
    # a flag fall and lift between laps instead of rounding to a lap boundary --
    # the last structural gap between the simulator and the decision under study
    # (v2 plan §6).
    sc_until_s: float | None = None
    # True when the known flag is a virtual safety car: no bunching, VSC lap
    # factor and VSC pit discount (RaceInputs.vsc_*). None/False: a safety car,
    # exactly as before.
    sc_until_vsc: bool | None = None
    # Wall-clock instant the known flag is DECLARED, if after the resume. None:
    # out from the resume on, exactly as before. Set, the resume lap runs green
    # up to it and neutralised after it, so a real flag can fall part-way
    # round a lap from a lap-boundary state, with no per-car lap fractions
    # (D-75).
    sc_from_s: float | None = None


@dataclass(frozen=True)
class VectorRaceState:
    """Batched engine state, arrays shaped (S, N); see RaceState."""

    lap: int
    compound_names: tuple[str, ...]  # code -> name, in race.deg_mean order
    total_time: np.ndarray
    compound: np.ndarray             # int8 codes
    tyre_age: np.ndarray
    stops: np.ndarray
    alive: np.ndarray
    retired_lap: np.ndarray
    sc_remaining: np.ndarray         # (S,)
    sc_total: np.ndarray             # (S,)
    overtakes: np.ndarray            # (S,)
    pit_cooldown: np.ndarray
    plan_ptr: np.ndarray | None = None
    last_stop_lap: np.ndarray | None = None
    pitted_prev_lap: np.ndarray | None = None
    reactions: np.ndarray | None = None      # (S,)
    lap_frac: np.ndarray | None = None       # (S, N); see RaceState.lap_frac
    sc_until_s: np.ndarray | None = None     # (S,); see RaceState.sc_until_s
    sc_until_vsc: np.ndarray | None = None   # (S,) bool; see RaceState.sc_until_vsc
    sc_from_s: np.ndarray | None = None      # (S,); see RaceState.sc_from_s

    @property
    def n_scenarios(self) -> int:
        return self.total_time.shape[0]

    def tile(self, s: int) -> VectorRaceState:
        """Replicate a one-scenario state across `s` scenarios.

        Used by receding-horizon planning: the race so far is a single realised
        history, but the futures branched from it are independent draws.
        """
        if self.n_scenarios != 1:
            raise ValueError(f"tile() expects a 1-scenario state, got {self.n_scenarios}")
        rep = lambda a: None if a is None else np.repeat(a, s, axis=0)
        return VectorRaceState(
            lap=self.lap, compound_names=self.compound_names,
            total_time=rep(self.total_time), compound=rep(self.compound), tyre_age=rep(self.tyre_age),
            stops=rep(self.stops), alive=rep(self.alive), retired_lap=rep(self.retired_lap),
            sc_remaining=np.repeat(self.sc_remaining, s, axis=0),
            sc_total=np.repeat(self.sc_total, s, axis=0),
            overtakes=np.repeat(self.overtakes, s, axis=0),
            pit_cooldown=rep(self.pit_cooldown), plan_ptr=rep(self.plan_ptr),
            last_stop_lap=rep(self.last_stop_lap), pitted_prev_lap=rep(self.pitted_prev_lap),
            reactions=None if self.reactions is None else np.repeat(self.reactions, s, axis=0),
            lap_frac=rep(self.lap_frac),
            sc_until_s=(None if self.sc_until_s is None
                        else np.repeat(self.sc_until_s, s, axis=0)),
            sc_until_vsc=(None if self.sc_until_vsc is None
                          else np.repeat(self.sc_until_vsc, s, axis=0)),
            sc_from_s=(None if self.sc_from_s is None
                       else np.repeat(self.sc_from_s, s, axis=0)),
        )

    def scenario(self, s: int) -> RaceState:
        """Extract one scenario as a scalar-engine state."""
        return RaceState(
            lap=self.lap,
            total_time=self.total_time[s].copy(),
            compound=tuple(self.compound_names[c] for c in self.compound[s]),
            tyre_age=self.tyre_age[s].copy(),
            stops=self.stops[s].copy(),
            alive=self.alive[s].copy(),
            retired_lap=self.retired_lap[s].copy(),
            sc_remaining=int(self.sc_remaining[s]),
            sc_total=int(self.sc_total[s]),
            overtakes=int(self.overtakes[s]),
            pit_cooldown=self.pit_cooldown[s].copy(),
            plan_ptr=None if self.plan_ptr is None else self.plan_ptr[s].copy(),
            last_stop_lap=None if self.last_stop_lap is None else self.last_stop_lap[s].copy(),
            pitted_prev_lap=None if self.pitted_prev_lap is None else self.pitted_prev_lap[s].copy(),
            reactions=0 if self.reactions is None else int(self.reactions[s]),
            lap_frac=None if self.lap_frac is None else self.lap_frac[s].copy(),
            sc_until_s=None if self.sc_until_s is None else float(self.sc_until_s[s]),
            sc_until_vsc=None if self.sc_until_vsc is None else bool(self.sc_until_vsc[s]),
            sc_from_s=None if self.sc_from_s is None else float(self.sc_from_s[s]),
        )


@dataclass
class SimResult:
    finish_order: list[str]            # driver ids, P1 first (classified order)
    total_time_s: dict[str, float]
    n_stops: dict[str, int]
    retired: set[str] = field(default_factory=set)
    sc_laps: int = 0
    n_overtakes: int = 0            # green-lap on-track position changes
    n_reactions: int = 0            # rival-rule stops brought forward
    end_state: RaceState | None = None  # state after the last simulated lap

    def position(self, driver_id: str) -> int:
        return self.finish_order.index(driver_id) + 1


def points_for_position(pos: int) -> float:
    table = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]
    return float(table[pos - 1]) if pos <= len(table) else 0.0
