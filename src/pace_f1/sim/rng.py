"""Centralized scenario randomness for common-random-number (CRN) branching.

Every stochastic draw a race simulation can make is pre-generated here, keyed
by (car, lap). A counterfactual branch comparison MUST reuse the identical
ScenarioRandomness object so that safety cars, lap noise, pit-execution noise,
and overtaking rolls are matched across actions (README §10.3).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ScenarioRandomness:
    lap_noise: np.ndarray        # (n_cars, n_laps) standard normal
    pit_noise: np.ndarray        # (n_cars, n_laps) standard normal
    sc_events: np.ndarray        # (n_laps,) uniform [0,1) — SC deployment roll
    sc_duration: np.ndarray      # (n_laps,) uniform [0,1) — SC length roll
    retirement_events: np.ndarray  # (n_cars, n_laps) uniform [0,1)
    overtake_uniforms: np.ndarray  # (n_cars, n_laps) uniform [0,1)
    follow_uniforms: np.ndarray  # (n_cars, n_laps) uniform [0,1) — held-station gap
    pace_draw: np.ndarray        # (n_cars,) standard normal — posterior pace draw
    deg_draw: np.ndarray         # (n_cars,) standard normal — posterior deg draw
    # random VSC (D-97), drawn last so every earlier stream is unchanged
    vsc_events: np.ndarray | None = None    # (n_laps,) uniform [0,1) — VSC deployment roll
    vsc_duration: np.ndarray | None = None  # (n_laps,) uniform [0,1) — VSC length roll

    @property
    def n_cars(self) -> int:
        return self.lap_noise.shape[0]

    @property
    def n_laps(self) -> int:
        return self.lap_noise.shape[1]


def make_scenarios(
    n_scenarios: int, n_cars: int, n_laps: int, seed: int
) -> list[ScenarioRandomness]:
    """Generate a batch of scenario randomness objects from one master seed."""
    root = np.random.SeedSequence(seed)
    out = []
    for child in root.spawn(n_scenarios):
        rng = np.random.default_rng(child)
        out.append(
            ScenarioRandomness(
                lap_noise=rng.standard_normal((n_cars, n_laps)),
                pit_noise=rng.standard_normal((n_cars, n_laps)),
                sc_events=rng.random(n_laps),
                sc_duration=rng.random(n_laps),
                retirement_events=rng.random((n_cars, n_laps)),
                overtake_uniforms=rng.random((n_cars, n_laps)),
                follow_uniforms=rng.random((n_cars, n_laps)),
                pace_draw=rng.standard_normal(n_cars),
                deg_draw=rng.standard_normal(n_cars),
                vsc_events=rng.random(n_laps),
                vsc_duration=rng.random(n_laps),
            )
        )
    return out
