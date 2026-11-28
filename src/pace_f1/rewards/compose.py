"""Reward vector and scalarisation (README §12).

Every reward function returns named components BEFORE scalarisation, so the
ablation matrix (README §14) can switch terms on and off without touching the
policy code, and so a result table can always show what a scalar reward was
made of. Sign conventions are pinned by tests (README §16): finishing POSITION
is lower-better, so a positive `absolute_position_value` means the policy
gained places on the reference; POINTS are higher-better, so a positive
`expected_points_value` means it scored more.

The opponent-adjusted terms (OASV, pairwise, strategy swap) are Stage 5 and
arrive as `None` until `rewards/matching.py` exists; `compose` treats a missing
component as zero and reports that it did, rather than silently dropping it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from pace_f1.sim.state import points_for_position


@dataclass(frozen=True)
class RewardVector:
    absolute_position_value: float
    expected_points_value: float
    oasv: float | None
    pairwise_value: float | None
    swap_value: float | None
    downside_risk: float
    legality_penalty: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class RewardWeights:
    """R = alpha*absolute + beta*oasv + gamma*pairwise + eta*points
           - lambda*downside - mu*illegal   (README §12.5)"""

    alpha: float = 1.0
    beta: float = 0.0
    gamma: float = 0.0
    eta: float = 0.0
    lam: float = 0.0
    mu: float = 5.0

    @classmethod
    def arm(cls, name: str) -> RewardWeights:
        """The ablation arms of README §14 as weight presets."""
        presets = {
            "A0": cls(alpha=1.0),
            "A1": cls(alpha=1.0, eta=0.1),
            "A2": cls(alpha=0.0, beta=1.0),          # diagnostic, not deployable
            "A3": cls(alpha=1.0, beta=0.5),
            "A4": cls(alpha=1.0, beta=0.5, gamma=0.25),
            "A5": cls(alpha=1.0, beta=0.5),          # + swap auxiliary objective (policy-side)
            "A6": cls(alpha=1.0, lam=0.5),           # risk-conditioned
        }
        if name not in presets:
            raise ValueError(f"unknown ablation arm {name!r}; known: {sorted(presets)}")
        return presets[name]


def absolute_position_value(ref_positions, policy_positions) -> float:
    """A = E[P_ref | belief] - E[P_policy | belief]; positive = places gained."""
    return float(np.mean(ref_positions) - np.mean(policy_positions))


def expected_points_value(ref_positions, policy_positions) -> float:
    """Expected points gained on the reference; positive = more points."""
    pts = lambda ps: np.mean([points_for_position(int(p)) for p in np.asarray(ps)])
    return float(pts(policy_positions) - pts(ref_positions))


def downside_risk(positions, alpha: float = 0.10, finished=None) -> float:
    """CVaR of finishing position: mean of the worst `alpha` tail (higher = worse).

    Pass `finished` (bool mask) to condition on finishing: a retired car
    classifies last and the DNF hazard is plan-independent, so the unconditional
    tail measures attrition rather than strategy risk (Gate D, §3).
    """
    p = np.asarray(positions, dtype=float)
    if finished is not None:
        p = p[np.asarray(finished, dtype=bool)]
    if p.size == 0:
        return float("nan")
    q = np.quantile(p, 1.0 - alpha)
    return float(p[p >= q].mean())


def legality_penalty(legal_flags) -> float:
    """Share of episodes whose plan broke the tyre rules (0 = all legal)."""
    return float(1.0 - np.mean(np.asarray(legal_flags, dtype=float)))


def reward_vector(
    ref_positions, policy_positions, legal_flags, finished=None,
    oasv: float | None = None, pairwise: float | None = None, swap: float | None = None,
) -> RewardVector:
    return RewardVector(
        absolute_position_value=absolute_position_value(ref_positions, policy_positions),
        expected_points_value=expected_points_value(ref_positions, policy_positions),
        oasv=oasv,
        pairwise_value=pairwise,
        swap_value=swap,
        downside_risk=downside_risk(policy_positions, finished=finished),
        legality_penalty=legality_penalty(legal_flags),
    )


def compose(rv: RewardVector, w: RewardWeights) -> tuple[float, list[str]]:
    """Scalarise; returns (R, names of components that were None and taken as 0)."""
    missing = [k for k in ("oasv", "pairwise_value", "swap_value") if getattr(rv, k) is None]
    z = lambda v: 0.0 if v is None else float(v)
    r = (
        w.alpha * rv.absolute_position_value
        + w.beta * z(rv.oasv)
        + w.gamma * z(rv.pairwise_value)
        + w.eta * rv.expected_points_value
        - w.lam * rv.downside_risk
        - w.mu * rv.legality_penalty
    )
    return float(r), missing
