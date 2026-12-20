# SPDX-License-Identifier: MIT
"""Self-guided tomography (Ferrie 2014): a stochastic gradient ascent on the fidelity estimated directly from
measurement outcomes, for pure states in high dimension; the report carries the fidelity trace and the number of
measurement settings used."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass(frozen=True)
class SelfGuidedReport:
    iterations: int
    n_measurements: int
    final_fidelity_estimate: float
    fidelity_trace: np.ndarray


def self_guided_tomography(fidelity_oracle: Callable[[np.ndarray], float], dim: int, *, iterations: int = 300,
                           rng: np.random.Generator | None = None, a: float = 3.0, c: float = 1.0, alpha: float = 0.602,
                           gamma: float = 0.101) -> tuple:
    """SPSA ascent of the estimated fidelity ⟨ψ|ρ|ψ⟩ (each call of the oracle is one measurement setting: the projective
    measurement of the trial state on the unknown one).  Returns the trial state and the report."""
    rng = np.random.default_rng(0) if rng is None else rng
    x = rng.normal(size=2 * dim)
    trace = []
    n_meas = 0

    def state_of(v):
        psi = v[:dim] + 1j * v[dim:]
        return psi / np.linalg.norm(psi)

    for k in range(1, int(iterations) + 1):
        ak = a / (k + 50) ** alpha
        ck = c / k**gamma
        delta = rng.choice([-1.0, 1.0], size=2 * dim)
        f_plus = fidelity_oracle(state_of(x + ck * delta))
        f_minus = fidelity_oracle(state_of(x - ck * delta))
        n_meas += 2
        g = (f_plus - f_minus) / (2 * ck) * delta
        x = x + ak * g
        trace.append(fidelity_oracle(state_of(x)))
        n_meas += 1
    psi = state_of(x)
    return psi, SelfGuidedReport(int(iterations), n_meas, float(trace[-1]), np.asarray(trace))


__all__ = ["SelfGuidedReport", "self_guided_tomography"]
