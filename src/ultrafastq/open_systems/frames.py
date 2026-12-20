# SPDX-License-Identifier: MIT
"""Frames, units and stiffness for open systems whose scales span many orders of magnitude (X-ray transitions)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..capability import RegimeViolation
from .generators import LindbladGenerator


def rotating_frame(gen: LindbladGenerator, excitation_number: np.ndarray, omega0: float) -> LindbladGenerator:
    """The generator in the frame rotating at ``omega0``: H → H − ω₀ N̂ (collapse operators are unchanged when they
    carry a definite excitation change, which is the case for decay, dephasing and thermal pairs)."""
    N = np.asarray(excitation_number, dtype=complex)

    def h(t):
        return gen.hamiltonian(t) - float(omega0) * N

    return LindbladGenerator(h, gen.c_ops, gen.markov, gen.dims)


@dataclass(frozen=True)
class UnitScaling:
    """Times in 1/Γ₀ and energies in Γ₀: the natural units of a narrow resonance."""

    gamma0: float

    def to_scaled(self, value: float, kind: str) -> float:
        if kind == "time":
            return float(value) * self.gamma0
        if kind in ("energy", "rate", "detuning"):
            return float(value) / self.gamma0
        raise ValueError("kind must be 'time', 'energy', 'rate' or 'detuning'")

    def to_atomic(self, value: float, kind: str) -> float:
        if kind == "time":
            return float(value) / self.gamma0
        if kind in ("energy", "rate", "detuning"):
            return float(value) * self.gamma0
        raise ValueError("kind must be 'time', 'energy', 'rate' or 'detuning'")


def stiffness(gen: LindbladGenerator, t: float = 0.0) -> float:
    """Ratio of the fastest Hamiltonian frequency to the slowest dissipative rate: the dynamic range an integrator faces."""
    w = np.linalg.eigvalsh(gen.hamiltonian(t))
    fast = float(np.max(w) - np.min(w)) if w.size > 1 else 0.0
    rates = [float(np.max(np.linalg.eigvalsh(np.asarray(L).conj().T @ np.asarray(L)))) for L in gen.c_ops]
    slow = min([r for r in rates if r > 0.0], default=float("nan"))
    if not np.isfinite(slow) or slow <= 0.0:
        return float("inf") if fast > 0 else 0.0
    return fast / slow


def require_tractable(gen: LindbladGenerator, *, limit: float = 1e6, frame_declared: bool = False) -> float:
    """Refuse a lab-frame integration whose stiffness exceeds ``limit`` and name the remedy."""
    s = stiffness(gen)
    if s > limit and not frame_declared:
        raise RegimeViolation(f"stiffness {s:.2e} exceeds {limit:.0e}: integrate in the resonance frame "
                              "(rotating_frame) with Γ₀-scaled units (UnitScaling) or use the frequency-domain response")
    return s


__all__ = ["rotating_frame", "UnitScaling", "stiffness", "require_tractable"]
