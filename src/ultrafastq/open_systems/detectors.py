# SPDX-License-Identifier: MIT
"""Detector dynamics as Markov processes: dead time, afterpulsing, recovery; and the bias they induce."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class DeadTimeModel:
    tau_dead: float
    paralyzable: bool = False

    def measured_rate(self, true_rate: float) -> float:
        r, tau = float(true_rate), float(self.tau_dead)
        return r * np.exp(-r * tau) if self.paralyzable else r / (1.0 + r * tau)

    def correction(self, measured_rate: float) -> dict:
        """True rate from the measured one; the paralyzable inverse is double valued and refused above its maximum."""
        m, tau = float(measured_rate), float(self.tau_dead)
        if not self.paralyzable:
            if m * tau >= 1.0:
                raise ValueError("measured rate exceeds the non-paralyzable saturation 1/tau")
            return {"true_rate": m / (1.0 - m * tau), "valid": True, "branch": "unique"}
        if m > np.exp(-1.0) / tau:
            raise ValueError("measured rate exceeds the paralyzable maximum 1/(e tau)")
        from scipy.optimize import brentq
        r = brentq(lambda x: x * np.exp(-x * tau) - m, 0.0, 1.0 / tau)
        return {"true_rate": float(r), "valid": True, "branch": "low-rate"}


@dataclass(frozen=True)
class AfterpulseModel:
    probability: float
    decay_time: float

    def kernel(self, tau: np.ndarray) -> np.ndarray:
        tau = np.asarray(tau, float)
        return self.probability / self.decay_time * np.exp(-tau / self.decay_time) * (tau > 0)


@dataclass(frozen=True)
class RecoveryModel:
    recovery_time: float

    def efficiency(self, tau_since_click: np.ndarray) -> np.ndarray:
        tau = np.asarray(tau_since_click, float)
        return 1.0 - np.exp(-tau / self.recovery_time)


@dataclass(frozen=True)
class DetectorDynamicsChannel:
    """Acts on per-gate click probabilities (a rate representation), as a ``pre`` stage of a POVM."""

    dead_time: Optional[DeadTimeModel] = None
    afterpulse: Optional[AfterpulseModel] = None
    gate: float = 1.0
    name: str = "detector_dynamics"
    modes: Optional[tuple] = None

    def on(self, click_probabilities: Sequence[float]) -> np.ndarray:
        p = np.asarray(click_probabilities, float)
        rate = p / self.gate
        if self.dead_time is not None:
            rate = np.array([self.dead_time.measured_rate(r) for r in rate])
        p_out = np.clip(rate * self.gate, 0.0, 1.0)
        if self.afterpulse is not None:
            extra = np.zeros_like(p_out)
            extra[1:] = self.afterpulse.probability * p_out[:-1] * np.exp(-self.gate / self.afterpulse.decay_time)
            p_out = np.clip(p_out + extra * (1.0 - p_out), 0.0, 1.0)
        return p_out


def detector_dynamics_channel(dead_time=None, afterpulse=None, gate: float = 1.0) -> DetectorDynamicsChannel:
    return DetectorDynamicsChannel(dead_time, afterpulse, gate)


def g2_bias(model: DetectorDynamicsChannel, true_g2: float, rate: float, resolution: float) -> dict:
    """Bias of a measured g⁽²⁾(0) from dead time (suppression at high rate) and afterpulsing (inflation at short delay).

    Dead time: the pair rate within a window shorter than τ_dead is vetoed, so the measured coincidence rate is
    reduced by the survival factor 1/(1 + r τ) per detector (non-paralyzable).  Afterpulsing adds correlated
    counts with probability p_ap inside the resolution window.
    """
    g2 = float(true_g2)
    factor = 1.0
    if model.dead_time is not None:
        dt = model.dead_time
        factor *= (dt.measured_rate(rate) / rate) ** 2 if rate > 0 else 1.0
    measured = g2 * factor
    if model.afterpulse is not None:
        ap = model.afterpulse
        frac = ap.probability * (1.0 - np.exp(-resolution / ap.decay_time))
        measured = measured + frac / max(rate * resolution, 1e-300)
    return {"measured_g2": float(measured), "true_g2": g2, "relative_bias": float(measured / g2 - 1.0),
            "dead_time_factor": float(factor)}


def simulate_counts(true_rate: float, tau_dead: float, duration: float, rng: np.random.Generator, *,
                    paralyzable: bool = False) -> float:
    """Monte-Carlo measured rate: Poisson arrivals vetoed by dead time (the reference for the renewal formulas)."""
    n = rng.poisson(true_rate * duration)
    arrivals = np.sort(rng.uniform(0.0, duration, n))
    counted = 0
    dead_until = -np.inf
    for t in arrivals:
        if t >= dead_until:
            counted += 1
            dead_until = t + tau_dead
        elif paralyzable:
            dead_until = t + tau_dead
    return counted / duration


__all__ = ["DeadTimeModel", "AfterpulseModel", "RecoveryModel", "DetectorDynamicsChannel", "detector_dynamics_channel",
           "g2_bias", "simulate_counts"]
