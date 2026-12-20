# SPDX-License-Identifier: MIT
"""The two pulse envelopes of the second-quantized HHG references.

Both switch the light–matter interaction on and off inside the simulation box, so that the photon modes are free at
the start and the end.  ``envelope_jctc`` is Eq. (3) of arXiv:2409.13614 — sin² ramps of τ₁ = 6π/ω around a flat top,
nine cycles in all — and ``envelope_letter`` is Eq. (C1) of arXiv:2512.03987 — a sin² ramp over 2.5 cycles, flat to
5.5 cycles and a cos² ramp down to 8 cycles."""

from __future__ import annotations

import numpy as np


def envelope_jctc(t, omega: float = 0.057) -> np.ndarray:
    """Trapezoid with sin² shoulders: τ₁ = 6π/ω, τ₂ = 12π/ω, total 18π/ω (nine cycles, eight-cycle FWHM)."""
    t = np.asarray(t, float)
    tau1, tau2 = 6 * np.pi / omega, 12 * np.pi / omega
    f = np.where(t < tau1, np.sin(np.pi * t / (2 * tau1)) ** 2, 1.0)
    tail = t >= tau2
    f = np.where(tail, np.sin(np.pi * ((t - tau2) / tau1 + 1) / 2) ** 2, f)
    return np.clip(np.where(t > tau1 + tau2, 0.0, f), 0.0, 1.0)


def duration_jctc(omega: float = 0.057) -> float:
    return float(18 * np.pi / omega)


def envelope_letter(t, omega: float = 0.057) -> np.ndarray:
    """sin² ramp to 2.5 cycles, flat to 5.5, cos² ramp down to 8 cycles (reference Eq. C1)."""
    t = np.asarray(t, float)
    tau = 2 * np.pi / omega
    tr, td, ts = 2.5 * tau, 5.5 * tau, 8.0 * tau
    f = np.where(t < tr, np.sin(np.pi * t / (2 * tr)) ** 2, 1.0)
    down = (t >= td) & (t <= ts)
    f = np.where(down, np.cos(np.pi * (t - td) / (2 * tr)) ** 2, f)
    return np.clip(np.where(t > ts, 0.0, f), 0.0, 1.0)


def duration_letter(omega: float = 0.057) -> float:
    return float(8.0 * 2 * np.pi / omega)


def effective_coupling(omega: float = 0.057, alpha_fine: float = 1 / 137.035999) -> float:
    """λ_eff = √(8πα/∫f dτ) ≈ √(4παω/5) for the letter's envelope, whose ∫|f|²dτ ≈ 5 optical cycles."""
    return float(np.sqrt(4 * np.pi * alpha_fine * omega / 5))


def cavity_length(coupling: float) -> float:
    """L_C = 8π/λ² in atomic units."""
    return float(8 * np.pi / coupling**2)


__all__ = ["cavity_length", "duration_jctc", "duration_letter", "effective_coupling", "envelope_jctc",
           "envelope_letter"]
