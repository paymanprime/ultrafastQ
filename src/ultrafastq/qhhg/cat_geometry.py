# SPDX-License-Identifier: MIT
"""Geometric phases of the optical cat states that conditioning on high-harmonic generation produces (Gaharwar,
Borrego-Varillas, Ciappina, Ciriolo, Rivera-Dean, Stammer, Tzallas, Pisanty & Lewenstein, 'Geometric control of cat
states in high harmonic generation', arXiv:2608.20119 (2026)).

Conditioning the driving mode on harmonic emission leaves it, in the frame displaced by the laser amplitude, in the
state |δ⟩ − ⟨0|δ⟩|0⟩: a coherent state of the small shift δ with its vacuum component removed — the optical cat of
Lewenstein et al. (Nat. Phys. 17, 1104 (2021)).  The reference studies the geometry of these states as structured
drivers steer δ.  This module supplies the geometric machinery and its closed forms.

Taking the driver's phase once around, δ → δe^{iθ}, carries any state along e^{−iθn̂}, and the geometric
(Pancharatnam–Berry) phase accumulated is −2π⟨n̂⟩ modulo 2π.  For a coherent state that is −2π|δ|², twice the
phase-space area enclosed; for the HHG cat the vacuum removal raises the mean photon number to
⟨n̂⟩ = |δ|²/(1 − e^{−|δ|²}), so the cat's geometric phase differs from the coherent state's — maximally for small
shifts, where the cat tends to a single photon, and vanishing for large ones.  The Fubini–Study metric along the same
loop is the photon-number variance, which the vacuum removal also changes.  The discrete Pancharatnam phase of a
sampled loop, computed from state overlaps alone, checks both closed forms."""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln


def coherent_amplitudes(delta: complex, cutoff: int = 60) -> np.ndarray:
    """Fock amplitudes of |δ⟩."""
    n = np.arange(int(cutoff))
    d = complex(delta)
    mag = np.exp(-0.5 * abs(d) ** 2 + n * np.log(max(abs(d), 1e-300)) - 0.5 * gammaln(n + 1))
    return mag * np.exp(1j * n * np.angle(d)) if abs(d) > 0 else (n == 0).astype(complex)


def hhg_cat(delta: complex, cutoff: int = 60) -> np.ndarray:
    """The conditioned HHG cat |δ⟩ − ⟨0|δ⟩|0⟩, normalized, in the frame displaced by the laser amplitude."""
    c = coherent_amplitudes(delta, cutoff).copy()
    c[0] = 0.0
    return c / np.linalg.norm(c)


def mean_photons_cat(delta: complex) -> float:
    """⟨n̂⟩ = |δ|²/(1 − e^{−|δ|²}) for the HHG cat; one in the small-shift limit."""
    x = abs(complex(delta)) ** 2
    return float(1.0 if x < 1e-12 else x / (-np.expm1(-x)))


def number_variance_cat(delta: complex) -> float:
    """Var(n̂) of the HHG cat in closed form, from ⟨n̂⟩ and ⟨n̂²⟩ = (|δ|⁴ + |δ|²)/(1 − e^{−|δ|²})."""
    x = abs(complex(delta)) ** 2
    if x < 1e-12:
        return 0.0
    z = -np.expm1(-x)
    return float((x**2 + x) / z - (x / z) ** 2)


def pancharatnam_phase(states) -> float:
    """Discrete geometric phase of a closed loop of states, γ = −arg Π⟨ψ_k|ψ_{k+1}⟩, gauge invariant."""
    s = [np.asarray(v, complex) for v in states]
    prod = complex(1.0)
    for a, b in zip(s, s[1:] + s[:1]):
        prod *= np.vdot(a, b)
    return float(-np.angle(prod))


def wrap(phase: float) -> float:
    """Phase reduced to (−π, π]."""
    return float(np.angle(np.exp(1j * float(phase))))


def rotation_loop(state_of_delta, delta: complex, n_points: int = 400) -> list:
    """States along δ → δe^{iθ}, θ from 0 to 2π, for a state-building function."""
    th = np.linspace(0.0, 2 * np.pi, int(n_points), endpoint=False)
    return [state_of_delta(complex(delta) * np.exp(1j * t)) for t in th]


def loop_phase_closed_form(mean_photons: float) -> float:
    """Geometric phase of a full phase rotation: −2π⟨n̂⟩ modulo 2π."""
    return wrap(-2 * np.pi * float(mean_photons))


def fubini_study_metric(state_of_delta, delta: complex, step: float = 1e-4) -> float:
    """g_θθ from the fidelity between neighbouring states on the rotation loop: 1 − |⟨ψ(θ)|ψ(θ+dθ)⟩|² ≈ g dθ²."""
    a = state_of_delta(complex(delta))
    b = state_of_delta(complex(delta) * np.exp(1j * float(step)))
    return float((1 - abs(np.vdot(a, b)) ** 2) / float(step) ** 2)


__all__ = ["coherent_amplitudes", "fubini_study_metric", "hhg_cat", "loop_phase_closed_form", "mean_photons_cat",
           "number_variance_cat", "pancharatnam_phase", "rotation_loop", "wrap"]
