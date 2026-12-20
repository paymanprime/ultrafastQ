# SPDX-License-Identifier: MIT
"""Ramsey-type coherent control of free electrons and its decoherence (watch-list item ``free_electron_qubits``;
Echternkamp, Feist, Schäfer & Ropers, 'Ramsey-type phase control of free-electron beams', Nat. Phys. 12, 1000 (2016);
arXiv:1605.00534).

A free electron crossing an optical near-field exchanges quanta ħω with it, which on the energy ladder is the PINEM
operator U(g) of :mod:`ultrafastq.dynamics.electron_tomography`.  Two such interactions in sequence, with a relative
optical phase φ set by the light's polarization in the reference's nanostructure, compose additively when nothing
happens in between,

    U(g₂e^{iφ}) U(g₁) = U(g₁ + g₂e^{iφ}),

so equal couplings add coherently at φ = 0 and cancel at φ = π, returning the electron to its initial energy: the
constructive and destructive quantum interference the reference demonstrates.  The zero-loss probability traces
Ramsey fringes, P₀(φ) = J₀²(4|g| |cos(φ/2)|).

Decoherence enters two ways.  Fluctuations of the relative phase — timing jitter between the pulse and the electron —
average the fringes, and free propagation between the two fields (the dispersion operator e^{iβn²/2}) breaks the
additivity, with the Talbot property that β = 4π restores it and β = 2π is equivalent to shifting φ by π.  Two
adjacent ladder levels serve as the qubit; :func:`qubit_leakage` reports how much population a given coupling leaves
outside them, which is the price of calling a ladder a qubit."""

from __future__ import annotations

import numpy as np

from .electron_tomography import dispersion_operator, pinem_operator


def initial_state(n_max: int = 30) -> np.ndarray:
    """An electron in the zero-loss level of a ladder of 2·n_max + 1 levels."""
    psi = np.zeros(2 * int(n_max) + 1, complex)
    psi[int(n_max)] = 1.0
    return psi


def ramsey_sequence(g1: complex, g2: complex, phase: float = 0.0, *, drift: float = 0.0, n_max: int = 30) -> np.ndarray:
    """Final ladder amplitudes after U(g₁), a free drift of dispersion β and U(g₂e^{iφ})."""
    psi = initial_state(n_max)
    psi = pinem_operator(complex(g1), n_max) @ psi
    if drift:
        psi = dispersion_operator(float(drift), n_max) @ psi
    psi = pinem_operator(complex(g2) * np.exp(1j * float(phase)), n_max) @ psi
    return psi


def zero_loss_probability(g1: complex, g2: complex, phase: float = 0.0, **kw) -> float:
    """Probability of leaving with the initial energy."""
    n_max = kw.get("n_max", 30)
    return float(abs(ramsey_sequence(g1, g2, phase, **kw)[int(n_max)]) ** 2)


def fringe_closed_form(g: float, phase) -> np.ndarray:
    """P₀(φ) = J₀²(4|g| |cos(φ/2)|) for two equal couplings and no drift."""
    from scipy.special import jv
    return jv(0, 4 * abs(float(g)) * np.abs(np.cos(np.asarray(phase, float) / 2))) ** 2


def jittered_fringe(g: float, phases, *, jitter: float, n_samples: int = 2001) -> np.ndarray:
    """Fringes averaged over Gaussian fluctuations of the relative phase with standard deviation ``jitter``."""
    eps = np.linspace(-5 * float(jitter), 5 * float(jitter), int(n_samples)) if jitter > 0 else np.array([0.0])
    w = np.exp(-0.5 * (eps / float(jitter)) ** 2) if jitter > 0 else np.array([1.0])
    w = w / w.sum()
    ph = np.asarray(phases, float)
    return np.array([float(np.sum(w * fringe_closed_form(g, p + eps))) for p in ph])


def fringe_visibility(values) -> float:
    """(max − min)/(max + min) of a fringe."""
    v = np.asarray(values, float)
    return float((v.max() - v.min()) / (v.max() + v.min())) if (v.max() + v.min()) > 0 else 0.0


def qubit_leakage(g: complex, *, levels=(0, -1), n_max: int = 30) -> dict:
    """Population a single interaction leaves inside and outside a two-level subspace of the ladder."""
    psi = pinem_operator(complex(g), n_max) @ initial_state(n_max)
    idx = [int(n_max) + int(k) for k in levels]
    inside = float(sum(abs(psi[i]) ** 2 for i in idx))
    return {"inside": inside, "leakage": float(1 - inside), "populations": np.abs(psi) ** 2}


__all__ = ["fringe_closed_form", "fringe_visibility", "initial_state", "jittered_fringe", "qubit_leakage",
           "ramsey_sequence", "zero_loss_probability"]
