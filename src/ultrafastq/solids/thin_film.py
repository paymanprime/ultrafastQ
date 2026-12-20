# SPDX-License-Identifier: MIT
"""Harmonic generation in a thin film: propagation with absorption and phase mismatch.

A film of thickness L (z from 0 at the entrance to L at the exit) radiates harmonic q from a source of uniform strength
S (the single-shot response per unit length, from ``SolidResponse``). The driver is taken as undepleted and not
absorbed. The harmonic field obeys dE/dz = S exp(i dk z) - (alpha/2) E, where:
* dk = k_q - q k_1 is the phase mismatch;
* alpha is the harmonic's intensity absorption coefficient.

**Transmission** (forward emission, measured behind the exit face):

    |E_q(L)|^2 = |S|^2 |exp((i dk + alpha/2) L) - 1|^2 / |i dk + alpha/2|^2 * exp(-alpha L).

Its limits:
* alpha -> 0: the Maker fringes, |S|^2 sin^2(dk L/2) / (dk/2)^2, oscillating with the coherence length pi/dk;
* dk -> 0: |S|^2 (1 - exp(-alpha L/2))^2 / (alpha/2)^2, which saturates at 4|S|^2/alpha^2 once L >> 1/alpha. Only the
  last absorption length behind the exit face contributes. An above-gap harmonic is therefore a surface emission
  whatever the thickness.

**Reflection** (backward emission, measured in front of the entrance face): the same with dk_back = k_q + q k_1 and the
path to the entrance face. Its coherence length pi/dk_back is a fraction of a wavelength, so a thin layer at the
entrance contributes.

Fresnel factors at the faces multiply both (``fresnel_t`` for the driver entering, |t|^2 = 4n/(1+n)^2 for intensity
at normal incidence). The optical constants are inputs: a material's refractive indices and absorption at the
harmonics must be stated with their sources.
"""
from __future__ import annotations

import numpy as np

__all__ = ["film_yield", "film_yield_reflected", "coherence_length", "fresnel_t"]


def _yield(L, dk, alpha):
    L = np.asarray(L, float)
    g = 1j * np.asarray(dk, float) + 0.5 * np.asarray(alpha, float)
    small = np.abs(g) * L < 1e-8
    amp = np.where(small, L + 0j, (np.exp(g * L) - 1.0) / np.where(small, 1.0, g))
    return np.abs(amp) ** 2 * np.exp(-np.asarray(alpha, float) * L)


def film_yield(L, dk, alpha, source: float = 1.0) -> np.ndarray:
    """The transmitted harmonic intensity |E_q(L)|^2 (see the module docstring)."""
    return float(source) ** 2 * _yield(L, dk, alpha)


def film_yield_reflected(L, dk_back, alpha, source: float = 1.0) -> np.ndarray:
    """The backward-emitted harmonic intensity at the entrance face: the same form, with the backward mismatch
    k_q + q k_1 and the absorption along the way back."""
    return float(source) ** 2 * _yield(L, dk_back, alpha)


def coherence_length(dk) -> np.ndarray:
    """pi / |dk|."""
    return np.pi / np.abs(np.asarray(dk, float))


def fresnel_t(n: float) -> float:
    """The intensity transmission 4n/(1+n)^2 of a face at normal incidence (vacuum to index n)."""
    return 4.0 * float(n) / (1.0 + float(n)) ** 2
