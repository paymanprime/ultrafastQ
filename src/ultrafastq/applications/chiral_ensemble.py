# SPDX-License-Identifier: MIT
"""Chiral response over the two-polarization quantum ensemble (G.5).

The two polarization components of a quantum driver form a two-mode
Gaussian state; Wigner samples of the four quadratures give classical
polarization ellipses over which the sub-cycle chiral response of a
molecular ensemble is averaged.  Two proxy observables are implemented:

* :func:`chiral_hhg_dissymmetry_ensemble` — for a bicircular ω–2ω or
  elliptical field the enantio-sensitive part of the harmonic yield is
  taken proportional to the field's helicity measure ``h(t) ∝
  E_x(t)Ė_y(t) − E_y(t)Ė_x(t)`` (handedness × ellipticity); the
  dissymmetry ``g = 2(Y_L − Y_R)/(Y_L + Y_R)`` of a chiral sample with
  response coefficient ``κ_c`` is averaged over the ensemble, giving its
  mean and shot-to-shot standard deviation (the quantum polarization noise
  floor of a chiral measurement).  A field confined to one plane keeps
  the reflection in that plane, so in the electric-dipole approximation an
  isotropic chiral medium emits the same in-plane yield for both
  enantiomers (:mod:`ultrafastq.symmetry.improper`): the dissymmetry of the
  proxy stands for an effect beyond it, the magnetic-dipole response of
  ordinary circular dichroism or a non-collinear geometry, and ``κ_c``
  carries its size (a part in thousands for magnetic-dipole dichroism,
  :func:`ultrafastq.structured_light.magnetic_dipole_dissymmetry`).
* :func:`pecd_asymmetry_ensemble` — photoelectron circular dichroism: the
  forward–backward asymmetry ``b₁ = b₁⁽¹⁾ S₃/S₀`` follows the field's
  helicity; its ensemble mean and variance follow from the Stokes
  statistics of the two-mode state (polarization squeezing reduces the
  shot-to-shot spread of the asymmetry).

Both are labelled proxies: the molecular response is a coefficient, not a
computed dipole.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..gaussian_multimode import MultimodeGaussianState


def _sample_fields(state: MultimodeGaussianState, n_samples: int, rng: np.random.Generator):
    xp = rng.multivariate_normal(state.mean, state.cov, size=int(n_samples))
    ax = (xp[:, 0] + 1j * xp[:, 1]) / np.sqrt(2)
    ay = (xp[:, 2] + 1j * xp[:, 3]) / np.sqrt(2)
    return ax, ay


def instantaneous_chirality(ax: np.ndarray, ay: np.ndarray, omega_ratio: int = 1) -> np.ndarray:
    """Cycle-averaged ``h = ⟨E_x Ė_y − E_y Ė_x⟩`` for E_x = Re[a_x e^{-iωt}],
    E_y = Re[a_y e^{-i r ω t}] (r = omega_ratio): for r = 1 this is
    ω·Im(a_x* a_y) = ω S₃/2 (helicity); for r ≠ 1 the cycle average of the
    lowest-order term vanishes and the third-order correlation
    ``Im[(a_x)² a_y*]`` (two amplitudes of the ω component and one of the
    rω component, phase-matched for r = 2) is used as the proxy, normalized
    by I^{3/2} in :func:`chiral_hhg_dissymmetry_ensemble`."""
    if omega_ratio == 1:
        return np.imag(np.conj(ax) * ay)
    return np.imag(ax**2 * np.conj(ay))


def chiral_hhg_dissymmetry_ensemble(state: MultimodeGaussianState, chiral_coupling: float = 0.05,
                                    omega_ratio: int = 1, n_samples: int = 4000,
                                    rng: Optional[np.random.Generator] = None) -> dict:
    """Ensemble mean and standard deviation of the dissymmetry
    g = 2(Y_L − Y_R)/(Y_L + Y_R) with Y_{L/R} = |E|⁴ (1 ± κ_c h/|E|²)."""
    rng = np.random.default_rng(0) if rng is None else rng
    ax, ay = _sample_fields(state, n_samples, rng)
    I = np.abs(ax) ** 2 + np.abs(ay) ** 2
    h = instantaneous_chirality(ax, ay, omega_ratio)
    chi = chiral_coupling * h / np.maximum(I, 1e-12) ** (1 if omega_ratio == 1 else 1.5)
    YL, YR = I**2 * (1 + chi), I**2 * (1 - chi)
    g = 2 * (YL - YR) / (YL + YR)
    g_mean_field = None
    a0x = (state.mean[0] + 1j * state.mean[1]) / np.sqrt(2)
    a0y = (state.mean[2] + 1j * state.mean[3]) / np.sqrt(2)
    I0 = abs(a0x) ** 2 + abs(a0y) ** 2
    if I0 > 0:
        h0 = instantaneous_chirality(np.array([a0x]), np.array([a0y]), omega_ratio)[0]
        g_mean_field = float(2 * chiral_coupling * h0 / I0 ** (1 if omega_ratio == 1 else 1.5))
    return {"g_mean": float(np.mean(g)), "g_std": float(np.std(g)), "g_mean_field": g_mean_field,
            "yield_weighted_g": float(np.sum(g * (YL + YR)) / np.sum(YL + YR)),
            "snr_single_shot": float(abs(np.mean(g)) / max(np.std(g), 1e-300)),
            "scope": ("proxy: chiral response ∝ the field's helicity measure with coefficient κ_c, which stands for an effect "
                      "beyond the electric-dipole response to a planar field (magnetic-dipole or non-collinear); molecular "
                      "dipoles not computed")}


def pecd_asymmetry_ensemble(state: MultimodeGaussianState, b1_per_unit_helicity: float = 0.1,
                            n_samples: int = 4000, rng: Optional[np.random.Generator] = None) -> dict:
    """PECD forward–backward asymmetry b₁ = b₁⁽¹⁾ S₃/S₀ over the ensemble
    of polarization states (Wigner samples), with the Gaussian Stokes
    moments for comparison."""
    from ..structured_light import vector_beam_stokes
    rng = np.random.default_rng(0) if rng is None else rng
    ax, ay = _sample_fields(state, n_samples, rng)
    S0 = np.abs(ax) ** 2 + np.abs(ay) ** 2
    S3 = 2 * np.imag(np.conj(ax) * ay)
    hel = S3 / np.maximum(S0, 1e-12)
    b1 = b1_per_unit_helicity * hel
    st = vector_beam_stokes(state)
    return {"b1_mean": float(np.mean(b1)), "b1_std": float(np.std(b1)), "helicity_mean": float(np.mean(hel)),
            "helicity_std": float(np.std(hel)), "stokes": st,
            "snr_single_shot": float(abs(np.mean(b1)) / max(np.std(b1), 1e-300)),
            "scope": "proxy: b1 linear in the field helicity; molecular PECD coefficient supplied"}
