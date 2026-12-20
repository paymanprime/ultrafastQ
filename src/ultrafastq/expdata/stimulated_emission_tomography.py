# SPDX-License-Identifier: MIT
"""Stimulated-emission tomography of a photon-pair source (Liscidini & Sipe, Phys. Rev. Lett. 111,
193602 (2013)).

Seeding one arm of a parametric source with a bright, narrow beam at ω_i stimulates emission in the other arm with a
spectrum proportional to |F(ω_s, ω_i)|², the modulus squared of the joint spectral amplitude, times the seed power and
the detection efficiency.  Scanning the seed across the idler grid therefore measures |F| row by row, in classical
light levels and in far less time than coincidence measurements, which is the point of the technique.

What the scan cannot see is the phase of F.  For a source whose joint amplitude is real and non-negative — a Gaussian
pump with no chirp — the recovered modulus is the joint amplitude itself and its Schmidt number is exact; when the
amplitude carries phase (a chirped pump, whose phase i·C(ω_s+ω_i)² does not factorise), the phase adds correlations that the modulus does not
show, and the Schmidt number from a stimulated scan falls below the true one.  This module builds the scan, recovers
the modulus, and computes Schmidt numbers from either the singular values of the amplitude or the eigenvalues of the
reduced density matrix, with Poisson counting noise optional."""

from __future__ import annotations

import numpy as np


def double_gaussian_jsa(omega: np.ndarray, pump_sigma: float = 1.0, phasematch_sigma: float = 0.25, *,
                        chirp: float = 0.0) -> np.ndarray:
    """F(ω_s, ω_i) ∝ exp[−(ω_s+ω_i)²/4σ_p²] exp[−(ω_s−ω_i)²/4σ_pm²] exp[i·chirp·(ω_s+ω_i)²] — a chirped pump —
    normalised to unit
    Frobenius norm.  Without chirp the Schmidt number is (a + b)/2√(ab) with a = 1/4σ_p², b = 1/4σ_pm²."""
    ws, wi = np.meshgrid(np.asarray(omega, float), np.asarray(omega, float), indexing="ij")
    f = np.exp(-(ws + wi) ** 2 / (4 * pump_sigma**2) - (ws - wi) ** 2 / (4 * phasematch_sigma**2))
    f = f.astype(complex) * np.exp(1j * float(chirp) * (ws + wi) ** 2)
    return f / np.linalg.norm(f)


def analytic_schmidt_number(pump_sigma: float = 1.0, phasematch_sigma: float = 0.25) -> float:
    """K = (a + b)/(2√(ab)) for the chirp-free double Gaussian."""
    a, b = 1.0 / (4 * pump_sigma**2), 1.0 / (4 * phasematch_sigma**2)
    return float((a + b) / (2 * np.sqrt(a * b)))


def schmidt_number(amplitude) -> float:
    """K = 1/Σλ² from the singular values of the joint amplitude (λ_k = s_k²/Σ s²)."""
    s = np.linalg.svd(np.asarray(amplitude), compute_uv=False)
    lam = s**2 / np.sum(s**2)
    return float(1.0 / np.sum(lam**2))


def schmidt_number_reduced(amplitude) -> float:
    """The same number from the eigenvalues of the reduced density matrix FF†/tr(FF†) — the independent route."""
    f = np.asarray(amplitude)
    rho = f @ f.conj().T
    rho = rho / np.trace(rho).real
    return float(1.0 / np.trace(rho @ rho).real)


def stimulated_spectrum(amplitude, seed_index: int, *, seed_photons: float = 1e6, efficiency: float = 1.0,
                        arm: str = "idler", rng=None):
    """Counts in the unseeded arm when the seed sits in one bin of the other arm: N·η·|F|² along that row (or column),
    Poisson-sampled when an rng is given."""
    f = np.asarray(amplitude)
    row = f[:, int(seed_index)] if arm == "idler" else f[int(seed_index), :]
    mean = float(seed_photons) * float(efficiency) * np.abs(row) ** 2
    return mean if rng is None else rng.poisson(mean).astype(float)


def recover_modulus(amplitude, *, seed_photons: float = 1e6, efficiency: float = 1.0, arm: str = "idler", rng=None):
    """Scan the seed over every bin and assemble √(counts), normalised: the modulus of the joint amplitude."""
    f = np.asarray(amplitude)
    n = f.shape[1] if arm == "idler" else f.shape[0]
    cols = [stimulated_spectrum(f, j, seed_photons=seed_photons, efficiency=efficiency, arm=arm, rng=rng) for j in range(n)]
    m = np.sqrt(np.clip(np.stack(cols, axis=1 if arm == "idler" else 0), 0, None))
    return m / np.linalg.norm(m)


def set_schmidt_number(amplitude, **kw) -> float:
    """Schmidt number a stimulated scan would report: that of the recovered modulus."""
    return schmidt_number(recover_modulus(amplitude, **kw))


__all__ = ["analytic_schmidt_number", "double_gaussian_jsa", "recover_modulus", "schmidt_number",
           "schmidt_number_reduced", "set_schmidt_number", "stimulated_spectrum"]
