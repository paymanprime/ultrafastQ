# SPDX-License-Identifier: MIT
"""Chiral discrimination sensitivity: a model of the minimum detectable
dissymmetry with a polarization-squeezed probe.

Circular-dichroism and chiral-HHG spectroscopy measure the dissymmetry
factor g = 2(I₊ − I₋)/(I₊ + I₋) between the two helicities, the definition
of :func:`ultrafastq.structured_light.dissymmetry`,
:func:`~ultrafastq.structured_light.enantiosensitive_signal` and
:mod:`ultrafastq.applications.chiral_ensemble` (twice the normalized
difference that :func:`~ultrafastq.structured_light.circular_dichroism`
returns).

The noise model.  For a probe linearly polarized along x the helicity
difference is the Stokes operator S₃ and g = 2 S₃/S₀.  With N coherent
photons in x and vacuum in y, Var S₃ = N: the shot-noise floor
Var g = 4/N (the Fisher information g²/4 per photon of
``structured_light.chiral_hhg_symmetry``).  With the y mode squeezed in the
quadrature that S₃ reads, Var S₃ = N e^{−2r} + sinh² r
(:func:`ultrafastq.structured_light.stokes_covariance` of that state), so
for a bright probe (N ≫ e^{2r} sinh² r) the variance falls by e^{−2r} and the
minimum detectable dissymmetry by e^{−r}.  The calculator takes that
bright-probe law,

    Var g = 4 e^{−2r}/N + dark_var,

with ``dark_var`` a squeezing-independent variance floor of the estimate of
g.  It is a model of the detection floor, not a simulation of a
spectrometer: losses, the photons of the squeezed mode itself and the
response of the sample are left out.

* :func:`minimum_dissymmetry` — the shot-noise-limited g floor at N
  probe photons, the squeezed floor, and the e^{−r} advantage;
  optional dark-noise floor that caps the advantage.
* :func:`required_photons_for_g` — inverse: photons (or shots) to
  resolve a target dissymmetry at stated confidence and power, vacuum
  against squeezed — the squeezed probe cuts the budget by e^{−2r}.
* :func:`cd_significance` — significance and detection call for a
  measured (I₊, I₋) spectrum, with the same noise model.

Anchors (test suite): the law against the operator variance of S₃ of the
probe state; the advantage e^{−r} (photon budget ∝ e^{−2r}), independent
of N; its saturation at the dark-noise floor; the significance ∝ √N.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ..structured_light import circular_dichroism


def _squeezed_noise_var(r: float, n_photons: float,
                        dark_var: float) -> float:
    """Variance of the estimate of g = 2(I₊ − I₋)/(I₊ + I₋): the shot
    noise 4/N of the helicity difference of N photons, scaled by e^{−2r},
    plus a squeezing-independent dark floor."""
    return 4.0 * np.exp(-2.0 * float(r)) / float(n_photons) + float(dark_var)


def minimum_dissymmetry(
    n_photons: float,
    r: float = 0.0,
    dark_var: float = 0.0,
    snr: float = 1.0,
) -> dict:
    """Minimum detectable dissymmetry factor g_min = snr·√Var g at N
    photons, vacuum against squeezed orthogonal mode (2·snr/√N at the
    shot-noise limit)."""
    v_vac = _squeezed_noise_var(0.0, n_photons, dark_var)
    v_sq = _squeezed_noise_var(r, n_photons, dark_var)
    g_vac = snr * np.sqrt(v_vac)
    g_sq = snr * np.sqrt(v_sq)
    return {
        "g_min_vacuum": float(g_vac),
        "g_min_squeezed": float(g_sq),
        "advantage": float(g_sq / g_vac),
        "ideal_advantage": float(np.exp(-r)),
        "dark_limited": bool(dark_var > 0
                             and v_sq < 2.0 * dark_var),
        "n_photons": float(n_photons),
    }


def required_photons_for_g(
    g_target: float,
    r: float = 0.0,
    confidence: float = 0.95,
    power: float = 0.9,
    dark_var: float = 0.0,
) -> dict:
    """Photons needed to resolve a dissymmetry g_target at stated
    confidence and power, vacuum against squeezed. In the shot-noise regime
    the squeezed budget is e^{−2r} of the vacuum budget, 4 z²/g²."""
    z = norm.ppf(confidence) + norm.ppf(power)
    # z^2 * Var <= g^2, Var = 4 e^{-2r}/N + dark  ->  N = 4 z^2 e^{-2r}/(g^2 - z^2 dark)
    denom = g_target**2 - z**2 * dark_var
    if denom <= 0:
        raise ValueError("target below the dark-noise floor at any N")
    n_vac = 4.0 * z**2 / denom
    n_sq = 4.0 * z**2 * np.exp(-2.0 * r) / denom
    return {
        "photons_vacuum": float(n_vac),
        "photons_squeezed": float(n_sq),
        "budget_ratio": float(n_sq / n_vac),
        "ideal_ratio": float(np.exp(-2.0 * r)),
        "confidence": float(confidence),
        "power": float(power),
    }


def cd_significance(
    intensity_plus: np.ndarray,
    intensity_minus: np.ndarray,
    n_photons: float,
    r: float = 0.0,
    dark_var: float = 0.0,
) -> dict:
    """Dissymmetry spectrum g = 2(I₊ − I₋)/(I₊ + I₋) and its detection
    significance for a measured (I₊, I₋) pair, with the noise model of the
    module. Returns the per-point g, the peak significance in sigmas,
    and a 5-sigma detection call."""
    g = 2.0 * np.asarray(circular_dichroism(np.asarray(intensity_plus),
                                            np.asarray(intensity_minus)),
                         dtype=float)
    sigma = np.sqrt(_squeezed_noise_var(r, n_photons, dark_var))
    signif = np.abs(g) / sigma
    peak = int(np.argmax(signif))
    return {
        "g": g,
        "significance": signif,
        "peak_significance": float(signif[peak]),
        "peak_index": peak,
        "detected_5sigma": bool(signif[peak] >= 5.0),
        "noise_sigma": float(sigma),
    }
