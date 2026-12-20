# SPDX-License-Identifier: MIT
"""Ultrafast squeezed light and the dynamics of its quantum uncertainty (Sennary, Rivera-Dean, ElKabbash, Pervak,
Lewenstein & Hassan, 'Attosecond quantum uncertainty dynamics and ultrafast squeezed light for quantum communication',
Light Sci. Appl. 14, 350 (2025)).

The reference synthesizes quantum light pulses spanning 0.33–0.73 PHz by degenerate four-wave mixing, measures
amplitude squeezing, follows the amplitude uncertainty in time across the waveform, switches between amplitude and
phase squeezing, and proposes an attosecond encryption protocol built on that switch.

A Kerr-type four-wave-mixing interaction acts on the quadratures of a bright field as a shear: with the amplitude
quadrature X along the mean field and a nonlinear phase Φ, X′ = X and P′ = P + 2ΦX (vacuum variance one).  Photon
number is conserved, so the amplitude quadrature alone is not squeezed; the sheared ellipse has a minimum variance
1 + 2Φ² − 2Φ√(1 + Φ²) → 1/4Φ² along a rotated direction, and a rotation of the ellipse — by interference, dispersion
or the relative phase of the synthesized components — puts that direction on the amplitude (amplitude squeezing) or
a quarter turn away (phase squeezing).  Because the nonlinear phase follows the instantaneous intensity, the amplitude
uncertainty changes within the pulse, on the time scale of the waveform itself.  An encoding that switches the
squeezed quadrature between amplitude and phase is read reliably only by a measurement of the right quadrature; a
measurement of the other sees the anti-squeezed noise."""

from __future__ import annotations

import numpy as np


def band_properties(nu_low_phz: float = 0.33, nu_high_phz: float = 0.73) -> dict:
    """Width, centre, octave span and transform-limited Gaussian FWHM duration of a spectral band in PHz."""
    lo, hi = float(nu_low_phz), float(nu_high_phz)
    width = hi - lo
    return {"width_phz": width, "centre_phz": 0.5 * (lo + hi), "octaves": float(np.log2(hi / lo)),
            "centre_wavelength_nm": float(299.792458 / (0.5 * (lo + hi))),
            "tl_fwhm_fs": float(0.4413 / width)}


def kerr_shear_covariance(nonlinear_phase: float) -> np.ndarray:
    """Quadrature covariance (vacuum = identity) after the shear P → P + 2ΦX of a coherent input."""
    phi = float(nonlinear_phase)
    s = np.array([[1.0, 0.0], [2 * phi, 1.0]])
    return s @ s.T


def quadrature_variance(cov: np.ndarray, angle: float) -> float:
    """Variance of X cos a + P sin a."""
    u = np.array([np.cos(float(angle)), np.sin(float(angle))])
    return float(u @ np.asarray(cov, float) @ u)


def optimal_squeezing(nonlinear_phase: float) -> dict:
    """Minimum variance of the sheared ellipse, 1 + 2Φ² − 2Φ√(1+Φ²), and the angle at which it occurs."""
    phi = float(nonlinear_phase)
    vmin = 1 + 2 * phi**2 - 2 * phi * np.sqrt(1 + phi**2)
    w, v = np.linalg.eigh(kerr_shear_covariance(phi))
    ang = float(np.arctan2(v[1, 0], v[0, 0]))
    return {"v_min": float(vmin), "v_min_numeric": float(w[0]), "angle": ang, "v_max": float(w[1]),
            "db": float(-10 * np.log10(vmin))}


def rotated_amplitude_variance(nonlinear_phase: float, rotation: float) -> float:
    """Amplitude-quadrature variance after the ellipse is rotated by ``rotation`` towards the amplitude direction."""
    cov = kerr_shear_covariance(nonlinear_phase)
    r = np.array([[np.cos(rotation), -np.sin(rotation)], [np.sin(rotation), np.cos(rotation)]])
    return quadrature_variance(r @ cov @ r.T, 0.0)


def uncertainty_dynamics(time_fs, intensity, *, peak_phase: float = 1.0, rotation: float | None = None) -> dict:
    """Amplitude variance across a pulse when the nonlinear phase follows the instantaneous intensity and the ellipse
    is rotated by a fixed angle (by default the optimum at the intensity peak)."""
    i = np.asarray(intensity, float)
    phis = float(peak_phase) * i / i.max()
    rot = -optimal_squeezing(peak_phase)["angle"] if rotation is None else float(rotation)
    var = np.array([rotated_amplitude_variance(p, rot) for p in phis])
    return {"time_fs": np.asarray(time_fs, float), "variance": var, "rotation": rot,
            "min_variance": float(var.min()), "t_min_fs": float(np.asarray(time_fs)[int(np.argmin(var))])}


def encoding_error(nonlinear_phase: float, *, amplitude: float = 1.0, basis_match: bool = True) -> float:
    """Bit-error probability when a bit is carried by a displacement of the squeezed quadrature and read by a
    homodyne measurement of the matching quadrature (noise V_min) or of the other one (noise V_max)."""
    from scipy.stats import norm
    o = optimal_squeezing(nonlinear_phase)
    v = o["v_min"] if basis_match else o["v_max"]
    return float(norm.sf(float(amplitude) / np.sqrt(v / 2)))


__all__ = ["band_properties", "encoding_error", "kerr_shear_covariance", "optimal_squeezing", "quadrature_variance",
           "rotated_amplitude_variance", "uncertainty_dynamics"]
