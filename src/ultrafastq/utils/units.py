# SPDX-License-Identifier: MIT
"""Atomic-unit conversions and pulse helpers for strong-field calculations."""

from __future__ import annotations

import numpy as np

# Fundamental conversion constants
HARTREE_EV = 27.211386245988
AU_TIME_FS = 0.024188843265857  # 1 a.u. of time in femtoseconds
AU_FIELD_V_PER_M = 5.14220674763e11
AU_INTENSITY_W_CM2 = 3.50944758e16  # intensity of E0 = 1 a.u.


def wavelength_nm_to_omega_au(wavelength_nm: float) -> float:
    """Carrier angular frequency (a.u.) from wavelength in nm.

    ``ω [a.u.] = 45.5633525 / λ[nm]`` (from ħω = hc/λ in Hartree).
    """
    if wavelength_nm <= 0:
        raise ValueError("wavelength must be positive")
    return 45.563352529 / wavelength_nm


def omega_au_to_wavelength_nm(omega_au: float) -> float:
    """Wavelength in nm from the carrier angular frequency (a.u.): the exact inverse of
    :func:`wavelength_nm_to_omega_au`, ``λ[nm] = 45.563352529 / ω[a.u.]``."""
    if omega_au <= 0:
        raise ValueError("the angular frequency must be positive")
    return 45.563352529 / omega_au


def intensity_wcm2_to_E0_au(intensity_w_cm2: float) -> float:
    """Peak field amplitude (a.u.) from intensity in W/cm²."""
    if intensity_w_cm2 < 0:
        raise ValueError("intensity must be non-negative")
    return np.sqrt(intensity_w_cm2 / AU_INTENSITY_W_CM2)


def E0_au_to_intensity_wcm2(E0_au: float) -> float:
    """Intensity in W/cm² from peak field amplitude (a.u.)."""
    return E0_au**2 * AU_INTENSITY_W_CM2


def harmonic_energy_ev(order: float, omega_au: float) -> float:
    """Photon energy in eV of a given harmonic order."""
    return order * omega_au * HARTREE_EV


def keldysh_gamma(Ip_au: float, E0_au: float, omega_au: float) -> float:
    """Keldysh parameter ``γ = ω √(2 Ip) / E0``.

    ``γ ≪ 1`` → tunneling regime; ``γ ≫ 1`` → multiphoton regime.
    """
    return omega_au * np.sqrt(2.0 * Ip_au) / E0_au
