# SPDX-License-Identifier: MIT
"""Metrology of photoelectron circular dichroism: attosecond chiral delays and enantiomeric-excess sensitivity
(Beaulieu et al., 'Attosecond-resolved photoionization of chiral molecules', Science 358, 1288 (2017); Kastner et al.,
ChemPhysChem 17, 1119 (2016), enantiomeric-excess sensitivity below one percent by femtosecond PECD).

Photoelectron circular dichroism is an electric-dipole effect, so its forward–backward asymmetry reaches several per
cent, and it is linear in the enantiomeric excess: A = (G/2)·ee for a PECD G = 2(F − B)/(F + B) of the pure
enantiomer.  With N detected electrons the asymmetry is known to √((1 − A²)/N), so the excess is known to
σ_ee ≈ 2/(|G|√N) — the scaling behind the sub-percent sensitivity of the femtosecond measurements.  In attosecond
photoelectron interferometry the same asymmetry appears as a delay: the forward and backward sideband phases differ by
Δφ, and τ = Δφ/2ω.  Beaulieu et al. found forward–backward delays in camphor that depend on the emission angle and
reach 24 as, which at 800 nm is a sideband-phase difference of about 0.11 rad."""

from __future__ import annotations

import numpy as np

AS_PER_AU = 24.188843265857


def pecd_from_counts(forward: float, backward: float) -> float:
    """G = 2(F − B)/(F + B)."""
    f, b = float(forward), float(backward)
    return float(2 * (f - b) / (f + b))


def asymmetry_for_excess(pecd_pure: float, enantiomeric_excess: float) -> float:
    """The forward–backward asymmetry (F − B)/(F + B) of a sample with the given excess: (G/2)·ee."""
    return float(0.5 * float(pecd_pure) * float(enantiomeric_excess))


def excess_uncertainty(pecd_pure: float, electrons: float, *, enantiomeric_excess: float = 0.0) -> float:
    """σ_ee from counting statistics: √((1 − A²)/N)/(|G|/2)."""
    a = asymmetry_for_excess(pecd_pure, enantiomeric_excess)
    return float(np.sqrt((1 - a**2) / float(electrons)) / (abs(float(pecd_pure)) / 2))


def electrons_for_excess(pecd_pure: float, target_uncertainty: float) -> float:
    """Electrons needed to reach a given enantiomeric-excess uncertainty (near zero excess)."""
    return float((2.0 / (abs(float(pecd_pure)) * float(target_uncertainty))) ** 2)


def delay_from_phase(phase_difference: float, omega: float = 0.057) -> dict:
    """τ = Δφ/2ω for a sideband-phase difference between forward and backward emission."""
    tau = float(phase_difference) / (2 * float(omega))
    return {"tau_au": tau, "tau_as": float(tau * AS_PER_AU)}


def phase_for_delay(delay_as: float, omega: float = 0.057) -> float:
    """The sideband-phase difference a forward–backward delay corresponds to."""
    return float(2 * float(omega) * float(delay_as) / AS_PER_AU)


def delay_uncertainty(counts: float, *, contrast: float = 1.0, omega: float = 0.057) -> float:
    """Delay resolution from a sideband-oscillation fit: σ_φ ≈ √2/(C√N) for N counts and contrast C, so
    σ_τ = σ_φ/2ω, in attoseconds."""
    sigma_phi = np.sqrt(2.0) / (float(contrast) * np.sqrt(float(counts)))
    return float(sigma_phi / (2 * float(omega)) * AS_PER_AU)


def mirror_delay(delay_as: float) -> float:
    """The other enantiomer reverses forward and backward, so the chiral delay changes sign."""
    return -float(delay_as)


__all__ = ["AS_PER_AU", "asymmetry_for_excess", "delay_from_phase", "delay_uncertainty", "electrons_for_excess",
           "excess_uncertainty", "mirror_delay", "pecd_from_counts", "phase_for_delay"]
