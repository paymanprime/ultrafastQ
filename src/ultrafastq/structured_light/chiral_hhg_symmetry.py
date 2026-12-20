# SPDX-License-Identifier: MIT
"""Chiral spectroscopy by dynamical symmetry breaking in high-harmonic generation (Neufeld, Ayuso, Decleva, Ivanov,
Smirnova & Cohen, 'Ultrasensitive chiral spectroscopy by dynamical symmetry breaking in high harmonic generation',
Phys. Rev. X 9, 031002 (2019)).

A driving field with a dynamical symmetry that includes an improper operation — a reflection or inversion combined
with a time translation — forbids some harmonics from any achiral or racemic medium, because the medium shares that
symmetry.  A chiral medium does not, so it emits the otherwise forbidden harmonics.  The mechanism needs only
electric-dipole transitions: the forbidden amplitude is the product of the medium's pseudoscalar and the field's, and
therefore scales with the enantiomeric excess, vanishes for racemic mixtures and changes sign between enantiomers,
which the harmonics carry as the sign of their polarization helicity.  The allowed harmonics do not depend on the
chirality, so they serve as a reference in the same spectrum: the ratio of forbidden to allowed intensity returns the
magnitude of the excess and the helicity its sign.

The reference computes chiral–achiral signal levels (the normalized difference between chiral and achiral spectra)
up to 99% for bromochlorofluoromethane and propylene oxide.  By definition such a level corresponds to a residual
background amplitude of 7% of the chiral one, which sets the enantiomeric excess below which the forbidden channel
cannot distinguish a chiral sample from the background.  The forbidden channels themselves follow from the field's
dynamical-symmetry group (:mod:`ultrafastq.symmetry.improper`), and the sensitivity to the excess is compared with
circular dichroism on a common metric, the Fisher information per detected photon.  This module builds the forbidden amplitude from :mod:`ultrafastq.structured_light.local_chirality` —
the molecular pseudoscalar computed from transition dipoles and averaged over orientations — and gives the signal
level against a residual background, the excess inferred from the forbidden/allowed ratio, and the helicity."""

from __future__ import annotations

import numpy as np

from .local_chirality import molecular_pseudoscalar


def forbidden_amplitude(d1, d2, d3, *, enantiomeric_excess: float = 1.0, field_pseudoscalar: float = 1.0,
                        coupling: float = 1.0) -> float:
    """Amplitude of a symmetry-forbidden harmonic: coupling · ee · (χ/6) · h, zero for achiral or racemic media."""
    chi = molecular_pseudoscalar(d1, d2, d3)
    return float(coupling * float(enantiomeric_excess) * chi / 6.0 * float(field_pseudoscalar))


def allowed_amplitude(*, achiral_response: float = 1.0, enantiomeric_excess: float = 0.0) -> float:
    """Amplitude of a symmetry-allowed harmonic: set by the achiral response, independent of the excess."""
    _ = enantiomeric_excess
    return float(achiral_response)


def chiral_achiral_signal(chiral_amplitude: float, background_amplitude: float = 0.0) -> float:
    """Normalized difference between the chiral and achiral intensities in the forbidden channel,
    (|A|² − ε²)/(|A|² + ε²), where the achiral medium leaves only a residual symmetry-breaking background ε."""
    a2, b2 = float(chiral_amplitude) ** 2, float(background_amplitude) ** 2
    return float((a2 - b2) / (a2 + b2)) if a2 + b2 > 0 else 0.0


def background_for_signal(level: float) -> float:
    """Residual background, relative to the chiral amplitude, that a given signal level allows: √((1 − s)/(1 + s))."""
    s = float(level)
    return float(np.sqrt((1 - s) / (1 + s)))


def helicity(d1, d2, d3, *, enantiomeric_excess: float = 1.0, field_pseudoscalar: float = 1.0) -> int:
    """Sign of the polarization helicity of the forbidden harmonic, which carries the medium's handedness."""
    return int(np.sign(forbidden_amplitude(d1, d2, d3, enantiomeric_excess=enantiomeric_excess,
                                           field_pseudoscalar=field_pseudoscalar)))


def excess_from_spectrum(forbidden_intensity: float, allowed_intensity: float, calibration: float,
                         helicity_sign: int = 1) -> float:
    """The enantiomeric excess read from one spectrum: |ee| = √((I_f/I_a)/κ) with κ the ratio for the pure
    enantiomer, and its sign from the helicity."""
    return float(np.sign(helicity_sign) * np.sqrt(max(float(forbidden_intensity) / float(allowed_intensity), 0.0)
                                                   / float(calibration)))




def excess_fisher_per_photon(enantiomeric_excess: float, *, chiral_ratio: float, background_ratio: float) -> float:
    """Fisher information about the enantiomeric excess per photon detected in the allowed (reference) harmonic, when
    the forbidden channel carries a fraction f(ee) = a²ee² + b² of it: a² = ``chiral_ratio`` (forbidden over allowed
    intensity for a pure enantiomer) and b² = ``background_ratio`` (the residual of an imperfect symmetry).
    F = (∂f/∂ee)²/f = 4a⁴ee²/(a²ee² + b²); the sign of the excess comes from the helicity."""
    a2, b2, e = float(chiral_ratio), float(background_ratio), float(enantiomeric_excess)
    return 4 * a2**2 * e**2 / (a2 * e**2 + b2)


def dichroism_fisher_per_photon(dissymmetry: float) -> float:
    """Fisher information about the excess per detected photon for circular dichroism with dissymmetry factor g,
    counts split between the two helicities with rates ∝ 1 ± g·ee/2: F = g²/4."""
    return float(dissymmetry) ** 2 / 4


def photons_for_excess_precision(fisher_per_photon: float, precision: float = 0.01) -> float:
    """Detected photons for a standard deviation ``precision`` of the enantiomeric excess."""
    return 1.0 / (float(fisher_per_photon) * float(precision) ** 2)


def excess_floor(background_amplitude_ratio: float) -> float:
    """Enantiomeric excess at which the chiral intensity in the forbidden channel equals the residual background,
    b/a; below it the Fisher information falls quadratically with the excess."""
    return float(background_amplitude_ratio)


__all__ = ["allowed_amplitude", "background_for_signal", "chiral_achiral_signal", "dichroism_fisher_per_photon", "excess_fisher_per_photon", "excess_floor", "excess_from_spectrum", "forbidden_amplitude", "helicity", "photons_for_excess_precision"]
