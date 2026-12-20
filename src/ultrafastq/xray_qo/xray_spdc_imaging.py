# SPDX-License-Identifier: MIT
"""Imaging of X-ray photon pairs from parametric down-conversion in diamond, with an area detector (Goodrich et al.,
arXiv:2310.13078 (2023); journal version 'Quantum correlation imaging via X-ray parametric down-conversion',
Optica 13, 135 (2026)).

A 15 keV synchrotron pump (~10¹¹ photons/s) Bragg-diffracts from diamond (111) at θ_B = 11.576°; detuned by
Δθ = 0.022°, the phase matching emits pairs on a ring around the diffracted beam, each photon at an angle α set by its
energy (reference Eq. 4),

    E(α) = E_p / (α²/a + 1),       a = 2Δθ sin 2θ,

so the two photons of a pair lie on opposite sides of the Bragg peak with α₁α₂ = a, and the emission probability
follows the inverted parabola x(1 − x) in the energy fraction x = E/E_p (Eqs. 1, 14–16).  A 512×512 Timepix3 detector
(55 µm pixels, 28.3 mm square, 69.7 cm away) with a 12.7 mm tantalum beamstop records both photons: the detector edge
removes photons below ~6 keV (all below ~4 keV) and the beamstop the highest energies, so that about 30% of the pairs
are detected; after energy-sum (15.0 ± 0.66 keV) and collinearity selections the rate is 4,145 ± 39 pairs/hour
(1.15 Hz), with a pair time resolution σ_Δt = 16.3 ns.  Before these selections, accidental coincidences of scattered
pump photons (~7.3 kHz after the time-over-threshold cut) outnumber the pairs: 1.74 Hz in a ±2σ_Δt window
(:func:`accidental_pair_rate`).

The measured rate feeds the X-ray ghost-imaging budget of ``applications.imaging``: pairs per pixel for a target
signal-to-noise ratio and the acquisition time, against the earlier record of 317 pairs/hour."""

from __future__ import annotations

import numpy as np

SETUP = {"pump_kev": 15.0, "pump_flux": 1e11, "bragg_deg": 11.576, "detuning_deg": 0.022, "distance_mm": 697.0,
         "detector_mm": 28.3, "beamstop_mm": 12.7, "pixel_um": 55.0, "pixels": 512, "pairs_per_hour": 4145.0,
         "pairs_per_hour_error": 39.0, "sigma_dt_ns": 16.3, "sigma_e_kev": 0.33, "degenerate_angle_deg": 0.995,
         "background_rate_hz": 7300.0, "previous_record_per_hour": 317.0, "detected_fraction": 0.30}


def phase_matching_constant(*, bragg_deg: float = SETUP["bragg_deg"], detuning_deg: float = SETUP["detuning_deg"]) -> float:
    """a = 2Δθ sin 2θ (rad²), with θ the detuned angle θ_B + Δθ."""
    th = np.radians(bragg_deg + detuning_deg)
    return float(2 * np.radians(detuning_deg) * np.sin(2 * th))


def photon_energy(alpha, *, pump_kev: float = SETUP["pump_kev"], a: float | None = None):
    """E(α) = E_p/(α²/a + 1) for emission angle α (rad) from the diffracted pump (reference Eq. 4)."""
    a = phase_matching_constant() if a is None else a
    return pump_kev / (np.asarray(alpha, float) ** 2 / a + 1)


def emission_angle(energy_kev, *, pump_kev: float = SETUP["pump_kev"], a: float | None = None):
    """Inverse of Eq. 4: α = √[a(E_p/E − 1)]."""
    a = phase_matching_constant() if a is None else a
    return np.sqrt(a * (pump_kev / np.asarray(energy_kev, float) - 1))


def cross_section_eisenberger(x, *, a: float | None = None):
    """dσ/dΩ ∝ [R(x) + R(1 − x)]^{−2} with R(x) = √[a(1 − x)/x] (Eisenberger–McCall, reference Eq. 14)."""
    a = phase_matching_constant() if a is None else a
    x = np.asarray(x, float)
    return 1.0 / (np.sqrt(a * (1 - x) / x) + np.sqrt(a * x / (1 - x))) ** 2


def spdc_spectrum(x):
    """The same distribution in closed form, x(1 − x) (reference Eq. 16, up to the constant 1/a)."""
    x = np.asarray(x, float)
    return x * (1 - x)


def single_acceptance(energy_kev, *, n_phi: int = 721, beamstop_mm: float = SETUP["beamstop_mm"],
                      detector_mm: float = SETUP["detector_mm"], distance_mm: float = SETUP["distance_mm"],
                      offset_mm: tuple = (0.0, 0.0)):
    """Fraction of the circle of photons of a given energy that lands on the detector and outside the square beamstop
    (both squares centred on the Bragg peak unless offset)."""
    e = np.atleast_1d(np.asarray(energy_kev, float))
    r = distance_mm * np.tan(emission_angle(e))
    phi = np.linspace(0, 2 * np.pi, int(n_phi), endpoint=False)
    x = r[:, None] * np.cos(phi)[None, :] + offset_mm[0]
    y = r[:, None] * np.sin(phi)[None, :] + offset_mm[1]
    on_det = (np.abs(x) < detector_mm / 2) & (np.abs(y) < detector_mm / 2)
    blocked = (np.abs(x - offset_mm[0]) < beamstop_mm / 2) & (np.abs(y - offset_mm[1]) < beamstop_mm / 2)
    return np.mean(on_det & ~blocked, axis=1)


def pair_acceptance(energy_kev, *, n_phi: int = 721, pump_kev: float = SETUP["pump_kev"], **kw):
    """Probability that both photons of a pair (energies E and E_p − E, on opposite sides of the Bragg peak) are
    recorded."""
    e = np.atleast_1d(np.asarray(energy_kev, float))
    phi = np.linspace(0, 2 * np.pi, int(n_phi), endpoint=False)
    dm, bs, L = kw.get("detector_mm", SETUP["detector_mm"]), kw.get("beamstop_mm", SETUP["beamstop_mm"]), kw.get("distance_mm", SETUP["distance_mm"])

    def ok(rr, ph):
        x, y = rr * np.cos(ph), rr * np.sin(ph)
        return (np.abs(x) < dm / 2) & (np.abs(y) < dm / 2) & ~((np.abs(x) < bs / 2) & (np.abs(y) < bs / 2))
    r1 = L * np.tan(emission_angle(e, pump_kev=pump_kev))
    r2 = L * np.tan(emission_angle(pump_kev - e, pump_kev=pump_kev))
    return np.mean(ok(r1[:, None], phi[None, :]) & ok(r2[:, None], phi[None, :] + np.pi), axis=1)


def detected_pair_fraction(*, n: int = 1201, pump_kev: float = SETUP["pump_kev"], **kw) -> float:
    """∫x(1 − x)A_pair dx / ∫x(1 − x)dx: the fraction of pairs the geometry alone lets through."""
    x = np.linspace(1e-3, 1 - 1e-3, int(n))
    w = spdc_spectrum(x)
    acc = pair_acceptance(x * pump_kev, pump_kev=pump_kev, **kw)
    return float(np.sum(w * acc) / np.sum(w))


def detected_pair_fraction_mc(n_pairs: int = 200000, *, seed: int = 7, pump_kev: float = SETUP["pump_kev"],
                              distance_mm: float = SETUP["distance_mm"], detector_mm: float = SETUP["detector_mm"],
                              beamstop_mm: float = SETUP["beamstop_mm"]) -> float:
    """The same fraction by Monte Carlo: energy fractions drawn from x(1 − x) (a Beta(2, 2) law), a random azimuth,
    both photons placed on the detector plane and tested against the two squares."""
    rng = np.random.default_rng(int(seed))
    x = rng.beta(2.0, 2.0, int(n_pairs))
    phi = rng.uniform(0, 2 * np.pi, int(n_pairs))
    r1 = distance_mm * np.tan(emission_angle(x * pump_kev, pump_kev=pump_kev))
    r2 = distance_mm * np.tan(emission_angle((1 - x) * pump_kev, pump_kev=pump_kev))

    def ok(rr, ph):
        xx, yy = rr * np.cos(ph), rr * np.sin(ph)
        inside = (np.abs(xx) < detector_mm / 2) & (np.abs(yy) < detector_mm / 2)
        return inside & ~((np.abs(xx) < beamstop_mm / 2) & (np.abs(yy) < beamstop_mm / 2))
    return float(np.mean(ok(r1, phi) & ok(r2, phi + np.pi)))


def acceptance_edges(*, beamstop_mm: float = SETUP["beamstop_mm"], detector_mm: float = SETUP["detector_mm"],
                     distance_mm: float = SETUP["distance_mm"], pump_kev: float = SETUP["pump_kev"]) -> dict:
    """Energies where the centred squares start and finish cutting the ring: the beamstop blocks every photon above
    E(r = s/2) and part of those above E(r = s/√2); the detector loses part below E(r = d/2) and all below E(r = d/√2)."""
    def e_at(r):
        return float(photon_energy(np.arctan(r / distance_mm), pump_kev=pump_kev))
    return {"beamstop_partial_kev": e_at(beamstop_mm / np.sqrt(2)), "beamstop_full_kev": e_at(beamstop_mm / 2),
            "detector_partial_kev": e_at(detector_mm / 2), "detector_full_kev": e_at(detector_mm / np.sqrt(2))}


def accidental_pair_rate(*, background_rate_hz: float = SETUP["background_rate_hz"],
                         sigma_dt_ns: float = SETUP["sigma_dt_ns"], n_sigma: float = 2.0) -> float:
    """Random coincidences of the scattered-pump background on the one camera, per second: R² · nσ.

    The background is one Poisson stream of total rate R on the one detector.  Each of its photons has R · 2nσ others
    within ±nσ of its arrival time, and a coincidence is an unordered pair, counted once, so the rate of accidental
    pairs with |Δt| < nσ is R · (R · 2nσ)/2 = R² · nσ.  (R_a R_b · 2nσ is the rate between two separate detectors of
    rates R_a and R_b.)  With the reference's 7.3 kHz and σ = 16.3 ns this is 0.87 Hz per σ of half-window: the
    accidentals exceed the 1.15 Hz of selected pairs for windows wider than about ±1.3σ."""
    return float(background_rate_hz**2 * n_sigma * sigma_dt_ns * 1e-9)


def ghost_imaging_time(target_snr: float, n_pixels: int, *, pairs_per_hour: float = SETUP["pairs_per_hour"],
                       pump_flux: float = SETUP["pump_flux"]) -> dict:
    """Acquisition time for X-ray ghost imaging at the measured detected-pair rate, through
    ``applications.imaging.xray_ghost_imaging_budget`` with the synchrotron as a 1 Hz 'pulse' of the full flux."""
    from ..applications.imaging import xray_ghost_imaging_budget
    rate = pairs_per_hour / 3600.0
    b = xray_ghost_imaging_budget(target_snr, pump_flux, conversion_efficiency=rate / pump_flux, rep_rate_hz=1.0,
                                  n_pixels=n_pixels, heralding_efficiency=1.0)
    return {"pairs_needed": b["total_pairs"], "seconds": b["acquisition_seconds"], "pair_rate_hz": rate}


__all__ = ["SETUP", "accidental_pair_rate", "acceptance_edges", "cross_section_eisenberger", "detected_pair_fraction",
           "detected_pair_fraction_mc", "emission_angle", "ghost_imaging_time", "pair_acceptance", "phase_matching_constant", "photon_energy",
           "single_acceptance", "spdc_spectrum"]
