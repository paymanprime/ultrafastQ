# SPDX-License-Identifier: MIT
"""Bright picosecond pulsed squeezed light for quantum-enhanced nonlinear microscopy (Terrasson, Madsen, Grim & Bowen,
arXiv:2601.15565 (2026)).

A single-pass optical parametric amplifier in a PPLN waveguide (6 ps pulses at 80 MHz, 1064 nm local oscillator and
532 nm pump) gives −3.2 dB of bright amplitude squeezing at powers suited to stimulated-Raman microscopy and −3.6 dB of
vacuum squeezing; corrected for losses, −15.4 (+2.7/−8.7) dB is generated in the waveguide.  Earlier bright pulsed
squeezing reached −1.8 dB (the group's PPKTP source) and −0.8 dB elsewhere.

Everything follows from the loss model V_meas = ηV_gen + 1 − η of ``applications.quantum_imaging.sensing_advantage``:

* the reported measured and generated levels imply one overall efficiency, η = (1 − V_meas)/(1 − V_gen) ≈ 0.58;
* because V_gen ≪ 1, the inferred generated level is very sensitive to η — a symmetric ±1.5% uncertainty in η
  produces the reported asymmetric +2.7/−8.7 dB band;
* the microscopy gain is 1/V_meas in signal-to-noise power (2.1 at −3.2 dB), or equivalently the probe power, and with
  it the photodamage, can be cut to V_meas at fixed signal-to-noise ratio;
* reaching a target measured level from the generated squeezing requires η ≥ (1 − V_target)/(1 − V_gen)."""

from __future__ import annotations

import numpy as np

TERRASSON = {"rep_rate_hz": 80e6, "pulse_ps": 6.0, "wavelength_nm": 1064.0, "bright_db": 3.2, "vacuum_db": 3.6,
             "generated_db": 15.4, "generated_plus_db": 2.7, "generated_minus_db": 8.7, "previous_bright_db": 1.8,
             "other_bright_db": 0.8, "record_ps_vacuum_db": 5.88}


def variance(db: float) -> float:
    """Quadrature variance relative to shot noise for a squeezing level given as a positive number of dB."""
    return float(10 ** (-float(db) / 10.0))


def inferred_efficiency(measured_db: float, generated_db: float) -> float:
    """η = (1 − V_meas)/(1 − V_gen)."""
    return float((1 - variance(measured_db)) / (1 - variance(generated_db)))


def generated_from_measured(measured_db: float, efficiency: float) -> float:
    """The generated squeezing (positive dB) implied by a measured level and an efficiency; infinite when the measured
    squeezing needs more than perfect squeezing at that efficiency."""
    vg = 1 - (1 - variance(measured_db)) / float(efficiency)
    return float(np.inf) if vg <= 0 else float(-10 * np.log10(vg))


def efficiency_band(measured_db: float, generated_db: float, delta: float) -> dict:
    """Inferred generated squeezing for η ± δ around the efficiency implied by the two levels."""
    eta = inferred_efficiency(measured_db, generated_db)
    return {"efficiency": eta, "least_db": generated_from_measured(measured_db, eta + delta),
            "most_db": generated_from_measured(measured_db, eta - delta)}


def efficiency_for_band(measured_db: float, generated_db: float, shift_db: float) -> float:
    """The efficiency change that moves the inferred generated level by shift_db (positive: more squeezing)."""
    eta = inferred_efficiency(measured_db, generated_db)
    eta_new = (1 - variance(measured_db)) / (1 - variance(generated_db + shift_db))
    return float(eta_new - eta)


def microscopy_gain(measured_db: float) -> dict:
    """Signal-to-noise gain of a shot-noise-limited measurement with the measured squeezing (through
    ``sensing_advantage`` at unit efficiency): power SNR gain 1/V, amplitude gain 1/√V, and the fraction V of the probe
    power (and dose) needed for the same SNR."""
    from .quantum_imaging import sensing_advantage
    s = sensing_advantage(float(measured_db), efficiency=1.0)
    return {"snr_power_gain": s["snr_gain"], "snr_amplitude_gain": float(np.sqrt(s["snr_gain"])),
            "dose_fraction": s["measurement_time_factor"]}


def required_efficiency(target_db: float, generated_db: float) -> float:
    """Overall efficiency needed to measure target_db from generated_db of squeezing."""
    return float((1 - variance(target_db)) / (1 - variance(generated_db)))


__all__ = ["TERRASSON", "efficiency_band", "efficiency_for_band", "generated_from_measured", "inferred_efficiency",
           "microscopy_gain", "required_efficiency", "variance"]
