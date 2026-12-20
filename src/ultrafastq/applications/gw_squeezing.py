# SPDX-License-Identifier: MIT
"""Squeezed light in a kilometre-scale gravitational-wave detector (Tse et al., 'Quantum-enhanced Advanced LIGO
detectors in the era of gravitational-wave astronomy', Phys. Rev. Lett. 123, 231107 (2019); with Acernese et al.
(Virgo), Phys. Rev. Lett. 123, 231108 (2019)).

During the third observing run both LIGO detectors injected squeezed vacuum.  The source generated 7.2 ± 0.3 dB of
squeezing and 7.6 ± 0.2 dB of anti-squeezing; after the losses of the injection and readout chain the Livingston
detector saw 2.7 ± 0.1 dB of shot-noise squeezing in normal operation (up to 3.2 ± 0.1 dB), raising its
binary-neutron-star range by 14% to 140 Mpc, and Hanford 2.0 dB, a 12% range gain to 120 Mpc.  Because the observable
volume grows as the cube of the range, those gains are the reported 50% and 40% increases in the expected detection
rate.

The module reads these numbers through the loss model of ``applications.quantum_imaging.sensing_advantage``: the
generated and detected squeezing imply the chain's overall efficiency, the shot-noise amplitude falls by
10^{−dB/20}, and the range gains less than that because the range integrates the spectrum at low frequency, where
frequency-independent squeezing *raises* the radiation-pressure noise by the anti-squeezing — the problem the filter
cavity of ``mcculler2020`` solves."""

from __future__ import annotations

import numpy as np

TSE = {"generated_squeezing_db": 7.2, "generated_antisqueezing_db": 7.6, "nonlinear_gain": 2.9,
       "opo_escape_efficiency": 0.98, "l1_squeezing_db": 2.7, "l1_max_squeezing_db": 3.2, "h1_squeezing_db": 2.0,
       "l1_range_gain": 0.14, "h1_range_gain": 0.12, "l1_range_mpc": 140.0, "h1_range_mpc": 120.0,
       "l1_rate_gain": 0.50, "h1_rate_gain": 0.40, "band_hz": (50.0, 5000.0)}


def detection_rate_gain(range_gain: float) -> float:
    """Relative increase of the event rate for a relative range increase: the observable volume goes as range³."""
    return float((1.0 + float(range_gain)) ** 3 - 1.0)


def chain_efficiency(generated_db: float, detected_db: float) -> float:
    """Overall efficiency of injection and readout implied by the generated and detected squeezing."""
    vg = 10 ** (-float(generated_db) / 10)
    vd = 10 ** (-float(detected_db) / 10)
    return float((1 - vd) / (1 - vg))


def shot_noise_amplitude_factor(squeezing_db: float) -> float:
    """Factor by which the shot-noise amplitude spectral density falls: 10^{−dB/20}."""
    return float(10 ** (-float(squeezing_db) / 20))


def radiation_pressure_factor(antisqueezing_db: float, efficiency: float) -> float:
    """Factor by which frequency-independent squeezing raises the radiation-pressure noise amplitude: the
    anti-squeezed quadrature, degraded by the same chain efficiency, √(ηV₊ + 1 − η)."""
    vp = 10 ** (float(antisqueezing_db) / 10)
    return float(np.sqrt(float(efficiency) * vp + 1 - float(efficiency)))


def source_purity(squeezing_db: float, antisqueezing_db: float) -> float:
    """Purity of the generated single-mode state, 1/√(V₋V₊): unity for a minimum-uncertainty squeezed state."""
    return float(1.0 / np.sqrt(10 ** (-float(squeezing_db) / 10) * 10 ** (float(antisqueezing_db) / 10)))


def report(detector: str = "L1") -> dict:
    """The reference's numbers for one detector, read through the loss model and the range-to-rate relation."""
    det = str(detector).upper()
    sq = TSE["l1_squeezing_db"] if det == "L1" else TSE["h1_squeezing_db"]
    rg = TSE["l1_range_gain"] if det == "L1" else TSE["h1_range_gain"]
    eta = chain_efficiency(TSE["generated_squeezing_db"], sq)
    return {"detector": det, "detected_squeezing_db": sq, "efficiency": eta,
            "shot_noise_amplitude_factor": shot_noise_amplitude_factor(sq),
            "shot_noise_sensitivity_gain": float(1 / shot_noise_amplitude_factor(sq) - 1),
            "radiation_pressure_factor": radiation_pressure_factor(TSE["generated_antisqueezing_db"], eta),
            "range_gain": rg, "rate_gain": detection_rate_gain(rg)}


__all__ = ["TSE", "chain_efficiency", "detection_rate_gain", "radiation_pressure_factor", "report",
           "shot_noise_amplitude_factor", "source_purity"]
