# SPDX-License-Identifier: MIT
"""Absolute detector calibration by three routes, each returning its efficiency with its assumption list."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class CalibrationResult:
    efficiency: float
    uncertainty: float
    route: str
    assumptions: tuple = field(default_factory=tuple)


def klyshko_efficiency(singles_signal: float, coincidences: float, *, background_coincidences: float = 0.0,
                       n_shots: int = 1) -> CalibrationResult:
    """η_idler = C / S_signal for an ideal pair source (Klyshko): the idler efficiency from signal singles and pairs.

    The coincidences are the signal singles whose idler partner is detected, a binomial subset of them, so the
    standard error of C/S given the singles is ``√[η(1 − η)/S]`` (it vanishes as η → 1; coincidences and singles are
    not independent counts).  Accidental coincidences in the raw count add their Poisson variance: with the
    subtracted background B the error is ``√[η(1 − η)/S + B/S²]``; the uncertainty of the background estimate itself
    is not included.  ``n_shots``, the number of gates of the record, does not enter: the error is conditional on the
    singles."""
    c = float(coincidences) - float(background_coincidences)
    s = float(singles_signal)
    eta = c / s if s > 0 else float("nan")
    err = (np.sqrt(max(eta * (1.0 - eta), 0.0) / s + max(float(background_coincidences), 0.0) / s**2)
           if s > 0 else float("nan"))
    return CalibrationResult(float(eta), float(err), "klyshko",
                             ("pairs are strictly correlated (no uncorrelated singles beyond the subtracted background)",
                              "mode matching of signal and idler detection is perfect", "no dead-time loss of coincidences"))


def nrf_efficiency(noise_reduction_factor: float, *, uncertainty: float = 0.0) -> CalibrationResult:
    """From the twin-beam noise-reduction factor NRF = Var(n_a − n_b)/(⟨n_a⟩ + ⟨n_b⟩): NRF = 1 − η for ideal twin beams."""
    eta = 1.0 - float(noise_reduction_factor)
    return CalibrationResult(float(eta), float(uncertainty), "nrf",
                             ("ideal twin beams with equal efficiencies in both arms", "no excess noise on the difference",
                              "photon-number statistics measured without saturation"))


def squeezing_efficiency(measured_variance: float, source_variance: float, *, vacuum: float = 0.5) -> CalibrationResult:
    """From the measured squeezing of a known source: V_meas = η V_src + (1 − η) V_vac → η."""
    eta = (float(measured_variance) - vacuum) / (float(source_variance) - vacuum)
    return CalibrationResult(float(eta), float("nan"), "squeezing",
                             ("the source variance is known independently", "no phase noise in the local oscillator",
                              "the local-oscillator mode overlap is part of η"))


def cross_check_calibration(*results: CalibrationResult) -> dict:
    etas = np.array([r.efficiency for r in results])
    shared = set.intersection(*[set(r.assumptions) for r in results]) if results else set()
    differing = {r.route: tuple(sorted(set(r.assumptions) - shared)) for r in results}
    return {"routes": [r.route for r in results], "efficiencies": etas.tolist(), "spread": float(etas.max() - etas.min()),
            "agree": bool(etas.max() - etas.min() < 2 * max([r.uncertainty for r in results if np.isfinite(r.uncertainty)] + [1e-3])),
            "shared_assumptions": tuple(sorted(shared)), "differing_assumptions": differing}


__all__ = ["CalibrationResult", "klyshko_efficiency", "nrf_efficiency", "squeezing_efficiency", "cross_check_calibration"]
