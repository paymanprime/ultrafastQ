# SPDX-License-Identifier: MIT
"""Macroscopic QED: the Gaussian channel of an absorbing medium from its Green function and the fluctuation–dissipation
noise, and the conditions under which it equals the phenomenological loss channel."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional

import numpy as np

from ..channels import GaussianChannel


@dataclass(frozen=True)
class MQEDReport:
    """Whether the Green-function channel equals the phenomenological loss channel. ``conditions`` are computed from
    the input (weak dispersion of the loss, zero temperature, the added noise within the tolerance); ``assumptions``
    are stated by the caller and not tested (a homogeneous slab, the far field: they are not reported as passed checks);
    ``dispersion`` and ``deviation`` are the tested quantities,
    against ``tolerance``."""

    transmissivity: float
    added_noise: float
    thermal_occupation: float
    conditions: Mapping[str, bool]
    deviation: float
    valid: bool
    note: str = ""
    assumptions: Mapping[str, bool] = field(default_factory=dict)
    dispersion: float = 0.0
    tolerance: float = 1e-2


def _bose(omega: float, temperature: float) -> float:
    if temperature <= 0.0:
        return 0.0
    x = float(omega) / float(temperature)                           # k_B = 1 in the working units
    return 1.0 / np.expm1(x) if x < 700 else 0.0


def channel_from_green_function(refractive_index: np.ndarray, omegas: np.ndarray, length: float, *,
                                omega0: Optional[float] = None, temperature: float = 0.0,
                                far_field: bool = True, tolerance: float = 1e-2) -> tuple:
    """Gaussian channel of a homogeneous absorbing slab from its (complex) refractive index over a bandwidth.

    In macroscopic QED the field transmitted through a linear absorbing medium
    is a_out = t(ω) a_in + ∫ noise, with the noise fixed by the fluctuation–
    dissipation theorem; for a homogeneous slab the far-field transmission is
    t(ω) = exp(i n(ω) ω L / c) and the channel is a loss η(ω) = |t|² with added
    noise (1 − η)(½ + n̄(ω, T)).  The report states the conditions under which
    this equals the single-parameter phenomenological loss channel: homogeneity
    (assumed by the input, one refractive index), weak dispersion of the loss
    1 − η over the bandwidth, far field, T ≈ 0 (no thermal noise), and the added
    noise within ``tolerance`` of the phenomenological (1 − η₀)/2 across the band.
    """
    n = np.asarray(refractive_index, dtype=complex)
    w = np.asarray(omegas, dtype=float)
    c = 137.035999                                                    # atomic units
    eta = np.exp(-2.0 * np.imag(n) * w * float(length) / c)
    w0 = float(omega0) if omega0 is not None else float(np.mean(w))
    k0 = int(np.argmin(np.abs(w - w0)))
    eta0 = float(eta[k0])
    nth = _bose(w0, temperature)
    y_exact = (1.0 - eta) * (0.5 + np.array([_bose(x, temperature) for x in w]))
    y_pheno = (1.0 - eta0) * 0.5
    deviation = float(np.max(np.abs(y_exact - y_pheno)) / max(abs(y_pheno), 1e-300)) if eta0 < 1.0 else 0.0
    dispersion = float((eta.max() - eta.min()) / max(1.0 - eta0, 1e-300)) if eta0 < 1.0 else 0.0
    conditions = {"weak_dispersion": bool(dispersion < tolerance), "zero_temperature": bool(nth < tolerance),
                  "added_noise_within_tolerance": bool(deviation <= tolerance)}
    assumptions = {"homogeneous": True, "far_field": bool(far_field)}
    valid = all(conditions.values()) and bool(far_field)
    ch = GaussianChannel.loss([eta0], thermal=nth)
    rep = MQEDReport(eta0, float((1.0 - eta0) * (0.5 + nth)), float(nth), conditions, deviation, valid,
                     f"eta = {eta0:.6f} at omega0 = {w0:.4g}; dispersion of the loss {dispersion:.2e}; n_th = {nth:.2e}; "
                     f"deviation of the added noise from the phenomenological (1-eta)/2: {deviation:.2e}; assumed: a "
                     f"homogeneous slab{', the far field' if far_field else ''}",
                     assumptions=assumptions, dispersion=dispersion, tolerance=float(tolerance))
    return ch, rep


__all__ = ["MQEDReport", "channel_from_green_function"]
