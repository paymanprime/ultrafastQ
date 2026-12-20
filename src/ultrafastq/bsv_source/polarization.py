# SPDX-License-Identifier: MIT
"""Macroscopic polarization entanglement of bright twin beams.

The Stokes operators of the two polarization modes obey
``S₀ = a†a + b†b`` and ``S₁ = a†a − b†b``.  For twin beams the photon
numbers are correlated mode by mode, so the excess noise cancels in the
difference and only the binomial partition noise of the loss survives,
giving the closed form ``NRF = Var(S₁)/⟨S₀⟩ = 1 − η`` independently of
brightness and mode number, against ``1 + n/M ≫ 1`` for two independent
beams of the same brightness.  Sub-shot-noise values of this factor are
the operational signature of macroscopic polarization entanglement, and
the beam stays entangled as it is made brighter: the number of entangled
photons grows with ``⟨S₀⟩`` while the log-negativity, ``2r/ln 2`` in the
lossless case, grows only linearly in the squeezing (Iskhakov, Agafonov,
Chekhova, Leuchs, Phys. Rev. Lett. 109, 150502 (2012); Chekhova, Leuchs,
Żukowski, Opt. Commun. 337, 27 (2015); Stobińska et al., Phys. Rev. A 86,
063823 (2012)).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def stokes_moments(n_per_mode: float, eta: float = 1.0, modes: float = 1.0, correlated: bool = True) -> dict:
    """Means and variances of the Stokes operators ``S₁ = a†a − b†b``,
    ``S₂ = a†b + b†a`` and ``S₃ = −i(a†b − b†a)`` of two polarization
    beams of ``n_per_mode`` photons each, in ``modes`` equally populated
    modes, behind a loss channel of transmission ``eta``.

    ``correlated=True``: photon-number-correlated polarization modes, each
    pair of modes a two-mode squeezed vacuum (twin beams). Only the
    partition noise of the loss survives in ``S₁``, ``Var S₁ = (1 − η)⟨S₀⟩``,
    while ``S₂`` and ``S₃`` carry the pair correlation,
    ``Var S₂ = Var S₃ = ⟨S₀⟩[1 + η(2n/M + 1)]`` (``4n(n/M + 1)`` without
    loss).  ``correlated=False``: two independent thermal beams of the same
    brightness, the classical reference, whose three variances are equal,
    ``⟨S₀⟩(1 + ηn/M)``."""
    n, e, M = float(n_per_mode), float(eta), float(modes)
    if not 0.0 <= e <= 1.0:
        raise ValueError("eta must lie in [0, 1]")
    if M <= 0:
        raise ValueError("n_modes must be positive")
    S0 = 2.0 * e * n
    if correlated:
        var1 = (1.0 - e) * S0                                   # only partition noise survives
        var2 = S0 * (1.0 + e * (2.0 * n / M + 1.0))             # shot noise + η² (2n + 4n²/M), the pair term
        cov = float(e**2 * (n + n**2 / M))                      # photon-number covariance of the two modes
    else:
        var1 = S0 * (1.0 + e * n / M)                           # independent beams carry their own excess noise
        var2 = var1                                             # unpolarized thermal light: the same in every basis
        cov = 0.0
    nrf = float(var1 / S0) if S0 > 0 else float("nan")
    return {"S0": S0, "mean_S0": S0, "mean_S1": 0.0, "var_S1": float(var1), "var_S2": float(var2), "var_S3": float(var2),
            "covariance": cov, "shot_noise": S0, "nrf": nrf, "nonclassical": bool(nrf < 1.0),
            "sub_shot_noise": bool(nrf < 1.0), "eta": e, "n_per_mode": n, "modes": M, "correlated": bool(correlated),
            "scope": "ideal twin beams behind a loss channel; the classical reference is two independent beams of equal brightness"}


def stokes_entanglement_witness(n_per_mode: float, eta: float = 1.0, modes: float = 1.0) -> dict:
    """Variance witness for macroscopic polarization entanglement, with the
    classical reference of two independent beams."""
    tw = stokes_moments(n_per_mode, eta, modes, correlated=True)
    cl = stokes_moments(n_per_mode, eta, modes, correlated=False)
    return {"nrf": tw["nrf"], "nrf_classical": cl["nrf"], "threshold": 1.0,
            "sub_shot_noise": bool(float(eta) > 0.0), "certified": bool(tw["nrf"] < 1.0),
            "margin_db": float(-10.0 * np.log10(tw["nrf"])) if tw["nrf"] > 0 else float("inf"),
            "photons": tw["S0"], "eta": float(eta), "modes": float(modes),
            "scope": "variance criterion on the Stokes difference; certifies photon-number correlation, not a Bell violation"}


def polarization_log_negativity(r: float, eta: float = 1.0) -> dict:
    """Logarithmic negativity of the polarization-entangled pair for a
    squeezing parameter ``r``.  Lossless closed form ``2r/ln 2``."""
    rr = float(r)
    e = float(eta)
    nu_pure = float(np.exp(-2.0 * rr))
    nu = e * nu_pure + (1.0 - e)
    en = float(max(0.0, -np.log2(nu))) if nu > 0 else float("inf")
    return {"log_negativity": en if e >= 1.0 else en,
            "log_negativity_lossless_closed_form": float(2.0 * rr / np.log(2.0)),
            "nu_tilde": float(nu), "squeezing": rr, "photons": float(np.sinh(rr) ** 2),
            "entangled": bool(nu < 1.0), "eta": e,
            "scope": "Gaussian two-mode description; loss modelled as a symmetric channel"}


def brightness_scan(r_list: Sequence[float], eta: float = 1.0, modes: float = 1.0) -> dict:
    """Witness, log-negativity and photon number against the squeezing: the
    witness is fixed by the loss while the entangled photon number grows."""
    r = np.asarray(r_list, float)
    n = np.sinh(r) ** 2
    nrf = np.array([stokes_entanglement_witness(float(x), eta, modes)["nrf"] for x in n])
    en = np.array([polarization_log_negativity(float(x), eta)["log_negativity"] for x in r])
    return {"squeezing": r, "n_per_mode": n, "photons": 2.0 * float(eta) * n, "nrf": nrf,
            "log_negativity": en, "eta": float(eta),
            "scope": "brightness scan at fixed loss: the noise reduction factor is brightness independent"}
