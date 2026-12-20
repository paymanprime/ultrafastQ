# SPDX-License-Identifier: MIT
"""Heralded bright sub-Poissonian light from twin beams.

Conditioning on the photon number of one arm of a bright twin beam
narrows the distribution of the other.  With ``M`` modes, ``N`` photons
per arm and per-arm efficiency ``η`` the detected moments are
``Var(N_i) = ηN + η²N²/M`` and ``Cov = η²(N + N²/M)``, so the conditional
Fano factor ``F = Var(N₂|N₁)/⟨N₂⟩`` follows in closed form,

    F = (1 − η)(1 + η + 2ηa)/(1 + ηa),   a = N/M,

which is zero for perfect detection, one without a herald and never below
the loss bound ``1 − η``.  For a bright source it is not monotonic in
``η``: it first rises above one (1.87 at η = 0.05 for N/M = 630) and
falls below one only for η above about one half.  Iskhakov, Usenko,
Andersen, Filip, Chekhova and Leuchs (Opt. Lett. 41, 2149 (2016))
measured ``F = 0.63 ± 0.01`` on 6.3 × 10⁵ photons from a source with
7.8 dB of twin-beam noise reduction; the efficiency that value implies
sits below the one the noise-reduction factor alone gives, and the
difference is the mode mismatch between herald and heralded arms.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.optimize import brentq


def heralded_fano(n_photons: float, n_modes: float, eta: float, excess_noise: float = 0.0) -> dict:
    """Conditional Fano factor of the heralded arm."""
    N, M, e = float(n_photons), float(n_modes), float(eta)
    if not 0.0 <= e <= 1.0:
        raise ValueError("eta must lie in [0, 1]")
    if M <= 0 or N < 0:
        raise ValueError("need n_modes > 0 and n_photons >= 0")
    a = N / M
    F = float(max(0.0, (1.0 - e) * (1.0 + e + 2.0 * e * a) / (1.0 + e * a) + float(excess_noise)))
    return {"fano": F, "sub_poissonian": bool(F < 1.0), "eta": e, "photons": N, "n_modes": M, "photons_per_mode": a,
            "loss_bound": float(1.0 - e), "noise_suppression": float(1.0 / F) if F > 0 else float("inf"),
            "suppression_db": float(-10.0 * np.log10(F)) if F > 0 else float("inf"),
            "variance": float(F * N), "poissonian_variance": N,
            "fano_unconditional": float(1.0 + e * a),          # Fano factor of the arm without a herald
            "low_occupation_limit": float(1.0 - e**2), "high_occupation_limit": float(2.0 * (1.0 - e)),
            "scope": "Gaussian-moment model of the conditional variance; ideal correlation apart from loss and mode mismatch"}


def nrf_to_fano(nrf: float, eta: float, n_photons: float = 6.3e5, n_modes: float = 1000.0) -> dict:
    """Consistency of a measured twin-beam noise reduction factor with a
    stated detection efficiency: the ideal correlation gives
    ``NRF = 1 - eta``, so a measured factor at or above that bound is
    consistent with the efficiency, and the excess is the correlation lost
    to filtering."""
    x = float(nrf)
    e = float(eta)
    if not 0.0 < x <= 1.0:
        raise ValueError("nrf must lie in (0, 1]")
    bound = 1.0 - e
    f = heralded_fano(n_photons, n_modes, e)
    return {"nrf": x, "nrf_db": float(-10.0 * np.log10(x)), "loss_bound": float(bound),
            "consistent": bool(x >= bound - 1e-12), "eta": e, "fano": f["fano"],
            "eta_from_nrf": float(1.0 - x), "excess_over_bound": float(x - bound),
            "scope": "the noise-reduction factor of an ideal correlation is 1 - eta; a larger value means correlation lost to filtering and mode mismatch"}


def heralding_scan(n_photons: float, n_modes: float, etas: Sequence[float]) -> dict:
    """Conditional Fano factor across a range of heralding efficiencies,
    with the loss bound ``1 - eta`` for comparison."""
    e = np.asarray(etas, float)
    f = np.array([heralded_fano(n_photons, n_modes, float(x))["fano"] for x in e])
    return {"eta": e, "fano": f, "loss_bound": 1.0 - e, "above_bound": bool(np.all(f >= 1.0 - e - 1e-9)),
            "monotonic": bool(np.all(np.diff(f) < 0)), "photons": float(n_photons), "n_modes": float(n_modes),
            "scope": "conditional-variance model across efficiencies at fixed occupation"}


def infer_heralding_efficiency(fano_measured: float, n_photons: float = 6.3e5, n_modes: float = 1000.0,
                               uncertainty: float = 0.0) -> dict:
    """Effective heralding efficiency implied by a measured Fano factor."""
    F = float(fano_measured)
    def g(e):
        return heralded_fano(n_photons, n_modes, e)["fano"] - F
    eta = float(brentq(g, 1e-6, 1.0 - 1e-12)) if g(1e-6) * g(1.0 - 1e-12) < 0 else float("nan")
    return {"eta_herald": eta, "eta_herald_uncertainty": float(uncertainty), "fano": F,
            "noise_suppression": float(1.0 / F) if F > 0 else float("inf"),
            "scope": "inversion of the conditional-variance model at the stated photon number and mode count"}
