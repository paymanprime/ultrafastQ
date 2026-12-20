# SPDX-License-Identifier: MIT
"""The driver kept quantum: the joint driver-harmonic mixture with back-action.

**Per shot.** A shot of a quantum driver (a node of its intensity law, u = I/<I>) carries n_in = N u driver photons.
In the medium:
* k_ion atoms ionize, each taking (Ip + 2 Up(I))/omega driver photons: the drift energy, the convention of
  ``dynamics.backaction``;
* k_h photons of harmonic q are emitted, each taking q driver photons.

Given the shot, k_ion and k_h are Poisson with means N_at eta(I) and Y_q(I). The bookkeeping is exact per realization:

    n_out = n_in - q k_h - m_ion(I) k_ion,        m_ion = (Ip + 2 Up)/omega.

The driver leaves depleted by the fraction eps(I) = (q Y_q + m_ion N_at eta)/n_in on average. The fixed-driver
approximation that every route of the library makes needs eps << 1 (:func:`fixed_driver_validity`).

**Conditioning the driver on a harmonic click** (efficiency eta_d), in closed form for a Poisson count of mean Y:

    P(click) = 1 - exp(-eta_d Y),
    E[k | click] = (Y - exp(-eta_d Y) Y (1 - eta_d)) / (1 - exp(-eta_d Y)).

* **A driver of fixed photon number** (a Fock state; ``photon_statistics="fixed"``): the conditional driver photon number
  falls by q (E[k | click] - Y). The harmonic photons were paid for in driver photons.
* **A coherent driver** (``photon_statistics="poisson"``, the default for ``coherent=True``) is not of fixed photon number.
  Its Poissonian photon-number noise (variance N) correlates with the emission, so a click also selects components with
  more photons: N Var(u) d ln P(click)/du = d ln P(click)/du at leading order, independent of N. For a local yield law
  Y proportional to I^p (p = d ln Y/d ln I) this is +p Y eta e^{-eta Y}/(1 - e^{-eta Y}), against the paid
  -q Y eta e^{-eta Y}/(1 - e^{-eta Y}): the selection offsets a fraction p/q of the paid photons. They cancel at leading
  order only for perturbative conversion (p = q). Exact QuTiP dynamics of q = 3 conversion (H = g(a^3 b^dag + h.c.),
  driver |alpha = 5>) give a net shift of -0.16 photons against -2.62 paid, reproduced to 0.1 % by a Poisson mixture of
  Fock drivers; a Fock driver |25> shifts by exactly the paid photons. For strong-field harmonics (p about 4-5 in the
  plateau, q about 19) about a fifth of the paid photons is offset.
  The selection is computed analytically (a quadrature over a relative spread of 1/sqrt(N) would lose it to rounding).
  A coherent driver taken as one classical component would give the paid photons alone.
* **A fluctuating driver (BSV):** a click also selects the strong shots, E[u | click] > 1, which raises the conditional
  driver photon number by about N (E[u | click] - 1). For any bright driver this selection dominates by many orders
  of magnitude and reverses the sign of the conditional shift: the depletion signature of a conditional measurement is
  hidden by the driver's own intensity statistics.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

__all__ = ["shot_bookkeeping", "joint_driver_harmonic_mixture", "fixed_driver_validity"]

_AU_I = 3.50944758e16


def shot_bookkeeping(n_in: float, q: int, k_h: float, k_ion: float, m_ion: float) -> dict:
    """n_out and the energy balance (in driver photons) of one realization."""
    n_out = float(n_in) - int(q) * float(k_h) - float(m_ion) * float(k_ion)
    deposited = int(q) * float(k_h) + float(m_ion) * float(k_ion)
    return {"n_out": n_out, "deposited": deposited, "balance": float(n_in) - n_out - deposited}


def _conditional_k(Y, eta_d):
    """E[k | click] and P(click) for a Poisson count of mean Y detected with efficiency eta_d."""
    Y = np.asarray(Y, float)
    p_nc = np.exp(-eta_d * Y)
    p_c = 1.0 - p_nc
    with np.errstate(invalid="ignore", divide="ignore"):
        ek = np.where(p_c > 1e-300, (Y - p_nc * Y * (1.0 - eta_d)) / np.maximum(p_c, 1e-300), 1.0)
    return ek, p_c


def joint_driver_harmonic_mixture(yield_fn: Callable, ionization_fn: Callable, q: int, *, mean_photons: float, mean_intensity_wcm2: float,
                                  Ip: float, omega: float, n_atoms: float, n_modes: float = 1.0, eta_d: float = 0.1,
                                  coherent: bool = False, n_nodes: int = 1600, tail: float = 1e-9, photon_statistics: str = "poisson") -> dict:
    """The joint mixture over the driver's intensity law (``coherent`` gives one component at the mean).

    ``yield_fn(I)`` is the mean number of harmonic-q photons per shot at peak intensity I (W/cm^2) from the whole
    medium; ``ionization_fn(I)`` is the ionization probability per atom. Returns the mean depletion, the mean outgoing
    driver photon number with and without conditioning on a harmonic click, the conditional shift and its two parts
    (the paid photons and the selection of strong shots), and E[u | click].
    The shot quadrature converges at about 1600 nodes (E[u|click] for H19 of argon under single-mode BSV: 1.774, 1.762,
    1.760, 1.7605, 1.7603 at 400-6400 nodes).
    """
    from ..ensembles.estimators import GammaIntensityLaw
    if coherent:
        u, w = np.ones(1), np.ones(1)
    else:
        law = GammaIntensityLaw(1.0, float(n_modes))
        qq = np.geomspace(float(tail), 0.5, int(n_nodes) // 2)
        p = np.concatenate([np.linspace(1e-9, 0.5, int(n_nodes) // 2, endpoint=False), (1 - qq)[::-1]])
        w = np.gradient(p)
        w = w / w.sum()
        u = law.ppf(p)
    I = float(mean_intensity_wcm2) * u
    n_in = float(mean_photons) * u
    Y = np.asarray(yield_fn(I), float)
    eta = np.asarray(ionization_fn(I), float)
    up = I / _AU_I / (4 * omega**2)
    m_ion = (Ip + 2 * up) / omega
    k_ion = float(n_atoms) * eta
    n_out = n_in - int(q) * Y - m_ion * k_ion                       # mean per component
    ek, pc = _conditional_k(Y, float(eta_d))
    P = float(w @ pc)
    mean_out = float(w @ n_out)
    if P <= 0.0:                                                    # no clicks: conditioning is empty, report the unconditioned values
        u_click, selection, paid = float(w @ u), 0.0, 0.0
    else:
        # the shift from its parts, each a difference of small quantities: subtracting two means of ~N photons would
        # lose the shift to rounding (N eps ~ 2e-4 photons at N = 2e12)
        wc = w * pc / P
        u_click = float(wc @ u)
        mk = m_ion * k_ion
        selection = float(mean_photons) * (u_click - float(w @ u)) - (float(wc @ mk) - float(w @ mk)) - int(q) * (float(wc @ Y) - float(w @ Y))
        paid = int(q) * float(wc @ (ek - Y))                       # extra photons paid by the conditioned harmonic photons
    if coherent and photon_statistics == "poisson":
        # the coherent state's photon-number noise: N Var(u) d ln P/du with Var(u) = 1/N, at leading order
        h = 1e-4
        y_pm = np.asarray(yield_fn(float(mean_intensity_wcm2) * np.array([1 + h, 1 - h])), float)
        if np.all(y_pm > 0):
            lnP = np.log(-np.expm1(-eta_d * y_pm))
            selection = float((lnP[0] - lnP[1]) / (2 * h))
        else:
            selection = 0.0                                         # no emission: conditioning is empty
    elif photon_statistics not in ("poisson", "fixed"):
        raise ValueError("photon_statistics is 'poisson' (coherent) or 'fixed' (a Fock driver)")
    shift = selection - paid
    eps = float(w @ ((int(q) * Y + m_ion * k_ion))) / float(w @ n_in)
    return {"depletion_fraction": eps, "mean_out": mean_out, "mean_out_given_click": mean_out + shift, "shift": shift,
            "shift_paid_photons": -paid, "shift_selection": selection, "u_given_click": u_click,
            "click_probability": P, "mean_photons": float(mean_photons), "coherent": bool(coherent), "n_modes": float(n_modes), "q": int(q)}


def fixed_driver_validity(depletion_fraction: float, tol: float = 0.01) -> dict:
    """The fixed-driver diagnostic: valid below ``tol``, marginal below 10 tol, invalid beyond."""
    e = float(depletion_fraction)
    verdict = "valid" if e < tol else ("marginal" if e < 10 * tol else "invalid")
    return {"depletion_fraction": e, "tolerance": float(tol), "verdict": verdict,
            "note": "every route of the library keeps the driver fixed; its depletion by the medium must be small"}
