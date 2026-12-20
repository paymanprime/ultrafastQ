# SPDX-License-Identifier: MIT
"""Quantum-ADK tunnelling ionization: tunnelling rates averaged over the
photon statistics of the driver, the effective intensity of a quantum
driver, and the correlation between ionization and the field.

For a driver whose field amplitude is distributed as P(E) (the Husimi
amplitude law of the photon-statistics ensemble), the cycle-averaged
tunnelling rate is ``⟨Γ⟩ = ∫ P(E) Γ_ADK(E) dE``.  Because the ADK rate is
exponentially steep, ``exp(−2κ³/3E)``, the bright tail of a squeezed or
thermal driver dominates the average: the *effective intensity*
``I_eff``, defined by ``Γ_ADK(E_eff) = ⟨Γ⟩``, exceeds the mean intensity by
a boost that grows with the tail weight (g⁽²⁾) and with the tunnelling
nonlinearity, so that a bright squeezed vacuum of a given pulse energy
ionizes like a coherent pulse of much larger energy (Jiang, Pan, Wu
*et al.*, Nature 654, 356 (2026): a >20-fold boost in sodium at
g⁽²⁾ = 1.5).  Conditioning on ionization selects the bright shots: the
posterior amplitude law ``P(E | ion) ∝ P(E) Γ(E)`` and the mutual
information between the ionization outcome and the field quantify the
light–electron correlation that the quantum treatment describes as
entanglement (here at the classical-correlation level of the ensemble
picture).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.optimize import brentq

from .sfa import adk_rate_absolute


def _amplitude_law(driver, E0_mean: float, n_points: int = 2000):
    E, P = driver.amplitude_distribution(E0_mean, n_points) if "n_points" in driver.amplitude_distribution.__code__.co_varnames else driver.amplitude_distribution(E0_mean)
    E = np.asarray(E, float)
    P = np.asarray(P, float)
    P = P / np.trapezoid(P, E)
    return E, P


def qadk_rate(driver, E0_mean: float, Ip: float, cycle_average: bool = True, n_points: int = 2000) -> dict:
    """Quasi-static tunnelling average; valid for Keldysh parameter γ ≪ 1 and fields below the
    barrier-suppression field I_p²/4 (``field_over_bsi_at_mean`` is returned).  Ionization in the multiphoton regime or
    with saturation is computed by :mod:`ultrafastq.strong_field.ionization_rates`.

    Photon-statistics-averaged tunnelling rate and the effective intensity.

    ``cycle_average`` applies the factor √(3E/(πκ³)) of the ADK rate for a
    linearly polarized cycle; the boost is independent of it to first order.
    Returns the mean rate, the coherent-driver rate at the mean amplitude,
    the effective field/intensity and the boost ``I_eff/I_mean``."""
    E, P = _amplitude_law(driver, E0_mean, n_points)
    kappa = np.sqrt(2 * Ip)

    def rate(e):
        e = np.maximum(np.asarray(e, float), 1e-12)
        r = adk_rate_absolute(e, Ip)
        return r * np.sqrt(3 * e / (np.pi * kappa**3)) if cycle_average else r
    mean_rate = float(np.trapezoid(P * rate(E), E))
    coherent_rate = float(rate(E0_mean))
    def f(e):
        return np.log(max(rate(e), 1e-300)) - np.log(max(mean_rate, 1e-300))
    lo, hi = 1e-4 * E0_mean, 50 * E0_mean
    E_eff = brentq(f, lo, hi) if f(lo) < 0 < f(hi) else (E0_mean if mean_rate <= coherent_rate else hi)
    return {"field_over_bsi_at_mean": float(E0_mean) / (float(Ip) ** 2 / 4.0), "mean_rate": mean_rate, "coherent_rate": coherent_rate, "rate_ratio": mean_rate / max(coherent_rate, 1e-300),
            "E_eff": float(E_eff), "I_eff_over_I_mean": float((E_eff / E0_mean) ** 2), "Ip": Ip, "E0_mean": E0_mean,
            "scope": "cycle-averaged ADK rate averaged over the driver's Husimi amplitude law; no depletion; single temporal mode"}


def effective_intensity_boost(driver, E0_mean: float, Ip: float, **kw) -> float:
    return qadk_rate(driver, E0_mean, Ip, **kw)["I_eff_over_I_mean"]


def boost_vs_g2(mode_numbers, E0_mean: float, Ip: float, driver_cls=None) -> dict:
    """Boost versus the driver's g⁽²⁾ = 1 + 2/M for multimode BSV drivers."""
    from ..drivers import BSVDriver
    cls = BSVDriver if driver_cls is None else driver_cls
    rows = []
    for M in mode_numbers:
        q = qadk_rate(cls(int(M)), E0_mean, Ip)
        rows.append({"M": int(M), "g2": 1.0 + 2.0 / M, "boost": q["I_eff_over_I_mean"], "rate_ratio": q["rate_ratio"]})
    return {"rows": rows}


def infer_intensity_from_boost(driver, target_boost: float, Ip: float, I_range_wcm2=(1e9, 1e14)) -> dict:
    """Mean intensity at which the quantum driver's effective-intensity
    boost equals ``target_boost`` (the boost decreases with intensity as the
    tunnelling exponent saturates)."""
    from ..utils import intensity_wcm2_to_E0_au
    logs = np.linspace(np.log10(I_range_wcm2[0]), np.log10(I_range_wcm2[1]), 40)
    boosts = np.array([effective_intensity_boost(driver, intensity_wcm2_to_E0_au(10**l), Ip) for l in logs])
    order = np.argsort(boosts)
    if not (boosts.min() <= target_boost <= boosts.max()):
        return {"intensity_wcm2": float("nan"), "boosts": boosts, "intensities_wcm2": 10**logs, "bracketed": False}
    I_star = 10 ** np.interp(target_boost, boosts[order], logs[order])
    return {"intensity_wcm2": float(I_star), "boosts": boosts, "intensities_wcm2": 10**logs, "bracketed": True}


def ionization_conditioned_state(driver, E0_mean: float, Ip: float, n_points: int = 2000, p_ion_scale: float = 1.0) -> dict:
    """Posterior amplitude law given ionization, ``P(E|ion) ∝ P(E) p(E)`` with
    ``p(E) = min(1, p_ion_scale · Γ_cycle(E))`` the per-shot ionization
    probability, the mean intensity of the ionizing shots, and the mutual
    information between the binary ionization outcome and the field."""
    E, P = _amplitude_law(driver, E0_mean, n_points)
    kappa = np.sqrt(2 * Ip)
    e = np.maximum(E, 1e-12)
    p = np.minimum(1.0, p_ion_scale * adk_rate_absolute(e, Ip) * np.sqrt(3 * e / (np.pi * kappa**3)))
    p_ion = float(np.trapezoid(P * p, E))
    post = P * p / max(p_ion, 1e-300)
    I_mean = float(np.trapezoid(P * E**2, E))
    I_post = float(np.trapezoid(post * E**2, E))
    def h(x):
        return -(x * np.log2(np.maximum(x, 1e-300)) + (1 - x) * np.log2(np.maximum(1 - x, 1e-300)))
    mutual = float(h(p_ion) - np.trapezoid(P * h(p), E))
    return {"E": E, "prior": P, "posterior": post, "p_ionization": p_ion, "I_mean": I_mean, "I_conditioned": I_post,
            "conditioned_over_mean_intensity": I_post / max(I_mean, 1e-300), "mutual_information_bits": mutual,
            "mutual_information_over_H_ion": mutual / max(h(p_ion), 1e-300),
            "scope": "classical correlation between the ionization outcome and the field in the ensemble picture (the quantum treatment describes it as light-electron entanglement)"}


def keldysh_parameter(E0: float, omega: float, Ip: float) -> float:
    return float(np.sqrt(2 * Ip) * omega / E0)


def multiphoton_boost(driver, n_photons: float, E0_mean: Optional[float] = None) -> dict:
    """Effective-intensity boost in the multiphoton regime (rate ∝ Iⁿ):
    ``⟨Iⁿ⟩/⟨I⟩ⁿ``, the driver's n-th normalized intensity moment.  For the
    gamma intensity laws of thermal (k = 1) and M-mode BSV (k = M/2)
    drivers it is the closed form ``Γ(k+n)/(Γ(k) kⁿ)`` (= (2n−1)!! for a
    single-mode BSV, n! for thermal light); other drivers are integrated
    numerically over their amplitude law."""
    from scipy.special import gammaln

    from ..experiment import _gamma_shape
    k = _gamma_shape(driver)
    if k is not None:
        boost = float(np.exp(gammaln(k + n_photons) - gammaln(k) - n_photons * np.log(k)))
        route = "closed form (gamma law)"
    else:
        E, P = _amplitude_law(driver, 1.0 if E0_mean is None else E0_mean)
        I = E**2
        boost = float(np.trapezoid(P * I**n_photons, E) / np.trapezoid(P * I, E) ** n_photons)
        route = "quadrature over the amplitude law"
    return {"boost": boost, "n_photons": float(n_photons), "gamma_shape": k, "route": route}


def infer_nonlinearity_from_boost(driver, target_boost: float, n_range=(1.0, 12.0)) -> dict:
    """Effective photon number n at which the multiphoton boost of the
    driver equals ``target_boost`` (monotonic in n)."""
    ns = np.linspace(n_range[0], n_range[1], 221)
    b = np.array([multiphoton_boost(driver, n)["boost"] for n in ns])
    if not (b.min() <= target_boost <= b.max()):
        return {"n_photons": float("nan"), "bracketed": False, "boosts": b, "n_grid": ns}
    return {"n_photons": float(np.interp(target_boost, b, ns)), "bracketed": True, "boosts": b, "n_grid": ns}
