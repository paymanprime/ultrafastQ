# SPDX-License-Identifier: MIT
"""Spectroscopy applications of extreme quantum optics.

* :func:`etpa_rates` — entangled two-photon absorption (ETPA): frequency-
  anti-correlated biphotons (e.g. from strong-field pair generation) drive
  two-photon transitions with a rate *linear* in photon flux,
  ``R = sigma_e * phi + delta_r * phi**2``, versus the purely quadratic
  classical law. The entangled cross-section scales inversely with the
  entanglement time T_e (1/T_e is the JSA anti-diagonal bandwidth — the pair correlation
  time), so broader pair spectra push the classical crossover to higher
  flux.
* :func:`xuv_absorption_scan` — transmit any harmonic spectrum through a
  Lorentzian or Fano resonance and retrieve the line parameters — the
  attosecond transient-absorption workhorse, chained directly onto
  ``run_experiment`` outputs.
* :func:`heralded_absorption_snr` — background-suppressed absorption
  spectroscopy with heralded single photons (pair sources): coincidence
  gating removes background counts that plague direct XUV detection.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def etpa_rates(
    jsa: np.ndarray,
    omega_s: np.ndarray,
    omega_i: np.ndarray,
    flux: np.ndarray,
    sigma_classical: float = 1e-4,
    entanglement_area: Optional[float] = None,
) -> dict:
    """Entangled vs classical two-photon absorption rate curves.

    Parameters
    ----------
    jsa, omega_s, omega_i : arrays
        Joint spectral amplitude (from :func:`ultrafastq.theory.sfpg_jsa`)
        and its frequency grids.
    flux : numpy.ndarray
        Photon fluxes (pairs per unit time, scaled units).
    sigma_classical : float
        Classical two-photon cross-section (sets delta_r).

    Returns
    -------
    dict
        ``"entanglement_time"`` T_e = 1/(sum-frequency std);
        ``"sigma_entangled"`` ∝ sigma_classical/T_e;
        ``"rate_entangled"``, ``"rate_classical"`` arrays over flux;
        ``"crossover_flux"`` where the quadratic term overtakes.
    """
    # entanglement (correlation) time from the ANTI-diagonal bandwidth:
    # T_e = 1/std(w_s - w_i). Broad pair bandwidth (long plateau ridge)
    # -> short T_e -> large entangled cross-section — the SFPG advantage.
    Ws, Wi = np.meshgrid(omega_s, omega_i)
    w2 = np.abs(jsa) ** 2
    w2 = w2 / w2.sum()
    diff = Ws - Wi
    d_mean = float(np.sum(diff * w2))
    d_std = float(np.sqrt(np.sum((diff - d_mean) ** 2 * w2)))
    T_e = 1.0 / max(d_std, 1e-12)
    # σ_e = δ/(A_e T_e) (Fei et al.) when an entanglement area is given; otherwise the
    # area-normalized form σ_e ∝ δ/T_e used for relative curves
    sigma_e = sigma_classical / T_e if entanglement_area is None else sigma_classical / (entanglement_area * T_e)
    delta_r = sigma_classical
    rate_e = sigma_e * flux + delta_r * flux**2
    rate_c = delta_r * flux**2
    return {
        "entanglement_time": float(T_e),
        "sigma_entangled": float(sigma_e),
        "rate_entangled": rate_e,
        "rate_classical": rate_c,
        "crossover_flux": float(sigma_e / delta_r),
    }


def xuv_absorption_scan(
    harmonics: np.ndarray,
    spectrum: np.ndarray,
    line_center: float,
    line_width: float,
    depth: float = 0.8,
    fano_q: Optional[float] = None,
) -> dict:
    """XUV absorption spectroscopy through a Lorentzian/Fano line.

    Parameters
    ----------
    harmonics, spectrum : arrays
        Source spectrum (harmonic orders and intensity).
    line_center, line_width : float
        Resonance position (harmonic orders) and FWHM.
    depth : float
        Peak absorption depth in (0, 1].
    fano_q : float, optional
        Fano asymmetry; None → symmetric Lorentzian.

    Returns
    -------
    dict
        ``"transmitted"``, ``"absorbance"`` (−ln T), and the retrieved
        ``"fit_center"``, ``"fit_width"`` from moments of the absorbance —
        the anchor: retrieval matches input for well-resolved lines.
    """
    eps = 2.0 * (harmonics - line_center) / line_width
    if fano_q is None:
        absorb = depth / (1.0 + eps**2)
    else:
        absorb = depth * ((fano_q + eps) ** 2 / (1.0 + eps**2)) / (1 + fano_q**2)
    T = np.clip(1.0 - absorb, 1e-9, 1.0)
    transmitted = spectrum * T
    A = -np.log(T)
    w = A / max(A.sum(), 1e-300)
    c_fit = float(np.sum(harmonics * w))
    # retrieve the FWHM from the absorption profile 1 - T, whose half-max
    # width equals the true line width independent of depth (the
    # absorbance -ln T sharpens nonlinearly with depth)
    prof = 1.0 - T
    half = prof.max() / 2.0
    above = harmonics[prof >= half]
    w_fit = float(above.max() - above.min()) if len(above) > 1 else 0.0
    return {
        "transmitted": transmitted,
        "absorbance": A,
        "fit_center": c_fit,
        "fit_width": w_fit,
    }


def heralded_absorption_snr(
    pairs_per_shot: float,
    n_shots: int,
    sample_transmission: float,
    background_per_shot: float = 0.0,
    heralding_efficiency: float = 1.0,
) -> dict:
    """SNR of heralded vs direct absorption measurement.

    Direct detection sees signal + background; coincidence gating with the
    heralding idler suppresses the (uncorrelated) background by the
    heralding duty cycle. With zero background the two converge.

    Returns
    -------
    dict
        ``"snr_direct"``, ``"snr_heralded"``, ``"improvement"``.
    """
    S = pairs_per_shot * n_shots * sample_transmission * heralding_efficiency
    B_direct = background_per_shot * n_shots
    gate = min(pairs_per_shot * heralding_efficiency, 1.0)
    B_herald = B_direct * gate
    snr_d = S / np.sqrt(max(S + B_direct, 1e-300))
    snr_h = S / np.sqrt(max(S + B_herald, 1e-300))
    return {
        "snr_direct": float(snr_d),
        "snr_heralded": float(snr_h),
        "improvement": float(snr_h / snr_d) if snr_d > 0 else np.inf,
    }
