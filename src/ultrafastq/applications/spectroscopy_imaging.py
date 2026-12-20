# SPDX-License-Identifier: MIT
"""Quantum-enhanced spectroscopy (G.2) and imaging (G.4).

* :func:`transient_absorption_snr` — signal-to-noise ratio of a small
  differential absorption ΔA measured with a coherent probe (shot noise),
  an amplitude-squeezed probe (intensity noise reduced by e^{−2r},
  degraded by the sample transmission and detection efficiency), and a
  twin-beam probe with a reference arm (differential noise reduced by the
  noise-reduction factor ``1 − η_eff`` of the twin beams).  Photon number
  on the sample is fixed (dose), so the comparison is at equal damage.
* :func:`etpa_rates_from_jsa` — entangled two-photon absorption with a realistic
  joint spectral amplitude: the entanglement time ``T_e`` from the width of
  the JSA along ``ω_s − ω_i`` (its inverse), the ETPA cross-section
  ``σ_e = δ/(A_e T_e)`` (Fei *et al.*), the linear ETPA rate ``σ_e φ`` against
  the classical quadratic rate ``δ φ²`` and the crossover flux.  The
  absolute size of ETPA is disputed (Landes *et al.* 2021); the estimate is
  a design-level number with that caveat recorded.
* :func:`ghost_image_snr` — ghost imaging of a transmission object with
  thermal (classical) light versus photon pairs, with a click detector on
  the object arm (efficiency, dark counts) and a spatially resolving
  reference arm: SNR of the reconstructed pixel versus shots.
* :func:`dose_limited_microscopy` — figures of merit at fixed absorbed
  dose: minimum detectable transmission change and the dose reduction at
  equal SNR for squeezed and twin-beam probes.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def transient_absorption_snr(n_probe_photons: float, delta_absorption: float, transmission: float = 0.9,
                             detection_efficiency: float = 0.9, squeezing_r: float = 0.0,
                             twin_beam_efficiency: Optional[float] = None) -> dict:
    """SNR of ΔA (fractional absorption change) for three probes at equal
    photons on the sample."""
    N = float(n_probe_photons) * transmission * detection_efficiency          # detected photons
    signal = N * delta_absorption
    eta_tot = transmission * detection_efficiency
    snr_coh = signal / np.sqrt(N)
    # amplitude squeezing: intensity variance N[η e^{-2r} + (1-η)]
    var_sq = N * (eta_tot * np.exp(-2 * squeezing_r) + (1 - eta_tot))
    snr_sq = signal / np.sqrt(var_sq)
    out = {"snr_coherent": float(snr_coh), "snr_squeezed": float(snr_sq), "gain_squeezed": float(snr_sq / snr_coh),
           "detected_photons": N}
    if twin_beam_efficiency is not None:
        # differential measurement: noise of N_s − N_r = 2N(1 − η_tb) for twin beams (+ shot noise of the difference)
        nrf = 1.0 - twin_beam_efficiency * eta_tot
        var_tb = 2 * N * nrf
        snr_tb = signal / np.sqrt(var_tb)
        out.update({"snr_twin_beam": float(snr_tb), "gain_twin_beam": float(snr_tb / snr_coh), "noise_reduction_factor": float(nrf)})
    return out


def etpa_rates_from_jsa(jsa: np.ndarray, omega: np.ndarray, flux_photons_per_s_cm2: np.ndarray, tpa_cross_section_cm4s: float,
                        entanglement_area_cm2: float) -> dict:
    """Thin wrapper of :func:`ultrafastq.applications.spectroscopy.etpa_rates`
    (one implementation for both entry points): entanglement time from the
    anti-diagonal width of the JSA, ``σ_e = δ/(A_e T_e)``, the linear ETPA
    rate against the quadratic classical rate and the crossover flux, with
    the caveat that measured ETPA enhancements are disputed (Landes et al.
    2021)."""
    from .spectroscopy import etpa_rates
    out = etpa_rates(jsa, omega, omega, np.asarray(flux_photons_per_s_cm2, float), sigma_classical=tpa_cross_section_cm4s,
                     entanglement_area=entanglement_area_cm2)
    flux = np.asarray(flux_photons_per_s_cm2, float)
    # this entry point reports the linear (entangled) term alone against the quadratic classical
    # term, so that their crossover flux is visible; ``etpa_rates`` returns the entangled rate
    # including the quadratic term
    return {"entanglement_time_s": float(out["entanglement_time"]), "sigma_etpa_cm2": float(out["sigma_entangled"]),
            "rate_etpa": out["sigma_entangled"] * flux, "rate_tpa": out["rate_classical"],
            "crossover_flux": float(out["sigma_entangled"] / tpa_cross_section_cm4s),
            "caveat": "σ_e = δ/(A_e T_e) is the standard design estimate; measured ETPA enhancements are disputed (Landes et al. 2021)"}


def ghost_image_snr(object_transmission: np.ndarray, n_shots: int, mean_photons_per_shot: float = 1.0,
                    light: str = "pairs", efficiency: float = 0.5, dark_count_prob: float = 0.0,
                    rng: Optional[np.random.Generator] = None) -> dict:
    """Monte-Carlo ghost image: per shot the reference camera records the
    pixel of the photon (pairs) or the thermal speckle pattern (thermal),
    and the object arm's click detector fires with probability
    ``1 − (1 − p_dark)(1 − ηT_pixel)^n``.  The image is the correlation
    ⟨click × reference⟩ − ⟨click⟩⟨reference⟩; SNR = contrast / rms noise
    of the background pixels."""
    rng = np.random.default_rng(0) if rng is None else rng
    T = np.asarray(object_transmission, float).ravel()
    n_pix = len(T)
    acc = np.zeros(n_pix)
    ref_acc = np.zeros(n_pix)
    clicks = 0
    for _ in range(int(n_shots)):
        if light == "pairs":
            n = rng.poisson(mean_photons_per_shot)
            pix = rng.integers(0, n_pix, size=n)
            ref = np.bincount(pix, minlength=n_pix).astype(float)
            # object-arm photons hit the same pixels as their twins
            p_click = 1 - (1 - dark_count_prob) * np.prod((1 - efficiency * T[pix])) if n > 0 else dark_count_prob
        else:
            # thermal speckle: per-pixel intensities exponential with unit mean, photons Poisson
            I = rng.exponential(1.0, n_pix) * mean_photons_per_shot / n_pix
            ref = rng.poisson(I).astype(float)
            n_obj = rng.poisson(I * T * efficiency)
            p_click = 1 - (1 - dark_count_prob) * float(np.all(n_obj == 0))
        c = float(rng.random() < p_click)
        clicks += c
        acc += c * ref
        ref_acc += ref
    N = float(n_shots)
    corr = acc / N - (clicks / N) * (ref_acc / N)
    bright = T > 0.5
    dark = ~bright
    contrast = corr[bright].mean() - corr[dark].mean() if dark.any() and bright.any() else float("nan")
    noise = corr[dark].std() if dark.sum() > 1 else float("nan")
    return {"image": corr, "snr": float(contrast / noise) if noise > 0 else float("nan"), "contrast": float(contrast),
            "click_rate": clicks / N, "light": light}


def dose_limited_microscopy(dose_photons: float, transmission: float, detection_efficiency: float = 0.9,
                            squeezing_r: float = 0.0, twin_beam_efficiency: float = 0.9, snr_target: float = 5.0) -> dict:
    """Minimum detectable fractional transmission change at fixed dose and
    the dose reduction at equal SNR."""
    N = dose_photons * transmission * detection_efficiency
    eta = transmission * detection_efficiency
    var_coh = N
    var_sq = N * (eta * np.exp(-2 * squeezing_r) + 1 - eta)
    var_tb = 2 * N * (1 - twin_beam_efficiency * eta)
    dmin = {k: float(snr_target * np.sqrt(v) / N) for k, v in (("coherent", var_coh), ("squeezed", var_sq), ("twin_beam", var_tb))}
    dose_red = {k: float(v / var_coh) for k, v in (("squeezed", var_sq), ("twin_beam", var_tb))}
    return {"min_detectable_change": dmin, "dose_reduction_at_equal_snr": dose_red, "detected_photons": float(N),
            "note": "twin-beam differential detection carries the shot noise of two beams; it wins only when 1 − η_tb η < ½"}
