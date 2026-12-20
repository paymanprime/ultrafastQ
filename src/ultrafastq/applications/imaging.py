# SPDX-License-Identifier: MIT
"""Quantum imaging with correlated photon pairs.

* :func:`ghost_imaging` — correlation imaging: the signal photon
  interrogates an object and hits a *bucket* (no spatial resolution);
  the idler never touches the object but is position-resolved. The image
  is recovered from bucket–position coincidences,
  ``G(x) = <b · 1_x(idler)> - <b><1_x>`` — X-ray ghost imaging with SPDC
  pairs reduces dose on the sample.
* :func:`coincidence_imaging_snr` — SNR budget: sqrt(N)-scaling with pair
  number, background suppression by coincidence gating.
* :func:`xray_ghost_imaging_budget` — chains
  :func:`ultrafastq.xray_qo.xray_spdc_rates` into an acquisition-time
  estimate for a target SNR.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def ghost_imaging(
    object_mask: np.ndarray,
    n_pairs: int,
    psf_sigma_pixels: float = 0.0,
    background_rate: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """Simulate a ghost-imaging acquisition and reconstruct the object.

    Parameters
    ----------
    object_mask : numpy.ndarray
        1-D transmission profile T(x) in [0, 1] (the unknown).
    n_pairs : int
        Detected photon pairs.
    psf_sigma_pixels : float
        Position-correlation blur between signal and idler.
    background_rate : float
        Uncorrelated bucket-click probability per frame.

    Returns
    -------
    dict
        ``"image"`` — normalized reconstruction; ``"fidelity"`` — Pearson
        correlation with the true mask; ``"bucket_mean"``.
    """
    rng = rng or np.random.default_rng(7)
    T = np.clip(np.asarray(object_mask, dtype=float), 0.0, 1.0)
    npix = len(T)
    idler_x = rng.integers(0, npix, size=n_pairs)
    shift = (rng.normal(0.0, psf_sigma_pixels, size=n_pairs).round().astype(int)
             if psf_sigma_pixels > 0 else 0)
    signal_x = np.clip(idler_x + shift, 0, npix - 1)
    bucket = (rng.random(n_pairs) < T[signal_x]).astype(float)
    if background_rate > 0:
        bucket = np.maximum(bucket, (rng.random(n_pairs) < background_rate))
    counts = np.bincount(idler_x, minlength=npix).astype(float)
    coinc = np.bincount(idler_x, weights=bucket, minlength=npix)
    with np.errstate(invalid="ignore", divide="ignore"):
        G = np.where(counts > 0, coinc / np.maximum(counts, 1), 0.0)
    G = G - bucket.mean() * background_rate  # background pedestal removal
    img = (G - G.min()) / max(G.max() - G.min(), 1e-12)
    ref = (T - T.min()) / max(T.max() - T.min(), 1e-12)
    fid = float(np.corrcoef(img, ref)[0, 1])
    return {"image": img, "fidelity": fid, "bucket_mean": float(bucket.mean())}


def coincidence_imaging_snr(
    n_pairs: float, background: float = 0.0, contrast: float = 1.0
) -> float:
    """Per-pixel SNR ≈ contrast·√N_pairs/√(1 + B/N) — the √N law."""
    if n_pairs <= 0:
        return 0.0
    return float(contrast * np.sqrt(n_pairs) / np.sqrt(1.0 + background / n_pairs))


def xray_ghost_imaging_budget(
    target_snr: float,
    pump_photons_per_pulse: float,
    conversion_efficiency: float = 1e-12,
    rep_rate_hz: float = 120.0,
    n_pixels: int = 64,
    heralding_efficiency: float = 0.3,
) -> dict:
    """Acquisition budget for X-ray ghost imaging from SPDC pair rates.

    Chains the pair-rate model into pairs/pixel needed (SNR²), total
    pairs, pulses, and wall-clock time.

    Returns
    -------
    dict
        ``"pairs_per_pixel"``, ``"total_pairs"``, ``"n_pulses"``,
        ``"acquisition_seconds"``.
    """
    from ..xray_qo.nuclear import xray_spdc_rates

    rates = xray_spdc_rates(pump_photons_per_pulse,
                            conversion_efficiency=conversion_efficiency)
    pairs_per_pulse = rates["pairs_per_pulse"] * heralding_efficiency
    per_pixel = target_snr**2
    total = per_pixel * n_pixels
    n_pulses = total / max(pairs_per_pulse, 1e-300)
    return {
        "pairs_per_pixel": float(per_pixel),
        "total_pairs": float(total),
        "n_pulses": float(n_pulses),
        "acquisition_seconds": float(n_pulses / rep_rate_hz),
    }
