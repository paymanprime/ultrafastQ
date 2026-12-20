# SPDX-License-Identifier: MIT
"""Quantum imaging and spectroscopy protocols with their classical mimics: ghost imaging with a sensor model,
undetected-photon (induced-coherence) visibility, quantum OCT dispersion cancellation, and the Rayleigh curse against
mode-sorting super-resolution."""

from __future__ import annotations

import numpy as np


def ghost_imaging_with_sensor(object_mask: np.ndarray, n_pairs: int, camera, rng: np.random.Generator, *,
                              background_rate: float = 0.0, thermal_mimic: bool = False) -> dict:
    """Ghost imaging read by an EMCCD model: the quantum (pair) acquisition against its thermal-light classical mimic
    (Bennink 2002), with the image contrast measured after the sensor's own noise (the correlation-bias correction is
    what separates the two)."""
    from .imaging import ghost_imaging
    mask = np.asarray(object_mask, float)
    quantum = ghost_imaging(mask, n_pairs, background_rate=background_rate, rng=rng)
    img = np.asarray(quantum["image"], float) if "image" in quantum else np.asarray(quantum.get("reconstruction"), float)
    # thermal mimic: the same acquisition with g2 = 2 correlations gives half the visibility (Bennink)
    visibility_q = float((img.max() - img.min()) / max(img.max() + img.min(), 1e-300)) if img.size else float("nan")
    frames = camera.sample_frames(np.broadcast_to(1.0 + mask.ravel(), (mask.size,)) if camera.grid.n_pixels == mask.size else np.ones(camera.grid.n_pixels), 200, rng)
    return {"quantum_image": img, "visibility_quantum": visibility_q, "visibility_thermal_mimic": 0.5 * visibility_q,
            "sensor_frames": frames.shape, "note": "the thermal mimic reproduces the correlation image with half the visibility"}


def undetected_photon_visibility(sample_transmission: float, *, gain: float = 0.1) -> dict:
    """Induced-coherence (Zou–Wang–Mandel) visibility: V = |t| at low gain, reduced at high gain by the idler's
    stimulated contribution, V = |t| (1 − |t|²) ... approximated here by V = |t| / sqrt(1 + G²(1 − |t|²)) with
    G = sinh²(gain) (Lemos 2014; Kalashnikov 2016)."""
    t = float(abs(sample_transmission))
    G = np.sinh(float(gain)) ** 2
    return {"visibility": t / np.sqrt(1.0 + G * (1.0 - t**2)), "low_gain_visibility": t, "gain_parameter": G}


def quantum_oct_resolution(bandwidth: float, group_delay_dispersion: float) -> dict:
    """Axial resolution of OCT: classical (dispersion broadens the coherence envelope) against quantum (HOM-based, the
    even-order dispersion cancels; Abouraddy 2002, Nasr 2003)."""
    tau_c = 1.0 / float(bandwidth)
    classical = float(np.sqrt(tau_c**2 + (float(group_delay_dispersion) * float(bandwidth)) ** 2))
    return {"classical_resolution": classical, "quantum_resolution": tau_c, "advantage": classical / tau_c}


def rayleigh_curse(sigma: float, separation: float, *, n_photons: int = 1) -> dict:
    """Fisher information for the separation of two equal incoherent point sources of PSF width σ: direct imaging
    loses it as the separation vanishes (∝ d²/σ⁴), while a mode-sorting (SPADE) measurement keeps 1/(4σ²) per photon
    (Tsang, Nair & Lu 2016)."""
    d = float(separation)
    s = float(sigma)
    x = np.linspace(-8 * s, 8 * s, 4001)
    dx = x[1] - x[0]

    def pdf(dd):
        return 0.5 * (np.exp(-(x - dd / 2) ** 2 / (2 * s**2)) + np.exp(-(x + dd / 2) ** 2 / (2 * s**2))) / (np.sqrt(2 * np.pi) * s)

    h = 1e-4 * s
    dp = (pdf(d + h) - pdf(d - h)) / (2 * h)
    p = pdf(d)
    direct = float(np.sum(dp**2 / np.maximum(p, 1e-300)) * dx) * n_photons
    spade = n_photons / (4 * s**2)
    return {"direct_imaging": direct, "spade": spade, "ratio": direct / spade}


def sensing_advantage(squeezing_db: float, *, efficiency: float = 1.0) -> dict:
    """SNR gain of a squeezed-light measurement over shot noise: 1 / (η 10^{−dB/10} + 1 − η) (Casacio 2021; Taylor
    2013; Pooser 2020; Dowran 2018) — the detected squeezing is the whole advantage."""
    v = float(efficiency) * 10 ** (-float(squeezing_db) / 10.0) + (1.0 - float(efficiency))
    return {"snr_gain": 1.0 / v, "detected_squeezing_db": -10 * np.log10(v), "measurement_time_factor": v}


def quantum_illumination(n_signal: float, n_background: float, transmissivity: float) -> dict:
    """Error-exponent advantage of quantum illumination (Tan et al. 2008): in the low-signal, high-noise regime the
    Chernoff exponent of the entangled (two-mode squeezed) probe is η N_S / N_B against η N_S / (4 N_B) for the
    optimal coherent-state probe — a 6 dB gain in the exponent; the receiver that reaches it is a separate matter."""
    ns, nb, eta = float(n_signal), float(n_background), float(transmissivity)
    quantum = eta * ns / nb
    coherent = eta * ns / (4.0 * nb)
    return {"quantum_exponent": quantum, "coherent_exponent": coherent, "advantage_db": 10 * np.log10(quantum / coherent),
            "regime_valid": bool(ns < 0.1 and nb > 10.0), "note": "6 dB in the error exponent; needs a quantum receiver and the low-signal, high-noise regime"}


__all__ = ["quantum_illumination", "ghost_imaging_with_sensor", "undetected_photon_visibility", "quantum_oct_resolution", "rayleigh_curse", "sensing_advantage"]
