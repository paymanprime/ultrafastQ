# SPDX-License-Identifier: MIT
"""Strong-field pair generation (SFPG): entangled XUV photon pairs.

After Sloan, Gorlach, Even Tzur, Rivera, Cohen, Kaminer & Soljačić,
Nat. Photon. 19, 751 (2025): a strongly driven medium converts q pump photons into a frequency-entangled
photon pair with

``ω_s + ω_i = q ω₀``,

generalizing SPDC (q = 1) to arbitrarily high orders with broad, tunable
XUV bandwidth — "thousands of entangled pairs per shot" over the plateau.

The compact model here builds the joint spectral amplitude (JSA)

``JSA(ω_s, ω_i) = A(ω_s) A(ω_i) · pump_q(ω_s + ω_i − q ω₀) · φ_pm``,

with the single-photon plateau amplitude A(ω) taken from any harmonic
spectrum (default: flat plateau with cutoff), the q-photon pump envelope
of width √q·σ_pump, and an optional phase-matching sinc.  From the JSA:
pair rates, the frequency anti-correlation ridge, Schmidt decomposition
(entanglement entropy and Schmidt number), and heralded single-photon
purity — the design quantities for XUV biphoton experiments.

Analytic anchors: q = 1 recovers the SPDC energy ridge exactly; a
separable (product) JSA gives Schmidt number 1 and heralded purity 1; the
narrow-pump limit maximizes frequency entanglement (Schmidt number grows
as plateau width / pump width).
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np


def sfpg_jsa(
    omega_s: np.ndarray,
    omega_i: np.ndarray,
    q: int,
    omega0: float,
    pump_sigma: float,
    plateau_amp: Optional[Callable[[np.ndarray], np.ndarray]] = None,
    plateau_cutoff: Optional[float] = None,
    pm_length: float = 0.0,
) -> np.ndarray:
    """Joint spectral amplitude of the q-photon pair-generation process.

    Parameters
    ----------
    omega_s, omega_i : numpy.ndarray
        Signal/idler frequency grids (a.u.).
    q : int
        Pump-photon order (q = 1 is SPDC).
    omega0 : float
        Pump carrier frequency (a.u.).
    pump_sigma : float
        Single-pump-photon spectral width; the q-photon envelope width is
        ``√q σ`` (Gaussian convolution of q pump photons).
    plateau_amp : callable, optional
        Single-photon spectral amplitude A(ω); default: flat plateau up to
        ``plateau_cutoff`` (or 1.2·qω₀/2) with smooth exponential edge.
    pm_length : float
        Phase-matching parameter; 0 disables the sinc factor.

    Returns
    -------
    numpy.ndarray, shape (len(omega_i), len(omega_s))
        Normalized JSA (∑|JSA|² dω dω = 1), with rows = idler frequencies and columns = signal frequencies: pass
        ``indexing="idler_signal"`` to :func:`ultrafastq.modes.temporal_schmidt_modes`, whose default is rows = signal.
    """
    if q < 1:
        raise ValueError("q must be >= 1")
    Ws, Wi = np.meshgrid(omega_s, omega_i)
    sigma_q = np.sqrt(q) * pump_sigma
    pump = np.exp(-((Ws + Wi - q * omega0) ** 2) / (4.0 * sigma_q**2))

    if plateau_amp is None:
        cut = plateau_cutoff if plateau_cutoff is not None else 0.6 * q * omega0

        def plateau_amp(w):
            return np.where(w <= cut, 1.0, np.exp(-(w - cut) / (0.05 * cut)))

    amp = plateau_amp(Ws) * plateau_amp(Wi)
    jsa = pump * amp
    if pm_length > 0:
        dk = (Ws - Wi) * pm_length
        jsa = jsa * np.sinc(dk / np.pi)
    dws = omega_s[1] - omega_s[0]
    dwi = omega_i[1] - omega_i[0]
    norm = np.sqrt(np.sum(np.abs(jsa) ** 2) * dws * dwi)
    return jsa / norm if norm > 0 else jsa


def sfpg_schmidt_analysis(jsa: np.ndarray) -> dict:
    """Schmidt decomposition of a JSA: entanglement diagnostics.

    Returns
    -------
    dict
        ``"schmidt_number"`` K = 1/Σλ² (λ normalized Schmidt weights);
        ``"entropy_bits"`` — entanglement entropy −Σλ log₂ λ;
        ``"heralded_purity"`` — purity of the heralded single photon,
        = 1/K; ``"weights"``.
    """
    U, s, Vt = np.linalg.svd(jsa)
    lam = s**2
    lam = lam / lam.sum()
    K = 1.0 / np.sum(lam**2)
    ent = float(-np.sum(lam[lam > 1e-15] * np.log2(lam[lam > 1e-15])))
    return {
        "schmidt_number": float(K),
        "entropy_bits": ent,
        "heralded_purity": float(1.0 / K),
        "weights": lam,
    }


def sfpg_pair_rate(
    q: int,
    pump_intensity: float,
    base_efficiency: float = 1e-6,
    saturation_order: float = 0.5,
) -> dict:
    """Pair rate scaling with pump order and intensity.

    In the strong-field (non-perturbative) regime the pair yield follows
    the plateau physics rather than the perturbative I^q law: the model
    interpolates ``R ∝ η₀ I^{q·s}`` with the saturation exponent s < 1
    (s = 1 recovers perturbative q-photon scaling; the plateau's
    intensity-insensitivity corresponds to small s).  With the paper's
    "thousands of pairs per shot" as the normalization anchor at
    I = 1 (scaled units), ``base_efficiency`` sets the absolute scale.

    Returns
    -------
    dict
        ``"pairs_per_shot"``, ``"scaling_exponent"``.
    """
    if q < 1:
        raise ValueError("q must be >= 1")
    expo = q * saturation_order
    return {
        "pairs_per_shot": float(base_efficiency * pump_intensity**expo * 1e9),
        "scaling_exponent": float(expo),
    }


def sfpg_energy_ridge(jsa: np.ndarray, omega_s: np.ndarray,
                      omega_i: np.ndarray) -> dict:
    """Locate the frequency anti-correlation ridge of the JSA.

    Returns the mean and standard deviation of ``ω_s + ω_i`` weighted by
    |JSA|² — the energy-conservation observable.  It equals q ω₀ ± √q σ_pump
    only when the plateau amplitude is flat across the ridge: the default
    plateau of :func:`sfpg_jsa` falls off above 1.2 q ω₀/2, which cuts the
    ridge's high-energy end, so that q = 10, σ_pump = 0.3 ω₀ give
    9.61 ± 0.87 ω₀ (the JSA's maximum stays at q ω₀).
    """
    Ws, Wi = np.meshgrid(omega_s, omega_i)
    w2 = np.abs(jsa) ** 2
    tot = Ws + Wi
    mean = float(np.sum(tot * w2) / np.sum(w2))
    var = float(np.sum((tot - mean) ** 2 * w2) / np.sum(w2))
    return {"sum_mean": mean, "sum_std": float(np.sqrt(var))}
