# SPDX-License-Identifier: MIT
"""SU(1,1) / nonlinear-interferometer metrology.

The parametric-amplifier interferometer (Yurke, McCall & Klauder,
PRA 33, 4033 (1986), peer-reviewed): OPA1 (two-mode squeezer, gain r₁)
→ phase φ on the internal signal/idler → OPA2 (gain r₂ = k·r₁,
de-amplifying orientation) → direct detection of the total photon
number. Everything here is computed EXACTLY from the library's
multimode Gaussian machinery (two-mode squeezers, rotations, loss
channels, photon-number covariance).

Key physics implemented and anchored:

* Ideal unseeded dark fringe: ``(Δφ)² = 1/(⟨N⟩(⟨N⟩+2))`` with the
  phase-sensing photon number ``⟨N⟩ = 2 sinh²r₁`` — the Heisenberg
  scaling 1/⟨N⟩ for large ⟨N⟩, below the shot-noise limit
  ``Δφ_SNL = 1/√⟨N⟩``.
* SNR / signal amplification of the second amplifier:
  ``(G + g)² = e^{2r}`` with G = cosh r, g = sinh r.
* DETECTION-loss tolerance by gain unbalancing (Manceau, Leuchs,
  Khalili & Chekhova, PRL 119, 223604 (2017), peer-reviewed): with
  r₂ > r₁ the phase signal is amplified above the detection noise
  BEFORE the lossy detector — supersensitivity survives detection
  losses as high as 80% (their headline: 2.3 dB below shot noise with
  the second gain twice the first). Corroborated by Frascella et al.,
  npj Quantum Inf. 7, 72 (2021): ~3 dB below SNL at 50% loss, tolerant
  to ~87%.
* INTERNAL loss (between the OPAs) is NOT protected — it damages the
  quantum correlations before re-amplification.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..gaussian_multimode import (
    MultimodeGaussianState,
    intensity_covariance,
    phase_symplectic,
    two_mode_squeezer_symplectic,
)


def su11_state(
    r1: float,
    phi: float,
    unbalance: float = 1.0,
    eta_internal: float = 1.0,
    eta_detection: float = 1.0,
) -> MultimodeGaussianState:
    """Full SU(1,1) chain: TMS(r₁) → internal loss → phase φ →
    TMS(−k·r₁) → detection loss. Returns the two-mode Gaussian state
    hitting the detectors."""
    st = MultimodeGaussianState.vacuum(2)
    st = st.apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, r1))
    if eta_internal < 1.0:
        st = st.loss([eta_internal, eta_internal])
    st = st.apply_symplectic(phase_symplectic([phi, 0.0]))
    st = st.apply_symplectic(
        two_mode_squeezer_symplectic(2, 0, 1, -unbalance * r1))
    if eta_detection < 1.0:
        st = st.loss([eta_detection, eta_detection])
    return st


def _n_total_stats(st: MultimodeGaussianState) -> tuple[float, float]:
    nbar = float(np.sum(st.mean_photon_numbers()))
    cov_n = intensity_covariance(st)          # includes shot noise
    return nbar, float(np.sum(cov_n))


def phase_sensitivity(
    r1: float,
    unbalance: float = 1.0,
    eta_internal: float = 1.0,
    eta_detection: float = 1.0,
    phis: Optional[np.ndarray] = None,
    dphi: float = 1e-4,
    dark_counts: float = 0.0,
    electronic_noise_var: float = 0.0,
) -> dict:
    """Optimal phase sensitivity of the SU(1,1) interferometer.

    Error propagation on direct total-photon detection:
    ``Δφ(φ) = √Var(N_out) / |d⟨N_out⟩/dφ|``, scanned over the working
    point. Detector realism: ``dark_counts`` (mean Poissonian dark
    counts per detector per shot; two detectors → Var += 2ν) and
    ``electronic_noise_var`` add φ-independent noise floors that
    degrade the readout without touching the signal slope. Compared against the shot-noise limit ``1/√⟨N⟩`` and the
    Heisenberg dark-fringe law ``1/√(⟨N⟩(⟨N⟩+2))`` of the SAME
    phase-sensing photon number ⟨N⟩ = 2 sinh²r₁.

    Returns
    -------
    dict
        ``"delta_phi"`` (optimal), ``"phi_opt"``, ``"n_phase_sensing"``,
        ``"snl"``, ``"heisenberg"``, ``"db_below_snl"``
        (10 log₁₀[(Δφ_SNL/Δφ)²]; positive ⇒ supersensitive),
        ``"sub_shot_noise"``, and the full ``"curve"`` (φ, Δφ).
    """
    if phis is None:
        phis = np.concatenate([np.logspace(-3.5, -0.5, 40),
                               np.linspace(0.4, np.pi - 0.05, 40)])
    phis = np.asarray(phis, dtype=float)

    def dphi_at(phi):
        n_p, _ = _n_total_stats(su11_state(r1, phi + dphi, unbalance,
                                           eta_internal, eta_detection))
        n_m, _ = _n_total_stats(su11_state(r1, phi - dphi, unbalance,
                                           eta_internal, eta_detection))
        _, var = _n_total_stats(su11_state(r1, phi, unbalance,
                                           eta_internal, eta_detection))
        var += 2.0 * dark_counts + electronic_noise_var
        slope = (n_p - n_m) / (2 * dphi)
        if abs(slope) < 1e-14:
            return np.inf
        return float(np.sqrt(max(var, 0.0)) / abs(slope))

    curve = np.array([dphi_at(p) for p in phis])
    i = int(np.argmin(curve))
    n_ps = 2.0 * np.sinh(r1) ** 2
    snl = 1.0 / np.sqrt(n_ps)
    best = float(curve[i])
    return {
        "delta_phi": best,
        "phi_opt": float(phis[i]),
        "n_phase_sensing": float(n_ps),
        "snl": float(snl),
        "heisenberg": float(1.0 / np.sqrt(n_ps * (n_ps + 2.0))),
        "db_below_snl": float(10.0 * np.log10((snl / best) ** 2)),
        "sub_shot_noise": bool(best < snl),
        "curve": (phis, curve),
    }


def snr_enhancement(r: float) -> dict:
    """Signal amplification of a parametric amplifier:
    ``(G + g)² = e^{2r}``, G = cosh r, g = sinh r — the factor by which
    the second OPA lifts the phase signal above detection noise."""
    G, g = np.cosh(r), np.sinh(r)
    return {
        "G": float(G),
        "g": float(g),
        "enhancement": float((G + g) ** 2),
        "enhancement_exact_e2r": float(np.exp(2.0 * r)),
    }


def heisenberg_limit(n_phase_sensing: float) -> dict:
    """Dark-fringe limits for ⟨N⟩ phase-sensing photons:
    ``(Δφ)² = 1/(⟨N⟩(⟨N⟩+2))`` (exact) → 1/⟨N⟩ (Heisenberg asymptote),
    vs the shot-noise limit 1/√⟨N⟩."""
    N = float(n_phase_sensing)
    return {
        "delta_phi_exact": float(1.0 / np.sqrt(N * (N + 2.0))),
        "delta_phi_heisenberg": float(1.0 / N),
        "snl": float(1.0 / np.sqrt(N)),
    }


def loss_tolerance_curve(
    r1: float,
    unbalance: float = 2.0,
    detection_losses: Optional[np.ndarray] = None,
    eta_internal: float = 1.0,
) -> dict:
    """Supersensitivity vs DETECTION loss (the Manceau/Frascella plot).

    Returns Δφ and dB-below-SNL across detection losses, plus the
    maximum tolerable loss (where supersensitivity is lost). With
    balanced gain (k = 1) the dark-fringe output is vacuum, which loss
    does not change, and the phase variance grows by ``(1 + η)/(2η)`` at
    detection efficiency η: at r₁ = 1, 6.8 dB falls to 2.0 dB at 80 %
    loss and the advantage is lost at 88 %. Unbalanced gain (k > 1)
    recovers most of the remaining decibels (5.2 dB at 80 % loss with
    k = 2); internal loss is never protected.
    """
    if detection_losses is None:
        detection_losses = np.linspace(0.0, 0.95, 20)
    losses = np.asarray(detection_losses, dtype=float)
    dphis, dbs = [], []
    for L in losses:
        out = phase_sensitivity(r1, unbalance=unbalance,
                                eta_internal=eta_internal,
                                eta_detection=1.0 - L)
        dphis.append(out["delta_phi"])
        dbs.append(out["db_below_snl"])
    dphis, dbs = np.array(dphis), np.array(dbs)
    tol = losses[dbs > 0.0]
    return {
        "detection_losses": losses,
        "delta_phi": dphis,
        "db_below_snl": dbs,
        "max_tolerable_loss": float(tol.max()) if len(tol) else 0.0,
    }
