# SPDX-License-Identifier: MIT
"""Experiment design and measurement schemes for extreme quantum optics.

The measurement-side protocols that connect quantum-optical theory to
detector signals.

* :func:`rabbitt_sidebands` — RABBITT two-photon interference sidebands
  with a quantum-optical field treatment: sideband oscillation
  ``S_2q(τ) = A + B cos(2ω_IR τ − Δφ_atomic − Δφ_XUV)``; the classical
  limit reproduces the standard beating, and driver phase noise (from a
  non-coherent IR probe) degrades the visibility in a statistics-dependent
  way.
* :func:`xuv_homodyne_trace` — XUV homodyne detection forward model:
  quadrature distributions vs local-oscillator phase for any native or
  Gaussian harmonic state; squeezing shows as sub-vacuum variance at the
  right phase (the attosecond quantum-noise access of the newest
  proposals).
* :func:`schmidt_mode_decomposition` — Schmidt/JSI analysis of multimode
  harmonic correlations from shot-to-shot intensity covariance matrices
  (the Theidel-type tripartite analysis): returns Schmidt modes, number,
  and the Cauchy–Schwarz cross-correlation witness.
* :func:`cauchy_schwarz_witness` — the classical bound
  ``g⁽²⁾_cross ≤ √(g⁽²⁾₁ g⁽²⁾₂)``; violation certifies non-classical
  cross-correlations between harmonic modes.

Pure NumPy throughout; QuTiP states can enter through :mod:`ultrafastq.qutip_bridge` conversions.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np

from ..qed.conditioning import CoherentSuperposition
from ..states.core import GaussianState

# ---------------------------------------------------------------------------
# Quantum RABBITT
# ---------------------------------------------------------------------------

def rabbitt_sidebands(
    delays: np.ndarray,
    omega_ir: float,
    atomic_phase: float = 0.0,
    xuv_phase_difference: float = 0.0,
    ir_phase_noise_std: float = 0.0,
    amplitude_ratio: float = 1.0,
    n_noise_samples: int = 400,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """RABBITT sideband signal with quantum-optical IR-probe statistics.

    The sideband between harmonics q−1 and q+1 arises from interfering
    absorption/emission pathways:

    ``S(τ) = |a₊ e^{iω_IR τ} + a₋ e^{−iω_IR τ+iΔφ}|²
    = A + B cos(2 ω_IR τ − Δφ_atomic − Δφ_XUV)``.

    A quantum IR probe with phase uncertainty (e.g. thermal or
    phase-diffused light rather than a coherent state) randomizes the
    pathway phase shot-to-shot, reducing the beating visibility — the
    quantum-optical reformulation's operational content: RABBITT visibility
    is a g⁽¹⁾-type coherence meter of the probe.

    Parameters
    ----------
    delays : numpy.ndarray
        XUV–IR delays (a.u.).
    omega_ir : float
        IR frequency (a.u.); beating at 2ω_IR.
    atomic_phase : float
        Two-photon atomic phase difference Δφ_atomic (radians) — the
        attosecond observable.
    xuv_phase_difference : float
        Phase difference of the two neighboring harmonics.
    ir_phase_noise_std : float
        Shot-to-shot IR phase standard deviation (radians); 0 = coherent
        probe, ≫ 1 = fully dephased.
    amplitude_ratio : float
        |a₋/a₊| pathway imbalance.
    n_noise_samples : int
        Monte-Carlo shots for the phase-noise average.

    Returns
    -------
    dict
        ``"signal"`` — delay trace; ``"visibility"`` — fitted contrast
        B/A; ``"extracted_phase"`` — the phase of the 2ω_IR component
        (equals Δφ_atomic + Δφ_XUV for a coherent probe);
        ``"visibility_coherent"`` — the zero-noise reference;
        ``"signal_coherent"`` — the zero-noise trace itself.
    """
    rng = rng or np.random.default_rng(0)
    total_phase = atomic_phase + xuv_phase_difference
    a_p, a_m = 1.0, amplitude_ratio

    def trace(phase_offsets: np.ndarray) -> np.ndarray:
        # each shot: pathways acquire the probe phase coherently (+φ, −φ)
        s = np.zeros_like(delays)
        for ph in phase_offsets:
            arg = 2.0 * (omega_ir * delays + ph) - total_phase
            s += a_p**2 + a_m**2 + 2 * a_p * a_m * np.cos(arg)
        return s / len(phase_offsets)

    S = trace(rng.normal(0.0, ir_phase_noise_std, n_noise_samples))
    S_coh = trace(np.zeros(1))

    def fit(sig: np.ndarray) -> tuple[float, float]:
        c = np.cos(2 * omega_ir * delays)
        s = np.sin(2 * omega_ir * delays)
        A = np.stack([np.ones_like(delays), c, s], axis=1)
        coef, *_ = np.linalg.lstsq(A, sig, rcond=None)
        amp = np.hypot(coef[1], coef[2])
        phase = np.arctan2(coef[2], coef[1])
        return amp / coef[0], phase

    vis, phase = fit(S)
    vis_c, _ = fit(S_coh)
    return {
        "signal": S,
        "visibility": float(vis),
        "extracted_phase": float(phase),
        "visibility_coherent": float(vis_c),
        "signal_coherent": S_coh,
    }


# ---------------------------------------------------------------------------
# XUV homodyne forward model
# ---------------------------------------------------------------------------

def xuv_homodyne_trace(
    state: Union[GaussianState, CoherentSuperposition],
    lo_phases: np.ndarray,
    detection_efficiency: float = 1.0,
) -> dict:
    """Quadrature variance vs local-oscillator phase for an XUV mode.

    The forward model of XUV homodyne proposals: mixing the harmonic mode
    with a phase-controlled local oscillator and recording quadrature
    statistics.  Detection loss η mixes in vacuum:
    ``Var_meas = η Var + (1−η)/2``.

    Returns
    -------
    dict
        ``"variances"`` — Var X(θ) per LO phase; ``"squeezing_db"`` —
        best squeezing after loss; ``"phase_of_min"``.
    """
    from ..measure.schemes import homodyne_distribution

    variances = []
    for th in lo_phases:
        if isinstance(state, GaussianState):
            v = np.array([np.cos(th), np.sin(th)])
            var = float(v @ state.cov @ v)
        else:
            x, P = homodyne_distribution(state, theta=th)
            m = np.trapezoid(x * P, x)
            var = float(np.trapezoid((x - m) ** 2 * P, x))
        variances.append(
            detection_efficiency * var + (1.0 - detection_efficiency) * 0.5
        )
    variances = np.array(variances)
    i_min = int(np.argmin(variances))
    return {
        "variances": variances,
        "squeezing_db": float(-10.0 * np.log10(2.0 * variances[i_min])),
        "phase_of_min": float(lo_phases[i_min]),
    }


# ---------------------------------------------------------------------------
# Schmidt-mode / JSI analysis of multimode harmonic correlations
# ---------------------------------------------------------------------------

def schmidt_mode_decomposition(
    covariance: np.ndarray,
) -> dict:
    """Schmidt analysis of a shot-to-shot harmonic intensity covariance.

    Given the measured covariance matrix ``C_ij = ⟨δI_i δI_j⟩`` between
    harmonic channels (the Theidel-type multi-channel record), the
    normalized correlation kernel is SVD-decomposed into Schmidt modes:

    ``C̃ = Σ_k λ_k u_k v_k†``,  Schmidt number ``K = (Σλ)² / Σλ²``.

    K = 1 signals a single collective mode (one squeezed supermode);
    K > 1 quantifies genuine multimode structure.

    Parameters
    ----------
    covariance : numpy.ndarray
        Symmetric intensity covariance matrix between channels.

    Returns
    -------
    dict
        ``"schmidt_number"``, ``"weights"`` (normalized λ_k), and
        ``"modes"`` (columns = supermode coefficients).
    """
    C = np.asarray(covariance, dtype=float)
    if not np.allclose(C, C.T, atol=1e-10):
        raise ValueError("covariance matrix must be symmetric")
    # normalize to correlation kernel to remove per-channel gain;
    # |diag| handles sub-shot-noise (negative excess-variance) channels
    d = np.sqrt(np.clip(np.abs(np.diag(C)), 1e-300, None))
    K = C / np.outer(d, d)
    U, s, Vt = np.linalg.svd(K)
    s = np.clip(s, 0.0, None)
    if s.max() <= 0:
        return {"schmidt_number": float("nan"), "weights": s, "modes": U}
    s_n = s / s.max()  # K is scale-invariant; guard against overflow
    lam = s / s.sum()
    schmidt = float((s_n.sum()) ** 2 / np.sum(s_n**2))
    return {"schmidt_number": schmidt, "weights": lam, "modes": U}


def cauchy_schwarz_witness(
    g2_11: float, g2_22: float, g2_12: float,
    se_11: Optional[float] = None, se_22: Optional[float] = None, se_12: Optional[float] = None,
    z_min: float = 3.0, rel_tol: float = 1e-9, cov: Optional[np.ndarray] = None,
) -> dict:
    """Cauchy–Schwarz cross-correlation witness.

    Classical fields obey ``g⁽²⁾₁₂ ≤ √(g⁽²⁾₁₁ g⁽²⁾₂₂)``.  The witness reports
    the signed ``margin = g₁₂ − √(g₁₁g₂₂)`` and the ratio.  Without standard
    errors, ``violated`` requires the margin to exceed a round-off tolerance
    (``rel_tol`` relative), so that modes sharing one squeezed supermode,
    which sit exactly at the boundary, are not reported as violating.  With
    standard errors the margin's uncertainty follows by the delta method
    and ``violated`` requires ``z = margin/SE ≥ z_min`` (default 3σ).

    The three correlation functions are estimated from the same shots, so
    their errors are correlated; ``cov`` (a 3x3 covariance of
    ``(g2_11, g2_22, g2_12)`` in that order) propagates them exactly through
    the same gradient, and without it the three are treated as independent,
    which is the conservative choice only when the correlations are positive.
    For measured data the reference route is
    :func:`ultrafastq.analysis.cross_g2_estimate`, which resamples the shot
    pairs jointly and reports a percentile interval of the ratio.

    Returns
    -------
    dict
        ``"ratio"``, ``"margin"``, ``"classical_bound"``, ``"violated"``,
        ``"tolerance"``; with errors also ``"margin_se"``, ``"z"`` and
        ``"errors_correlated"``.
    """
    bound = float(np.sqrt(max(g2_11 * g2_22, 0.0)))
    margin = float(g2_12 - bound)
    tol = float(rel_tol * max(1.0, abs(g2_12), bound))
    out = {"ratio": float(g2_12 / bound) if bound > 0 else float("inf"), "margin": margin,
           "classical_bound": bound, "tolerance": tol}
    if (se_11 is not None and se_22 is not None and se_12 is not None or cov is not None) and bound > 0:
        d11 = -0.5 * g2_22 / bound            # d margin / d g2_11
        d22 = -0.5 * g2_11 / bound
        grad = np.array([d11, d22, 1.0])
        if cov is not None:
            C = np.asarray(cov, dtype=float)
            if C.shape != (3, 3):
                raise ValueError("cov must be the 3x3 covariance of (g2_11, g2_22, g2_12)")
            var = float(grad @ C @ grad)
        else:
            var = float((d11 * se_11) ** 2 + (d22 * se_22) ** 2 + se_12**2)
        se = float(np.sqrt(max(var, 0.0)))
        out["errors_correlated"] = cov is not None
        out["margin_se"] = se
        out["z"] = float(margin / se) if se > 0 else float("inf")
        out["violated"] = bool(out["z"] >= z_min)
    else:
        out["violated"] = bool(margin > tol)
    return out
