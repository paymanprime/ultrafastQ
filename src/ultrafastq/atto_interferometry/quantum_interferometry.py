# SPDX-License-Identifier: MIT
"""Attosecond quantum-optical interferometry.

Interferometric attosecond observables where the QUANTUM state of the
fields matters, built on the field's converged paradigm (2024–2026): a
two-color driver in which one component carries quantum fluctuations,
with the interferometric signal computed as a phase-space (Husimi-Q)
ensemble average of otherwise-classical trajectories.

* :func:`quantum_rabbitt_sidebands` — quantized-field RABBITT: sideband
  contrast is the normalized FIRST-ORDER cross-coherence
  ``g¹_{q,q+2}`` of the two harmonic modes (density-matrix TDPT picture,
  Dubois et al., arXiv:2606.13447, PREPRINT) times the two-path factor of
  their intensities, ``2√(n̄_q n̄_{q+2})/(n̄_q + n̄_{q+2})`` for equal
  matrix elements. Coherent harmonics recover the library's classical
  :func:`ultrafastq.expdesign.rabbitt_sidebands` exactly, unequal
  amplitudes included; independent thermal harmonics carry no
  first-order coherence and the sidebands vanish.
* :func:`harmonic_quantum_state` — the ω/2ω AQI model (Rivera-Dean,
  Petrovic, Lewenstein & Stammer, arXiv:2511.01097, Rep. Prog. Phys. (2026)): a weak
  displaced-squeezed 2ω field perturbs the semiclassical action
  σ = σ_x + iσ_y; odd harmonics ∝ cos σ stay quasi-coherent (g² ≈ 1),
  even harmonics ∝ sin σ ≈ σ inherit the 2ω statistics (g² > 2), and
  the quadrature asymmetry is squeezing-LIKE only — the state is a
  classical mixture and the minimum variance NEVER falls below the
  vacuum 1/2 (flagged in outputs).
* :func:`four_family_interferometer` — the ω–ω/2 temporal four-slit
  (Even Tzur et al., arXiv:2502.09427 / arXiv:2511.18362, PREPRINTS):
  families 2N+1, 2N, 2N±½ with intensities |cos σ₁ ± cos σ₂|²,
  |i sin σ₁ ± sin σ₂|²; the BSV single-quadrature statistics give the
  exact M-mode laws ``g²_half = 1 + 2/M`` (=3 single-mode; measured 2.3
  ↔ M_eff ≈ 1.5) and ``g²_even = (M+4)(M+6)/(M(M+2))`` (=35/3
  single-mode; measured 4.8 ↔ M_eff ≈ 2.6), and the mean intensity of
  the half-integer family, the variance of the BSV quadrature at the
  two-color phase, is π-periodic in that phase (the half-cycle /
  "400 nm" periodicity) with contrast tanh 2r.
* :func:`attosecond_quantum_tomography` — AQT / internal homodyne: the
  two-color phase plays the local-oscillator role; per-phase quadrature
  records are reconstructed with the library's ML tomography. FLAG: the
  LO is not independent of the probed state, so this is a
  basis-dependent reconstruction, not genuine QST
  (``genuine_squeezing`` is always reported alongside).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ..gaussian_multimode import MultimodeGaussianState
from ..gaussian_multimode.harmonics import _complex_moments

# ---------------------------------------------------------------------------
# quantized-field RABBITT
# ---------------------------------------------------------------------------

def quantum_rabbitt_sidebands(
    delays: np.ndarray,
    omega_ir: float,
    state: MultimodeGaussianState,
    mode_pair: tuple[int, int] = (0, 1),
    atomic_phase: float = 0.0,
    envelope_sigma: float = 0.0,
    path_amplitudes: tuple[complex, complex] = (1.0, 1.0),
) -> dict:
    """RABBITT sidebands with quantized harmonic fields.

    The sideband between the harmonics q and q' = q + 2 is reached from q by absorbing an IR photon and from q' by
    emitting one, with the two-photon amplitudes ``M_q a_q`` and ``M_q' a_q'`` (``path_amplitudes = (M_q, M_q')``, 1
    and 1 by default; the IR field is classical here). Its signal is

    ``S(τ) ∝ |M_q|² n̄_q + |M_q'|² n̄_q' + 2 Re[M_q* M_q' ⟨a_q† a_q'⟩ e^{−i(2ω_IR τ − φ_at)}]``,

    so that, normalized to its mean, ``S(τ) = 1 + V cos(2ω_IR τ − φ_at − arg(M_q* M_q' ⟨a_q† a_q'⟩))`` with the
    visibility

    ``V = 2|M_q M_q' ⟨a_q† a_q'⟩| / (|M_q|² n̄_q + |M_q'|² n̄_q') = |g¹| · 2|M_q M_q'|√(n̄_q n̄_q') / (|M_q|² n̄_q + |M_q'|² n̄_q')``.

    ``g¹ = ⟨a_q† a_q'⟩ / √(n̄_q n̄_q') = (⟨δa_q†δa_q'⟩ + ᾱ_q* ᾱ_q') / √(n̄_q n̄_q')`` is the normalized first-order
    cross-coherence of the two harmonic modes: photon statistics enter the interferogram through it (Dubois et al.
    framework, PREPRINT). The second factor (``"intensity_balance"``) is the classical two-path factor of unequal
    pathways; it is 1 when the two pathways have equal rates, ``|M_q|² n̄_q = |M_q'|² n̄_q'``, and only then is the
    contrast ``|g¹|``. ``envelope_sigma`` (an IR phase spread, radians) multiplies the contrast by
    ``exp(−2σ²)``.

    Anchors: equal-phase coherent modes of equal intensity → |g¹| = 1, contrast 1 and the classical
    :func:`ultrafastq.expdesign.rabbitt_sidebands` phase; coherent modes of amplitudes α_q, α_q' → |g¹| = 1 and the
    classical visibility ``2|α_q α_q'|/(|α_q|² + |α_q'|²)`` (``rabbitt_sidebands(amplitude_ratio=|α_q'/α_q|)``);
    independent thermal modes → g¹ = 0, no oscillation; at equal intensities the contrast is linear in |g¹|.

    Returns
    -------
    dict
        ``"signal"`` (normalized to its mean), ``"contrast"`` (the visibility V, with the factor of
        ``envelope_sigma``), ``"g1_cross"`` (complex), ``"intensity_balance"`` (the two-path factor above; 0 for a
        pair without photons), ``"mean_photons"`` (n̄_q, n̄_q'), ``"extracted_phase"`` (lstsq, classical-pipeline
        compatible).
    """
    i, j = mode_pair
    alph, m, _s = _complex_moments(state)
    nbar = state.mean_photon_numbers()
    g1 = (m[i, j] + np.conj(alph[i]) * alph[j]) \
        / max(np.sqrt(nbar[i] * nbar[j]), 1e-300)
    m_i, m_j = (complex(x) for x in path_amplitudes)
    rate = abs(m_i) ** 2 * float(nbar[i]) + abs(m_j) ** 2 * float(nbar[j])
    balance = float(2.0 * abs(m_i * m_j) * np.sqrt(nbar[i] * nbar[j]) / rate) if rate > 0 else 0.0
    vis_cl = float(np.exp(-2.0 * envelope_sigma**2))
    contrast = vis_cl * abs(g1) * balance
    phase = atomic_phase + np.angle(g1) + (np.angle(np.conj(m_i) * m_j) if abs(m_i * m_j) > 0 else 0.0)
    tau = np.asarray(delays, dtype=float)
    signal = 1.0 + contrast * np.cos(2.0 * omega_ir * tau - phase)

    # lstsq phase extraction (same convention as the classical module)
    M_ls = np.column_stack([np.cos(2 * omega_ir * tau),
                            np.sin(2 * omega_ir * tau),
                            np.ones_like(tau)])
    c, s, _ = np.linalg.lstsq(M_ls, signal, rcond=None)[0]
    return {
        "signal": signal,
        "contrast": float(contrast),
        "g1_cross": complex(g1),
        "intensity_balance": balance,
        "mean_photons": (float(nbar[i]), float(nbar[j])),
        "extracted_phase": float(np.arctan2(s, c)),
    }


# ---------------------------------------------------------------------------
# the omega/2-omega AQI harmonic state
# ---------------------------------------------------------------------------

def harmonic_quantum_state(
    sigma_x0: float = 0.7,
    sigma_y0: float = 0.15,
    epsilon_mean: complex = 0.0,
    squeeze_r: float = 0.8,
    squeeze_phi: float = 0.0,
    action_coupling: float = 0.05,
    n_samples: int = 40000,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """ω/2ω harmonic photon statistics from the Husimi-Q action ensemble.

    Each phase-space sample ε of the weak 2ω displaced-squeezed field
    (Husimi covariance = state covariance + vacuum/2) perturbs the
    complex action, ``σ(ε) = σ₀ + κ ε``; harmonic intensities follow
    ``I_odd ∝ |cos σ|²``, ``I_even ∝ |sin σ|²`` (Rivera-Dean et al.
    Eq. E2/E6, Rep. Prog. Phys. (2026)), and moments are ensemble averages.

    The model is the weak-perturbation limit, κ |ε| ≪ 1 (``"perturbation"``
    is κ times the larger Husimi quadrature width): there g²_odd stays
    within 0.1 % of 1 and g²_even approaches 2 + tanh² r for a squeezed
    vacuum at κ = 0.01. At κ |ε| of order one (κ = 0.5 with r = 1: g²_odd
    = 22, g²_even = 35) the expansion fails; the default is 0.05.

    Returns
    -------
    dict
        ``"g2_odd"`` (≈1), ``"g2_even"`` (>2 with squeezing; →2 thermal
        limit, →3 single-quadrature limit), ``"mean_odd"``,
        ``"mean_even"``, ``"min_quadrature_variance"`` (≥ 1/2 ALWAYS —
        classical mixture), ``"variance_ratio"`` min/max (squeezed-LIKE
        asymmetry), ``"genuine_squeezing"`` = False.
    """
    rng = rng or np.random.default_rng(0)
    # Husimi covariance of D(eps)S(r): quadrature vars (e^{∓2r}+1)/2
    vx = 0.5 * (np.exp(-2 * squeeze_r) + 1.0)
    vy = 0.5 * (np.exp(+2 * squeeze_r) + 1.0)
    x = rng.normal(0.0, np.sqrt(vx), n_samples)
    y = rng.normal(0.0, np.sqrt(vy), n_samples)
    c, s = np.cos(squeeze_phi), np.sin(squeeze_phi)
    eps = (x * c - y * s) + 1j * (x * s + y * c) + complex(epsilon_mean)

    sig = (sigma_x0 + 1j * sigma_y0) + action_coupling * eps
    I_odd = np.abs(np.cos(sig)) ** 2
    I_even = np.abs(np.sin(sig) - np.sin(sigma_x0 + 1j * sigma_y0)) ** 2

    def g2(I):
        m = I.mean()
        return float((I**2).mean() / max(m**2, 1e-300))

    # effective quadrature scan of the even-harmonic amplitude ensemble
    amp = np.cos(sigma_x0 + 1j * sigma_y0) * action_coupling * eps
    thetas = np.linspace(0, np.pi, 60, endpoint=False)
    variances = np.array([0.5 + 2.0 * np.var(np.real(amp
                                                     * np.exp(-1j * th)))
                          for th in thetas])
    return {
        "g2_odd": g2(I_odd),
        "g2_even": g2(I_even),
        "mean_odd": float(I_odd.mean()),
        "mean_even": float(I_even.mean()),
        "min_quadrature_variance": float(variances.min()),
        "variance_ratio": float(variances.min() / variances.max()),
        "genuine_squeezing": False,
        "perturbation": float(action_coupling * np.sqrt(max(vx, vy))),
        "provenance": "peer-reviewed:Rep-Prog-Phys-2026 (arXiv-2511.01097)",
    }


# ---------------------------------------------------------------------------
# the omega - omega/2 four-family interferometer
# ---------------------------------------------------------------------------

def four_family_interferometer(
    n_modes: float = 1.0,
    sigma_bar: float = 0.6,
    perturbation: float = 0.05,
    phases: Optional[np.ndarray] = None,
    squeeze_r: float = 1.5,
) -> dict:
    """Photon statistics and phase curves of the ω–ω/2 four-slit.

    BSV at ω/2 opens four harmonic families (Even Tzur et al. Eq. 1,
    PREPRINTS arXiv:2502.09427 / arXiv:2511.18362). Half-integer amplitudes ∝ σ
    (one-BSV-photon) sample the BSV single quadrature; even amplitudes
    ∝ σ² (two-BSV-photon). With M effective modes (χ²_M statistics):

    ``g²_half = 1 + 2/M``  (M=1 → 3 exactly; measured 2.3 ↔ M ≈ 1.5),
    ``g²_even = (M+4)(M+6)/(M(M+2))``  (M=1 → 35/3; measured 4.8 ↔
    M ≈ 2.6),  ``g²_odd ≈ 1`` (coherent-dominated).

    The mean half-integer intensity vs two-color phase φ is the variance of the BSV quadrature at that phase, ``I(φ) ∝
    V₊ cos²φ + V₋ sin²φ`` with ``V± = e^{±2r}/2`` (``squeeze_r``: the BSV's squeezing), on a small phase-independent
    background: π-periodic — the half-cycle ("400 nm") periodicity — with contrast tanh 2r (``"phase_contrast"``); a
    phase-insensitive (thermal) field at ω/2 would give none.

    Returns
    -------
    dict
        analytic ``"g2_half"``, ``"g2_even"``, ``"g2_odd"``,
        ``"intensity_vs_phase"`` (half-integer family),
        ``"phase_period"`` = π, ``"phase_contrast"``.
    """
    M = float(n_modes)
    g2_half = 1.0 + 2.0 / M
    g2_even = (M + 4.0) * (M + 6.0) / (M * (M + 2.0))
    phases = (np.linspace(0, 2 * np.pi, 200)
              if phases is None else np.asarray(phases, float))
    v_plus, v_minus = 0.5 * np.exp(2.0 * squeeze_r), 0.5 * np.exp(-2.0 * squeeze_r)
    I_phi = perturbation**2 * (v_plus * np.cos(phases) ** 2
                               + v_minus * np.sin(phases) ** 2) / v_plus \
        + 2.0 * perturbation**2 * 1e-3
    return {
        "g2_half": float(g2_half),
        "g2_even": float(g2_even),
        "g2_odd": 1.0,
        "phases": phases,
        "intensity_vs_phase": I_phi,
        "phase_period": float(np.pi),
        "phase_contrast": float((I_phi.max() - I_phi.min()) / (I_phi.max() + I_phi.min())),
        "sigma_bar": float(sigma_bar),
        "provenance": "preprint:arXiv-2502.09427/arXiv-2511.18362",
    }


# ---------------------------------------------------------------------------
# attosecond quantum tomography (internal homodyne)
# ---------------------------------------------------------------------------

def attosecond_quantum_tomography(
    displacement: complex = 0.0,
    squeeze_like_r: float = 0.3,
    n_phases: int = 20,
    n_shots: int = 500,
    n_max: int = 12,
    n_iter: int = 120,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """AQT: reconstruct the effective harmonic state via internal homodyne.

    The two-color phase φ acts as the local oscillator; per-phase
    quadrature records ``X_φ = √2 Re(σ_c e^{−iφ}) + vacuum noise`` are
    reconstructed with the library's ML tomography
    (:func:`ultrafastq.analysis.mlqst_homodyne`) in place of filtered
    backprojection.

    FLAG (both source papers, PREPRINTS): the LO is generated by the
    same process as the state — the reconstruction is basis-dependent,
    a known systematic, NOT genuine quantum-state tomography; and the
    classical-mixture structure bounds ``min variance ≥ 1/2``
    (``genuine_squeezing`` always False here).

    Returns
    -------
    dict
        ``"rho"``, ``"displacement_ratio"`` (max_φ⟨X_φ⟩/ΔX — 0.13-type
        diagnostic), ``"variance_ratio"`` (min/max — 0.55-type),
        ``"min_variance"``, ``"genuine_squeezing"``.
    """
    from ..analysis import mlqst_homodyne, rho_quadrature_variance

    rng = rng or np.random.default_rng(0)
    n_tot = n_phases * n_shots
    # coherent-state CENTERS carry only the EXCESS classical spread
    # (one quadrature; the vacuum floor is added by the projection
    # noise below) -- min variance = 1/2 exactly for r = 0
    c_samp = (complex(displacement)
              + 1j * rng.normal(0, squeeze_like_r, n_tot))
    th = np.repeat(np.linspace(0, np.pi, n_phases, endpoint=False),
                   n_shots)
    x = np.sqrt(2.0) * np.real(c_samp * np.exp(-1j * th)) \
        + rng.normal(0, np.sqrt(0.5), n_tot)

    out = mlqst_homodyne(x, th, n_max=n_max, n_iter=n_iter)
    thetas = np.linspace(0, np.pi, 40, endpoint=False)
    vs = np.array([rho_quadrature_variance(out["rho"], t) for t in thetas])
    means = []
    d = out["rho"].shape[0]
    a = np.diag(np.sqrt(np.arange(1, d)), k=1)
    for t in thetas:
        xq = (a * np.exp(-1j * t) + a.conj().T * np.exp(1j * t)) \
            / np.sqrt(2.0)
        means.append(abs(np.real(np.trace(out["rho"] @ xq))))
    disp_ratio = float(max(means) / np.sqrt(vs.max()))
    return {
        "rho": out["rho"],
        "displacement_ratio": disp_ratio,
        "variance_ratio": float(vs.min() / vs.max()),
        "min_variance": float(vs.min()),
        "genuine_squeezing": bool(vs.min() < 0.5 - 0.02),
        "provenance": "peer-reviewed:Rep-Prog-Phys-2026 (arXiv-2511.01097); preprint:arXiv-2511.18362",
    }
