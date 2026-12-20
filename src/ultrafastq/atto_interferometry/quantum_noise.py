# SPDX-License-Identifier: MIT
"""Attosecond quantum-noise protocols (preprint provenance).

The universal signature across all three protocols: SQUEEZING APPEARS
AS A 2ω MODULATION OF A VARIANCE.

* :func:`streaking_quantum_noise` — attosecond streaking of a
  squeezed-coherent IR field (Zhou & He, arXiv:2604.13485; certification
  context Stammer et al., arXiv:2607.06395; both PREPRINTS):
  ``⟨p(τ)⟩ = p₀ − (E_c/ω) f(τ) cos(ωτ − φ)`` (coherent part only) and
  ``⟨Δp²(τ)⟩ = σ₀² + (E_V²/ω²) f²(τ)[cosh 2r − sinh 2r cos(2ωτ − θ)]``
  — the variance modulation certifies squeezing where g²(0) cannot.
  Includes the lstsq retrieval of (φ, θ).
* :func:`stochastic_ata` — attosecond transient quantum fluctuations
  (Mor et al., ResearchSquare rs-9463610, PREPRINT): the dressed medium
  acts as a fluctuation-preserving beam splitter,
  ``E_gen(ω, Δt) ≈ α(Δt) E_in(ω)``; for near-zero-mean (half-integer)
  fields the delay oscillation of ``I_ATA = ⟨|E_in + E_gen|²⟩`` directly
  measures the field–field covariance, with the exact amplitude
  retrieval ``⟨|E_gen|²⟩ = ½(DC − √(DC² − A²))`` and an optional
  six-wave-mixing 4ω_IR line.
* :func:`comb_timing_jitter` — quantum-limited timing of attosecond
  pulse trains from the joint-comb Gaussian state: ``Δt = Δφ_P/ω_eff``
  from the composite-mode phase-quadrature variance (coherent comb →
  shot-noise jitter; phase-squeezed supermode → e^{−r} reduction), plus
  the time-resolved intensity mean/variance of the train, in photons
  n(t) of the field mode at time t (coherent → Var n(t) = ⟨n(t)⟩ shot
  noise exactly).
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np

from ..gaussian_multimode import MultimodeGaussianState

# ---------------------------------------------------------------------------
# streaking of squeezed light
# ---------------------------------------------------------------------------

def streaking_quantum_noise(
    taus: np.ndarray,
    r: float,
    theta: float,
    omega: float,
    phi: float = 0.0,
    E_c: float = 0.05,
    E_v: float = 0.05,
    sigma0_sq: float = 1e-4,
    p0: float = 2.0,
    envelope_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> dict:
    """Streaking mean and variance for a squeezed-coherent IR dressing.

    Returns forward curves plus the lstsq retrieval: φ from the ω
    oscillation of the mean, θ from the 2ω oscillation of the variance.
    Anchors: r = 0 → variance carries NO 2ω modulation (envelope only);
    the mean is r-independent; retrieval round-trips (φ, θ).
    """
    tau = np.asarray(taus, dtype=float)
    f = (envelope_fn(tau) if envelope_fn is not None
         else np.exp(-(tau - tau.mean()) ** 2
                     / (2 * (0.25 * (tau[-1] - tau[0])) ** 2)))
    mean_p = p0 - (E_c / omega) * f * np.cos(omega * tau - phi)
    var_p = sigma0_sq + (E_v**2 / omega**2) * f**2 * (
        np.cosh(2 * r) - np.sinh(2 * r) * np.cos(2 * omega * tau - theta))

    def _fit(sig, w, weights):
        Mls = np.column_stack([weights * np.cos(w * tau),
                               weights * np.sin(w * tau), weights])
        c, s, _ = np.linalg.lstsq(Mls, sig, rcond=None)[0]
        return float(np.arctan2(s, c)), float(np.hypot(c, s))

    phi_fit, amp1 = _fit(-(mean_p - p0), omega, f)
    th_fit, amp2 = _fit(-(var_p - sigma0_sq), 2 * omega, f**2)
    return {
        "mean_p": mean_p,
        "var_p": var_p,
        "phi_retrieved": phi_fit,
        "theta_retrieved": th_fit,
        "modulation_2w_amplitude": amp2,
        "provenance": "preprint:arXiv-2604.13485",
    }


# ---------------------------------------------------------------------------
# stochastic attosecond transient absorption
# ---------------------------------------------------------------------------

def stochastic_ata(
    delays: np.ndarray,
    omega_ir: float,
    alpha0: float = 0.15,
    phi0: float = 0.4,
    power_in: float = 1.0,
    six_wave: float = 0.0,
    comb_orders: Optional[Sequence[float]] = None,
    omega0: float = 0.057,
) -> dict:
    """Delay-resolved ATA of a stochastic (near-zero-mean) XUV field.

    ``E_gen = α(Δt) E_in`` with ``α = α₀e^{i(2ω_IR Δt + φ₀)} +
    α₆e^{i4ω_IR Δt}``; the signal ``I(Δt) = P_in |1 + α|²`` oscillates
    through the field–field covariance. Exact retrieval identity, from
    the fitted DC and 2ω amplitude A:
    ``⟨|E_gen|²⟩ = ½(DC − √(DC² − A²)) = P_in α₀²`` (four-wave only).
    The analytic limit of
    :mod:`~ultrafastq.atto_interferometry.transient_absorption`, the
    shot-resolved simulation with dressed helium.
    The time-domain train from the half-integer comb has period
    2π/(tooth spacing) with sub-cycle field bursts (the paper's ~40 as
    figure at their parameters).

    Returns
    -------
    dict
        ``"signal"``, Fourier ``"amp_2w"``, ``"amp_4w"``,
        ``"e_gen_power_retrieved"`` vs ``"e_gen_power_true"``,
        ``"train_period"`` if a comb is given.
    """
    dt = np.asarray(delays, dtype=float)
    alpha = alpha0 * np.exp(1j * (2 * omega_ir * dt + phi0)) \
        + six_wave * np.exp(1j * 4 * omega_ir * dt)
    signal = power_in * np.abs(1.0 + alpha) ** 2

    # JOINT lstsq of all components: prevents spectral leakage of the
    # 2w line into the 4w estimate over a finite delay window
    Mls = np.column_stack([np.ones_like(dt),
                           np.cos(2 * omega_ir * dt),
                           np.sin(2 * omega_ir * dt),
                           np.cos(4 * omega_ir * dt),
                           np.sin(4 * omega_ir * dt)])
    d0, c2, s2, c4, s4 = np.linalg.lstsq(Mls, signal, rcond=None)[0]
    DC = float(d0)
    amp2 = float(np.hypot(c2, s2))
    amp4 = float(np.hypot(c4, s4))
    # the retrieval of the preprint from the FITTED DC and 2w amplitude
    ret = 0.5 * (DC - np.sqrt(max(DC**2 - amp2**2, 0.0))) if six_wave == 0 else np.nan
    # E_gen proportional to E_in with a deterministic alpha is this model's assumption; the shot-resolved
    # simulation (transient_absorption.histogram_collapse) tests the delay invariance of the normalized moments
    out = {
        "signal": signal,
        "amp_2w": float(amp2),
        "amp_4w": float(amp4),
        "e_gen_power_true": float(power_in * alpha0**2),
        "e_gen_power_retrieved": float(ret) if six_wave == 0 else np.nan,
        "provenance": "preprint:researchsquare-rs-9463610",
    }
    if comb_orders is not None:
        q = np.asarray(comb_orders, dtype=float)
        spacing = float(np.min(np.diff(np.sort(q)))) * omega0
        t = np.linspace(0, 3 * 2 * np.pi / spacing, 3000)
        # complex field -> carrier-free envelope intensity |A(t)|^2
        A_t = np.sum([np.exp(-1j * qq * omega0 * t) for qq in q], axis=0)
        I_t = np.abs(A_t) ** 2
        # dominant train period: the shortest lag at which the intensity correlates with itself as well as anywhere
        # (the Pearson coefficient of the overlapping parts, so that the finite window biases nothing), refined by a
        # parabola through the peak. The first local maximum of the raw autocorrelation was a sidelobe for more than
        # three teeth (73.55 a.u. instead of 110.23 for five teeth spaced by omega)
        x = I_t - I_t.mean()
        lags = np.arange(1, 2 * len(x) // 3)
        r = np.array([np.corrcoef(x[:-L], x[L:])[0, 1] for L in lags])
        peaks = np.where((r[1:-1] > r[:-2]) & (r[1:-1] > r[2:]))[0] + 1
        if len(peaks):
            i = peaks[r[peaks] >= r[peaks].max() - 1e-3][0]
            d = 0.5 * (r[i - 1] - r[i + 1]) / (r[i - 1] - 2 * r[i] + r[i + 1])
            out["train_period"] = float((lags[i] + d) * (t[1] - t[0]))
        else:
            out["train_period"] = np.nan
        out["train_period_expected"] = float(2 * np.pi / spacing)
    return out


# ---------------------------------------------------------------------------
# timing jitter of the attosecond comb
# ---------------------------------------------------------------------------

def comb_timing_jitter(
    state: MultimodeGaussianState,
    omega: float,
    orders: Sequence[float],
    times: Optional[np.ndarray] = None,
) -> dict:
    """Quantum-limited timing jitter and intensity noise of a pulse train.

    The composite pulse mode ``b = Σ_q u_q* a_q``, ``u_q = α_q/|α|`` with
    ``|α| = (Σ_q |α_q|²)^{1/2}``, carries the timing: its mean
    ``β = ⟨b⟩ = |α|`` is real, so ``P_b`` is the phase quadrature and
    ``Δt = √Var(P_b) / (|⟨X_b⟩| ω_eff)``, with ``⟨X_b⟩ = √2 |β|`` in the
    library's quadratures (``a = (x + ip)/√2``, vacuum variance 1/2) and
    ω_eff the intensity-weighted comb frequency — the Δφ/ω law with the
    quantum-limited Δφ.

    With ``times``, the photon number ``n(t) = b(t)†b(t)`` of the field at
    each time, ``b(t) = K^{-1/2} Σ_q a_q e^{−iqωt}`` (K the number of
    orders: the positive-frequency field ``E⁺(t) = Σ_q a_q e^{−iqωt}``
    normalized to one mode, so that the intensity is ``E⁻E⁺ = K n(t)``):
    ``"intensity_mean"`` ⟨n(t)⟩ and ``"intensity_var"`` Var n(t), from the
    projected single-mode Gaussian moments.  For a coherent comb
    ``⟨n(t)⟩ = |Σ_q α_q e^{−iqωt}|²/K``, the classical train with its
    spectral phases.

    Anchors: single coherent mode → Δt = 1/(2|α| qω) exactly (the number-phase limit Δφ = 1/(2|α|)); phase-squeezed
    supermode → jitter × e^{−r} at every carrier phase; coherent comb → Var n(t) = n̄(t) (shot noise) at every t. For
    real amplitudes the jitter is unchanged, and so is the time-resolved intensity when the amplitudes are also of equal
    modulus and the second moments real (squeezing along x or p).
    """
    from ..gaussian_multimode.harmonics import _complex_moments

    q = np.asarray(orders, dtype=float)
    alph, _m, _s = _complex_moments(state)
    if len(alph) != len(q):
        raise ValueError("state mode count must match orders")
    w = np.abs(alph)
    norm = np.sqrt(np.sum(w**2))
    if norm < 1e-15:
        raise ValueError("comb has no coherent amplitude")
    u = alph / norm                       # composite-mode coefficients
    beta = np.sum(np.conj(u) * alph)      # = norm
    omega_eff = float(np.sum(q * omega * w**2) / np.sum(w**2))

    def project(c_vec):
        """The single-mode state of the mode b = Σ_k c_k a_k (Σ_k |c_k|² = 1):
        X_b = Σ_k (Re c_k x_k − Im c_k p_k), P_b = Σ_k (Im c_k x_k + Re c_k p_k)."""
        n = state.n_modes
        U = np.zeros((2, 2 * n))
        for k in range(n):
            U[0, 2 * k] = np.real(c_vec[k])
            U[0, 2 * k + 1] = -np.imag(c_vec[k])
            U[1, 2 * k] = np.imag(c_vec[k])
            U[1, 2 * k + 1] = np.real(c_vec[k])
        return MultimodeGaussianState(U @ state.mean,
                                      U @ state.cov @ U.T)

    b_state = project(np.conj(u))         # b = Σ u_k* a_k: ⟨b⟩ = β = |α| real
    # phase quadrature of the composite mode (beta real by construction)
    var_P = float(b_state.cov[1, 1])
    delta_t = float(np.sqrt(var_P) / (np.sqrt(2.0) * abs(beta) * omega_eff))

    out = {"timing_jitter": delta_t, "omega_eff": omega_eff,
           "var_phase_quadrature": var_P, "mean_amplitude": float(abs(beta))}
    if times is not None:
        times = np.asarray(times, dtype=float)
        I_mean, I_var = [], []
        for t in times:
            bt = project(np.exp(-1j * q * omega * t) / np.sqrt(len(q)))   # b(t) = E⁺(t)/√K
            al_b, m_b, s_b = _complex_moments(bt)
            nbar = bt.mean_photon_numbers()[0]
            var_n = (abs(m_b[0, 0]) ** 2 + abs(s_b[0, 0]) ** 2
                     + 2 * np.real(np.conj(al_b[0]) * m_b[0, 0] * al_b[0]
                                   + np.conj(al_b[0]) * s_b[0, 0]
                                   * np.conj(al_b[0])) + nbar)
            I_mean.append(nbar)
            I_var.append(var_n)
        out["times"] = times
        out["intensity_mean"] = np.array(I_mean)
        out["intensity_var"] = np.array(I_var)
    return out
