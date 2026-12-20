# SPDX-License-Identifier: MIT
"""Theory frameworks for extreme quantum optics.

* :func:`hhg_field_coherence` — coherence read from correlation functions
  rather than mean fields: a harmonic driven by a field of undetermined
  phase has ⟨a⟩ = 0 and a state diagonal in the photon number, with the
  photon statistics of the coherent harmonic (Stammer, PRR 6, L032033
  (2024), for one emitter).  For N independent emitters the counts add,
  and their intensity correlation follows ``g⁽²⁾(N) − 1 = (g⁽²⁾(1) − 1)/N``
  exactly (a property of sums of independent counts, computed here by
  convolution).
* :func:`quantum_tunneling_enhancement` — quantum-light-boosted tunneling
  ionization (theory: Fang, Sun, He & Liu, PRL 130, 253201 (2023); measurement: Jiang, Pan, Wu et al., Nature 654, 356 (2026)): a broad
  photon-number distribution samples the exponentially nonlinear tunneling
  rate far above the mean intensity, producing the measured >20-fold BSV
  boost at equal mean energy.
* :func:`bsv_photoemission_statistics` — driver photon statistics imprinted
  on multiphoton photoemission electron numbers (Heimerl et al., Nat.
  Phys. 20, 945 (2024)): extreme-event electron statistics from BSV.
* :func:`harmonic_mode_squeezing` — squeezing OF the harmonic modes from
  dipole-correlation Bogoliubov coefficients (Stammer et al., PRL 132,
  143603 (2024) structure), returning a GaussianState per harmonic.
* :func:`conditioned_harmonic_entanglement` — multi-harmonic entangled
  coherent states from QO-SFA conditioning (Stammer et al., PRX Quantum 4,
  010201 (2023)), extending the two-branch qed module to N harmonic modes.

Pure NumPy throughout; QuTiP interop available through
:mod:`ultrafastq.qutip_bridge` on the returned native states.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np

from ..qed.conditioning import CoherentSuperposition, coherent_overlap
from ..states.core import GaussianState, g2_from_pn, mean_n

# ---------------------------------------------------------------------------
# Coherence controversy: correlation functions instead of mean fields
# ---------------------------------------------------------------------------

def hhg_field_coherence(
    pn_harmonic: np.ndarray,
    n_emitters: int = 1,
    phase_averaged: bool = True,
) -> dict:
    """First/second-order coherence of a harmonic mode vs emitter number.

    A phase-averaged single-emitter harmonic state has vanishing mean
    field (|⟨a⟩|²/⟨n⟩ = 0) yet well-defined intensity correlations:
    coherence is read from correlation functions, not from mean fields.
    The counts of independent emitters add, and whatever the statistics of
    one emitter, the sum approaches the Poissonian g⁽²⁾ = 1 as 1/N.

    Parameters
    ----------
    pn_harmonic : numpy.ndarray
        Single-emitter photon-number distribution of the harmonic mode.
    n_emitters : int
        Number of independent emitters contributing to the mode; the
        emitted counts convolve (independent-sum statistics).
    phase_averaged : bool
        If True (physical for undetermined absolute phase), ⟨a⟩ = 0.

    Returns
    -------
    dict
        ``"g1"`` — |⟨a⟩|²/⟨n⟩ (0 when phase-averaged);
        ``"g2"`` — intensity correlation of the summed counts;
        ``"g2_single"`` — the single-emitter g⁽²⁾;
        ``"mean_n_total"``.

    Notes
    -----
    For N independent emitters with single-emitter statistics (n̄₁, g₂⁽¹⁾)
    the mean and the variance of the summed counts are N times one
    emitter's, so ``g₂(N) = 1 + (g₂⁽¹⁾ − 1)/N`` exactly; the convolution of
    the distributions reproduces it without approximation.  The law is
    that of counts that add (independent modes, or fields without mutual
    coherence).  Fields that add in one mode follow it only about a mean
    amplitude that dominates (:func:`ultrafastq.propagation.n_emitter_scaling`);
    N thermal emitters in one mode stay thermal.
    """
    g2_1 = g2_from_pn(pn_harmonic)
    # exact N-emitter distribution by repeated convolution
    total = pn_harmonic.copy()
    for _ in range(n_emitters - 1):
        total = np.convolve(total, pn_harmonic)
    total = total / total.sum()
    return {
        "g1": 0.0 if phase_averaged else float("nan"),
        "g2": g2_from_pn(total),
        "g2_single": g2_1,
        "mean_n_total": mean_n(total),
    }


# ---------------------------------------------------------------------------
# Quantum-light-modified tunneling ionization
# ---------------------------------------------------------------------------

def adk_rate(E: np.ndarray, Ip: float = 0.5, Z: float = 1.0) -> np.ndarray:
    """Static tunneling (ADK-like) rate ``w ∝ E^{1−2n*} exp(−2(2Ip)^{3/2}/3E)``.

    Compact hydrogenic form adequate for enhancement-ratio studies; the
    exponential field dependence is the lever that quantum intensity
    fluctuations act on.
    """
    E = np.asarray(E, dtype=float)
    kappa = np.sqrt(2.0 * Ip)
    nstar = Z / kappa
    # clamp BEFORE the power so the E = 0 branch never evaluates the
    # singular E^{negative}; the np.where then zeroes those entries.
    E_safe = np.maximum(E, 1e-12)
    w = E_safe ** (1.0 - 2.0 * nstar) * np.exp(
        -2.0 * kappa**3 / (3.0 * E_safe)
    )
    return np.where(E > 0, w, 0.0)


def quantum_tunneling_enhancement(
    driver: str,
    mean_E0: float,
    Ip: float = 0.5,
    n_modes: int = 1,
    rate_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> dict:
    """Tunneling-ionization boost from driver photon statistics (quasi-static: valid for γ ≪ 1 below the
    barrier-suppression field I_p²/4, reported as ``field_over_bsi_at_mean``; for the multiphoton regime and
    saturation use :mod:`ultrafastq.strong_field.ionization_rates`).

    Averages the exponentially nonlinear tunneling rate over the driver's
    field-amplitude distribution:

    ``⟨w⟩_quantum = ∫ dE P(E) w(E)`` vs ``w(⟨E⟩)`` for coherent light —

    the mechanism behind the >20-fold BSV enhancement at equal mean pulse energy measured by Jiang, Pan, Wu et al.,
    Nature 654, 356 (2026) (theory: Fang, Sun, He & Liu, PRL 130, 253201 (2023)): the heavy tail of the BSV intensity
    distribution samples the rate where it is orders of magnitude larger.

    Parameters
    ----------
    driver : {"coherent", "thermal", "bsv"}
    mean_E0 : float
        Field amplitude (a.u.) at the mean intensity.
    Ip : float
        Ionization potential (a.u.).
    n_modes : int
        BSV Schmidt-mode number.
    rate_fn : callable, optional
        Alternative rate function w(E) (default :func:`adk_rate` at Ip) —
        the composability hook for Yudin-Ivanov or TDSE-derived rates.

    Returns
    -------
    dict
        ``"quantum_rate"``, ``"classical_rate"``, ``"enhancement"`` (their
        ratio), and ``"effective_intensity_ratio"`` — the equivalent
        coherent-intensity multiplier (the paper's "20-fold boost" number
        corresponds to this exceeding ~20 for their BSV parameters).
    """
    from ..states.core import intensity_distribution

    w = rate_fn if rate_fn is not None else (lambda E: adk_rate(E, Ip))
    if driver == "coherent":
        rate_q = float(w(np.array([mean_E0]))[0])
        return {"field_over_bsi_at_mean": float(mean_E0) / (float(Ip) ** 2 / 4.0),
            "quantum_rate": rate_q,
            "classical_rate": rate_q,
            "enhancement": 1.0,
            "effective_intensity_ratio": 1.0,
        }
    I, P = intensity_distribution(driver, mean_E0**2, n_modes=n_modes,
                                  n_points=4000)
    E = np.sqrt(I)
    rate_q = float(np.trapezoid(P * w(E), I))
    rate_c = float(w(np.array([mean_E0]))[0])
    # effective intensity: the coherent intensity giving the same rate
    scan = np.linspace(1.0, 60.0, 400)
    rates_scan = w(mean_E0 * np.sqrt(scan))
    idx = int(np.argmin(np.abs(rates_scan - rate_q)))
    return {"field_over_bsi_at_mean": float(mean_E0) / (float(Ip) ** 2 / 4.0),
        "quantum_rate": rate_q,
        "classical_rate": rate_c,
        "enhancement": rate_q / rate_c if rate_c > 0 else np.inf,
        "effective_intensity_ratio": float(scan[idx]),
    }


# ---------------------------------------------------------------------------
# BSV multiphoton photoemission electron statistics
# ---------------------------------------------------------------------------

def bsv_photoemission_statistics(
    driver_pn_kind: str,
    mean_electrons: float,
    nonlinearity_order: int,
    n_modes: int = 1,
    n_max_electrons: int = 200,
) -> dict:
    """Electron-number statistics of order-n multiphoton photoemission.

    For an n-photon process the per-shot electron yield follows the driver
    intensity as ``N_e ∝ I^n``; compounding Poissonian emission at fixed
    intensity with the driver's P(I) gives the full electron distribution.
    BSV drivers produce the extreme-event statistics of Heimerl et al.
    (2024): events with dozens of electrons at sub-unity mean — likelihoods
    that would be ~10⁻¹²⁸ under Poissonian statistics.

    The moments are exact: for the Gamma intensity laws of coherent, thermal and BSV light, ⟨N⟩ = mean_electrons and
    ⟨N(N−1)⟩/⟨N⟩² = ⟨I^{2n}⟩/⟨I^n⟩² in closed form (single-mode BSV, n = 4: 183.9).

    Parameters
    ----------
    driver_pn_kind : {"coherent", "thermal", "bsv"}
    mean_electrons : float
        Mean electrons per pulse (their 0.27 benchmark scale).
    nonlinearity_order : int
        Photon order n of the emission process.
    n_modes : int
        BSV mode number.
    n_max_electrons : int
        Electron-number cutoff of the returned distribution (the statistics
        are computed without it).

    Returns
    -------
    dict
        ``"pe"`` — the electron-number distribution P(N) for N ≤ n_max_electrons
        (not renormalized: it sums to 1 − ``"p_beyond"``);
        ``"p_beyond"`` — the probability of more than n_max_electrons electrons;
        ``"g2_electrons"`` — electron bunching ⟨N(N−1)⟩/⟨N⟩², exact;
        ``"p_extreme"`` — probability of ≥ 30 electrons in one pulse;
        ``"p_extreme_poisson"`` — same for a Poissonian driver at equal
        mean (the contrast that makes the effect spectacular).
    """
    from scipy.special import gammainc, gammaln

    ne = np.arange(n_max_electrons + 1)
    n = int(nonlinearity_order)

    def at_least(m: int, lam: np.ndarray) -> np.ndarray:            # P(N >= m | lambda), without cancellation
        return np.asarray(gammainc(m, np.maximum(lam, 0.0)), float) if m >= 1 else np.ones_like(lam, dtype=float)

    def poisson(lam: float) -> np.ndarray:
        if lam <= 0:
            p = np.zeros_like(ne, dtype=float)
            p[0] = 1.0
            return p
        logp = -lam + ne * np.log(lam) - gammaln(ne + 1)
        return np.exp(logp)

    if driver_pn_kind == "coherent":
        pe = poisson(mean_electrons)
        g2 = 1.0
        lam_mix, w_mix = np.array([float(mean_electrons)]), np.array([1.0])
    else:
        # the Gamma law of the intensity in units of its mean: shape s and scale 1/s (thermal: s = M; BSV: s = M/2)
        if driver_pn_kind == "thermal":
            s = float(n_modes)
        elif driver_pn_kind == "bsv":
            s = 0.5 * float(n_modes)
        else:
            raise ValueError(f"driver_pn_kind is 'coherent', 'thermal' or 'bsv', not {driver_pn_kind!r}")

        def log_moment(k: int) -> float:                     # ln <I^k> of the Gamma law with mean 1
            return float(gammaln(s + k) - gammaln(s) - k * np.log(s))

        g2 = float(np.exp(log_moment(2 * n) - 2.0 * log_moment(n)))
        # P(N) for N <= n_max: the compound Poisson over the law, by a quadrature in the probability. Each
        # bin of the intensity, geometric from 1e-10 <I> to where the law's tail is negligible beyond the intensity
        # at which n_max electrons are likely, has its exact probability and its exact share of <I^n> (the law's
        # incomplete gamma functions; I^n P_s(I) / <I^n> is the law of shape s + n), so the normalization and the mean
        # number of electrons are exact, and the bin's mean rate lambda = <N> <I^n | bin> / <I^n>.
        from scipy.special import gammaincc
        i_top = float(np.exp((np.log(max(n_max_electrons, 30) / mean_electrons) + log_moment(n)) / n))
        u_hi = max(40.0, 4.0 * i_top, (s + 60.0 + 12.0 * np.sqrt(s + 60.0)) / s)
        edges = np.concatenate([[0.0], np.geomspace(1e-10, u_hi, 6000)])

        def mass_of(shape: float) -> np.ndarray:            # each bin's probability under the Gamma law of `shape`
            lo, hi = gammainc(shape, s * edges), gammaincc(shape, s * edges)
            return np.where(lo[1:] < 0.5, np.diff(lo), -np.diff(hi))     # whichever side has no cancellation
        w_mix = mass_of(s)
        lam_mix = float(mean_electrons) * np.divide(mass_of(s + n), w_mix, out=np.zeros_like(w_mix),
                                                    where=w_mix > 0)
        keep = w_mix > 0
        lk, wk = lam_mix[keep], w_mix[keep]
        lgn = gammaln(ne + 1)
        pe = np.zeros(ne.size)
        step = max(1, int(2_000_000 // ne.size))            # bins at a time: a few MB, whatever n_max
        for a in range(0, lk.size, step):
            lb, wb = lk[a:a + step], wk[a:a + step]
            logp = -lb[:, None] + ne[None, :] * np.log(np.maximum(lb, 1e-300))[:, None] - lgn[None, :]
            pe += wb @ np.exp(logp)
    one = np.array([float(mean_electrons)])
    return {
        "pe": pe,
        "p_beyond": float(np.sum(w_mix * at_least(n_max_electrons + 1, lam_mix))),
        "g2_electrons": g2,
        "p_extreme": float(np.sum(w_mix * at_least(30, lam_mix))),
        "p_extreme_poisson": float(at_least(30, one)[0]),
    }


# ---------------------------------------------------------------------------
# Squeezing OF harmonics: Bogoliubov coefficients from dipole correlations
# ---------------------------------------------------------------------------

def harmonic_mode_squeezing(
    dipole_t: np.ndarray,
    t: np.ndarray,
    harmonic_omegas: Sequence[float],
    coupling: float = 1e-4,
    max_pair_amplitude: float = 1.0,
) -> list[GaussianState]:
    """Gaussian state of each harmonic mode including two-photon correlations.

    Beyond the pure-displacement approximation: the second-order response
    contributes a two-photon (squeezing) term to each harmonic mode with
    Bogoliubov coefficient set by the dipole autocorrelation spectrum,

    ``ξ(ω) = −g² ∫∫ dt dt′ ⟨d(t)d(t′)⟩ e^{iω(t+t′)}``,

    here evaluated in the factorized approximation
    ``⟨d(t)d(t′)⟩ ≈ ⟨d(t)⟩⟨d(t′)⟩`` that yields ξ(ω) = −[g∫⟨d⟩e^{iωt}dt]²
    — the structure of the displaced-squeezed harmonic states now observed
    (Theidel et al., PRX Quantum 5, 040319 (2024)).

    Domain.  The squeezing parameter of mode ``q`` is ``r_q = |ξ(ω_q)| =
    |g I_q|² = |α_q|²``, its coherent photon number.  The squeezed photon
    number grows as ``sinh² r_q``, so the second-order picture holds only
    for ``r_q`` well below one.  Above ``max_pair_amplitude`` (default 1.0)
    the function raises ``ValueError``.  This is the bound of
    :func:`ultrafastq.gaussian_multimode.joint_harmonic_state` with
    ``include_cross=False``, which reduces to this function mode by mode.

    Parameters
    ----------
    dipole_t, t : numpy.ndarray
        Dipole expectation on a time grid (a.u.).
    harmonic_omegas : sequence of float
        Mode frequencies to evaluate (a.u.).
    coupling : float
        Mode coupling g (small; perturbative regime).
    max_pair_amplitude : float
        Largest squeezing parameter ``r_q`` accepted (default 1.0).

    Returns
    -------
    list of GaussianState
        Displaced squeezed state per harmonic mode; squeezing vanishes as
        g → 0 faster than displacement (the analytic anchor: r ∝ g² while
        |α| ∝ g).
    """
    states = []
    for w in harmonic_omegas:
        integ = np.trapezoid(dipole_t * np.exp(1j * w * t), t)
        alpha = -1j * coupling * integ
        xi = -((coupling * integ) ** 2)
        r = abs(xi)
        if not np.isfinite(r):
            raise ValueError("harmonic_mode_squeezing: the dipole's Fourier component is not finite")
        if r > float(max_pair_amplitude):
            raise ValueError(
                f"harmonic_mode_squeezing: the squeezing parameter r = |g I_q|^2 = {r:.4g} of the mode at omega = "
                f"{float(w):g} exceeds max_pair_amplitude = {float(max_pair_amplitude):g}; the factorized second-order "
                f"response holds only for weak emission (its photon number grows as sinh^2 r). Lower the coupling, or "
                f"use gaussian_multimode.joint_harmonic_state_from_kernel with the connected dipole correlation")
        phi = 0.5 * np.angle(xi) if r > 0 else 0.0
        st = GaussianState.squeezed_vacuum(r, phi=phi).displaced(alpha)
        states.append(st)
    return states


# ---------------------------------------------------------------------------
# Multi-harmonic entangled coherent states from conditioning
# ---------------------------------------------------------------------------

def conditioned_harmonic_entanglement(
    alpha_fund: complex,
    delta_alpha: complex,
    harmonic_shifts: Sequence[complex],
) -> dict:
    """Joint fundamental + N-harmonic entangled coherent state, conditioned.

    The QO-SFA conditioning picture extended beyond one harmonic: the joint
    state after HHG is a two-branch entangled coherent state over N+1 modes,

    ``|Ψ⟩ ∝ |α+δα⟩⊗ᵢ|χᵢ⟩ − ξ |α⟩⊗ᵢ|0⟩``,

    with ξ the multimode no-interaction overlap.  Returns the reduced
    single-mode states and the bipartite entanglement of the fundamental
    with all harmonics jointly (closed form through coherent overlaps).

    Parameters
    ----------
    alpha_fund : complex
        Fundamental amplitude.
    delta_alpha : complex
        Fundamental depletion shift.
    harmonic_shifts : sequence of complex
        Harmonic-mode amplitudes χᵢ generated in the interaction branch.

    Returns
    -------
    dict
        ``"entropy_bits"`` — fundamental ⊗ (all harmonics) entanglement
        entropy; ``"branch_overlap"`` — |⟨branch₀|branch₁⟩|² (product of
        all mode overlaps); ``"fundamental_state"`` — reduced
        CoherentSuperposition of the fundamental (exact two-component
        mixture representation of the pure-state branches).
    """
    from ..qed.conditioning import entangled_coherent_entropy

    # joint branch overlaps factorize over modes
    sA = coherent_overlap(alpha_fund, alpha_fund + delta_alpha)
    sB = 1.0 + 0.0j
    for chi in harmonic_shifts:
        sB *= coherent_overlap(0.0, chi)
    # two-branch entangled coherent state entropy with the harmonic side
    # treated as one composite mode of overlap sB — exact, since only the
    # overlaps enter the reduced spectrum.
    # represent composite-B branch pair with amplitudes chosen to give sB:
    # a single coherent pair (0, β) with ⟨0|β⟩ = e^{−β²/2} = |s_B| stands for the whole harmonic side
    beta = np.sqrt(max(-2.0 * np.log(max(abs(sB), 1e-300)), 0.0))
    xi = sA * sB
    # the conditioned state is |α+δα⟩|χ⟩ − ξ|α⟩|0⟩: weight −ξ on the no-interaction branch, one on the other
    S = entangled_coherent_entropy(
        alpha_fund, alpha_fund + delta_alpha, 0.0, beta, c_plus=-xi, c_minus=1.0
    )
    fund = CoherentSuperposition(
        [alpha_fund + delta_alpha, alpha_fund], [1.0, -xi]
    )
    return {
        "entropy_bits": S,
        "branch_overlap": float(abs(sA * sB) ** 2),
        "fundamental_state": fund,
    }
