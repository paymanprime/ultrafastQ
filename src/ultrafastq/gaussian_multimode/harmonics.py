# SPDX-License-Identifier: MIT
"""Joint Gaussian state of the harmonic comb + Theidel-style analysis.

* :func:`joint_harmonic_state` — the multimode upgrade of
  :func:`ultrafastq.theory.harmonic_mode_squeezing`: instead of a list
  of independent single-mode states, the full N-mode Gaussian state of
  the comb, including the CROSS two-photon correlations
  ``ξ_qq' = −g² I_q I_q'`` (I_q = ∫⟨d(t)⟩e^{iω_q t}dt) that entangle
  harmonic pairs — the joint object behind the Theidel-type multimode
  measurements (PRX Quantum 5, 040319 (2024)). With
  ``include_cross=False`` it reduces mode-by-mode EXACTLY to the
  per-mode states of ``theory.harmonic_mode_squeezing``; with cross terms the state is
  pure (all ν = 1/2) and harmonic pairs carry log-negativity scaling as
  the pair correlation.
* :func:`intensity_covariance` — the measured object: shot-to-shot
  photon-number covariance ``C_ij = Cov(n_i, n_j)`` from the Gaussian
  moments, ``Cov(nᵢ,nⱼ) = |mᵢⱼ|² + |sᵢⱼ|² + 2Re[ᾱᵢᾱⱼ*mᵢⱼ + ᾱᵢ*ᾱⱼ*sᵢⱼ]
  + δᵢⱼn̄ᵢ`` (``mᵢⱼ = ⟨δaᵢ†δaⱼ⟩``, ``sᵢⱼ = ⟨δaᵢδaⱼ⟩``) — feed directly into
  the existing :func:`ultrafastq.expdesign.schmidt_mode_decomposition`.
* :func:`cross_g2` — normalized cross-correlation g²(i,j) with the TMSV
  anchor ``g²_× = 2 + 1/sinh²r`` and the Cauchy–Schwarz comparison.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from scipy.linalg import expm

from ..modes import Mode
from ..numerics import quadrature
from .core import MultimodeGaussianState


def _complex_basis(n: int) -> np.ndarray:
    """W mapping (x₁,p₁,…) → (a₁,…,a_N, a₁†,…,a_N†)."""
    W = np.zeros((2 * n, 2 * n), dtype=complex)
    for k in range(n):
        W[k, 2 * k] = 1.0 / np.sqrt(2.0)
        W[k, 2 * k + 1] = 1j / np.sqrt(2.0)
        W[n + k, 2 * k] = 1.0 / np.sqrt(2.0)
        W[n + k, 2 * k + 1] = -1j / np.sqrt(2.0)
    return W


def joint_harmonic_state(
    dipole_t: np.ndarray,
    t: np.ndarray,
    harmonic_omegas: Sequence[float],
    coupling: float = 1e-4,
    include_cross: bool = True,
    model: str = "rank_one_ansatz",
    max_pair_amplitude: float = 1.0,
) -> MultimodeGaussianState:
    """Joint N-mode Gaussian state of the harmonic comb in the rank-one
    pair ansatz.

    The pair matrix ``ξ_qq' = −(g I_q)(g I_q')`` is built from the Fourier
    components ``I_q = ∫ ⟨d(t)⟩ e^{iω_q t} dt`` of the *mean* dipole, on top
    of the displacements ``α_q = −i g I_q``.  This is a phenomenological
    ansatz (``model="rank_one_ansatz"``, the only value accepted here): a
    c-number source produces coherent light, so the two-photon term does
    not follow from ⟨d(t)⟩ alone; it stands for the factorized second-order
    response with a chosen coupling ``g``.  The route that derives the
    pair and normal terms from the *connected* two-time dipole correlation
    ``K(t,t') = ⟨d(t)d(t')⟩ − ⟨d(t)⟩⟨d(t')⟩`` is
    :func:`joint_harmonic_state_from_kernel`, which returns exactly
    coherent light for a c-number source.  The symplectic action is built
    exactly via the complex-basis generator ``G = [[0, ξ], [ξ̄, 0]]`` and
    applied to vacuum; displacements are added afterwards.

    Domain. The ansatz is a second-order (weak-emission) model, valid only while its pair amplitude ``r`` is small.
    ``r`` is the largest singular value of ``ξ`` and the squeezing parameter of the squeezed supermode. For the rank-one
    ``ξ`` it is ``r = Σ_q |g I_q|² = Σ_q |α_q|²``, the coherent photon number of the comb; with ``include_cross=False``
    it is ``max_q |g I_q|²``. The supermode's photon number grows as ``sinh² r ≈ e^{2r}/4``, so above ``r ≈ 1`` the
    state no longer describes a perturbative emission. For ``r > max_pair_amplitude`` (default 1.0) the function raises
    ``ValueError``: lower the coupling, or use :func:`joint_harmonic_state_from_kernel`, whose photon numbers are second
    order in ``g``. A non-finite dipole or covariance is refused as well. A unit fundamental dipole over eight cycles at
    ``g = 0.03`` (``r ≈ 44``) returned 2.5e37 photons, and the 1D TDSE atom's dipole at ``g = 0.1`` returned a NaN
    covariance.

    Parameters
    ----------
    dipole_t, t : arrays
        Dipole expectation ⟨d(t)⟩ on a time grid (a.u.).
    harmonic_omegas : sequence of float
        Mode frequencies (a.u.).
    coupling : float
        Mode coupling g (perturbative).
    include_cross : bool
        False → zero the q ≠ q′ correlations; the reduced single-mode
        states then equal the per-mode function exactly.
    max_pair_amplitude : float
        Largest pair amplitude ``r`` accepted (default 1.0).

    Returns
    -------
    MultimodeGaussianState
    """
    if model != "rank_one_ansatz":
        raise ValueError("joint_harmonic_state implements the rank-one pair ansatz only; use "
                         "joint_harmonic_state_from_kernel for a connected two-time dipole correlation")
    omegas = np.asarray(harmonic_omegas, dtype=float)
    n = len(omegas)
    I_q = np.array([np.trapezoid(dipole_t * np.exp(1j * w * t), t)
                    for w in omegas])
    v = coupling * I_q
    xi = -np.outer(v, v)  # symmetric rank-1
    if not include_cross:
        xi = np.diag(np.diag(xi))
    # pair amplitude: the largest singular value of xi (|v|^2 for the rank-one form, max |v_q|^2 for the diagonal)
    pair = float(np.sum(np.abs(v) ** 2) if include_cross else np.max(np.abs(v) ** 2, initial=0.0))
    if not np.isfinite(pair):
        raise ValueError("joint_harmonic_state: the dipole's Fourier components are not finite")
    if pair > float(max_pair_amplitude):
        raise ValueError(
            f"joint_harmonic_state: the pair amplitude r = {pair:.4g} exceeds max_pair_amplitude = "
            f"{float(max_pair_amplitude):g}. r is the squeezing parameter of the ansatz (sum_q |g I_q|^2, the coherent "
            f"photon number of the comb, for the rank-one form; max_q |g I_q|^2 with include_cross=False); the ansatz "
            f"is a weak-emission model whose photon number grows as sinh^2 r. Lower the coupling, or use "
            f"joint_harmonic_state_from_kernel with the connected dipole correlation")
    alphas = -1j * coupling * I_q

    W = _complex_basis(n)
    # generator sign fixed to the library's squeezed_vacuum convention
    # (opposite sign rotates the squeeze ellipse by 90 degrees)
    G_c = np.zeros((2 * n, 2 * n), dtype=complex)
    G_c[:n, n:] = -xi
    G_c[n:, :n] = -np.conj(xi)
    K = np.linalg.inv(W) @ G_c @ W
    if np.abs(np.imag(K)).max() > 1e-10:
        raise RuntimeError("complex leakage in symplectic generator")
    S = expm(np.real(K))
    st = (MultimodeGaussianState.vacuum(n)
          .apply_symplectic(S)
          .displace(alphas))
    if not (np.all(np.isfinite(st.cov)) and np.all(np.isfinite(st.mean))):
        raise ValueError(f"joint_harmonic_state: the covariance is not finite (pair amplitude r = {pair:.4g}); "
                         f"lower the coupling or use joint_harmonic_state_from_kernel")
    st.modes = tuple(Mode("frequency", q, center=float(w)) for q, w in enumerate(omegas))
    return st


def joint_harmonic_state_from_kernel(
    dipole_mean: np.ndarray,
    kernel: np.ndarray,
    t: np.ndarray,
    harmonic_omegas: Sequence[float],
    coupling: float = 1e-4,
) -> MultimodeGaussianState:
    """Joint N-mode Gaussian state of the harmonic comb from the connected
    two-time dipole correlation.

    With the linearized (first-Born) emission ``δa_q = −i g ∫ δd(t) e^{iω_q t} dt``
    of a mode coupled through ``g d (a + a†)``, the displacements and the
    normally ordered moments are

    ``α_q = −i g ∫ ⟨d(t)⟩ e^{iω_q t} dt``,
    ``N_qq' = ⟨δa_q†δa_q'⟩ = g² ∬ K(t,t') e^{−iω_q t + iω_q' t'} dt dt'``,
    ``M_qq' = ⟨δa_qδa_q'⟩ = −g² ∬ K_T(t,t') e^{i(ω_q t + ω_q' t')} dt dt'``,

    with ``K(t,t') = ⟨d(t)d(t')⟩ − ⟨d(t)⟩⟨d(t')⟩`` (Hermitian in ``t,t'``; ``kernel[k, j] = K(t_k, t_j)``) and ``K_T`` its time-ordered version,
    ``K_T(t,t') = K(max(t,t'), min(t,t'))``: the Dyson series orders the two
    emission times, so the pair moment sees the emitter's retarded response
    to the vacuum field as well as its fluctuations (the unordered kernel is
    off by O(1), the omitted ``(−i)²`` rotates the ellipse by 90°; both are
    fixed by the exact emitter–mode oracle of the identity registry).  The state is assembled by
    :meth:`MultimodeGaussianState.from_moments`, the covariance convention
    shared with the current-correlation routes of the finite chains and the
    Hubbard ring.  A c-number source (``kernel = 0``) gives exactly coherent
    light; squeezing and pair entanglement come from the connected kernel
    only.  Valid to second order in ``g`` (no back-action on the emitter).
    """
    omegas = np.asarray(harmonic_omegas, dtype=float)
    t = np.asarray(t, dtype=float)
    K = np.asarray(kernel, dtype=complex)
    # trapezoid weights, the same quadrature as the displacement integral: a connected correlation does not vanish at
    # the ends of the pulse (an emitter fluctuates in its ground state), so the boundary rows and columns of the
    # double integral carry half weight; the rectangular sum leaves an O(dt) error that does not scale with g
    wq = quadrature.weights(t)                               # numerics.quadrature: one rule for every route
    E = np.exp(1j * np.outer(omegas, t))                     # E[q, k] = e^{i ω_q t_k}
    Ew = E * wq[None, :]
    alphas = -1j * coupling * (Ew @ np.asarray(dipole_mean))   # the same trapezoid weights as the two double integrals
    N = coupling**2 * (np.conj(Ew) @ K @ Ew.T)              # Σ_kj w_k e^{-iω_q t_k} K_kj w_j e^{iω_q' t_j}
    # pair moment: the Dyson series time-orders the two emission times, so M uses the time-ordered connected
    # correlator K_T(t,t') = K(max(t,t'), min(t,t')) (K[k, j] = ⟨d(t_k)d(t_j)⟩_c with t_k ≥ t_j below the diagonal)
    KT = np.tril(K, -1)
    KT = KT + KT.T + np.diag(np.diag(K))
    M = -coupling**2 * (Ew @ KT @ Ew.T)                     # −Σ_kj w_k e^{iω_q t_k} K_T,kj w_j e^{iω_q' t_j}
    N = 0.5 * (N + N.conj().T)
    M = 0.5 * (M + M.T)
    st = MultimodeGaussianState.from_moments(alphas, N, M)
    st.modes = tuple(Mode("frequency", q, center=float(w)) for q, w in enumerate(omegas))
    return st


# ---------------------------------------------------------------------------
# Theidel-style intensity-covariance analysis
# ---------------------------------------------------------------------------

def _complex_moments(state: MultimodeGaussianState
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(ᾱ, m, s): displacements, ⟨δa†δa⟩ and ⟨δaδa⟩ matrices."""
    n = state.n_modes
    alph = np.array([(state.mean[2 * k] + 1j * state.mean[2 * k + 1])
                     / np.sqrt(2.0) for k in range(n)])
    m = np.zeros((n, n), dtype=complex)   # m_ij = <da_i^dag da_j>
    s = np.zeros((n, n), dtype=complex)   # s_ij = <da_i da_j>
    for i in range(n):
        for j in range(n):
            Vxx = state.cov[2 * i, 2 * j]
            Vxp = state.cov[2 * i, 2 * j + 1]
            Vpx = state.cov[2 * i + 1, 2 * j]
            Vpp = state.cov[2 * i + 1, 2 * j + 1]
            m[i, j] = 0.5 * (Vxx + Vpp + 1j * (Vxp - Vpx)) \
                - 0.5 * (1.0 if i == j else 0.0)
            s[i, j] = 0.5 * (Vxx - Vpp + 1j * (Vxp + Vpx))
    return alph, m, s


def intensity_covariance(state: MultimodeGaussianState,
                         subtract_shot_noise: bool = False) -> np.ndarray:
    """Shot-to-shot photon-number covariance C_ij = Cov(n_i, n_j).

    For a (displaced) Gaussian state with ``mᵢⱼ = ⟨δaᵢ†δaⱼ⟩`` and
    ``sᵢⱼ = ⟨δaᵢδaⱼ⟩`` (Wick's theorem on ``δnᵢ = ᾱᵢ*δaᵢ + ᾱᵢδaᵢ† +
    :δaᵢ†δaᵢ:``, using ``⟨δaᵢδaⱼ†⟩ = mᵢⱼ* + δᵢⱼ``):
    ``Cov(nᵢ,nⱼ) = |mᵢⱼ|² + |sᵢⱼ|² + 2Re[ᾱᵢ ᾱⱼ* mᵢⱼ + ᾱᵢ* ᾱⱼ* sᵢⱼ]
    + δᵢⱼ n̄ᵢ`` — the diagonal carries the shot-noise commutator term
    (thermal Var = n̄² + n̄, coherent Var = n̄ exactly).  The ordering
    of the conjugates in the ``m`` term matters off the diagonal: it
    pairs ``ᾱᵢ`` (from ``ᾱᵢδaᵢ†``) with ``ᾱⱼ*`` (from ``ᾱⱼ*δaⱼ``) and
    ``mᵢⱼ``; for ``i = j`` both orderings reduce to ``|ᾱᵢ|²mᵢᵢ``, so
    single-mode statistics cannot distinguish them.  Anchors: displaced
    thermal light split on a beam splitter with a phase in one arm,
    ``Cov(n₁,n₂) = t²r²n̄² + 2trn̄ Re(ᾱ₁*ᾱ₂e^{−iθ})``, and the Fock-space
    oracle :func:`ultrafastq.benchmarks.number_covariance_fock_oracle`
    on states with non-collinear displacement phases, and the quadrature
    Isserlis route of :func:`ultrafastq.gaussian_multimode.mixture._gaussian_nn`.
    This is exactly the matrix the Theidel-type multi-channel records
    measure. For supermode (Schmidt) analysis use
    ``subtract_shot_noise=True``: the Poissonian floor n̄ᵢ on the
    diagonal otherwise masks the perturbative correlations, and
    experiments extract the EXCESS covariance for exactly this reason —
    then feed :func:`ultrafastq.expdesign.schmidt_mode_decomposition`.
    """
    alph, m, s = _complex_moments(state)
    n = state.n_modes
    nbar = state.mean_photon_numbers()
    C = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            C[i, j] = (abs(m[i, j]) ** 2 + abs(s[i, j]) ** 2
                       + 2.0 * np.real(alph[i] * np.conj(alph[j]) * m[i, j]
                                       + np.conj(alph[i]) * np.conj(alph[j])
                                       * s[i, j]))
            if i == j and not subtract_shot_noise:
                # commutator (shot-noise) term: Var n includes +<n>
                C[i, j] += nbar[i]
    return C


def cross_g2(state: MultimodeGaussianState, i: int, j: int) -> dict[str, Any]:
    """Normalized cross-correlation g²(i,j) and the Cauchy–Schwarz test.

    ``g²ᵢⱼ = ⟨nᵢnⱼ⟩/(⟨nᵢ⟩⟨nⱼ⟩)``; for i = j the auto-correlation.
    Anchors: TMSV cross ``g²_× = 2 + 1/sinh²r`` with thermal autos
    (g² = 2) → Cauchy–Schwarz ratio ``(2 + 1/n̄)/2 > 1`` (non-classical).
    ``cs_violated`` requires the signed margin ``g²ᵢⱼ − √(g²ᵢᵢg²ⱼⱼ)`` to
    exceed a round-off tolerance (``1e-9`` relative): modes that share a single
    squeezed supermode sit *exactly* at the boundary (margin ~1e-16) and are
    not reported as violating.  For measured correlations use
    :func:`ultrafastq.expdesign.cauchy_schwarz_witness` with standard errors.
    """
    C = intensity_covariance(state)
    nbar = state.mean_photon_numbers()
    g2_ij = 1.0 + C[i, j] / max(nbar[i] * nbar[j], 1e-300)
    if i == j:
        # remove the +<n> shot-noise term: <n(n-1)> = <n^2> - <n>
        g2_ij = 1.0 + (C[i, i] - nbar[i]) / max(nbar[i] ** 2, 1e-300)
    g2_ii = 1.0 + (C[i, i] - nbar[i]) / max(nbar[i] ** 2, 1e-300)
    g2_jj = 1.0 + (C[j, j] - nbar[j]) / max(nbar[j] ** 2, 1e-300)
    bound = np.sqrt(g2_ii * g2_jj)
    margin = float(g2_ij - bound)
    tol = 1e-9 * max(1.0, abs(g2_ij), abs(bound))
    return {
        "g2_cross": float(g2_ij),
        "g2_auto_i": float(g2_ii),
        "g2_auto_j": float(g2_jj),
        "cs_ratio": float(g2_ij / bound) if bound > 0 else np.inf,
        "cs_margin": margin,                       # g2_ij − sqrt(g2_ii g2_jj); zero at the classical boundary
        "cs_tolerance": float(tol),
        "cs_violated": bool(i != j and margin > tol),   # a violation must exceed round-off; a rank-one comb sits at the boundary
    }
