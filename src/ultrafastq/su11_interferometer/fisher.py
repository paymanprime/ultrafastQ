# SPDX-License-Identifier: MIT
"""Fisher-information layer for the SU(1,1) interferometer.

Puts the module's moment-based sensitivities on the rigorous footing
of estimation theory and quantifies readout optimality:

* :func:`gaussian_qfi` — general Gaussian quantum Fisher information
  (mixed states included), in the library's Var(vacuum) = ½
  convention: ``F_Q = 2 vec(Σ')ᵀ (4Σ⊗Σ − Ω⊗Ω)⁺ vec(Σ') + μ'ᵀΣ⁻¹μ'``
  — calibrated against three exact anchors (coherent 4|α|²,
  squeezed-vacuum phase 2sinh²2r, TMSV arm-phase sinh²2r, each to
  1e-7).
* :func:`quantum_fisher_information` — the SU(1,1) QFI at two stages:
  ``"post_encoding"`` (probe + internal loss only — the fundamental
  limit, invariant under the second amplifier and thus under the gain
  unbalance k) and ``"at_detector"`` (after OPA2 + detection loss —
  what any readout of the detected state can at best extract). The
  gap between the two, and its closure by increasing k, is the
  Manceau loss-tolerance story in Fisher language.
* :func:`classical_fisher_information` — per-readout CFI:
  ``"direct"`` (the moment-based total-photon estimator, including
  dark counts and electronic noise), ``"homodyne"`` (LO-phase-
  optimized 1D Gaussian outcome, ``F = m'²/v + v'²/(2v²)``), and
  ``"pnr"`` (full photon-number-resolving CFI
  ``Σ (∂P/∂φ)²/P`` over the joint count distribution, via qutip
  truncation; ideal PNR saturates the QFI).
* :func:`fisher_summary` — one table: QFI at both stages, CFI per
  readout, and readout efficiencies CFI/QFI.

Also: :func:`ultrafastq.su11_interferometer.phase_sensitivity` gains
``dark_counts`` (Poissonian, per detector per shot) and
``electronic_noise_var`` — φ-independent noise floors that degrade
the direct readout without touching the signal slope.

The chain rule of the module: QFI(post-encoding) ≥ QFI(at detector)
≥ CFI(readout) = 1/(Δφ)² for an efficient estimator.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from ..gaussian_multimode import (
    MultimodeGaussianState,
    phase_symplectic,
    two_mode_squeezer_symplectic,
)
from .su11 import su11_state

# ---------------------------------------------------------------------------
# general Gaussian QFI
# ---------------------------------------------------------------------------

def _omega(n: int) -> np.ndarray:
    O = np.zeros((2 * n, 2 * n))
    for k in range(n):
        O[2 * k, 2 * k + 1] = 1.0
        O[2 * k + 1, 2 * k] = -1.0
    return O


def gaussian_qfi(state_fn: Callable[[float], MultimodeGaussianState],
                 phi: float, dphi: float = 1e-4) -> float:
    """Quantum Fisher information of a Gaussian family φ ↦ state.

    Var(vacuum) = ½ convention; numeric central differences for
    (μ', Σ'); pseudo-inverse handles the pure-state singularity of
    ``M = 4Σ⊗Σ − Ω⊗Ω``.
    """
    sp, sm, s0 = state_fn(phi + dphi), state_fn(phi - dphi), \
        state_fn(phi)
    dS = (sp.cov - sm.cov) / (2 * dphi)
    dm = (sp.mean - sm.mean) / (2 * dphi)
    S = s0.cov
    O = _omega(S.shape[0] // 2)
    M = 4.0 * np.kron(S, S) - np.kron(O, O)
    v = dS.reshape(-1)
    term_cov = 2.0 * float(v @ np.linalg.pinv(M, rcond=1e-10) @ v)
    term_mean = float(dm @ np.linalg.solve(S, dm))
    return term_cov + term_mean


def _probe_state(r1: float, phi: float,
                 eta_internal: float = 1.0) -> MultimodeGaussianState:
    """Post-encoding state: TMS(r₁) → internal loss → phase φ on the
    signal arm (no OPA2, no detection loss)."""
    st = MultimodeGaussianState.vacuum(2).apply_symplectic(
        two_mode_squeezer_symplectic(2, 0, 1, r1))
    if eta_internal < 1.0:
        st = st.loss([eta_internal, eta_internal])
    return st.apply_symplectic(phase_symplectic([phi, 0.0]))


def quantum_fisher_information(
    r1: float,
    phi: float = 1e-3,
    unbalance: float = 1.0,
    eta_internal: float = 1.0,
    eta_detection: float = 1.0,
    stage: str = "post_encoding",
    scan_phi: bool = False,
) -> dict:
    """SU(1,1) QFI at the chosen stage.

    With ``scan_phi=True`` the working point is optimized over a φ
    grid (returns ``qfi`` at the best point plus ``phi_opt``): under
    detection loss with k > 1 the optimum SHIFTS away from the dark
    fringe — evaluating only at φ → 0 misses the Manceau protection.

    ``"post_encoding"``: fundamental limit of the probe (ideal: exactly sinh²2r₁ = ⟨N⟩(⟨N⟩+2), the Yurke/QCRB identity;
    independent of k and of eta_detection by construction). ``"at_detector"``: after OPA2(−k·r₁) and detection loss —
    the ceiling for ANY readout of the detected light.
    """
    if stage == "post_encoding":
        fn = lambda p: _probe_state(r1, p, eta_internal)  # noqa: E731
    elif stage == "at_detector":
        fn = lambda p: su11_state(r1, p, unbalance,       # noqa: E731
                                  eta_internal, eta_detection)
    else:
        raise ValueError("stage must be 'post_encoding' or "
                         "'at_detector'")
    if scan_phi:
        grid = np.concatenate([np.logspace(-3, -0.5, 10),
                               np.linspace(0.4, np.pi - 0.05, 14)])
        vals = [gaussian_qfi(fn, p) for p in grid]
        i = int(np.argmax(vals))
        F, phi = vals[i], float(grid[i])
    else:
        F = gaussian_qfi(fn, phi)
    n_ps = 2.0 * np.sinh(r1) ** 2
    return {
        "qfi": float(F),
        "qcrb_delta_phi": float(1.0 / np.sqrt(F)) if F > 0 else np.inf,
        "ideal_qfi": float(n_ps * (n_ps + 2.0)),
        "stage": stage,
        "phi_opt": float(phi),
    }


# ---------------------------------------------------------------------------
# classical Fisher information per readout
# ---------------------------------------------------------------------------

def _cfi_direct(r1, phi, unbalance, eta_internal, eta_detection,
                dark_counts, electronic_noise_var, dphi) -> float:
    from .su11 import _n_total_stats

    def stats(p):
        return _n_total_stats(su11_state(r1, p, unbalance,
                                         eta_internal, eta_detection))

    n_p, _ = stats(phi + dphi)
    n_m, _ = stats(phi - dphi)
    _, var = stats(phi)
    var += 2.0 * dark_counts + electronic_noise_var
    slope = (n_p - n_m) / (2 * dphi)
    return float(slope**2 / var) if var > 0 else 0.0


def _cfi_homodyne(r1, phi, unbalance, eta_internal, eta_detection,
                  dphi, n_theta) -> tuple[float, float]:
    def quad_stats(p, th):
        st = su11_state(r1, p, unbalance, eta_internal, eta_detection)
        u = np.zeros(4)
        u[0], u[1] = np.cos(th), np.sin(th)
        return float(u @ st.mean), float(u @ st.cov @ u)

    best, th_best = 0.0, 0.0
    for th in np.linspace(0, np.pi, n_theta, endpoint=False):
        m_p, v_p = quad_stats(phi + dphi, th)
        m_m, v_m = quad_stats(phi - dphi, th)
        _, v0 = quad_stats(phi, th)
        dm = (m_p - m_m) / (2 * dphi)
        dv = (v_p - v_m) / (2 * dphi)
        F = dm**2 / v0 + dv**2 / (2 * v0**2)
        if F > best:
            best, th_best = float(F), float(th)
    return best, th_best


def _cfi_pnr(r1, phi, unbalance, eta_internal, eta_detection,
             dphi, dim) -> float:
    if eta_internal < 1.0 or eta_detection < 1.0:
        raise NotImplementedError("PNR CFI implemented for the "
                                  "lossless chain")
    import qutip as qt

    a = qt.tensor(qt.destroy(dim), qt.qeye(dim))
    b = qt.tensor(qt.qeye(dim), qt.destroy(dim))

    def probs(p):
        S1 = (r1 * (a * b - a.dag() * b.dag())).expm()
        R = (1j * p * a.dag() * a).expm()
        S2 = (-unbalance * r1 * (a * b - a.dag() * b.dag())).expm()
        psi = S2 * R * S1 * qt.tensor(qt.basis(dim, 0),
                                      qt.basis(dim, 0))
        P = np.abs(psi.full().reshape(dim, dim)) ** 2
        return P / P.sum()

    P0 = probs(phi)
    dP = (probs(phi + dphi) - probs(phi - dphi)) / (2 * dphi)
    mask = P0 > 1e-14
    return float(np.sum(dP[mask] ** 2 / P0[mask]))


def classical_fisher_information(
    r1: float,
    readout: str = "direct",
    phi: float = 1e-3,
    unbalance: float = 1.0,
    eta_internal: float = 1.0,
    eta_detection: float = 1.0,
    dark_counts: float = 0.0,
    electronic_noise_var: float = 0.0,
    dphi: float = 1e-4,
    n_theta: int = 60,
    dim: int = 25,
) -> dict:
    """CFI of a specific readout at the working point.

    ``"direct"`` — moment-based total-photon estimator (with dark
    counts / electronic noise); ``"homodyne"`` — best LO phase;
    ``"pnr"`` — full joint photon-number CFI (qutip, lossless chain).
    """
    if readout == "direct":
        F = _cfi_direct(r1, phi, unbalance, eta_internal,
                        eta_detection, dark_counts,
                        electronic_noise_var, dphi)
        extra = {}
    elif readout == "homodyne":
        F, th = _cfi_homodyne(r1, phi, unbalance, eta_internal,
                              eta_detection, dphi, n_theta)
        extra = {"lo_phase_opt": th}
    elif readout == "pnr":
        F = _cfi_pnr(r1, phi, unbalance, eta_internal, eta_detection,
                     dphi, dim)
        extra = {"fock_dim": dim}
    else:
        raise ValueError("readout must be 'direct', 'homodyne' or "
                         "'pnr'")
    return {"cfi": float(F),
            "delta_phi": float(1.0 / np.sqrt(F)) if F > 0 else np.inf,
            "readout": readout, **extra}


def fisher_summary(
    r1: float,
    phi: float = 1e-3,
    unbalance: float = 1.0,
    eta_internal: float = 1.0,
    eta_detection: float = 1.0,
    dark_counts: float = 0.0,
    include_pnr: bool = True,
) -> dict:
    """QFI at both stages + CFI per readout + readout efficiencies
    (CFI / QFI-at-detector)."""
    lossy = eta_internal < 1.0 or eta_detection < 1.0
    q_probe = quantum_fisher_information(r1, phi, unbalance,
                                         eta_internal, eta_detection,
                                         "post_encoding")
    q_det = quantum_fisher_information(r1, phi, unbalance,
                                       eta_internal, eta_detection,
                                       "at_detector", scan_phi=lossy)
    if lossy:
        phi = q_det["phi_opt"]   # evaluate readouts where QFI peaks
    readouts = ["direct", "homodyne"]
    if include_pnr and eta_internal == 1.0 and eta_detection == 1.0:
        readouts.append("pnr")
    cfi = {}
    for ro in readouts:
        cfi[ro] = classical_fisher_information(
            r1, ro, phi, unbalance, eta_internal, eta_detection,
            dark_counts=dark_counts)
    return {
        "qfi_post_encoding": q_probe["qfi"],
        "qfi_at_detector": q_det["qfi"],
        "cfi": {k: v["cfi"] for k, v in cfi.items()},
        "readout_efficiency": {
            k: v["cfi"] / q_det["qfi"] for k, v in cfi.items()},
        "loss_gap": q_probe["qfi"] - q_det["qfi"],
    }


def su11_covariance_jax(r1, phi, unbalance: float = 1.0):
    """JAX-traceable covariance (Var(vacuum) = ½, xpxp ordering) of the
    lossless SU(1,1) chain TMS(r₁) → phase φ on mode 1 → TMS(−k r₁), for
    automatic differentiation with respect to φ (or r₁)."""
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    ch, sh = jnp.cosh(r1), jnp.sinh(r1)
    S1 = jnp.array([[ch, 0, sh, 0], [0, ch, 0, -sh], [sh, 0, ch, 0], [0, -sh, 0, ch]])
    c, s_ = jnp.cos(phi), jnp.sin(phi)
    R = jnp.array([[c, -s_, 0, 0], [s_, c, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]])
    ch2, sh2 = jnp.cosh(-unbalance * r1), jnp.sinh(-unbalance * r1)
    S2 = jnp.array([[ch2, 0, sh2, 0], [0, ch2, 0, -sh2], [sh2, 0, ch2, 0], [0, -sh2, 0, ch2]])
    S = S2 @ R @ S1
    return 0.5 * S @ S.T


def qfi_autodiff(state_fn=None, phi: float = 0.0, backend: str = "auto", cov_fn=None, mean_fn=None) -> dict:
    """Quantum Fisher information of a Gaussian family with automatic
    differentiation when JAX is installed.

    Two ways to supply the family: ``state_fn(phi) -> MultimodeGaussianState``
    (NumPy-based, differentiated by finite differences with
    :func:`gaussian_qfi`), or JAX-traceable ``cov_fn(phi)`` (and optional
    ``mean_fn(phi)``) such as :func:`su11_covariance_jax`, differentiated
    exactly with ``jax.jacfwd``.  The covariance term uses the same
    convention as :func:`gaussian_qfi`, ``2 vec(Σ')ᵀ (4Σ⊗Σ − Ω⊗Ω)⁺ vec(Σ')``,
    so the two routes agree to the finite-difference error.  ``backend`` is
    ``"auto"`` (JAX when available and ``cov_fn`` is given), ``"jax"``
    (raise if unavailable) or ``"fd"``."""
    try:
        import jax
        import jax.numpy as jnp
        jax.config.update("jax_enable_x64", True)      # the pure-state pseudo-inverse needs double precision
        have = True
    except ImportError:
        have = False
    if backend == "jax" and not have:
        raise RuntimeError("jax is not installed (pip install 'ultrafastq[jax]')")
    if backend == "jax" and cov_fn is None:
        raise ValueError("the jax backend needs a JAX-traceable cov_fn (e.g. su11_covariance_jax)")
    if cov_fn is None or not have or backend == "fd":
        if state_fn is None:
            raise ValueError("give state_fn (finite differences) or cov_fn (JAX)")
        return {"qfi": float(gaussian_qfi(state_fn, phi)), "backend": "finite-difference"}
    S = jnp.asarray(cov_fn(phi))
    dS = jax.jacfwd(cov_fn)(phi)
    n = S.shape[0] // 2
    O = jnp.kron(jnp.eye(n), jnp.array([[0.0, 1.0], [-1.0, 0.0]]))
    M = 4.0 * jnp.kron(S, S) - jnp.kron(O, O)
    v = dS.reshape(-1)
    term_cov = 2.0 * v @ jnp.linalg.pinv(M, rtol=1e-10) @ v
    term_mean = 0.0
    if mean_fn is not None:
        dm = jax.jacfwd(mean_fn)(phi)
        term_mean = dm @ jnp.linalg.solve(S, dm)
    return {"qfi": float(term_cov + term_mean), "backend": "jax (forward-mode autodiff)"}
