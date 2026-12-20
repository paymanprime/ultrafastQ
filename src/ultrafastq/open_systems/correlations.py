# SPDX-License-Identifier: MIT
"""Two-time correlations by the quantum regression theorem, feeding the cumulant ladder."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy.linalg import expm

from ..correlations import Cumulants
from ..numerics import quadrature
from .generators import LindbladGenerator


def _propagate_operator(gen: LindbladGenerator, X: np.ndarray, t0: float, tau: float, n_sub: int = 1) -> np.ndarray:
    """e^{L τ} X for a (possibly time-dependent) generator, in n_sub midpoint steps."""
    d = X.shape[0]
    vec = np.asarray(X, dtype=complex).reshape(-1)
    dt = tau / max(int(n_sub), 1)
    for k in range(max(int(n_sub), 1)):
        vec = expm(gen.superoperator(t0 + (k + 0.5) * dt) * dt) @ vec
    return vec.reshape(d, d)


def _delays(taus) -> np.ndarray:
    """The delays τ of a correlation, propagated one after the other: non-negative and ascending."""
    tau = np.atleast_1d(np.asarray(taus, dtype=float))
    if tau.ndim != 1 or (tau.size and (tau[0] < 0.0 or np.any(np.diff(tau) < 0.0))):
        raise ValueError("the delays must be non-negative and ascending: the correlation is propagated from each delay to "
                         "the next (sort them, and take a negative delay from the conjugate correlation)")
    return tau


def two_time(gen: LindbladGenerator, rho0: np.ndarray, a_op: np.ndarray, b_op: np.ndarray, t: float,
             taus: np.ndarray, *, n_sub: int = 1) -> np.ndarray:
    """⟨A(t + τ) B(t)⟩ = Tr[A e^{Lτ}(B ρ(t))] by the quantum regression theorem (Born–Markov), at the delays ``taus``
    (non-negative and ascending)."""
    gen.require_markov()
    A = np.asarray(a_op, dtype=complex)
    B = np.asarray(b_op, dtype=complex)
    taus = _delays(taus)
    rho_t = _propagate_operator(gen, np.asarray(rho0, dtype=complex), 0.0, float(t), n_sub) if t > 0 else np.asarray(rho0, dtype=complex)
    out = []
    X = B @ rho_t
    prev = 0.0
    for tau in taus:
        X = _propagate_operator(gen, X, float(t) + prev, float(tau) - prev, n_sub) if tau > prev else X
        prev = float(tau)
        out.append(complex(np.trace(A @ X)))
    return np.array(out)


def g2_tau(gen: LindbladGenerator, rho0: np.ndarray, lowering: np.ndarray, t: float, taus: np.ndarray, **kw) -> np.ndarray:
    """g⁽²⁾(τ) = ⟨a†(t)a†(t+τ)a(t+τ)a(t)⟩ / (⟨a†a⟩(t)⟨a†a⟩(t+τ)) in the regression-theorem form, at the delays
    ``taus`` (non-negative and ascending)."""
    a = np.asarray(lowering, dtype=complex)
    ad = a.conj().T
    taus = _delays(taus)
    rho_t = _propagate_operator(gen, np.asarray(rho0, dtype=complex), 0.0, float(t), kw.get("n_sub", 1)) if t > 0 else np.asarray(rho0, dtype=complex)
    n_t = float(np.real(np.trace(ad @ a @ rho_t)))
    X = a @ rho_t @ ad
    out, prev = [], 0.0
    for tau in taus:
        X = _propagate_operator(gen, X, float(t) + prev, float(tau) - prev, kw.get("n_sub", 1)) if tau > prev else X
        prev = float(tau)
        num = float(np.real(np.trace(ad @ a @ X)))
        rho_tau = _propagate_operator(gen, rho_t, float(t), float(tau), kw.get("n_sub", 1)) if tau > 0 else rho_t
        n_tau = float(np.real(np.trace(ad @ a @ rho_tau)))
        out.append(num / (n_t * n_tau) if n_t * n_tau > 0 else float("nan"))
    return np.array(out)


def emission_spectrum(gen: LindbladGenerator, rho0: np.ndarray, lowering: np.ndarray, t: float, taus: np.ndarray,
                      omegas: np.ndarray, *, connected: bool = True, **kw) -> np.ndarray:
    """Wiener–Khinchin: S(ω) = 2 Re ∫ dτ e^{-iωτ} ⟨a†(t+τ) a(t)⟩_c over the given delays (non-negative and
    ascending), with ω the emitted frequency in the frame of the generator (a transition at +ω₀ emits at ω = +ω₀).

    ``connected=True`` (the incoherent spectrum) subtracts ⟨a†(t+τ)⟩⟨a(t)⟩, the mean field at the two times, so the
    elastic (coherent) line, which does not decay in τ, is not turned into window sidelobes; ``connected=False`` keeps
    it. In the steady state the subtracted product is |⟨a⟩|²; for a state that still evolves at t the mean field is
    propagated along the delays with the state, and the connected correlation decays as the correlations do.
    """
    a = np.asarray(lowering, dtype=complex)
    ad = a.conj().T
    taus = _delays(taus)
    corr = two_time(gen, rho0, ad, a, t, taus, **kw)
    if connected:
        n_sub = kw.get("n_sub", 1)
        rho = _propagate_operator(gen, np.asarray(rho0, dtype=complex), 0.0, float(t), n_sub) if t > 0 else np.asarray(rho0, dtype=complex)
        mean_a = complex(np.trace(a @ rho))
        mean_ad, prev = [], 0.0
        for tau in taus:                                    # ⟨a†(t+τ)⟩ along the delays
            rho = _propagate_operator(gen, rho, float(t) + prev, float(tau) - prev, n_sub) if tau > prev else rho
            prev = float(tau)
            mean_ad.append(complex(np.trace(ad @ rho)))
        corr = corr - np.array(mean_ad) * mean_a
    w = quadrature.weights(taus)
    return np.array([2.0 * np.real(np.sum(w * np.exp(-1j * om * taus) * corr)) for om in np.asarray(omegas, float)])


def cumulants_from_lindblad(gen: LindbladGenerator, rho0: np.ndarray, coupling_op: np.ndarray, grid: np.ndarray,
                            modes: tuple, coupling: float, *, three_point: Optional[Callable] = None) -> Cumulants:
    """The dissipative emitter as a source: ⟨d(t)⟩ and the connected two-time correlation ⟨d(t_k) d(t_j)⟩_c on ``grid``
    by the regression theorem, handed to the cumulant ladder (never materialized beyond the two-time kernel)."""
    from ..correlations import cumulants_from_kernel
    gen.require_markov()
    D = np.asarray(coupling_op, dtype=complex)
    t = np.asarray(grid, dtype=float)
    n = t.size
    d = D.shape[0]
    steps = [expm(gen.superoperator(0.5 * (t[k] + t[k - 1])) * (t[k] - t[k - 1])) for k in range(1, n)]   # one per step
    rho = np.asarray(rho0, dtype=complex).reshape(-1)
    rhos = [rho]
    for k in range(1, n):
        rho = steps[k - 1] @ rho
        rhos.append(rho)
    Dvec_left = np.kron(D, np.eye(d))                    # vec(D X) = (D ⊗ I) vec(X)
    trace_D = np.eye(d).reshape(-1) @ np.kron(D, np.eye(d))       # Tr(D X) as a linear functional on vec(X)
    d_mean = np.array([trace_D @ r for r in rhos])
    K = np.zeros((n, n), dtype=complex)
    for j in range(n):                                   # K[k, j] = <d(t_k) d(t_j)> for t_k >= t_j
        X = Dvec_left @ rhos[j]
        K[j, j] = trace_D @ X
        for k in range(j + 1, n):
            X = steps[k - 1] @ X
            K[k, j] = trace_D @ X
    K = K - np.outer(d_mean, d_mean)
    K = np.tril(K) + np.tril(K, -1).conj().T                # Hermitian completion
    cum = cumulants_from_kernel(np.real_if_close(d_mean), K, t, modes, coupling, three_point=three_point)
    return Cumulants(cum.order, cum.modes, cum.grid, cum.contract, cum.coupling,
                     {**dict(cum.meta), "source": "lindblad", "markov": gen.markov})


__all__ = ["two_time", "g2_tau", "emission_spectrum", "cumulants_from_lindblad"]
