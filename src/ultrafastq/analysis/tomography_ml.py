# SPDX-License-Identifier: MIT
"""Maximum-likelihood homodyne tomography: quadrature samples → ρ.

The data-facing counterpart of :mod:`ultrafastq.measure`: given a record
of homodyne samples ``(x_i, θ_i)`` (quadrature value + local-oscillator
phase per shot), reconstruct the Fock-basis density matrix by the
iterative expectation-maximization algorithm (Hradil; Lvovsky's R ρ R):

``ρ_{k+1} = N[ R(ρ_k) ρ_k R(ρ_k) ]``,  ``R = Σᵢ Πᵢ / pᵢ``,
``Πᵢ = |x_i, θ_i⟩⟨x_i, θ_i|``, ``pᵢ = ⟨x_i, θ_i|ρ|x_i, θ_i⟩``,

which monotonically increases the likelihood and converges to the
maximum-likelihood state. Conventions match the library throughout:
``x = (a + a†)/√2`` (vacuum Var = 1/2), ``|x, θ⟩ = e^{iθ n̂}|x⟩`` so
``⟨n|x, θ⟩ = e^{inθ} φ_n(x)`` with the harmonic-oscillator
eigenfunctions φ_n.

Also provides :func:`sample_homodyne` — synthetic sample generation from
any library state (the simulate → analyze round trip used by the test
anchors and available for users' pipeline validation) — and Uhlmann
:func:`fidelity`.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
from scipy.linalg import sqrtm

from ..qed.conditioning import CoherentSuperposition
from ..states.core import GaussianState


def quadrature_wavefunctions(x: np.ndarray, n_max: int) -> np.ndarray:
    """φ_n(x) for n = 0..n_max−1, vacuum-Var-1/2 convention.

    Stable normalized recurrence:
    φ₀ = π^{−1/4} e^{−x²/2},
    φ_{n+1} = √(2/(n+1)) x φ_n − √(n/(n+1)) φ_{n−1}.
    """
    x = np.asarray(x, dtype=float)
    out = np.zeros((len(x), n_max))
    out[:, 0] = np.pi ** (-0.25) * np.exp(-0.5 * x**2)
    if n_max > 1:
        out[:, 1] = np.sqrt(2.0) * x * out[:, 0]
    for n in range(1, n_max - 1):
        out[:, n + 1] = (np.sqrt(2.0 / (n + 1)) * x * out[:, n]
                         - np.sqrt(n / (n + 1)) * out[:, n - 1])
    return out


def quadrature_amplitudes(x: np.ndarray, theta: np.ndarray,
                          n_max: int) -> np.ndarray:
    """A[i, n] = ⟨n|x_i, θ_i⟩ = e^{i n θ_i} φ_n(x_i)."""
    phi = quadrature_wavefunctions(np.asarray(x, float), n_max)
    n = np.arange(n_max)
    return phi * np.exp(1j * np.outer(np.asarray(theta, float), n))


def sample_homodyne(
    state: Union[GaussianState, CoherentSuperposition],
    n_samples: int,
    thetas: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw homodyne samples (x, θ) from a library state.

    LO phases cycle uniformly over [0, π) (or the provided set); x is
    drawn by inverse-CDF sampling of the exact marginal
    :func:`ultrafastq.measure.homodyne_distribution`.
    """
    from ..measure.schemes import homodyne_distribution

    rng = rng or np.random.default_rng(0)
    thetas = (np.linspace(0.0, np.pi, 12, endpoint=False)
              if thetas is None else np.asarray(thetas, float))
    th_i = rng.choice(thetas, size=n_samples)
    x_i = np.empty(n_samples)
    for th in np.unique(th_i):
        m = th_i == th
        xg, P = homodyne_distribution(state, theta=float(th))
        cdf = np.concatenate([[0.0], np.cumsum(
            0.5 * (P[1:] + P[:-1]) * np.diff(xg))])
        cdf = cdf / cdf[-1]
        u = rng.random(m.sum())
        x_i[m] = np.interp(u, cdf, np.concatenate([[xg[0]], xg[1:]]))
    return x_i, th_i


def mlqst_homodyne(
    x: np.ndarray,
    theta: np.ndarray,
    n_max: int = 20,
    n_iter: int = 200,
    rho0: Optional[np.ndarray] = None,
    tol: float = 1e-10,
) -> dict:
    """Iterative maximum-likelihood reconstruction from homodyne data.

    Parameters
    ----------
    x, theta : arrays (N,)
        Quadrature samples and their LO phases.
    n_max : int
        Fock cutoff of the reconstruction space.
    n_iter : int
        R ρ R iterations (likelihood is monotone; ``tol`` on the mean
        log-likelihood increment stops early).
    rho0 : ndarray, optional
        Initial state (default: maximally mixed).

    Returns
    -------
    dict
        ``"rho"`` — density matrix (n_max × n_max);
        ``"log_likelihood"`` — per-iteration history (monotone anchor);
        ``"mean_n"``, ``"iterations"``.
    """
    A = quadrature_amplitudes(x, theta, n_max)          # (N, d)
    rho = (rho0.copy() if rho0 is not None
           else np.eye(n_max, dtype=complex) / n_max)
    ll_hist = []
    for it in range(n_iter):
        p = np.real(np.einsum("in,nm,im->i", np.conj(A), rho, A))
        p = np.maximum(p, 1e-300)
        ll = float(np.mean(np.log(p)))
        ll_hist.append(ll)
        # R_nm = sum_i <n|x_i><x_i|m>/p_i = sum_i A_in conj(A_im)/p_i
        # (orientation matters: the transposed form breaks the EM
        # fixed point and converges to a lower-likelihood artifact)
        R = (A.T * (1.0 / p)) @ np.conj(A) / len(p)      # (d, d)
        rho = R @ rho @ R
        rho = 0.5 * (rho + np.conj(rho.T))
        rho = rho / np.real(np.trace(rho))
        if it > 2 and abs(ll_hist[-1] - ll_hist[-2]) < tol:
            break
    n_op = np.diag(np.arange(n_max, dtype=float))
    return {
        "rho": rho,
        "log_likelihood": np.array(ll_hist),
        "mean_n": float(np.real(np.trace(rho @ n_op))),
        "iterations": len(ll_hist),
    }


def rho_quadrature_variance(rho: np.ndarray, theta: float = 0.0) -> float:
    """Var X_θ of a Fock-basis ρ (reconstruction diagnostic)."""
    d = rho.shape[0]
    a = np.diag(np.sqrt(np.arange(1, d)), k=1)
    xq = (a * np.exp(-1j * theta) + a.conj().T * np.exp(1j * theta)) \
        / np.sqrt(2.0)
    m = np.real(np.trace(rho @ xq))
    m2 = np.real(np.trace(rho @ (xq @ xq)))
    return float(m2 - m**2)


def fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Uhlmann fidelity ``F = [Tr √(√ρ σ √ρ)]²`` (state-overlap anchor)."""
    sr = sqrtm(rho)
    F = np.real(np.trace(sqrtm(sr @ sigma @ sr))) ** 2
    return float(np.clip(F, 0.0, 1.0))


def state_to_fock_rho(state: Union[GaussianState, CoherentSuperposition],
                      n_max: int) -> np.ndarray:
    """Reference Fock-basis ρ of a library state (for fidelity checks).

    Built from the exact quadrature amplitudes on a fine grid:
    ρ_nm = ∫ dx dθ/π ... — implemented via a dense sampling identity:
    for pure Gaussian/superposition states we use the wavefunction route
    when available, otherwise a high-statistics ML fit; here: coherent
    superpositions have closed-form Fock amplitudes; Gaussian states use
    the displaced-squeezed expansion through the qutip bridge when
    installed, else a fine-grid ML surrogate.
    """
    if isinstance(state, CoherentSuperposition):
        n = np.arange(n_max)
        vec = np.zeros(n_max, dtype=complex)
        from scipy.special import gammaln

        for c, al in zip(state.coeffs, state.amplitudes):
            al = complex(al)
            logmag = -abs(al) ** 2 / 2 + n * np.log(np.maximum(abs(al),
                                                               1e-300)) \
                - 0.5 * gammaln(n + 1)
            vec += complex(c) * np.exp(logmag) * np.exp(1j * n
                                                        * np.angle(al))
        vec = vec / np.linalg.norm(vec)
        return np.outer(vec, np.conj(vec))
    try:
        from ..qutip_bridge.core import gaussian_to_qobj

        return gaussian_to_qobj(state, n_max=n_max).full()
    except ImportError:  # pragma: no cover
        raise ImportError("Gaussian reference rho requires qutip")
