# SPDX-License-Identifier: MIT
"""Harmonic-side conditioning of joint driver–harmonic states.

A two-mode Gaussian state ``ρ_dh`` (driver mode d, harmonic mode h)
projected on a Fock state ``|n⟩`` of the harmonic mode leaves the driver
in a *non-Gaussian* state whose Wigner function is

    W_d(z_d) = 2π ∫ W_dh(z_d, z_h) W_n(z_h) d²z_h / P(n),

with ``W_n = q_n(z_h) N(z_h; 0, ½𝟙)`` a polynomial times the vacuum
Gaussian (``q_0 = 1``, ``q_1 = 2|z_h|² − 1`` in the library's convention).
For a Gaussian ``W_dh`` the ``z_h`` integral is elementary: the conditional
driver Wigner function is one polynomial×Gaussian component of degree
``2n`` — exactly representable in the LCoG for ``n = 0`` (Gaussian) and
``n = 1`` (quadratic prefactor).  Higher ``n`` needs higher-degree
components and raises ``NotImplementedError``.

:func:`joint_driver_harmonic_state` builds the joint Gaussian state of the
linearized transfer picture (Sec. III of the paper): harmonic quadratures
``δz_h = L δz_d + √(1−ℓ²) vac`` with ``L = ℓR(θ)`` and, by the same passive
coupling, ``δz_d → √(1−ℓ²) δz_d − ℓ Rᵀ vac``: the driver loses what the
harmonic gains and the pair is correlated through the shared fluctuation
(the earlier "copy" picture, driver unchanged, is not a valid state).

Anchors: a two-mode squeezed vacuum conditioned on ``|1⟩`` yields the Fock
state ``|1⟩`` with probability ``tanh²r/cosh²r``; conditioning on ``|0⟩``
yields vacuum with probability ``1/cosh²r``; a product state is unchanged;
probabilities match the photon-number distribution of the harmonic mode.
"""

from __future__ import annotations

import numpy as np

from ..gaussian_multimode import MultimodeGaussianState
from ..nongaussian.states import SumOfGaussians, _Component


def joint_driver_harmonic_state(driver_cov: np.ndarray, L, mean_driver: complex = 0.0,
                                mean_harmonic: complex = 0.0) -> MultimodeGaussianState:
    """Joint Gaussian state of the driver (mode 0) and one harmonic (mode 1)
    for a *passive* linear transfer: the harmonic mode starts in vacuum and
    the pair is coupled by the orthogonal symplectic
    ``[[√(1−ℓ²)𝟙, −ℓRᵀ], [ℓR, √(1−ℓ²)𝟙]]`` with ``L = ℓR(θ)`` (isotropic
    gain ℓ ≤ 1 and a rotation).  The harmonic then carries ``LΣ_dLᵀ +
    (1−ℓ²)½𝟙`` — the covariance of the linear-response picture — while the
    driver keeps ``(1−ℓ²)Σ_d + ℓ²½𝟙`` (it loses what the harmonic gains) and
    the two are correlated through the shared fluctuation.  A scalar ``L``
    is read as ℓ with θ = 0; a matrix must be a scaled rotation.  The joint
    covariance is verified to satisfy the uncertainty principle.
    """
    Sd = np.asarray(driver_cov, float)
    Lm = np.asarray(L, float)
    if Lm.ndim == 0:
        ell, R = float(Lm), np.eye(2)
    else:
        Lm = Lm.reshape(2, 2)
        ell = float(np.sqrt(abs(np.linalg.det(Lm))))
        R = Lm / ell if ell > 0 else np.eye(2)
        if not np.allclose(R @ R.T, np.eye(2), atol=1e-8):
            raise ValueError("L must be a scaled rotation (isotropic gain) for a passive joint state")
    if ell > 1.0 + 1e-12:
        raise ValueError("transfer gain exceeds one: the joint state would violate the uncertainty principle")
    T = np.sqrt(max(1.0 - ell**2, 0.0))
    S = np.block([[T * np.eye(2), -ell * R.T], [ell * R, T * np.eye(2)]])
    cov_in = np.zeros((4, 4))
    cov_in[:2, :2] = Sd
    cov_in[2:, 2:] = 0.5 * np.eye(2)
    cov = S @ cov_in @ S.T
    mean_in = np.array([np.sqrt(2) * np.real(mean_driver), np.sqrt(2) * np.imag(mean_driver), 0.0, 0.0])
    mean = S @ mean_in + np.array([0.0, 0.0, np.sqrt(2) * np.real(mean_harmonic), np.sqrt(2) * np.imag(mean_harmonic)])
    st = MultimodeGaussianState(mean, cov)
    if np.any(st.symplectic_eigenvalues() < 0.5 - 1e-9):
        raise ValueError("joint covariance violates the uncertainty principle")
    return st


def _fock_polynomial(n: int):
    """(a0, b, M) of q_n such that W_n = q_n(z) N(z; 0, ½𝟙)."""
    if n == 0:
        return 1.0, np.zeros(2), np.zeros((2, 2))
    if n == 1:
        return -1.0, np.zeros(2), 2.0 * np.eye(2)
    raise NotImplementedError("Fock conditioning with n >= 2 needs polynomial components of degree "
                              ">= 4")


def condition_on_harmonic(joint: MultimodeGaussianState, n: int = 1, mode: int = 1) -> dict:
    """Project mode ``mode`` of a two-mode Gaussian state on the Fock state
    ``|n⟩`` (n = 0 or 1) and return the conditional state of the other mode
    as a :class:`SumOfGaussians` together with the success probability.
    """
    if joint.n_modes != 2:
        raise ValueError("condition_on_harmonic expects a two-mode joint state")
    keep = 1 - mode
    idx_k = [2 * keep, 2 * keep + 1]
    idx_c = [2 * mode, 2 * mode + 1]
    mu = np.asarray(joint.mean, float)
    S = np.asarray(joint.cov, float)
    A = S[np.ix_(idx_k, idx_k)]
    B = S[np.ix_(idx_c, idx_c)]
    C = S[np.ix_(idx_k, idx_c)]
    mu_k, mu_c = mu[idx_k], mu[idx_c]
    a0, b, M = _fock_polynomial(n)
    Ainv = np.linalg.inv(A)
    G = C.T @ Ainv                                  # conditional mean of z_c: mu_c + G (z_k - mu_k)
    Sc = B - C.T @ Ainv @ C                         # conditional covariance of z_c
    Vac = 0.5 * np.eye(2)
    # ∫ N(z_c; m(z_k), Sc) N(z_c; 0, Vac) q(z_c) dz_c
    #   = N(m(z_k); 0, Sc + Vac) × E_{z_c ~ N(m', S')}[q]  with S' = (Sc^-1 + Vac^-1)^-1, m' = S' Sc^-1 m
    Sp = np.linalg.inv(np.linalg.inv(Sc) + np.linalg.inv(Vac))
    K = Sp @ np.linalg.inv(Sc)                      # m' = K m(z_k)
    # m(z_k) = mu_c + G (z_k - mu_k) = g0 + G z_k
    g0 = mu_c - G @ mu_k
    # Gaussian factor N(m(z_k); 0, Sc + Vac) as a Gaussian in z_k:
    #   exponent −½ (g0 + G z)^T (Sc+Vac)^-1 (g0 + G z) ; combine with N(z_k; mu_k, A)
    Wi = np.linalg.inv(Sc + Vac)
    P1 = Ainv + G.T @ Wi @ G                        # new precision
    h = Ainv @ mu_k - G.T @ Wi @ g0                 # new precision × mean
    A_new = np.linalg.inv(P1)
    mu_new = A_new @ h
    # constant factor from completing the square (for the probability)
    const = (np.exp(-0.5 * (mu_k @ Ainv @ mu_k + g0 @ Wi @ g0 - h @ A_new @ h))
             * np.sqrt(np.linalg.det(A_new) / (np.linalg.det(A) * np.linalg.det(2 * np.pi * (Sc + Vac)))))
    # polynomial E[q(z_c)] with z_c ~ N(m', Sp), m' = K g0 + K G z_k =: c0 + Cz z_k
    c0 = K @ g0
    Cz = K @ G
    # E[q] = a0 + b·m' + m'^T M m' + tr(M Sp)  → quadratic in z_k
    a0_new = a0 + b @ c0 + c0 @ M @ c0 + np.trace(M @ Sp)
    b_new = Cz.T @ b + 2.0 * Cz.T @ M @ c0
    M_new = Cz.T @ M @ Cz
    comp = _Component(2 * np.pi * const, mu_new.astype(complex), A_new, a0=complex(a0_new),
                      b=b_new.astype(complex), M=M_new.astype(complex))
    st = SumOfGaussians([comp], origin=np.zeros(2))
    prob = float(st.norm())
    return {"state": st.normalized() if prob > 0 else st, "probability": prob, "n": int(n),
            "conditioned_mode": int(mode)}
