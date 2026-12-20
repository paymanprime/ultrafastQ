# SPDX-License-Identifier: MIT
"""``StructuredCovariance.symplectic_eigenvalues(k)`` (k < n): -(Omega sigma)^2 is not symmetric (and (Omega sigma)^T
(Omega sigma) is sigma^2, not -(Omega sigma)^2), so a low-rank-plus-isotropic covariance reduces exactly to the
invariant subspace span{U, Omega U}, and other kinds use a non-symmetric (Arnoldi) solver on Omega sigma. Reference: the dense symplectic spectrum."""
import numpy as np
import pytest

from ultrafastq.conventions import omega
from ultrafastq.gaussian_multimode import StructuredCovariance
from ultrafastq.gaussian_multimode.core import symplectic_eigenvalues


def _dense(sc):
    return np.sort(symplectic_eigenvalues(sc.to_dense()))[::-1]


def test_the_squared_operator_is_not_symmetric():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(8, 8))
    sig = A @ A.T + np.eye(8)
    Om = omega(4)
    M = -(Om @ sig) @ (Om @ sig)
    assert not np.allclose(M, M.T)
    assert np.allclose((Om @ sig).T @ (Om @ sig), sig @ sig)
    assert np.allclose(np.sort(np.sqrt(np.linalg.eigvals(M).real))[::-1][::2], np.sort(symplectic_eigenvalues(sig))[::-1])


@pytest.mark.parametrize("S", [np.diag([0.8, 0.4, 0.2]), np.diag([0.8, -0.3, 0.1])])
def test_low_rank_isotropic_equals_the_dense_spectrum(S):
    rng = np.random.default_rng(0)
    n = 50
    U = np.linalg.qr(rng.normal(size=(2 * n, 3)))[0]
    lr = StructuredCovariance.lowrank_plus_diagonal(U, S, np.full(2 * n, 0.5))
    d = _dense(lr)
    for k in (1, 3, 5):                                   # k = 5 reaches into the vacuum level 1/2
        assert np.allclose(lr.symplectic_eigenvalues(k), d[:k], rtol=0, atol=1e-12)
    assert np.allclose(lr.symplectic_eigenvalues(), d, atol=1e-12)


def test_non_isotropic_diagonal_and_dense_kind_use_a_correct_solver():
    rng = np.random.default_rng(2)
    n = 40
    U = np.linalg.qr(rng.normal(size=(2 * n, 3)))[0]
    diag = np.repeat(0.5 + rng.uniform(0.0, 0.4, n), 2)       # independent thermal noise per mode
    lr = StructuredCovariance.lowrank_plus_diagonal(U, np.diag([0.8, 0.4, 0.2]), diag)
    d = _dense(lr)
    assert np.allclose(lr.symplectic_eigenvalues(3), d[:3], atol=1e-10)
    dense = StructuredCovariance("dense", lr.to_dense(), n)
    assert np.allclose(dense.symplectic_eigenvalues(4), d[:4], atol=1e-10)


def test_large_low_rank_needs_no_dense_matrix():
    rng = np.random.default_rng(3)
    n = 5000                                                   # beyond the dense budget of 4096 modes
    U = np.linalg.qr(rng.normal(size=(2 * n, 2)))[0]
    lr = StructuredCovariance.lowrank_plus_diagonal(U, np.diag([1.0, 0.3]), np.full(2 * n, 0.5))
    nu = lr.symplectic_eigenvalues(3)
    small = StructuredCovariance.lowrank_plus_diagonal(np.linalg.qr(rng.normal(size=(20, 2)))[0], np.diag([1.0, 0.3]),
                                                       np.full(20, 0.5))
    assert nu.shape == (3,) and np.isclose(nu[2], 0.5) and np.all(nu[:2] > 0.5)
    assert np.all(np.diff(nu) <= 0) and np.allclose(small.symplectic_eigenvalues(), _dense(small), atol=1e-12)
