"""The matrix-product layer states what it discards and what it does not converge."""
import warnings

import numpy as np
import pytest
import scipy.linalg as sl

from ultrafastq.tensornet import NearestNeighbourMPO, exact_evolution, krylov_expm, mps_from_dense, tdvp_evolve

SX = np.array([[0, 1], [1, 0]], complex) / 2
SY = np.array([[0, -1j], [1j, 0]]) / 2
SZ = np.array([[1, 0], [0, -1]], complex) / 2


def _random_state(n, seed):
    rng = np.random.default_rng(seed)
    psi = rng.standard_normal(2**n) + 1j * rng.standard_normal(2**n)
    return psi / np.linalg.norm(psi)


def _heisenberg(n, scale=1.0):
    J = [scale * x for x in (1.0, 0.7, 1.3, 0.9, 1.1, 0.8, 1.2)[: n - 1]]
    return NearestNeighbourMPO([2] * n, [scale * (0.3 * SZ + 0.1 * (j + 1) * SX) for j in range(n)],
                               [(SX, SX, J), (SY, SY, J), (SZ, SZ, [1.5 * x for x in J])])


@pytest.mark.parametrize("max_bond", [2, 4])
def test_the_discarded_weights_add_up_to_the_truncation_error(max_bond):
    """The discarded weight of a split is the sum of the squared singular values dropped, so for a normalized vector
    cut to a bond dimension the weights add up to the squared distance between the vector and its matrix product
    state, and the norm of the state is what remains."""
    psi = _random_state(6, 3)
    m = mps_from_dense(psi, [2] * 6, max_bond=max_bond)
    err = float(np.linalg.norm(m.to_dense() - psi) ** 2)
    assert err > 0.05
    assert sum(m.discarded) == pytest.approx(err, abs=1e-12)
    assert m.norm() ** 2 == pytest.approx(1.0 - err, abs=1e-12)


def test_an_untruncated_state_discards_nothing():
    assert sum(mps_from_dense(_random_state(6, 3), [2] * 6).discarded) < 1e-28


def test_krylov_expm_warns_when_its_space_does_not_converge():
    """Ten Lanczos vectors cannot carry exp(-i H) v for a norm of H near 200: the last iterate comes with a warning
    that states the estimate. The whole space, or a short step within forty vectors, meets the dense exponential
    without one."""
    rng = np.random.default_rng(1)
    A = rng.standard_normal((200, 200))
    A = (A + A.T) * 5
    v = rng.standard_normal(200) + 0j
    exact = sl.expm(-1j * A) @ v
    with pytest.warns(RuntimeWarning, match="not converged"):
        short = krylov_expm(lambda x: A @ x, v, -1j, m_max=10)
    assert np.linalg.norm(short - exact) > 0.1 * np.linalg.norm(exact)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        full = krylov_expm(lambda x: A @ x, v, -1j, m_max=200)
        small = krylov_expm(lambda x: A @ x, v, -0.01j)
    assert np.linalg.norm(full - exact) < 1e-9 * np.linalg.norm(exact)
    assert np.linalg.norm(small - sl.expm(-0.01j * A) @ v) < 1e-10 * np.linalg.norm(v)


def test_tdvp_counts_the_local_exponentials_that_do_not_converge():
    """A step far too long for the local Hamiltonians leaves Lanczos iterations unconverged: the result counts them and
    a warning says so. The same evolution in resolved steps counts none and meets the exact one."""
    n = 6
    psi = _random_state(n, 5)
    st = mps_from_dense(psi, [2] * n)                                    # bonds up to 8: local spaces beyond 40 vectors
    strong = _heisenberg(n, scale=400.0)
    with pytest.warns(RuntimeWarning, match="did not reach the Krylov tolerance"):
        bad = tdvp_evolve(st, strong, [0.0, 1.0], n_steps=1, cutoff=0.0)
    assert bad["krylov_unconverged"] > 0
    mpo = _heisenberg(n)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        good = tdvp_evolve(st, mpo, [0.0, 0.5], n_steps=20, cutoff=0.0)
    assert good["krylov_unconverged"] == 0 and good["discarded"] < 1e-24
    exact = exact_evolution(mpo, psi, [0.0, 0.5])[-1]
    assert np.linalg.norm(good["states"][-1].to_dense() - exact) < 1e-4
