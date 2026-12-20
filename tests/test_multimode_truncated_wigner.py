# SPDX-License-Identifier: MIT
"""The multimode truncated Wigner and its third-order (Moyal) diagnostic."""
import numpy as np
import pytest

from ultrafastq import conventions
from ultrafastq.dynamics.backaction import truncated_wigner
from ultrafastq.dynamics.multimode_wigner import (
    MultimodeHamiltonian,
    gaussian_covariance_evolution,
    truncated_wigner_multimode,
)
from ultrafastq.gaussian_multimode import MultimodeGaussianState, two_mode_squeezer_symplectic


def test_one_mode_reproduces_the_single_mode_engine():
    old = truncated_wigner(2.0 + 0.0j, 0.5 * np.eye(2), 3.0, kerr_gamma=0.05, parametric_gain=0.1, loss_rate=0.2, n_traj=4000)
    new = truncated_wigner_multimode([2.0], 0.5 * np.eye(2), 3.0, chi=np.array([[0.05]]), G=np.array([[0.1]]), kappa=0.2, n_traj=4000)
    assert np.allclose(old["alpha"], new["alpha"][:, 0], rtol=0, atol=1e-12)
    assert abs(old["g2"] - new["g2"][0]) < 1e-10 and abs(old["mean_n"] - new["mean_n"][0]) < 1e-10


def test_quadratic_dynamics_is_exact_and_has_no_third_order_term():
    J = np.array([[0.0, 0.3], [0.3, 0.1]])
    G = np.array([[0.0, 0.2], [0.2, 0.0]])
    kap = np.array([0.1, 0.3])
    r = truncated_wigner_multimode([1.0 + 0.5j, -0.3j], 0.5 * np.eye(4), 2.0, J=J, G=G, kappa=kap, n_traj=40000, n_steps=200)
    V = gaussian_covariance_evolution(J, G, kap, 0.5 * np.eye(4), 2.0)
    se = np.sqrt((V**2 + np.outer(np.diag(V), np.diag(V))) / 40000)       # the sampling error of a covariance estimate
    assert np.all(np.abs(r["cov"] - V) < 5 * se + 1e-12)
    assert r["third_order_max"] == 0.0 and r["third_order_integrated"] == 0.0 and r["valid"] and r["quadratic"]
    # the exact covariance solver: pure loss relaxes to the vacuum by e^{-kappa t}
    V0 = np.diag([2.0, 0.5, 0.25, 0.5])
    Vl = gaussian_covariance_evolution(np.zeros((2, 2)), np.zeros((2, 2)), np.array([0.4, 0.0]), V0, 1.5)
    eta = np.exp(-0.4 * 1.5)
    assert np.allclose(np.diag(Vl), [eta * 2.0 + (1 - eta) * 0.5, 0.5, eta * 0.25 + (1 - eta) * 0.5, 0.5], atol=1e-12)


def test_kerr_error_follows_the_integrated_third_order_term():
    exact = {}
    for al, chi, T in ((3.0, 0.02, 2.0), (1.5, 0.08, 10.0)):
        r = truncated_wigner_multimode([al], 0.5 * np.eye(2), T, chi=np.array([[chi]]), n_traj=40000, n_steps=400, n_record=20)
        ex = al * np.exp(al**2 * (np.exp(-1j * chi * T) - 1))           # <a(t)> of a coherent state under (chi/2) a^dag2 a^2
        exact[(al, chi)] = (abs(r["mean"][0] - ex) / al, r["third_order_integrated"], r["valid"])
    err, i3, valid = exact[(3.0, 0.02)]
    assert err < 3 / np.sqrt(40000) / 3.0 * 3 and i3 < 0.01 and valid                  # within sampling where I3 is small
    err, i3, valid = exact[(1.5, 0.08)]
    assert err > 0.03 and i3 > 0.1 and not valid and i3 > err                      # the diagnostic flags the failure


def test_cross_kerr_conserves_every_photon_number_and_is_diagnosed():
    chi = np.array([[0.0, 0.05], [0.05, 0.0]])
    r = truncated_wigner_multimode([2.0, 1.0j], 0.5 * np.eye(4), 5.0, chi=chi, n_traj=2000, n_steps=200, n_record=5)
    assert np.allclose(r["numbers_t"], r["numbers_t"][0], rtol=1e-6, atol=0)        # Heun keeps |alpha|^2 to O(dt^3) per step
    assert 0 < r["third_order_max"] < 1
    h = MultimodeHamiltonian(chi=chi)
    assert not h.is_quadratic() and h.M == 2


def _two_mode_squeezed(r):
    """The two-mode squeezed vacuum as the library holds it, its covariance, and the indices that take the library's
    ordering (x_1, p_1, x_2, p_2) to the block ordering (x_1, x_2, p_1, p_2)."""
    state = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, r))
    return state, np.asarray(state.cov, float), np.array([0, 2, 1, 3])


def test_a_correlated_state_evolves_the_same_in_either_ordering_of_its_quadratures():
    r = 0.8
    state, cov, block = _two_mode_squeezed(r)
    assert conventions.QUADRATURE == "xpxp"
    assert abs(cov[0, 2] - np.sinh(2 * r) / 2) < 1e-12              # <x_1 x_2> sits between the modes in the library's ordering
    zero, vacuum = np.zeros((2, 2)), 0.5 * np.eye(4)
    gain = np.array([[0.0, 1.0], [1.0, 0.0]])
    # the parametric gain that makes the state from the vacuum, and its reverse that takes the state back to the vacuum
    assert np.allclose(gaussian_covariance_evolution(zero, gain, 0.0, vacuum, r, ordering="xpxp"), cov, atol=1e-12)
    assert np.allclose(gaussian_covariance_evolution(zero, -gain, 0.0, state, r), vacuum, atol=1e-12)
    assert np.allclose(gaussian_covariance_evolution(zero, -gain, 0.0, cov, r, ordering="xpxp"), vacuum, atol=1e-12)
    assert np.allclose(gaussian_covariance_evolution(zero, -gain, 0.0, cov[np.ix_(block, block)], r), vacuum, atol=1e-12)
    # the library's covariance read as a block covariance is another state, which the same gain does not take to the vacuum
    assert np.abs(gaussian_covariance_evolution(zero, -gain, 0.0, cov, r) - vacuum).max() > 1.0
    # a dynamics that tells every quadrature apart: the result is returned in the ordering asked for
    J, kap = np.array([[0.2, 0.3], [0.3, -0.5]]), np.array([0.1, 0.4])
    in_block = gaussian_covariance_evolution(J, 0.3 * gain, kap, state, 1.3)
    in_library = gaussian_covariance_evolution(J, 0.3 * gain, kap, state, 1.3, ordering="xpxp")
    assert np.allclose(in_library[np.ix_(block, block)], in_block, atol=1e-12)
    assert not np.allclose(in_library, in_block, atol=1e-3)
    with pytest.raises(ValueError, match="ordering"):
        gaussian_covariance_evolution(zero, zero, 0.0, cov, 1.0, ordering="pxpx")
    with pytest.raises(ValueError, match="4 x 4"):
        gaussian_covariance_evolution(zero, zero, 0.0, np.eye(2), 1.0)


def test_the_sampler_keeps_the_correlations_of_a_state_of_the_library():
    r, n = 0.8, 100000
    state, cov, block = _two_mode_squeezed(r)
    pair = np.sinh(r) * np.cosh(r)                                   # |<a_1 a_2>| of the two-mode squeezed vacuum
    # the standard error of the sampled <a_1 a_2>: var(a_1 a_2) = <n_1 + 1/2><n_2 + 1/2> + |<a_1 a_2>|^2 for these samples
    se = np.sqrt(((np.sinh(r) ** 2 + 0.5) ** 2 + pair**2) / n)
    from_state = truncated_wigner_multimode(None, state, 1e-6, n_traj=n, n_steps=1, rng=np.random.default_rng(1))
    alpha = from_state["alpha"]
    assert abs(abs(np.mean(alpha[:, 0] * alpha[:, 1])) - pair) < 5 * se
    assert abs(np.mean(alpha[:, 0] ** 2)) < 5 * se                    # and no squeezing of a mode by itself
    assert np.allclose(from_state["mean_n"], np.sinh(r) ** 2, atol=0.02)
    assert from_state["ordering"] == "xxpp"
    # the covariance in the library's ordering, and the same covariance reordered by hand, draw the same samples
    library = truncated_wigner_multimode([0, 0], cov, 1e-6, n_traj=n, n_steps=1, rng=np.random.default_rng(1), ordering="xpxp")
    by_hand = truncated_wigner_multimode([0, 0], cov[np.ix_(block, block)], 1e-6, n_traj=n, n_steps=1, rng=np.random.default_rng(1))
    assert np.array_equal(library["alpha"], alpha) and np.array_equal(by_hand["alpha"], alpha)
    assert library["ordering"] == conventions.QUADRATURE
    sampling = np.sqrt((cov**2 + np.outer(np.diag(cov), np.diag(cov))) / n)
    assert np.all(np.abs(library["cov"] - cov) < 5 * sampling + 1e-12)
    assert np.allclose(library["cov"][np.ix_(block, block)], by_hand["cov"], atol=1e-12)
    # the state's mean is the initial mean when none is given
    moved = MultimodeGaussianState(np.array([1.0, 0.5, -0.3, 0.2]), cov)
    out = truncated_wigner_multimode(None, moved, 1e-6, n_traj=n, n_steps=1, rng=np.random.default_rng(2))
    assert np.allclose(out["mean"], [(1.0 + 0.5j) / np.sqrt(2), (-0.3 + 0.2j) / np.sqrt(2)], atol=0.02)
    with pytest.raises(ValueError, match="mean is None"):
        truncated_wigner_multimode(None, cov, 1.0)
