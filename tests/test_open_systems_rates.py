"""open_systems.transition_rates: the jump rates of a Lindblad generator between the eigenstates of its Hamiltonian,
against detailed balance and the superoperator's relaxation eigenvalues."""
import numpy as np

from ultrafastq.open_systems import LindbladGenerator, dephasing, thermal_pair, transition_rates

SM = np.array([[0.0, 1.0], [0.0, 0.0]])           # |g><e| with |g> = (1, 0), |e> = (0, 1)
SZ = np.diag([1.0, -1.0])


def test_thermal_two_level_atom_detailed_balance_and_relaxation_eigenvalue():
    """Thermal damping of a two-level atom: down rate gamma (n + 1), up rate gamma n, ratio n/(n + 1) (detailed balance);
    the population relaxes at -(sum of the rates) = -gamma (2n + 1), an eigenvalue of the superoperator."""
    w0, gamma, n = 1.3, 0.02, 0.7
    gen = LindbladGenerator(np.diag([0.0, w0]), thermal_pair(gamma, SM, n))
    r = transition_rates(gen)
    assert np.allclose(r["energies"], [0.0, w0])
    W = r["rates"]
    assert np.isclose(W[0, 1], gamma * (n + 1), rtol=1e-13) and np.isclose(W[1, 0], gamma * n, rtol=1e-13)
    assert np.isclose(W[1, 0] / W[0, 1], n / (n + 1), rtol=1e-13)
    assert np.array_equal(np.diag(W), [0.0, 0.0]) and np.allclose(sum(r["channels"]), W, rtol=0, atol=0)
    assert np.allclose(r["dephasing"], 0.0) and np.allclose(r["pure_dephasing"], 0.0)
    lam = np.linalg.eigvals(gen.superoperator())
    relax = -(W[0, 1] + W[1, 0])
    assert np.isclose(relax, -gamma * (2 * n + 1), rtol=1e-13)
    assert np.min(np.abs(lam - relax)) < 1e-12


def test_truncated_oscillator_obeys_detailed_balance_level_by_level():
    """Thermal damping of an oscillator (8 levels): W[m+1, m] = gamma n (m + 1), W[m, m+1] = gamma (n + 1)(m + 1), so
    every up/down ratio is n/(n + 1); the populations relax in a ladder with the slowest rate gamma."""
    d, w, gamma, n = 8, 1.0, 0.01, 0.4
    a = np.diag(np.sqrt(np.arange(1, d)), 1)
    gen = LindbladGenerator(w * np.diag(np.arange(d, dtype=float)), thermal_pair(gamma, a, n))
    W = transition_rates(gen)["rates"]
    m = np.arange(d - 1)
    assert np.allclose(W[m + 1, m], gamma * n * (m + 1), rtol=1e-12)
    assert np.allclose(W[m, m + 1], gamma * (n + 1) * (m + 1), rtol=1e-12)
    assert np.allclose(W[m + 1, m] / W[m, m + 1], n / (n + 1), rtol=1e-12)
    assert np.count_nonzero(np.abs(W) > 1e-15) == 2 * (d - 1)                # nearest-level jumps only


def test_dephasing_and_the_coherence_decay_of_the_superoperator():
    """dephasing(gamma_phi, sz) gives no transitions, the channel weight gamma_phi and the pure-dephasing rate gamma_phi
    of the coherence; with thermal damping the coherence decays at -(W_01 + W_10)/2 - gamma_phi, the real part of the
    superoperator's oscillating eigenvalues."""
    w0, gamma, n, gphi = 1.1, 0.03, 0.2, 0.012
    gen = LindbladGenerator(np.diag([0.0, w0]), thermal_pair(gamma, SM, n) + (dephasing(gphi, SZ),))
    r = transition_rates(gen)
    assert np.allclose(r["channels"][2], 0.0) and np.allclose(r["dephasing"], [0.0, 0.0, gphi], rtol=1e-13)
    assert np.isclose(r["pure_dephasing"][0, 1], gphi, rtol=1e-13) and r["pure_dephasing"][0, 0] == 0.0
    W = r["rates"]
    lam = np.linalg.eigvals(gen.superoperator())
    osc = lam[np.abs(lam.imag) > 0.5 * w0]
    assert np.allclose(osc.real, -0.5 * (W[0, 1] + W[1, 0]) - r["pure_dephasing"][0, 1], rtol=1e-10)


def test_the_rates_follow_the_eigenbasis_of_a_time_dependent_hamiltonian():
    """A two-level system written in a rotated basis, with a Hamiltonian depending on time: the rates between its
    eigenstates are those of the unrotated system (up to the ordering of the energies)."""
    th, ph = 0.7, 0.3
    U = np.array([[np.cos(th), -np.exp(-1j * ph) * np.sin(th)], [np.exp(1j * ph) * np.sin(th), np.cos(th)]])
    w0, gamma, n = 0.9, 0.05, 1.5

    def h(t):
        return U @ np.diag([0.0, w0 * (1.0 + 0.1 * t)]) @ U.conj().T
    c = tuple(U @ L @ U.conj().T for L in thermal_pair(gamma, SM, n))
    r = transition_rates(LindbladGenerator(h, c), t=2.0)
    assert np.allclose(r["energies"], [0.0, 1.2 * w0], atol=1e-14)
    assert np.allclose(r["rates"], [[0.0, gamma * (n + 1)], [gamma * n, 0.0]], rtol=1e-12, atol=1e-15)
    V = r["states"]
    assert np.allclose(V.conj().T @ V, np.eye(2), atol=1e-14)
