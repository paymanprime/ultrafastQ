# SPDX-License-Identifier: MIT
"""Non-Gaussian supermodes: the Gaussian limit against the symplectic exponential and gaussian_multimode, the Gaussian
interaction frame against the exact Fock-space evolution, the phase-space methods at short times, and matrix product
states evolved by TDVP against exact evolution."""
import numpy as np
import pytest
from scipy.linalg import expm

from ultrafastq.gaussian_multimode.core import MultimodeGaussianState
from ultrafastq.phasespace import from_quadratures
from ultrafastq.qhhg import supermodes as SM
from ultrafastq.tensornet import exact_evolution, mps_from_dense, tdvp_evolve


def test_gaussian_limit_is_the_symplectic_exponential_and_gaussian_multimode():
    rng = np.random.default_rng(0)
    M = 3
    A = rng.normal(size=(M, M)) + 1j * rng.normal(size=(M, M))
    A = 0.5 * (A + A.conj().T)
    B = 0.3 * (rng.normal(size=(M, M)) + 1j * rng.normal(size=(M, M)))
    B = 0.5 * (B + B.T)
    lin = SM.linearize(SM.CubicHamiltonian(A, B), np.zeros(M), [0.0, 0.7])
    U, V = lin["U"][-1], lin["V"][-1]
    T = expm(-1j * 0.7 * np.block([[A, B], [-B.conj(), -A.conj()]]))
    assert np.abs(T[:M, :M] - U).max() < 1e-12 and np.abs(T[:M, M:] - V).max() < 1e-12
    S = SM.symplectic_matrix(U, V)
    Om = np.kron(np.eye(M), np.array([[0, 1], [-1, 0]]))
    assert np.abs(S @ Om @ S.T - Om).max() < 1e-12
    g = from_quadratures(*(lambda st: (st.mean, st.cov))(MultimodeGaussianState.vacuum(M).apply_symplectic(S)))
    N, Mm = SM.gaussian_moments(U, V)
    assert np.abs(g.N - N).max() < 1e-13 and np.abs(g.Mm - Mm).max() < 1e-13
    sm = SM.supermodes(U, V)
    assert sm["residual"] < 1e-12 and np.all(np.diff(sm["r"]) <= 1e-12)


def test_gif_with_both_supermodes_meets_the_fock_core():
    H = SM.degenerate_opa(1.0)
    t = np.linspace(0.0, 0.4, 3)
    nm = (36, 24)
    ex = SM.fock_evolve(H, SM.coherent_fock([0.0, 2.0], nm), t, nm, substeps=2)
    ref = SM.lab_moments_from_fock(ex[-1], 2, nm)
    gif = SM.gif_evolve(H, [0.0, 2.0], t, n_max=16, substeps=6)
    m = gif["moments"][-1]
    assert gif["edge_weight"][-1] < 1e-7
    assert abs(m["N"][0, 0] - ref["N"][0, 0]) < 2e-5 * abs(ref["N"][0, 0])
    assert abs(m["N"][1, 1] - ref["N"][1, 1]) < 2e-5 * abs(ref["N"][1, 1])
    assert abs(m["n2"][0] - ref["n2"][0]) < 1e-4 * ref["n2"][0]
    one = SM.gif_evolve(H, [0.0, 2.0], t, n_principal=1, n_max=24, substeps=6)["moments"][-1]
    assert abs(one["N"][0, 0] - ref["N"][0, 0]) > 10 * abs(m["N"][0, 0] - ref["N"][0, 0])     # one supermode is an approximation


def test_phase_space_methods_at_short_times():
    H = SM.degenerate_opa(1.0)
    t = np.linspace(0.0, 0.4, 3)
    nm = (36, 24)
    ex = SM.fock_evolve(H, SM.coherent_fock([0.0, 2.0], nm), t, nm, substeps=2)
    n_ex = SM.lab_moments_from_fock(ex[-1], 2, nm)["N"][0, 0].real
    pp = SM.positive_p_opa(1.0, [0.0, 2.0], t, n_samples=8000, seed=4, n_steps_per_interval=100)
    assert abs(pp["n_signal"][-1] - n_ex) < 4 * pp["n_signal_err"][-1] and pp["finite"][-1] == 1.0
    tw = SM.truncated_wigner(H, [0.0, 2.0], t, n_samples=8000, seed=5)
    assert abs(tw["n"][-1, 0] - n_ex) < 0.1 * n_ex


def test_tdvp_without_truncation_is_exact_and_truncation_is_booked():
    ch = SM.time_bin_opa([1.0, 1.4, 0.8], 1.0, hop_signal=0.4, hop_pump=0.25, n_max_signal=3, n_max_pump=2)
    t = np.linspace(0.0, 0.6, 3)
    ex = exact_evolution(ch["mpo"], ch["psi0"].to_dense(), t, substeps=1)
    res = tdvp_evolve(ch["psi0"], ch["mpo"], t, n_steps=12, max_bond=None, cutoff=0.0)
    assert abs(abs(np.vdot(res["states"][-1].to_dense(), ex[-1])) ** 2 - 1) < 1e-10
    n_tdvp = [res["states"][-1].expect({j: ch["n_signal"]}).real for j in range(3)]
    st = mps_from_dense(ex[-1], ch["dims"])
    n_ex = [st.expect({j: ch["n_signal"]}).real for j in range(3)]
    assert np.allclose(n_tdvp, n_ex, atol=1e-10)
    tr = tdvp_evolve(ch["psi0"], ch["mpo"], t, n_steps=12, max_bond=3, cutoff=1e-12)
    assert tr["max_bond"] <= 3 and tr["discarded"] > 0


@pytest.mark.parametrize("amp", [100.0])
def test_gif_compression_at_pump_amplitude_100(amp):
    c = SM.gif_compression(0.02, amp, 1.0, n_max_frame=10)
    assert c["converged"] and c["compression"] < 1e-3 and c["pump_photons"] > 9900
