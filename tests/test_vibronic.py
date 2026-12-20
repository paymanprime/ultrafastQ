# SPDX-License-Identifier: MIT
"""Vibronic-coupling models: the MPO is the Hamiltonian, a diagonal model is the harmonic layer of ``nuclear_motion``,
the MPS follows the dense vector, a two-state model with an inter-state coupling follows an independent grid
propagation, the Jahn-Teller sum rules, and Jahn-Teller couplings common to two states leave their coherence untouched."""
import math

import numpy as np
import pytest

from ultrafastq.manybody.vibronic import (
    VibronicModel,
    jahn_teller_constant,
    manifold_coherence,
    oscillator_operators,
    t2_coupling_matrices,
    tetrahedral_t2_model,
)


def _kron(*ms):
    out = ms[0]
    for m in ms[1:]:
        out = np.kron(out, m)
    return out


def _random_model(rng, n=3, K=3):
    lin = rng.normal(size=(K, n, n)) * 0.01
    quad = rng.normal(size=(K, n, n)) * 0.004
    return VibronicModel(np.array([0.0, 0.02, 0.05])[:n], np.array([0.01, 0.007, 0.004])[:K], lin + lin.transpose(0, 2, 1),
                         quad + quad.transpose(0, 2, 1))


def test_mpo_is_the_hamiltonian():
    m = _random_model(np.random.default_rng(1))
    W, lay = m.mpo([5, 4, 6])
    H = W.dense().toarray()
    dims, e = lay["dims"], lay["electronic"]
    ops = [oscillator_operators(nb) for nb in lay["n_basis"]]

    def emb(d):
        mats = [np.eye(x) for x in dims]
        for j, o in d.items():
            mats[j] = o
        return _kron(*mats)
    Hd = emb({e: np.diag(m.energies)})
    for k in range(m.n_modes):
        j = lay["mode_site"][k]
        Hd = Hd + emb({j: m.omega[k] * (ops[k]["number"] + 0.5 * np.eye(lay["n_basis"][k]))})
        Hd = Hd + emb({j: ops[k]["q"], e: m.linear[k]}) + emb({j: ops[k]["q2"], e: 0.5 * m.quadratic[k]})
    assert np.abs(H - Hd).max() < 1e-15
    T = W.tensors()
    M = T[0]
    for A in T[1:]:
        M = np.einsum("awst,wvuy->avsuty", M, A)
        a, v, s1, s2, t1, t2 = M.shape
        M = M.reshape(a, v, s1 * s2, t1 * t2)
    assert np.abs(M[0, 0] - H).max() < 1e-15
    assert W.bond_dimensions == [4, 6, 4]


def test_oscillator_square_is_exact():
    o = oscillator_operators(6)
    big = oscillator_operators(12)
    assert np.allclose(o["q2"], (big["q"] @ big["q"])[:6, :6], atol=1e-14)


def test_diagonal_model_is_the_harmonic_layer():
    lin = np.zeros((2, 2, 2))
    quad = np.zeros((2, 2, 2))
    lin[0], lin[1] = np.diag([0.0, 0.004]), np.diag([0.001, -0.002])
    quad[0], quad[1] = np.diag([0.0, -0.002]), np.diag([0.0, 0.001])
    m = VibronicModel(np.array([0.0, 0.1]), np.array([0.01, 0.006]), lin, quad)
    t = np.linspace(0.0, 3000.0, 31)
    r = m.propagate(np.array([1.0, 1.0]) / math.sqrt(2), t, n_basis=24, method="dense")
    D = m.harmonic_surfaces().overlap(0, 1, t, n_basis=80)
    assert np.abs(r["rho"][:, 0, 1] / 0.5 - D).max() < 1e-10
    mp = m.propagate(np.array([1.0, 1.0]) / math.sqrt(2), t, n_basis=24, method="mps", max_bond=48, n_steps=2)
    assert np.abs(mp["rho"] - r["rho"]).max() < 1e-9


def test_mps_follows_the_dense_vector_for_a_jahn_teller_model():
    m = VibronicModel(np.zeros(3), np.full(3, 0.01), np.array([0.006 * A for A in t2_coupling_matrices("t2")]))
    t = np.linspace(0.0, 1200.0, 13)
    d = m.propagate(np.array([0.0, 0.0, 1.0]), t, n_basis=8, method="dense")
    s = m.propagate(np.array([0.0, 0.0, 1.0]), t, n_basis=8, method="mps", max_bond=40, n_steps=16)
    assert np.abs(s["rho"] - d["rho"]).max() < 1e-6
    assert abs(d["rho"][-1, 2, 2].real - 1.0) > 0.1                 # the coupling moves the population


def _grid_two_state(omega, kappa1, kappa2, lam, delta, t, n=512, L=14.0, steps=4000):
    q = np.linspace(-L, L, n, endpoint=False)
    dq = q[1] - q[0]
    k = 2 * np.pi * np.fft.fftfreq(n, d=dq)
    V = np.zeros((n, 2, 2))
    V[:, 0, 0] = 0.5 * omega * q**2 + kappa1 * q
    V[:, 1, 1] = 0.5 * omega * q**2 + delta + kappa2 * q
    V[:, 0, 1] = V[:, 1, 0] = lam * q
    ev, U = np.linalg.eigh(V)
    psi = np.zeros((n, 2), complex)
    psi[:, 0] = np.pi ** -0.25 * np.exp(-q**2 / 2) * math.sqrt(dq)
    psi[:, 0] /= np.linalg.norm(psi[:, 0])
    out = []
    tt = 0.0
    for target in t:
        nst = max(1, int(round((target - tt) / (t[-1] / steps)))) if target > tt else 0
        h = (target - tt) / nst if nst else 0.0
        half = np.einsum("nij,nj,nkj->nik", U, np.exp(-0.5j * h * ev), U)
        kin = np.exp(-1j * h * 0.5 * omega * k**2)
        for _ in range(nst):
            psi = np.einsum("nij,nj->ni", half, psi)
            psi = np.fft.ifft(kin[:, None] * np.fft.fft(psi, axis=0), axis=0)
            psi = np.einsum("nij,nj->ni", half, psi)
        tt = target
        out.append(psi.T @ psi.conj())
    return np.array(out)


def test_two_state_coupling_against_a_grid():
    omega, k1, k2, lam, delta = 0.01, 0.0, 0.008, 0.004, 0.012
    m = VibronicModel(np.array([0.0, delta]), np.array([omega]),
                      np.array([[[k1, lam], [lam, k2]]]))
    t = np.linspace(0.0, 1500.0, 7)
    r = m.propagate(np.array([1.0, 0.0]), t, n_basis=60, method="dense")
    g = _grid_two_state(omega, k1, k2, lam, delta, t)
    assert np.abs(r["rho"] - g).max() < 1e-5
    assert r["rho"][-1, 1, 1].real > 0.01                           # population crossed to the upper state


@pytest.mark.parametrize("sym", ["e", "t2"])
def test_jahn_teller_sum_rules(sym):
    rng = np.random.default_rng(4)
    mats = t2_coupling_matrices(sym)
    for _ in range(5):
        n = rng.normal(size=len(mats))
        n /= np.linalg.norm(n)
        lam = np.linalg.eigvalsh(0.3 * sum(c * A for c, A in zip(n, mats)))
        assert abs(jahn_teller_constant(lam, 1.0, sym) - 0.3) < 1e-12
        assert abs(jahn_teller_constant(2.0 * lam, 2.0, sym) - 0.3) < 1e-12


def test_common_jahn_teller_couplings_keep_the_coherence():
    """Two T2 states with the same Jahn-Teller constants (a common hole) and the same a1 surfaces: the coherence of
    their paired components stays one; a different constant decoheres them."""
    om = {"e_bend": 0.005}
    same = tetrahedral_t2_model({"B": {"E": 0.0, "e_bend": (0.006, 0.0)}, "C": {"E": 0.1, "e_bend": (0.006, 0.0)}}, om,
                                mode_types=("e_bend",))
    t = np.linspace(0.0, 2000.0, 21)
    c0 = np.array([0, 0, 1, 0, 0, 1]) / math.sqrt(2)
    r = same.propagate(c0, t, n_basis=20, method="dense")
    C = manifold_coherence(r["rho"], [0, 1, 2], [3, 4, 5])
    assert np.abs(np.abs(C) - 1).max() < 1e-10
    other = tetrahedral_t2_model({"B": {"E": 0.0, "e_bend": (0.006, 0.0)}, "C": {"E": 0.1, "e_bend": (-0.006, 0.0)}}, om,
                                 mode_types=("e_bend",))
    r = other.propagate(c0, t, n_basis=20, method="dense")
    assert np.abs(manifold_coherence(r["rho"], [0, 1, 2], [3, 4, 5])).min() < 0.2


def test_model_validation():
    with pytest.raises(ValueError):
        VibronicModel(np.zeros(2), np.array([0.01]), np.array([[[0.0, 1.0], [0.0, 0.0]]]))     # not symmetric
    with pytest.raises(ValueError):
        VibronicModel(np.zeros(2), np.array([-0.01]), np.zeros((1, 2, 2)))
    m = tetrahedral_t2_model({"B": {"E": 0.3}}, {"a1_stretch": 0.01, "e_bend": 0.005, "t2_bend": 0.004, "t2_stretch": 0.01})
    assert m.n_states == 3 and m.n_modes == 9 and m.labels[0] == "B_x"
    assert np.allclose(m.adiabatic(np.zeros(9)), 0.3)


def test_the_a1_stretch_factorizes_out_of_the_coherence():
    """The a1 coupling is the identity on each state's components and commutes with the rest, so the coherence of B and
    C is the a1 stretch's overlap times the coherence of the remaining modes (vibronic_sih4)."""
    om = {"a1_stretch": 0.01, "e_bend": 0.005}
    st = {"B": {"E": 0.0, "a1_stretch": (-0.012, -0.001), "e_bend": (0.006, 0.0)},
          "C": {"E": 0.1, "a1_stretch": (-0.014, -0.002), "e_bend": (0.0065, 0.0)}}
    t = np.linspace(0.0, 2000.0, 11)
    c0 = np.array([0, 0, 1, 0, 0, 1]) / math.sqrt(2)

    def coh(types, nb):
        r = tetrahedral_t2_model({k: {kk: vv for kk, vv in v.items() if kk == "E" or kk in types} for k, v in st.items()},
                                 {k: om[k] for k in types}, mode_types=types).propagate(c0, t, n_basis=nb, method="dense")
        return manifold_coherence(r["rho"], [0, 1, 2], [3, 4, 5])
    both = coh(("a1_stretch", "e_bend"), [10, 14, 14])
    a1 = coh(("a1_stretch",), 10)
    e = coh(("e_bend",), 14)
    assert np.abs(both - a1 * e * np.exp(-1j * 0.1 * t)).max() < 1e-10      # the electronic phase counted once
