"""theory.hubbard_hhg.doublon_density: the site-resolved double occupancy of a Hubbard-chain state, the terms of the
model's own doublon operator."""
import numpy as np
import pytest
from scipy.integrate import cumulative_trapezoid
from scipy.sparse.linalg import expm_multiply

from ultrafastq.theory.hubbard_hhg import HubbardHHG, _site_doublon_operators, closed_shell, doublon_density


def test_free_closed_shell_ring_has_a_quarter_doublon_per_site():
    """U = 0, L = 6 (a closed shell): the ground state is a product of the two spin Fermi seas at half filling, so
    <n_up n_dn> = <n_up><n_dn> = 1/4 on every site and the sum is L/4 = 1.5, the model's doublon operator's value."""
    assert closed_shell(6)
    m = HubbardHHG(L=6, U=0.0)
    _, psi = m.ground_state()
    d = doublon_density(m, psi)
    assert d.shape == (6,) and np.allclose(d, 0.25, atol=1e-9)
    assert abs(d.sum() - 1.5) < 1e-9
    assert abs(d.sum() - float(np.real(psi.conj() @ (m._doublon @ psi)))) < 1e-12


def test_the_site_operators_are_the_terms_of_the_model_operator():
    m = HubbardHHG(L=4, U=0.26)
    ops = _site_doublon_operators(4)
    total = ops[0]
    for op in ops[1:]:
        total = total + op
    assert (total - m._doublon).count_nonzero() == 0
    _, psi = m.ground_state()                                         # the interacting ring: translation invariant
    d = doublon_density(m, psi)
    assert np.allclose(d, d.mean(), atol=1e-9) and 0.0 < d.mean() < 0.25 - 1e-3       # U suppresses double occupancy
    rho = np.outer(psi, psi.conj())
    assert np.allclose(doublon_density(m, rho), d, rtol=0, atol=1e-13)              # a density matrix, the same numbers
    with pytest.raises(ValueError):
        doublon_density(m, psi[:-1])


def test_the_sum_after_a_pulse_is_the_model_doublon_number():
    """After a pulse the summed density equals HubbardHHG.doublon_number, which propagates the same state (the loop of
    that method, repeated here to keep the final state)."""
    m = HubbardHHG(L=4, U=0.26)
    E0, omega, n_cycles, pts = 0.01, 0.0228, 2.0, 40
    T = 2 * np.pi / omega
    t = np.linspace(0.0, n_cycles * T, int(n_cycles * pts))
    A = -cumulative_trapezoid(E0 * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(omega * t), t, initial=0.0)
    _, psi = m.ground_state()
    for i in range(len(t) - 1):
        psi = expm_multiply(-1j * (t[1] - t[0]) * m._hamiltonian(0.5 * (A[i] + A[i + 1])), psi)
    d = doublon_density(m, psi)
    total = m.doublon_number(E0, omega, n_cycles=n_cycles, pts_per_cycle=pts)
    assert abs(d.sum() - total) < 1e-12
    assert total > doublon_density(m, m.ground_state()[1]).sum()       # the pulse made doublons
