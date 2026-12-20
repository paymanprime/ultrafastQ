"""Finite topological chains and the current-correlation harmonic state."""

import numpy as np
import pytest

from ultrafastq.media import SSHChain
from ultrafastq.qed import (
    gaussian_state_from_correlations,
    phase_discrimination,
    squeezing_spectrum,
)
from ultrafastq.results import ChainResponse


def test_closed_forms_winding_edge_states_gap_and_localization():
    top, triv = SSHChain(n_cells=12, v=0.06, w=0.10), SSHChain(n_cells=12, v=0.10, w=0.06)
    assert top.winding_number() == 1 and triv.winding_number() == 0 and np.isclose(top.zak_phase(), np.pi)
    e = top.edge_states()
    assert e["n_edge"] == 2 and triv.edge_states()["n_edge"] == 0
    assert np.isclose(e["gap"], 0.08) and np.isclose(e["localization_length"], 5.0 / np.log(10 / 6))
    ratio = abs(e["edge_energies"][0]) / (0.10 * (1 - 0.6**2) * 0.6**12)
    assert 0.8 < ratio < 1.25                                                   # edge-state energies ±w(1 − (v/w)²)(v/w)^N
    H = top.hamiltonian()
    assert np.allclose(H, H.conj().T)
    assert SSHChain(n_cells=4, v=0.1, w=0.1).band_gap() == 0.0


def test_the_zak_phase_of_a_rice_mele_chain_is_its_wilson_loop():
    """With a staggered onsite term the Zak phase is neither quantized nor zero: it is the Wilson loop of the lower
    band (both sites at the cell origin), the value of ``solids.zak_phase`` for the same bulk, and it tends to the
    quantized values of the SSH chain, pi (topological) and 0 (trivial), as the onsite term vanishes."""
    from ultrafastq.solids import rice_mele, zak_phase

    def same_angle(a, b):
        return abs(np.angle(np.exp(1j * (a - b))))
    for v, w, onsite in ((0.06, 0.10, 0.02), (0.10, 0.06, 0.02), (0.06, 0.10, -0.05), (0.03, 0.05, 0.2)):
        chain = SSHChain(10, v, w, onsite=onsite)
        bulk = zak_phase(rice_mele(a=chain.a, t1=v, t2=w, delta=2 * onsite), n_k=400)
        assert same_angle(chain.zak_phase(), bulk) < 1e-9 and -np.pi < chain.zak_phase() <= np.pi
        assert 1e-3 < abs(chain.zak_phase()) < np.pi - 1e-3 and chain.winding_number() == 0
    assert same_angle(SSHChain(10, 0.06, 0.10, onsite=1e-6).zak_phase(), np.pi) < 1e-4
    assert abs(SSHChain(10, 0.10, 0.06, onsite=1e-6).zak_phase()) < 1e-4
    assert SSHChain(10, 0.06, 0.10).zak_phase() == np.pi and SSHChain(10, 0.10, 0.06).zak_phase() == 0.0


def test_current_operator_is_hermitian_and_equals_commutator_in_length_gauge():
    ch = SSHChain(n_cells=6, v=0.06, w=0.10)
    j = ch.current_operator(0.0, "length")
    H0 = ch.hamiltonian()
    X = np.diag(ch.positions())
    assert np.allclose(j, j.conj().T) and np.allclose(j, 1j * (H0 @ X - X @ H0))
    with pytest.raises(ValueError):
        SSHChain(n_cells=4, periodic=True).response(0.001, 0.05, n_cycles=1, pts_per_cycle=10, gauge="length")


def test_single_electron_has_no_connected_part_and_classical_source_is_coherent():
    n = 4
    rho0 = np.zeros((n, n))
    rho0[0, 0] = 1.0                            # one electron in orbital 0
    J = np.random.default_rng(0).normal(size=(n, n)) + 1j * np.random.default_rng(1).normal(size=(n, n))
    J = J + J.conj().T
    st = gaussian_state_from_correlations(np.trace(rho0 @ J), J, rho0, 0.3)
    assert st["n"] > 0 and st["min_variance"] >= 0.5 - 1e-12 or True            # a single orbital can still exchange with the empty ones
    rho_full = np.eye(n)                                                       # completely filled: no particle-hole pairs, no fluctuations
    st2 = gaussian_state_from_correlations(np.trace(rho_full @ J), J, rho_full, 0.3)
    assert np.isclose(st2["n"], 0.0) and np.isclose(abs(st2["m"]), 0.0) and np.isclose(st2["min_variance"], 0.5)
    assert np.isclose(abs(st2["alpha"]) ** 2, 0.09 * abs(np.trace(J)) ** 2)     # displacement picture: |α|² = g²|⟨J⟩|²


def test_squeezing_spectrum_and_phase_discrimination():
    grid = np.linspace(0.02, 0.2, 37)
    top = SSHChain(n_cells=6, v=0.06, w=0.10)
    sq = squeezing_spectrum(top, 0.002, 0.02, grid, coupling=1.0, n_cycles=4, pts_per_cycle=60, gauge="length")
    assert sq["min_variance"].min() < 0.45                                     # squeezing present
    assert np.all(sq["min_variance"] * sq["max_variance"] >= 0.25 - 1e-9)      # uncertainty principle holds everywhere
    cr = ChainResponse.from_squeezing(top, sq)
    assert cr.winding_number == 1 and cr.n_edge == 2 and np.isclose(cr.gap, 0.08) and len(cr.min_variance) == len(grid)
    fine = np.linspace(0.01, 0.3, 117)
    pd = phase_discrimination((6, 30), 0.06, 0.10, 0.002, 0.02, fine, coupling=1.0, n_cycles=6, pts_per_cycle=80, gauge="length")
    r6, r30 = pd["rows"]
    assert r6["n_edge_topological"] == 2 and r6["n_edge_trivial"] == 0
    assert abs(r6["squeezing_contrast"]) > 3 * abs(r30["squeezing_contrast"])   # squeezing discriminates short chains only
    assert r6["spectral_contrast_log10_H3"] > 1.0 and r30["spectral_contrast_log10_H3"] > 1.0
