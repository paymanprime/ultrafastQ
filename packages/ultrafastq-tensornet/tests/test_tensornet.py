"""The tensor-network plugin: a representation added from outside, checked against exact diagonalization."""

import numpy as np
import pytest
from ultrafastq_tensornet import MatrixProductState, mps_from_dense, register

SX = np.array([[0, 1], [1, 0]], complex) / 2
SY = np.array([[0, -1j], [1j, 0]]) / 2
SZ = np.diag([0.5, -0.5]).astype(complex)


def _heisenberg_ground_state(L):
    def op(o, k):
        return np.kron(np.kron(np.eye(2**k), o), np.eye(2 ** (L - k - 1)))
    H = sum(op(s, k) @ op(s, k + 1) for k in range(L - 1) for s in (SX, SY, SZ))
    w, v = np.linalg.eigh(H)
    return v[:, 0], op


def test_mps_reproduces_exact_diagonalization_at_converged_bond_dimension():
    L = 6
    psi, op = _heisenberg_ground_state(L)
    m = mps_from_dense(psi, 2, L, max_bond=8)
    assert isinstance(m, MatrixProductState) and m.discarded_weight < 1e-12 and m.bond_dimension <= 8
    assert abs(np.vdot(m.to_dense(), psi)) ** 2 > 1 - 1e-12
    exact = np.vdot(psi, op(SZ, 0) @ op(SZ, 3) @ psi) - np.vdot(psi, op(SZ, 0) @ psi) * np.vdot(psi, op(SZ, 3) @ psi)
    assert abs(m.connected_two_point(SZ, SZ, 0, 3) - exact) < 1e-10
    mat = psi.reshape(8, 8)
    s = np.linalg.svd(mat, compute_uv=False) ** 2
    assert abs(m.entanglement_entropy(3) + np.sum(s * np.log2(s))) < 1e-8


def test_truncation_is_reported_and_monotone():
    psi, _ = _heisenberg_ground_state(6)
    ws = [mps_from_dense(psi, 2, 6, max_bond=chi).discarded_weight for chi in (2, 4, 8)]
    assert ws[0] > ws[1] > ws[2] >= 0.0 and ws[0] > 1e-2
    with pytest.raises(Exception):
        mps_from_dense(psi, 2, 6).to_dense(budget_sites=3)


def test_plugin_registers_through_public_api_only():
    info = register()
    from ultrafastq.capability import CAPABILITIES
    from ultrafastq.states.convert import REPRESENTATIONS, convert, representation_of
    psi, _ = _heisenberg_ground_state(4)
    m = mps_from_dense(psi, 2, 4)
    assert "MPS" in REPRESENTATIONS and representation_of(m) == "MPS"
    assert np.allclose(convert(m, "dense"), psi)
    assert info["capability"] in CAPABILITIES and "plugin" in CAPABILITIES[info["capability"]].flags
    assert info["api_defects_found"]                      # the plugin reports the defects of the API it met
