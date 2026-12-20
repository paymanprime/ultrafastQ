"""The plugin's validation record (plugin API 1.0): the MPS of a Heisenberg ground state against exact diagonalization."""

from __future__ import annotations

import numpy as np

from .state import mps_from_dense

SX = np.array([[0, 1], [1, 0]], complex) / 2
SY = np.array([[0, -1j], [1j, 0]]) / 2
SZ = np.diag([0.5, -0.5]).astype(complex)


def heisenberg_ground_state(L: int):
    """The ground state of the open spin-1/2 Heisenberg chain of ``L`` sites by exact diagonalization, and the map
    ``op(o, k)`` of a one-site operator to the chain."""
    def op(o, k):
        return np.kron(np.kron(np.eye(2**k), o), np.eye(2 ** (L - k - 1)))
    H = sum(op(s, k) @ op(s, k + 1) for k in range(L - 1) for s in (SX, SY, SZ))
    w, v = np.linalg.eigh(H)
    return v[:, 0], op


class HeisenbergRecord:
    """``tensornet_heisenberg_ed``: the MPS of the ground state of a six-site Heisenberg chain at bond dimension eight
    against exact diagonalization — the overlap, the connected correlator of S_z on sites 0 and 3, the entanglement
    entropy of the middle cut, and the discarded weight."""

    plugin_kind = "validator"
    key = "tensornet_heisenberg_ed"

    def check(self) -> list:
        from ultrafastq.benchmarks.validation import ValidationResult
        L = 6
        psi, op = heisenberg_ground_state(L)
        m = mps_from_dense(psi, 2, L, max_bond=8)
        infidelity = float(1.0 - abs(np.vdot(m.to_dense(), psi)) ** 2)
        exact = np.vdot(psi, op(SZ, 0) @ op(SZ, 3) @ psi) - np.vdot(psi, op(SZ, 0) @ psi) * np.vdot(psi, op(SZ, 3) @ psi)
        corr = abs(m.connected_two_point(SZ, SZ, 0, 3) - exact)
        s = np.linalg.svd(psi.reshape(8, 8), compute_uv=False) ** 2
        s = s[s > 1e-300]
        entropy = abs(m.entanglement_entropy(3) + float(np.sum(s * np.log2(s))))
        return [
            ValidationResult(self.key, "overlap_with_exact_diagonalization", passed=infidelity < 1e-12, computed=infidelity,
                             expected="1 - |<mps|psi>|^2 below 1e-12", kind="analytic"),
            ValidationResult(self.key, "connected_szsz_0_3", passed=bool(corr < 1e-10), computed=float(corr),
                             expected="|MPS - exact| below 1e-10", kind="analytic"),
            ValidationResult(self.key, "entanglement_entropy_middle_cut", passed=bool(entropy < 1e-8), computed=float(entropy),
                             expected="|MPS - Schmidt spectrum| below 1e-8 (bits)", kind="analytic"),
            ValidationResult(self.key, "discarded_weight", passed=bool(m.discarded_weight < 1e-12), computed=float(m.discarded_weight),
                             expected="below 1e-12 at bond dimension 8", kind="analytic"),
        ]
