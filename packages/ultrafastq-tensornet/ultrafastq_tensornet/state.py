"""Matrix product states: SVD compression of a dense vector, local expectation values, two-point correlators,
entanglement entropies, with the discarded weight reported at every truncation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class MatrixProductState:
    tensors: list                        # site tensors A[k] of shape (chi_left, d, chi_right), left-canonical
    physical_dim: int
    discarded_weight: float = 0.0
    truncation_history: tuple = field(default_factory=tuple)
    modes: Optional[tuple] = None

    @property
    def n_sites(self) -> int:
        return len(self.tensors)

    @property
    def bond_dimension(self) -> int:
        return max(A.shape[2] for A in self.tensors[:-1]) if self.n_sites > 1 else 1

    def moments(self, order: int = 2):
        """Refused: a state of matter has no field-mode moments (plugin API 1.0, the representation protocol); its
        correlators are :meth:`expect`, :meth:`two_point` and :meth:`connected_two_point`."""
        raise NotImplementedError("a matrix-product state of matter has no field-mode moments; use expect() and two_point()")

    def to_dense(self, *, budget_sites: int = 20) -> np.ndarray:
        if self.n_sites > budget_sites:
            from ultrafastq.capability import BudgetExceeded
            raise BudgetExceeded(f"{self.n_sites} sites exceed the dense budget of {budget_sites}")
        psi = self.tensors[0]
        for A in self.tensors[1:]:
            psi = np.tensordot(psi, A, axes=([psi.ndim - 1], [0]))
        return psi.reshape(-1)

    def _env_left(self, ops: dict, upto: int) -> np.ndarray:
        L = np.ones((1, 1), dtype=complex)
        for k in range(upto):
            A = self.tensors[k]
            O = ops.get(k, np.eye(self.physical_dim))
            L = np.einsum("ab,aic,ij,bjd->cd", L, A.conj(), O, A)
        return L

    def expect(self, ops: dict) -> complex:
        """⟨Π_k O_k⟩ for local operators given as {site: matrix}."""
        L = self._env_left(ops, self.n_sites)
        return complex(L[0, 0])

    def two_point(self, op_i: np.ndarray, op_j: np.ndarray, i: int, j: int) -> complex:
        return self.expect({i: op_i, j: op_j})

    def connected_two_point(self, op_i: np.ndarray, op_j: np.ndarray, i: int, j: int) -> complex:
        return self.two_point(op_i, op_j, i, j) - self.expect({i: op_i}) * self.expect({j: op_j})

    def entanglement_entropy(self, cut: int) -> float:
        """Entropy across bond ``cut`` (between sites cut-1 and cut) from the Schmidt weights of a left-canonical MPS."""
        psi = self.tensors[0]
        for A in self.tensors[1:cut]:
            psi = np.tensordot(psi, A, axes=([psi.ndim - 1], [0]))
        # the right environment of a left-canonical MPS carries the Schmidt weights: build it explicitly
        R = np.ones((1, 1), dtype=complex)
        for A in reversed(self.tensors[cut:]):
            R = np.einsum("aic,bic,cd->ab", A.conj(), A, R) if R.shape[0] == A.shape[2] else np.einsum("aic,bid,cd->ab", A.conj(), A, R)
        w = np.linalg.eigvalsh(0.5 * (R + R.conj().T))
        w = np.clip(np.real(w), 0.0, None)
        w = w / max(w.sum(), 1e-300)
        w = w[w > 1e-15]
        return float(-np.sum(w * np.log2(w)))


def mps_from_dense(psi: np.ndarray, physical_dim: int, n_sites: int, *, max_bond: Optional[int] = None,
                   tol: float = 1e-12) -> MatrixProductState:
    """Left-canonical MPS of a dense vector by successive SVDs, truncated to ``max_bond`` with the discarded weight
    accumulated (never silent: it is in the state)."""
    psi = np.asarray(psi, dtype=complex).reshape(-1)
    psi = psi / np.linalg.norm(psi)
    d = int(physical_dim)
    tensors, history, discarded = [], [], 0.0
    M = psi.reshape(1, -1)
    for k in range(n_sites - 1):
        chi_l = M.shape[0]
        M = M.reshape(chi_l * d, -1)
        U, S, Vh = np.linalg.svd(M, full_matrices=False)
        keep = S > tol * S[0]
        if max_bond is not None:
            keep[max_bond:] = False
        drop = float(np.sum(S[~keep] ** 2))
        discarded += drop
        history.append((k + 1, int(keep.sum()), drop))
        U, S, Vh = U[:, keep], S[keep], Vh[keep]
        tensors.append(U.reshape(chi_l, d, -1))
        M = (S[:, None] * Vh)
        M = M / np.linalg.norm(M)
    tensors.append(M.reshape(M.shape[0], d, 1))
    return MatrixProductState(tensors, d, discarded, tuple(history))


__all__ = ["MatrixProductState", "mps_from_dense"]
