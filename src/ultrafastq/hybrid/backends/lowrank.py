# SPDX-License-Identifier: MIT
"""The Schmidt-truncated hybrid backend (core-change proposal accepted).

A pure matter ⊗ field state is held as ψ = U diag(s) Vᵀ with rank χ across the matter|field cut; the joint
Hamiltonian H = H_m ⊗ 1 + 1 ⊗ H_f + Σ_k g_k C_k ⊗ D_k acts term by term on the factors, so a propagation step
never forms the d_m × d_f matrix beyond one re-truncation, and the discarded Schmidt weight of every truncation is
accumulated and reported (never silent).  The dense backend stays the reference: the identity
``hybrid_lowrank_vs_dense_at_converged_rank`` pins the two, and the capacity matrix records the measured ceiling.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from ...capability import BudgetExceeded
from ...numerics import ConvergenceReport
from ..spec import FieldSpec, MatterSpec
from ..state import HybridState


@dataclass
class LowRankHybridState:
    U: np.ndarray                    # (d_m, chi), orthonormal columns
    s: np.ndarray                    # (chi,), descending, unit sum of squares
    V: np.ndarray                    # (d_f, chi), orthonormal columns
    matter: MatterSpec
    field: FieldSpec
    discarded_weight: float = 0.0
    truncation_history: tuple = field(default_factory=tuple)

    @property
    def rank(self) -> int:
        return int(self.s.size)

    @property
    def dims(self) -> tuple:
        return (self.matter.dim, self.field.dim)

    @classmethod
    def from_dense(cls, state: HybridState, max_rank: Optional[int] = None, tol: float = 1e-12) -> "LowRankHybridState":
        T = state.tensor()
        return cls.from_matrix(T, state.matter, state.field, max_rank=max_rank, tol=tol)

    @classmethod
    def from_matrix(cls, T: np.ndarray, matter: MatterSpec, field: FieldSpec, *, max_rank: Optional[int] = None,
                    tol: float = 1e-12, discarded: float = 0.0, history: tuple = ()) -> "LowRankHybridState":
        U, s, Vh = np.linalg.svd(np.asarray(T, dtype=complex), full_matrices=False)
        w = s**2
        keep = w > tol * w[0] if w.size and w[0] > 0 else np.ones_like(w, bool)
        if max_rank is not None:
            keep[int(max_rank):] = False
        drop = float(w[~keep].sum() / max(w.sum(), 1e-300))
        U, s, Vh = U[:, keep], s[keep], Vh[keep]
        s = s / np.sqrt(np.sum(s**2))
        return cls(U, s, Vh.conj().T, matter, field, discarded + drop, tuple(history) + ((int(s.size), drop),))

    def to_dense(self, *, budget_elements: int = 5_000_000) -> HybridState:
        if self.matter.dim * self.field.dim > budget_elements:
            raise BudgetExceeded(f"{self.matter.dim} x {self.field.dim} joint vector exceeds the dense budget")
        T = (self.U * self.s) @ self.V.conj().T
        return HybridState(T.reshape(-1), self.matter, self.field, pure=True)

    def matrix(self) -> np.ndarray:
        return (self.U * self.s) @ self.V.conj().T

    def schmidt_weights(self) -> np.ndarray:
        return self.s**2

    def entanglement_entropy(self) -> float:
        w = self.s**2
        w = w[w > 1e-15]
        return float(-np.sum(w * np.log2(w)))

    def reduced_matter_dm(self) -> np.ndarray:
        return (self.U * self.s**2) @ self.U.conj().T

    def reduced_field_dm(self) -> np.ndarray:
        """ρ_f[i, j] = Σ_m ψ_{m i} ψ*_{m j} with ψ = U diag(s) V^H: conj(V) diag(s²) Vᵀ."""
        return (np.conj(self.V) * self.s**2) @ self.V.T

    def field_moments(self):
        return self.to_dense().field_moments() if self.matter.dim * self.field.dim <= 5_000_000 else None


def _apply_h_matrix(T: np.ndarray, generator, t: float) -> np.ndarray:
    """H ψ on the (d_m, d_f) matrix form of ψ through the Kronecker structure of H: H_m T + T H_fᵀ + Σ g C T Dᵀ —
    O(d_m² d_f + d_m d_f²) per application, never the (d_m d_f)² matrix."""
    Hm = np.asarray(generator.h_matter(t), dtype=complex)
    Hf = np.asarray(generator.h_field, dtype=complex)
    out = Hm @ T + T @ Hf.T
    for g, Cm, Cf in generator.couplings:
        out += complex(g) * (np.asarray(Cm, dtype=complex) @ T @ np.asarray(Cf, dtype=complex).T)
    return out


def propagate_lowrank(state: LowRankHybridState, generator, t: np.ndarray, *, max_rank: int, order: int = 6,
                      tol: float = 1e-12) -> LowRankHybridState:
    """Taylor-expanded midpoint steps ψ ← Σ_j (−iΔt H)^j/j! ψ, re-truncated to ``max_rank`` after every step; the
    discarded weight accumulates in the state.  Time-dependent H is evaluated at the midpoint."""
    t = np.asarray(t, dtype=float)
    cur = state
    for k in range(1, t.size):
        dt = t[k] - t[k - 1]
        tm = 0.5 * (t[k] + t[k - 1])
        term = cur.matrix()
        total = term.copy()
        for j in range(1, int(order) + 1):
            term = (-1j * dt / j) * _apply_h_matrix(term, generator, tm)
            total += term
        total = total / np.linalg.norm(total)
        cur = LowRankHybridState.from_matrix(total, cur.matter, cur.field, max_rank=max_rank, tol=tol,
                                             discarded=cur.discarded_weight, history=cur.truncation_history)
    return cur


def rank_convergence(state: LowRankHybridState, generator, t: np.ndarray, ranks, observable, tol: float = 1e-6) -> ConvergenceReport:
    """Refine the rank until an observable of the final state is stable (the report is the backend's evidence)."""
    from ...numerics import refine
    results = {}

    def run(chi):
        results[int(chi)] = propagate_lowrank(state, generator, t, max_rank=int(chi))
        return float(observable(results[int(chi)]))

    return refine(run, "rank", [int(r) for r in ranks], tol)


__all__ = ["LowRankHybridState", "propagate_lowrank", "rank_convergence"]
