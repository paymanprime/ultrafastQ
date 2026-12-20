# SPDX-License-Identifier: MIT
"""Structured covariances for large mode counts: block, banded and low-rank-plus-diagonal, with partial
symplectic spectra and top-k supermodes, equal to the dense routines where both apply."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Union, cast

import numpy as np
from scipy.sparse.linalg import eigsh

from ..capability import BudgetExceeded
from ..conventions import omega as _omega


def _apply_omega(v: np.ndarray) -> np.ndarray:
    """Ω v for the xpxp symplectic form Ω = ⊕ [[0, 1], [−1, 0]] without forming the 2n × 2n matrix: (Ωv)_{2j} = v_{2j+1},
    (Ωv)_{2j+1} = −v_{2j} (rows of a matrix argument)."""
    out = np.empty_like(v)
    out[0::2] = v[1::2]
    out[1::2] = -v[0::2]
    return out


@dataclass(frozen=True)
class StructuredCovariance:
    kind: str                      # "block" | "lowrank_plus_diagonal" | "dense"
    payload: Any
    n_modes: int
    modes: Optional[tuple[Any, ...]] = None

    # ---- constructors ----------------------------------------------------------------------------------------
    @classmethod
    def block(cls, blocks: list[np.ndarray], modes: Optional[tuple[Any, ...]] = None) -> "StructuredCovariance":
        n = sum(b.shape[0] // 2 for b in blocks)
        return cls("block", [np.asarray(b, float) for b in blocks], n, modes)

    @classmethod
    def lowrank_plus_diagonal(cls, U: np.ndarray, S: np.ndarray, diag: np.ndarray, modes: Optional[tuple[Any, ...]] = None) -> "StructuredCovariance":
        """σ = diag + U S Uᵀ with U (2N × k), S (k × k): a few correlated supermodes on top of independent noise."""
        U = np.asarray(U, float)
        return cls("lowrank_plus_diagonal", (U, np.asarray(S, float), np.asarray(diag, float)), U.shape[0] // 2, modes)

    # ---- evaluation ------------------------------------------------------------------------------------------
    def matvec(self, v: np.ndarray) -> np.ndarray:
        v = np.asarray(v, float)
        if self.kind == "block":
            out, k = np.zeros_like(v), 0
            for b in self.payload:
                m = b.shape[0]
                out[k:k + m] = b @ v[k:k + m]
                k += m
            return out
        if self.kind == "lowrank_plus_diagonal":
            U, S, d = self.payload
            return cast(np.ndarray, d * v + U @ (S @ (U.T @ v)))
        return cast(np.ndarray, np.asarray(self.payload, float) @ v)

    def to_dense(self, *, budget_modes: int = 4096) -> np.ndarray:
        if self.n_modes > budget_modes:
            raise BudgetExceeded(f"{self.n_modes} modes exceed the dense budget of {budget_modes}; use the structured routines")
        if self.kind == "block":
            n = 2 * self.n_modes
            out, k = np.zeros((n, n)), 0
            for b in self.payload:
                m = b.shape[0]
                out[k:k + m, k:k + m] = b
                k += m
            return out
        if self.kind == "lowrank_plus_diagonal":
            U, S, d = self.payload
            return cast(np.ndarray, np.diag(d) + U @ S @ U.T)
        return np.asarray(self.payload, float)

    def symplectic_eigenvalues(self, k: Optional[int] = None) -> np.ndarray:
        """Symplectic eigenvalues (all, or the k largest), descending: the moduli ν of the eigenvalues ±iν of Ωσ.

        ``block``: per block, exactly.  ``lowrank_plus_diagonal`` with an isotropic diagonal c (the form of
        :func:`detect_structure`): exactly, for any k, by reduction: W = span{U, ΩU} is invariant under σ and Ω, and
        σ = c on its orthogonal complement, so the spectrum is that of the compression of σ to W (a dense problem of
        size dim W ≤ 2 rank) together with c on the remaining n − dim W/2 modes.  Otherwise (``dense``, or a
        non-isotropic diagonal) all of them densely, and the k < n largest by Arnoldi iteration (``eigs``) on the
        real operator Ωσ, whose eigenvalues ±iν come in distinct conjugate pairs (a dense fallback within the dense
        budget when ARPACK does not converge, e.g. for exactly degenerate ν).  """
        if self.kind == "block":
            vals: Union[list[float], np.ndarray]                # collected per block, then sorted into an array
            vals = []
            for b in self.payload:
                Om = _omega(b.shape[0] // 2)
                vals.extend(np.sort(np.abs(np.linalg.eigvals(1j * Om @ b)).real)[::2])
            vals = np.sort(np.array(vals))[::-1]
            return vals if k is None else vals[:k]
        if self.kind == "lowrank_plus_diagonal":
            U, S, d = self.payload
            if np.allclose(d, d[0], rtol=1e-13, atol=0.0):
                vals = self._lowrank_isotropic_spectrum(U, S, float(d[0]))
                return vals if k is None else vals[:k]
        if k is None or 2 * k >= 2 * self.n_modes - 1:
            sig = self.to_dense()
            Om = _omega(self.n_modes)
            return np.sort(np.abs(np.linalg.eigvals(1j * Om @ sig)).real)[::-1][::2]
        n = 2 * self.n_modes
        from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs
        A = LinearOperator((n, n), matvec=lambda v: _apply_omega(self.matvec(v)), dtype=float)
        try:
            w = eigs(A, k=2 * k, which="LM", return_eigenvectors=False, v0=np.random.default_rng(0).standard_normal(n))  # a fixed start vector: without one ARPACK draws a random start, and the result repeats only to round-off
        except ArpackNoConvergence:
            sig = self.to_dense()
            return np.sort(np.abs(np.linalg.eigvals(1j * _omega(self.n_modes) @ sig)).real)[::-1][::2][:k]
        return cast(np.ndarray, np.sort(np.abs(w))[::-1][::2])

    @staticmethod
    def _lowrank_isotropic_spectrum(U: np.ndarray, S: np.ndarray, c: float) -> np.ndarray:
        """All symplectic eigenvalues of σ = c𝟙 + U S Uᵀ (descending) from the invariant subspace W = span{U, ΩU}:
        σ(Ua) = U(c a + S Uᵀ U a) and σ(ΩUb) = c ΩUb + U S UᵀΩU b stay in W, Ω maps W onto itself, and for v ⊥ W
        σv = cv with Ωv ⊥ W, so with an orthonormal basis Q of W the ν of W are those of (QᵀΩQ, QᵀσQ) and the other
        n − dim W/2 are c."""
        n = U.shape[0] // 2
        B = np.hstack([U, _apply_omega(U)])
        Qf, sv, _ = np.linalg.svd(B, full_matrices=False)
        m = int(np.sum(sv > 1e-12 * max(float(sv[0]), 1e-300))) if sv.size else 0
        m += m % 2                                           # W is Omega-invariant, so its dimension is even
        Q = Qf[:, :m]
        UQ = Q.T @ U
        sig_w = c * np.eye(m) + UQ @ S @ UQ.T
        om_w = Q.T @ _apply_omega(Q)
        nu_w = np.sort(np.abs(np.linalg.eigvals(1j * om_w @ sig_w)).real)[::-1][::2]
        return np.sort(np.concatenate([nu_w, np.full(n - m // 2, c)]))[::-1]

    def log_negativity(self, cut: list[int], *, k: Optional[int] = None) -> float:
        """Log-negativity across ``cut`` from the partially transposed covariance (block kind: exact per block; dense fallback)."""
        sig = self.to_dense()
        n = self.n_modes
        T = np.eye(2 * n)
        for m in cut:
            T[2 * m + 1, 2 * m + 1] = -1.0
        pt = T @ sig @ T
        Om = _omega(n)
        nu = np.sort(np.abs(np.linalg.eigvals(1j * Om @ pt)).real)[::2]
        return float(np.sum(-np.log2(np.clip(2 * nu[nu < 0.5], 1e-300, None))))

    def supermodes(self, k: int) -> dict[str, np.ndarray]:
        """Top-k eigen-directions of σ − ½I: the k most excited (squeezed/anti-squeezed) quadrature directions."""
        n = 2 * self.n_modes
        from scipy.sparse.linalg import LinearOperator
        A = LinearOperator((n, n), matvec=lambda v: self.matvec(v) - 0.5 * v, dtype=float)
        w, v = eigsh(A, k=int(k), which="LM", v0=np.random.default_rng(0).standard_normal(n))  # a fixed start vector: without one ARPACK draws a random start, and the result repeats only to round-off
        order = np.argsort(-np.abs(w))
        return {"weights": w[order], "vectors": v[:, order]}


def detect_structure(cov: np.ndarray, *, tol: float = 1e-8, max_rank: int = 16) -> StructuredCovariance:
    """Recognize a block structure (independent groups of modes) or a low-rank-plus-isotropic-noise structure
    (a few correlated supermodes on top of the vacuum), else keep the matrix dense."""
    C = np.asarray(cov, float)
    n = C.shape[0]
    adj = np.abs(C - np.diag(np.diag(C))) > tol
    blocks: list[Union[list[int], tuple[int, ...]]]             # the sorted components, then the merged mode pairs
    seen, blocks = np.zeros(n, bool), []
    for i in range(n):
        if seen[i]:
            continue
        comp, stack = [], [i]
        while stack:
            j = stack.pop()
            if seen[j]:
                continue
            seen[j] = True
            comp.append(j)
            stack.extend(int(x) for x in np.nonzero(adj[j])[0] if not seen[x])
        blocks.append(sorted(comp))
    # a mode's two quadratures must stay together: merge components so that every block is a union of mode pairs
    merged = []
    for b in blocks:
        b = sorted(set(b) | {q ^ 1 for q in b})
        merged.append(b)
    blocks = sorted({tuple(b) for b in merged})
    contiguous = all(list(b) == list(range(b[0], b[-1] + 1)) for b in blocks)
    covers = sorted(q for b in blocks for q in b) == list(range(n))
    if len(blocks) > 1 and contiguous and covers:
        return StructuredCovariance.block([C[np.ix_(b, b)] for b in blocks])
    for c in (0.5, float(np.median(np.diag(C)))):
        M = C - c * np.eye(n)
        w, v = np.linalg.eigh(M)
        keep = np.abs(w) > tol
        if 0 < keep.sum() <= max_rank:
            resid = float(np.linalg.norm(M - v[:, keep] @ np.diag(w[keep]) @ v[:, keep].T) / max(np.linalg.norm(M), 1e-300))
            if resid < tol:
                return StructuredCovariance.lowrank_plus_diagonal(v[:, keep], np.diag(w[keep]), np.full(n, c))
    return StructuredCovariance("dense", C, n // 2)


__all__ = ["StructuredCovariance", "detect_structure"]
