# SPDX-License-Identifier: MIT
"""Matrix product states, nearest-neighbour MPOs and the two-site time-dependent variational principle.

The MPS representation of the ``tensornet`` plugin (``packages/ultrafastq-tensornet``: SVD compression of a dense
vector, local expectations, two-point correlators, entropies), here with time evolution, so that the time bins of a pulsed field can be followed beyond the reach
of dense vectors (Haegeman et al., PRB 94, 165116 (2016); Paeckel et al., Ann. Phys. 411, 167998 (2019)).

**MPS.**  Tensors A_j of shape (D_{j-1}, d_j, D_j), D_{-1} = D_L = 1; :meth:`MPS.canonicalize` moves the orthogonality
centre; every truncation records its discarded weight, the sum of the squared singular values dropped. The weights
of :func:`mps_from_dense` add up to the squared distance between the vector and its MPS, and those of a normalized
state are shares of its norm.

**MPO.**  :class:`NearestNeighbourMPO` builds H = sum_j h_j + sum_j sum_k c_jk L_k^(j) R_k^(j+1) (on-site terms and
products on neighbouring sites) as the lower-triangular finite-state MPO of bond dimension 2 + K; the coefficients may
depend on time (callables), and :meth:`NearestNeighbourMPO.dense` gives the full matrix for small chains.



**TDVP.**  :func:`tdvp_evolve`: one step is a left-to-right sweep of two-site evolutions by dt/2 (each followed by the
backward evolution of the new centre by dt/2) and the mirror sweep, a symmetric second-order integrator, with the MPO
at the step's midpoint for a time-dependent H; the local exponentials by Lanczos (:func:`krylov_expm`).  With no
truncation (``max_bond`` at the full dimension) it equals :func:`exact_evolution` up to the time step's error.
"""
from __future__ import annotations

from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
import scipy.sparse as sps
from scipy.sparse.linalg import expm_multiply

__all__ = ["MPS", "NearestNeighbourMPO", "BondMPO", "SumOfProductsMPO", "apply_local_sum", "correlation_matrix", "krylov_expm",
           "mps_from_dense", "product_mps", "reduced_density_matrix", "tdvp_evolve", "exact_evolution"]


def _krylov_expm(apply: Callable[[np.ndarray], np.ndarray], v: np.ndarray, tau: complex, m_max: int,
                 tol: float) -> tuple[np.ndarray, bool, float]:
    """The Lanczos exponential of :func:`krylov_expm`: the result, whether it converged (the Krylov space exhausted, or
    the estimate below ``tol``) and the estimate itself, |last coefficient of the small exponential| times the norm of
    the next Lanczos vector, relative to the norm of ``v``."""
    shape = v.shape
    b0 = np.linalg.norm(v)
    if b0 == 0:
        return v.copy(), True, 0.0
    n = v.size
    m_max = min(int(m_max), n)
    Q = np.zeros((m_max, n), complex)
    alpha = np.zeros(m_max)
    beta = np.zeros(m_max)
    Q[0] = v.reshape(-1) / b0
    k_used = m_max
    converged, estimate = True, 0.0
    for k in range(m_max):
        w = apply(Q[k].reshape(shape)).reshape(-1)
        alpha[k] = float(np.real(np.vdot(Q[k], w)))
        w = w - Q[:k + 1].T @ (Q[:k + 1].conj() @ w)
        w = w - Q[:k + 1].T @ (Q[:k + 1].conj() @ w)
        b = np.linalg.norm(w)
        if k + 1 < m_max:
            beta[k] = b
        T = np.diag(alpha[:k + 1]) + np.diag(beta[:k], 1) + np.diag(beta[:k], -1)
        ev, U = np.linalg.eigh(T)
        c = U @ (np.exp(tau * ev) * U[0].conj())
        exhausted = b < 1e-14 * max(1.0, abs(alpha[k])) or k + 1 == n
        estimate = 0.0 if exhausted else float(abs(c[-1]) * b)
        if exhausted or estimate < tol or k + 1 == m_max:
            k_used = k + 1
            converged = bool(exhausted or estimate < tol)
            break
        Q[k + 1] = w / b
    return (b0 * (c[:k_used] @ Q[:k_used])).reshape(shape), converged, estimate


def krylov_expm(apply: Callable[[np.ndarray], np.ndarray], v: np.ndarray, tau: complex, *, m_max: int = 40,
                tol: float = 1e-12) -> np.ndarray:
    """exp(tau H) v for a Hermitian H given by ``apply`` (tau = -i dt for a time step), by Lanczos with full
    re-orthogonalization, stopped when the Krylov space is exhausted or the last coefficient of the small exponential
    times the norm of the next Lanczos vector falls below ``tol``. When ``m_max`` vectors do not reach ``tol`` (a step
    too long for the norm of H) the last iterate is returned with a ``RuntimeWarning`` that states the estimate; take a
    shorter step or a larger ``m_max``."""
    out, converged, estimate = _krylov_expm(apply, v, tau, m_max, tol)
    if not converged:
        import warnings
        warnings.warn(f"krylov_expm: {min(int(m_max), v.size)} Lanczos vectors leave an estimated error of {estimate:.1e} "
                      f"(tolerance {tol:.1e}) relative to the vector: the exponential is not converged; take a shorter "
                      "step or a larger m_max", RuntimeWarning, stacklevel=2)
    return out


def _svd_split(theta: np.ndarray, max_bond: Optional[int], cutoff: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """The truncated SVD of a split and its discarded weight, the sum of the squared singular values dropped (the
    squared norm of what the truncation removes). ``cutoff`` is relative: the largest share of this split's own
    weight that may be dropped."""
    U, s, Vh = np.linalg.svd(theta, full_matrices=False)
    keep = s.size
    if cutoff > 0:
        tail = np.cumsum((s**2)[::-1])[::-1] / max(np.sum(s**2), 1e-300)     # weight from index k on
        idx = np.nonzero(tail > cutoff)[0]
        keep = int(idx[-1]) + 1 if idx.size else 1
    if max_bond is not None:
        keep = min(keep, int(max_bond))
    keep = max(keep, 1)
    disc = float(np.sum(s[keep:] ** 2))
    return U[:, :keep], s[:keep], Vh[:keep], disc


class MPS:
    """A matrix product state (module docstring); ``tensors`` A_j of shape (D_{j-1}, d_j, D_j)."""

    def __init__(self, tensors: Sequence[np.ndarray], center: Optional[int] = None):
        self.tensors = [np.asarray(A, complex) for A in tensors]
        for j, A in enumerate(self.tensors):
            if A.ndim != 3:
                raise ValueError("MPS tensors are (D_left, d, D_right)")
            if j and self.tensors[j - 1].shape[2] != A.shape[0]:
                raise ValueError("neighbouring bond dimensions disagree")
        if self.tensors[0].shape[0] != 1 or self.tensors[-1].shape[2] != 1:
            raise ValueError("the outer bonds have dimension one")
        self.center = center
        self.discarded: list[float] = []

    @property
    def n_sites(self) -> int:
        return len(self.tensors)

    @property
    def dims(self) -> list[int]:
        return [A.shape[1] for A in self.tensors]

    @property
    def bond_dimensions(self) -> list[int]:
        return [A.shape[2] for A in self.tensors[:-1]]

    def copy(self) -> "MPS":
        out = MPS([A.copy() for A in self.tensors], self.center)
        out.discarded = list(self.discarded)
        return out

    def canonicalize(self, center: int = 0) -> "MPS":
        """Bring the state to mixed canonical form with the orthogonality centre at ``center`` (QR sweeps; in place)."""
        T = self.tensors
        for j in range(0, int(center)):
            Dl, d, Dr = T[j].shape
            Q, R = np.linalg.qr(T[j].reshape(Dl * d, Dr))
            T[j] = Q.reshape(Dl, d, Q.shape[1])
            T[j + 1] = np.tensordot(R, T[j + 1], axes=(1, 0))
        for j in range(self.n_sites - 1, int(center), -1):
            Dl, d, Dr = T[j].shape
            Q, R = np.linalg.qr(T[j].reshape(Dl, d * Dr).T)
            T[j] = Q.T.reshape(Q.shape[1], d, Dr)
            T[j - 1] = np.tensordot(T[j - 1], R.T, axes=(2, 0))
        self.center = int(center)
        return self

    def norm(self) -> float:
        E = np.ones((1, 1), complex)
        for A in self.tensors:
            E = np.einsum("ab,asc,bsd->cd", E, A.conj(), A)
        return float(np.sqrt(abs(E[0, 0])))

    def normalize(self) -> "MPS":
        n = self.norm()
        c = self.center if self.center is not None else 0
        self.tensors[c] = self.tensors[c] / n
        return self

    def to_dense(self, *, budget: int = 2**22) -> np.ndarray:
        if int(np.prod(self.dims)) > budget:
            raise ValueError("the dense vector exceeds the budget")
        v = self.tensors[0][0]
        for A in self.tensors[1:]:
            v = np.tensordot(v, A, axes=(-1, 0))
        return v.reshape(-1)

    def expect(self, ops: dict) -> complex:
        """<prod_j O_j> for local operators {site: matrix}."""
        E = np.ones((1, 1), complex)
        for j, A in enumerate(self.tensors):
            B = A if j not in ops else np.einsum("st,atb->asb", np.asarray(ops[j], complex), A)
            E = np.einsum("ab,asc,bsd->cd", E, A.conj(), B)
        return complex(E[0, 0])

    def entanglement_entropy(self, cut: int) -> float:
        """The von Neumann entropy (nats) across the bond between sites cut-1 and cut."""
        psi = self.copy().canonicalize(int(cut))
        A = psi.tensors[int(cut)]
        s = np.linalg.svd(A.reshape(A.shape[0], -1), compute_uv=False)
        p = s**2 / np.sum(s**2)
        p = p[p > 1e-300]
        return float(-np.sum(p * np.log(p)))


def mps_from_dense(psi: np.ndarray, dims: Sequence[int], *, max_bond: Optional[int] = None, cutoff: float = 0.0) -> MPS:
    """The left-canonical MPS of a dense vector by successive SVDs (centre on the last site)."""
    dims = [int(d) for d in dims]
    rest = np.asarray(psi, complex).reshape(1, -1)
    tensors = []
    disc = []
    for d in dims[:-1]:
        Dl = rest.shape[0]
        M = rest.reshape(Dl * d, -1)
        U, s, Vh, w = _svd_split(M, max_bond, cutoff)
        tensors.append(U.reshape(Dl, d, U.shape[1]))
        rest = s[:, None] * Vh
        disc.append(w)
    tensors.append(rest.reshape(rest.shape[0], dims[-1], 1))
    out = MPS(tensors, center=len(dims) - 1)
    out.discarded = disc
    return out


def product_mps(vectors: Sequence[np.ndarray]) -> MPS:
    """The product state of local vectors (bond dimension one)."""
    return MPS([np.asarray(v, complex).reshape(1, -1, 1) for v in vectors], center=0)


class NearestNeighbourMPO:
    """H = sum_j h_j + sum_j sum_k c_jk L_k^(j) R_k^(j+1) (module docstring).  ``onsite``: a list (one per site) of
    matrices or callables t -> matrix (None for none); ``pairs``: a list of (L, R, coefficients) with L, R matrices
    on the local spaces and ``coefficients`` a sequence over the bonds j = 0..n-2 of numbers or callables of t."""

    def __init__(self, dims: Sequence[int], onsite: Sequence[Any], pairs: Sequence[tuple]):
        self.dims = [int(d) for d in dims]
        n = len(self.dims)
        if len(onsite) != n:
            raise ValueError("one on-site entry per site")
        self.onsite = list(onsite)
        self.pairs = [(np.asarray(L, complex), np.asarray(R, complex), list(c)) for L, R, c in pairs]
        for L, R, c in self.pairs:
            if len(c) != n - 1:
                raise ValueError("one coefficient per bond")

    @staticmethod
    def _value(x: Any, t: float) -> Any:
        return x(t) if callable(x) else x

    def tensors(self, t: float = 0.0) -> list[np.ndarray]:
        """The MPO tensors W_j (Dw_left, Dw_right, d, d) at time ``t`` (the outer ones are a row and a column)."""
        n = len(self.dims)
        K = len(self.pairs)
        Dw = K + 2
        out = []
        for j, d in enumerate(self.dims):
            W = np.zeros((Dw, Dw, d, d), complex)
            I = np.eye(d)
            W[0, 0] = I
            W[Dw - 1, Dw - 1] = I
            h = self._value(self.onsite[j], t)
            if h is not None:
                W[Dw - 1, 0] = np.asarray(h, complex)
            for k, (L, R, c) in enumerate(self.pairs):
                if j < n - 1:
                    W[Dw - 1, 1 + k] = complex(self._value(c[j], t)) * L
                if j > 0:
                    W[1 + k, 0] = R
            out.append(W)
        out[0] = out[0][Dw - 1:Dw]
        out[-1] = out[-1][:, 0:1]
        return out

    def dense(self, t: float = 0.0) -> sps.csr_matrix:
        """The full (sparse) matrix of H at time ``t`` (small chains)."""
        n = len(self.dims)

        def embed(op: np.ndarray, j: int) -> sps.csr_matrix:
            mats = [sps.identity(d, format="csr", dtype=complex) for d in self.dims]
            mats[j] = sps.csr_matrix(op)
            out = mats[0]
            for m in mats[1:]:
                out = sps.kron(out, m, format="csr")
            return out
        dim = int(np.prod(self.dims))
        H = sps.csr_matrix((dim, dim), dtype=complex)
        for j in range(n):
            h = self._value(self.onsite[j], t)
            if h is not None:
                H = H + embed(np.asarray(h, complex), j)
        for L, R, c in self.pairs:
            for j in range(n - 1):
                cj = complex(self._value(c[j], t))
                if cj != 0:
                    H = H + cj * (embed(L, j) @ embed(R, j + 1))
        return H.tocsr()


class BondMPO:
    """H = sum_j h_j + sum_j sum_k c_jk L_jk^(j) R_jk^(j+1) with operators that may differ from bond to bond: sites of
    different local dimensions, such as an electron coupled to a chain of photon modes (``qedhhg.mode_chain``).
    ``onsite``: one entry per site (a matrix, a callable t -> matrix, or None); ``bonds``: one list per bond j = 0..n-2
    of (L, R, coefficient), L on site j, R on site j+1, the coefficient a number or a callable of t. The finite-state
    MPO has bond dimension 2 + the most terms on any bond; :meth:`dense` gives the full matrix."""

    def __init__(self, dims: Sequence[int], onsite: Sequence[Any], bonds: Sequence[Sequence[tuple]]):
        self.dims = [int(d) for d in dims]
        n = len(self.dims)
        if len(onsite) != n or len(bonds) != n - 1:
            raise ValueError("one on-site entry per site and one term list per bond")
        self.onsite = list(onsite)
        self.bonds = []
        for j, terms in enumerate(bonds):
            row = []
            for L, R, c in terms:
                L, R = np.asarray(L, complex), np.asarray(R, complex)
                if L.shape != (self.dims[j],) * 2 or R.shape != (self.dims[j + 1],) * 2:
                    raise ValueError(f"bond {j}: the operators must act on sites {j} and {j + 1}")
                row.append((L, R, c))
            self.bonds.append(row)

    @staticmethod
    def _value(x: Any, t: float) -> Any:
        return x(t) if callable(x) else x

    def tensors(self, t: float = 0.0) -> list[np.ndarray]:
        n = len(self.dims)
        K = max([len(b) for b in self.bonds] + [0])
        Dw = K + 2
        out = []
        for j, d in enumerate(self.dims):
            W = np.zeros((Dw, Dw, d, d), complex)
            I = np.eye(d)
            W[0, 0] = I
            W[Dw - 1, Dw - 1] = I
            h = self._value(self.onsite[j], t)
            if h is not None:
                W[Dw - 1, 0] = np.asarray(h, complex)
            if j < n - 1:
                for k, (L, _, c) in enumerate(self.bonds[j]):
                    W[Dw - 1, 1 + k] = complex(self._value(c, t)) * L
            if j > 0:
                for k, (_, R, _) in enumerate(self.bonds[j - 1]):
                    W[1 + k, 0] = R
            out.append(W)
        out[0] = out[0][Dw - 1:Dw]
        out[-1] = out[-1][:, 0:1]
        return out

    def dense(self, t: float = 0.0) -> sps.csr_matrix:
        n = len(self.dims)

        def embed(ops: dict) -> sps.csr_matrix:
            mats = [sps.identity(d, format="csr", dtype=complex) for d in self.dims]
            for j, op in ops.items():
                mats[j] = sps.csr_matrix(op)
            out = mats[0]
            for m in mats[1:]:
                out = sps.kron(out, m, format="csr")
            return out
        dim = int(np.prod(self.dims))
        H = sps.csr_matrix((dim, dim), dtype=complex)
        for j in range(n):
            h = self._value(self.onsite[j], t)
            if h is not None:
                H = H + embed({j: np.asarray(h, complex)})
        for j, terms in enumerate(self.bonds):
            for L, R, c in terms:
                cj = complex(self._value(c, t))
                if cj != 0:
                    H = H + cj * embed({j: L, j + 1: R})
        return H.tocsr()


class SumOfProductsMPO:
    """H = sum_j h_j + sum_k c_k O_k^(a_k) P_k^(b_k): on-site terms and products of two operators on any two sites
    a_k < b_k.  ``onsite``: one entry
    per site (a matrix, a callable t -> matrix, or None); ``terms``: tuples (a, O, b, P, c), O on site a, P on site b,
    the coefficient c a number or a callable of t.  The finite-state MPO carries each product from its first site to its
    second through identities: bond j holds the products with a_k <= j < b_k, so its dimension is 2 + their number;
    :meth:`dense` gives the full matrix."""

    def __init__(self, dims: Sequence[int], onsite: Sequence[Any], terms: Sequence[tuple]):
        self.dims = [int(d) for d in dims]
        n = len(self.dims)
        if len(onsite) != n:
            raise ValueError("one on-site entry per site")
        self.onsite = list(onsite)
        self.terms = []
        for a, O, b, P, c in terms:
            a, b = int(a), int(b)
            if not 0 <= a < b < n:
                raise ValueError("every product acts on two sites a < b of the chain")
            O, P = np.asarray(O, complex), np.asarray(P, complex)
            if O.shape != (self.dims[a],) * 2 or P.shape != (self.dims[b],) * 2:
                raise ValueError(f"a product's operators must act on sites {a} and {b}")
            self.terms.append((a, O, b, P, c))
        self.open = [[k for k, (a, _, b, _, _) in enumerate(self.terms) if a <= j < b] for j in range(n - 1)]

    @staticmethod
    def _value(x: Any, t: float) -> Any:
        return x(t) if callable(x) else x

    @property
    def bond_dimensions(self) -> list[int]:
        return [2 + len(o) for o in self.open]

    def tensors(self, t: float = 0.0) -> list[np.ndarray]:
        n = len(self.dims)
        out = []
        for j, d in enumerate(self.dims):
            I = np.eye(d)
            lch = self.open[j - 1] if j > 0 else []
            rch = self.open[j] if j < n - 1 else []
            Dl = 1 if j == 0 else 2 + len(lch)
            Dr = 1 if j == n - 1 else 2 + len(rch)
            # bond layout: 0 = the product is complete, 1.. = the open products, last = nothing placed yet
            l_done, l_none = (None, 0) if j == 0 else (0, Dl - 1)
            r_done, r_none = (0, None) if j == n - 1 else (0, Dr - 1)
            lpos = {k: 1 + i for i, k in enumerate(lch)}
            rpos = {k: 1 + i for i, k in enumerate(rch)}
            W = np.zeros((Dl, Dr, d, d), complex)
            if l_done is not None:
                W[l_done, r_done] = I
            if r_none is not None:
                W[l_none, r_none] = I
            h = self._value(self.onsite[j], t)
            if h is not None:
                W[l_none, r_done] = W[l_none, r_done] + np.asarray(h, complex)
            for k in rch:
                a, O, _, _, c = self.terms[k]
                if a == j:
                    W[l_none, rpos[k]] = complex(self._value(c, t)) * O
                else:
                    W[lpos[k], rpos[k]] = I
            for k in lch:
                _, _, b, P, _ = self.terms[k]
                if b == j:
                    W[lpos[k], r_done] = P
            out.append(W)
        return out

    def dense(self, t: float = 0.0) -> sps.csr_matrix:
        def embed(ops: dict) -> sps.csr_matrix:
            mats = [sps.identity(d, format="csr", dtype=complex) for d in self.dims]
            for j, op in ops.items():
                mats[j] = sps.csr_matrix(op)
            out = mats[0]
            for m in mats[1:]:
                out = sps.kron(out, m, format="csr")
            return out
        dim = int(np.prod(self.dims))
        H = sps.csr_matrix((dim, dim), dtype=complex)
        for j, h in enumerate(self.onsite):
            hv = self._value(h, t)
            if hv is not None:
                H = H + embed({j: np.asarray(hv, complex)})
        for a, O, b, P, c in self.terms:
            cv = complex(self._value(c, t))
            if cv != 0:
                H = H + cv * embed({a: O, b: P})
        return H.tocsr()


def reduced_density_matrix(psi: MPS, site: int, other: Optional[MPS] = None) -> np.ndarray:
    """rho[s, s'] = sum over the other sites of psi(.., s, ..) other^*(.., s', ..): the density matrix of one site
    (``other`` None: psi with itself, not normalized) or the transition matrix Tr_rest |psi><other| of two states of the
    same sites."""
    A = psi.tensors
    B = (other if other is not None else psi).tensors
    if len(A) != len(B):
        raise ValueError("the two states have different sites")
    site = int(site)
    left = np.ones((1, 1), complex)
    for j in range(site):
        left = np.einsum("ab,asc,bsd->cd", left, A[j], B[j].conj())
    right = np.ones((1, 1), complex)
    for j in range(len(A) - 1, site, -1):
        right = np.einsum("asc,bsd,cd->ab", A[j], B[j].conj(), right)
    return np.einsum("ab,asc,btd,cd->st", left, A[site], B[site].conj(), right)


def correlation_matrix(psi: MPS, op_left: Any, op_right: Any, sites: Sequence[int]) -> np.ndarray:
    """M[a, b] = <O_left^(s_a) O_right^(s_b)> / <psi|psi> over the listed sites (the product of the two matrices on one
    site for a = b), for operators on different sites that commute (bosonic modes).  ``op_left`` and ``op_right`` are one
    matrix for every site or a sequence of matrices, one per listed site (sites of different dimensions).  Transfer
    matrices from both ends: O(n_pairs n D^3) instead of a full contraction per pair."""
    sites = [int(s) for s in sites]
    T = psi.tensors
    n = len(T)

    def per_site(op: Any) -> list:
        if isinstance(op, (list, tuple)):
            if len(op) != len(sites):
                raise ValueError("one operator per listed site")
            return [np.asarray(o, complex) for o in op]
        return [np.asarray(op, complex)] * len(sites)
    OLs, ORs = per_site(op_left), per_site(op_right)
    left = [np.ones((1, 1), complex)]
    for A in T:
        left.append(np.einsum("ab,asc,bsd->cd", left[-1], A.conj(), A))
    right: list = [None] * (n + 1)
    right[n] = np.ones((1, 1), complex)
    for j in range(n - 1, -1, -1):
        right[j] = np.einsum("asc,bsd,cd->ab", T[j].conj(), T[j], right[j + 1])
    nrm = float(np.real(left[n][0, 0]))

    def with_op(E: np.ndarray, j: int, O: np.ndarray) -> np.ndarray:
        return np.einsum("ab,asc,st,btd->cd", E, T[j].conj(), O, T[j])

    def plain(E: np.ndarray, j: int) -> np.ndarray:
        return np.einsum("ab,asc,bsd->cd", E, T[j].conj(), T[j])
    M = np.zeros((len(sites), len(sites)), complex)
    pos = {s: a for a, s in enumerate(sites)}
    for a, sa in enumerate(sites):
        M[a, a] = np.sum(with_op(left[sa], sa, OLs[a] @ ORs[a]) * right[sa + 1])
        for first, seconds, swap in ((OLs[a], ORs, False), (ORs[a], OLs, True)):
            E = with_op(left[sa], sa, first)
            for j in range(sa + 1, n):
                if j in pos:
                    val = np.sum(with_op(E, j, seconds[pos[j]]) * right[j + 1])
                    if swap:
                        M[pos[j], a] = val                        # O_left at the later site j, O_right at sa
                    else:
                        M[a, pos[j]] = val
                E = plain(E, j)
    return M / nrm


def apply_local_sum(psi: MPS, ops: dict) -> MPS:
    """sum_j O_j |psi> for local operators {site: matrix}, exactly: the MPO of a sum of local terms has bond dimension 2,
    so the bonds of the result double (no truncation)."""
    T = psi.tensors
    n = len(T)
    out = []
    for j, A in enumerate(T):
        Dl, d, Dr = A.shape
        OA = np.einsum("st,atb->asb", np.asarray(ops[j], complex), A) if j in ops else np.zeros_like(A)
        if n == 1:
            out.append(OA)
            continue
        if j == 0:
            B = np.zeros((1, d, 2 * Dr), complex)
            B[:, :, :Dr], B[:, :, Dr:] = A, OA                         # (keep the identity string, put the operator here)
        elif j == n - 1:
            B = np.zeros((2 * Dl, d, 1), complex)
            B[:Dl], B[Dl:] = OA, A
        else:
            B = np.zeros((2 * Dl, d, 2 * Dr), complex)
            B[:Dl, :, :Dr] = A
            B[:Dl, :, Dr:] = OA
            B[Dl:, :, Dr:] = A
        out.append(B)
    return MPS(out, center=None)


def _left_env(E: np.ndarray, A: np.ndarray, W: np.ndarray) -> np.ndarray:
    """E'(c, v, d) = sum E(a, w, b) A*(a, s, c) W(w, v, s, t) A(b, t, d)."""
    X = np.tensordot(E, A, axes=(2, 0))                        # (a, w, t, d)
    X = np.tensordot(X, W, axes=([1, 2], [0, 3]))              # (a, d, v, s)
    X = np.tensordot(A.conj(), X, axes=([0, 1], [0, 3]))       # (c, d, v)
    return X.transpose(0, 2, 1)


def _right_env(E: np.ndarray, A: np.ndarray, W: np.ndarray) -> np.ndarray:
    """E'(a, w, b) = sum A*(a, s, c) W(w, v, s, t) A(b, t, d) E(c, v, d)."""
    X = np.tensordot(A, E, axes=(2, 2))                        # (b, t, c, v)
    X = np.tensordot(W, X, axes=([1, 3], [3, 1]))              # (w, s, b, c)
    return np.tensordot(A.conj(), X, axes=([1, 2], [1, 3]))    # (a, w, b)


def _apply_two(L: np.ndarray, W1: np.ndarray, W2: np.ndarray, R: np.ndarray, th: np.ndarray) -> np.ndarray:
    X = np.tensordot(L, th, axes=(2, 0))                       # (a, w, t, r, d)
    X = np.tensordot(X, W1, axes=([1, 2], [0, 3]))             # (a, r, d, v, s)
    X = np.tensordot(X, W2, axes=([3, 1], [0, 3]))             # (a, d, s, u, q)
    return np.tensordot(X, R, axes=([1, 3], [2, 1]))           # (a, s, q, c)


def _apply_one(L: np.ndarray, W: np.ndarray, R: np.ndarray, A: np.ndarray) -> np.ndarray:
    X = np.tensordot(L, A, axes=(2, 0))                        # (a, w, t, d)
    X = np.tensordot(X, W, axes=([1, 2], [0, 3]))              # (a, d, v, s)
    return np.tensordot(X, R, axes=([1, 2], [2, 1]))           # (a, s, c)


def tdvp_evolve(psi: MPS, mpo: NearestNeighbourMPO, t: Sequence[float], *, n_steps: Union[int, Sequence[int]] = 10,
                max_bond: Optional[int] = None, cutoff: float = 1e-12, observe: Optional[Callable[[MPS, float], Any]] = None,
                krylov_tol: float = 1e-12) -> dict[str, Any]:
    """Evolve ``psi`` (copied) through the times ``t`` by two-site TDVP (module docstring) with ``n_steps`` steps per
    interval, truncating every split to ``max_bond`` and the discarded weight ``cutoff`` (a share of the split's own
    weight).  Returns the states at the times, the ``observe(state, t)`` values, the largest bond dimension
    (``max_bond``), the summed discarded weight (``discarded``: the squared singular values dropped) and the number of
    local exponentials whose Lanczos iteration did not reach ``krylov_tol`` (``krylov_unconverged``; a
    ``RuntimeWarning`` reports a count above zero: the step is too long for the local Hamiltonians)."""
    t = np.asarray(t, float)
    st = psi.copy().canonicalize(0)
    n = st.n_sites
    steps = [int(n_steps)] * (t.size - 1) if np.isscalar(n_steps) else [int(x) for x in n_steps]
    states = [st.copy()]
    obs = [observe(st, float(t[0]))] if observe is not None else []
    disc_total = 0.0
    unconverged, worst = 0, 0.0
    max_d = max(st.bond_dimensions) if n > 1 else 1
    for j in range(1, t.size):
        dt = (t[j] - t[j - 1]) / steps[j - 1]
        for s in range(steps[j - 1]):
            W = mpo.tensors(t[j - 1] + (s + 0.5) * dt)
            disc, bad, est = _tdvp_step(st, W, dt, max_bond, cutoff, krylov_tol)
            disc_total += disc
            unconverged += bad
            worst = max(worst, est)
            max_d = max(max_d, max(st.bond_dimensions) if n > 1 else 1)
        states.append(st.copy())
        if observe is not None:
            obs.append(observe(st, float(t[j])))
    if unconverged:
        import warnings
        warnings.warn(f"tdvp_evolve: {unconverged} local exponentials did not reach the Krylov tolerance {krylov_tol:.1e} "
                      f"(largest estimate {worst:.1e}): take more steps per interval", RuntimeWarning, stacklevel=2)
    return {"t": t, "states": states, "observed": obs, "max_bond": int(max_d), "discarded": float(disc_total),
            "krylov_unconverged": int(unconverged)}


def _tdvp_step(st: MPS, W: list, dt: float, max_bond: Optional[int], cutoff: float, ktol: float) -> tuple[float, int, float]:
    """One TDVP step: the discarded weight, the number of local exponentials that did not converge and the largest
    of their error estimates."""
    n = st.n_sites
    T = st.tensors
    if st.center != 0:
        st.canonicalize(0)
    one = np.ones((1, 1, 1), complex)
    R: list[Optional[np.ndarray]] = [None] * (n + 1)
    R[n] = one
    for j in range(n - 1, 0, -1):
        R[j] = _right_env(R[j + 1], T[j], W[j])
    Lenv: list[Optional[np.ndarray]] = [None] * (n + 1)
    Lenv[0] = one
    disc = 0.0
    h = 0.5 * dt
    bad = [0, 0.0]

    def expm(apply: Callable[[np.ndarray], np.ndarray], v: np.ndarray, tau: complex) -> np.ndarray:
        out, converged, estimate = _krylov_expm(apply, v, tau, 40, ktol)      # 40: the m_max of krylov_expm
        if not converged:
            bad[0] += 1
            bad[1] = max(bad[1], estimate)
        return out

    def two_site(j: int) -> Callable[[np.ndarray], np.ndarray]:
        Le, W1, W2, Re = Lenv[j], W[j], W[j + 1], R[j + 2]
        return lambda th: _apply_two(Le, W1, W2, Re, th)

    def one_site(j: int) -> Callable[[np.ndarray], np.ndarray]:
        Le, W1, Re = Lenv[j], W[j], R[j + 1]
        return lambda A: _apply_one(Le, W1, Re, A)
    if n == 1:
        T[0] = expm(one_site(0), T[0], -1j * dt)
        return 0.0, int(bad[0]), float(bad[1])
    # left to right
    for j in range(n - 1):
        th = np.tensordot(T[j], T[j + 1], axes=(2, 0))
        th = expm(two_site(j), th, -1j * h)
        Dl, d1, d2, Dr = th.shape
        U, s, Vh, w = _svd_split(th.reshape(Dl * d1, d2 * Dr), max_bond, cutoff)
        disc += w
        T[j] = U.reshape(Dl, d1, U.shape[1])
        T[j + 1] = (s[:, None] * Vh).reshape(s.size, d2, Dr)
        Lenv[j + 1] = _left_env(Lenv[j], T[j], W[j])
        if j < n - 2:
            T[j + 1] = expm(one_site(j + 1), T[j + 1], 1j * h)
    # right to left
    for j in range(n - 2, -1, -1):
        th = np.tensordot(T[j], T[j + 1], axes=(2, 0))
        th = expm(two_site(j), th, -1j * h)
        Dl, d1, d2, Dr = th.shape
        U, s, Vh, w = _svd_split(th.reshape(Dl * d1, d2 * Dr), max_bond, cutoff)
        disc += w
        T[j + 1] = Vh.reshape(Vh.shape[0], d2, Dr)
        T[j] = (U * s[None, :]).reshape(Dl, d1, s.size)
        R[j + 1] = _right_env(R[j + 2], T[j + 1], W[j + 1])
        if j > 0:
            T[j] = expm(one_site(j), T[j], 1j * h)
    st.center = 0
    return disc, int(bad[0]), float(bad[1])


def exact_evolution(mpo: NearestNeighbourMPO, psi0: np.ndarray, t: Sequence[float], *, substeps: int = 4) -> np.ndarray:
    """Dense reference: midpoint exponentials of :meth:`NearestNeighbourMPO.dense` (exact for a static H)."""
    t = np.asarray(t, float)
    psi = np.asarray(psi0, complex).copy()
    out = np.empty((t.size, psi.size), complex)
    out[0] = psi
    for j in range(1, t.size):
        h = (t[j] - t[j - 1]) / int(substeps)
        for s in range(int(substeps)):
            psi = expm_multiply(-1j * h * mpo.dense(t[j - 1] + (s + 0.5) * h), psi)
        out[j] = psi
    return out
