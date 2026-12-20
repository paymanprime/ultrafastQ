# SPDX-License-Identifier: MIT
"""Closed-shell atomic Hartree-Fock on the FE-DVR radial grid.

The many-electron core of :mod:`ultrafastq.manybody` starts from the restricted Hartree-Fock determinant of an atom whose
subshells are all filled (He, Be, Ne, Mg, Ar, Ca, Kr, Sr, Xe), nonrelativistic, in atomic units.  An occupied spin
orbital is P_nl(r)/r Y_lm(Omega) chi_sigma; a subshell holds q_nl = 2(2l + 1) electrons.  The radial functions are
expanded in the FE-DVR basis of :mod:`ultrafastq.tdse3d.fedvr` (coefficients c_a = P(r_a) sqrt(W_a), orthonormal), on a
grid graded for the nuclear charge (:func:`atomic_grid`: elements of about 0.01/Z at the nucleus, growing geometrically
to the box).

**Equations** (C. Froese Fischer, *The Hartree-Fock Method for Atoms*, Wiley, New York 1977; the closed-shell average
energy).  The total energy is

    E = sum_i q_i I(i) + 1/2 sum_ij q_i q_j [F^0(ij) - 1/2 sum_k (l_i k l_j; 0 0 0)^2 G^k(ij)],

with I(i) = <P_i| -1/2 d^2/dr^2 + l(l+1)/(2r^2) - Z/r |P_i>, and its variation gives, for every l, the Fock operator

    F_l u = -u''/2 + l(l+1)u/(2r^2) - Z u/r + V_H(r) u - (K_l u),
    V_H(r) = sum_j q_j Y^0(P_j, P_j; r)/r,
    (K_l u)(r) = sum_j (2l_j + 1) sum_k (l k l_j; 0 0 0)^2 Y^k(P_j, u; r) P_j(r)/r,
    Y^k(f, g; r) = r int r_<^k / r_>^(k+1) f(s) g(s) ds,

whose lowest n_l eigenvectors are the occupied P_nl (the canonical orbitals; the factor 2l_j + 1 = q_j/2 is the
same-spin half of the closed shell).  E = 1/2 sum_i q_i (I(i) + eps_i), and the virial theorem gives -V/T = 2.

**Poisson equation.** y = Y^k(f, g; r) solves y'' - k(k+1)y/r^2 = -(2k + 1) f g / r with y(0) = 0 and y(R) = Q_k / R^k,
Q_k = int s^k f g ds, for a source inside r < R. On the FE-DVR basis, (T + k(k+1)/(2r^2)) y_0 = (2k + 1) f g/(2r) is
solved with the Dirichlet condition at R (one banded Cholesky factorization per k, any number of sources at once), and y
= y_0 + Q_k r^(k+1)/R^(2k+1) adds the homogeneous solution (McCurdy, Baertschy and Rescigno, J. Phys. B 37, R137
(2004)): the multipole potential is exact in the basis. :class:`RadialPoisson` solves it on the whole grid or on the
first elements only (a source confined to them, such as an occupied orbital times anything), with the pure multipole
Q_k/r^(k+1) outside. Where R^(2k+1) would leave the double range (the exchange of a partial wave l with a closed shell
l_j needs k up to l + l_j, and l_max 120 on a 250 bohr box overflows), the boundary term is formed
from the scaled powers (r/R)^k; below, the plain powers, bit for bit.

**Self-consistency.**  From the bare-nucleus orbitals, the Fock matrices of all l are extrapolated by DIIS (Pulay) on
the commutators F_l D_l - D_l F_l, until the energy changes by less than ``tol`` and the commutators fall below
``comm_tol``.  The converged orbitals are the eigenvectors of the last Fock matrices.

**Checks.**  The Hartree-Fock-limit total energies of S. L. Saito, At. Data Nucl. Data Tables 95, 836 (2009) (B-spline
Hartree-Fock-Roothaan), collected in :data:`HF_REFERENCE`, are reproduced within 5e-9 hartree on the default grids (He
3.9e-10, Ne -3.6e-10, Ar 3.2e-10, Kr 4.7e-9, Xe -6.0e-10 hartree; 400-520 points, a few seconds), with the orbital
energies to the six decimals of the reference (Ar 3p -0.591017, Xe 4d -2.777881, Xe 5p -0.457290) and -V/T = 2 within
2e-8.  The Fock matrices are symmetric and the occupied orbitals their eigenvectors; the Poisson potential of a
hydrogenic 1s density is the closed form 1/r - (Z + 1/r) e^(-2Zr).

:class:`CentralPotentialReference` gives the same interface for one electron in a central potential (the Fock
operator T + V, no two-electron terms): the reference of the single-orbital identity of TDCIS.
"""
from __future__ import annotations

import math
from fractions import Fraction
from functools import lru_cache
from typing import Any, Optional, Sequence, Union

import numpy as np
from scipy.linalg import cho_solve_banded, cholesky_banded, eigh

from ..tdse3d.fedvr import FEDVRGrid, _gauss_lobatto

__all__ = ["CLOSED_SHELL_CONFIGURATIONS", "HF_REFERENCE", "wigner3j", "gaunt", "clebsch_gordan", "atomic_grid",
           "inner_points", "fedvr_values", "kinetic_matrix", "derivative_matrix", "RadialPoisson", "HFAtom", "hartree_fock",
           "CentralPotentialReference"]

_ATOMS = {"He": 2, "Be": 4, "Ne": 10, "Mg": 12, "Ar": 18, "Ca": 20, "Kr": 36, "Sr": 38, "Xe": 54}
_CORE = {
    "He": [(1, 0)],
    "Be": [(1, 0), (2, 0)],
    "Ne": [(1, 0), (2, 0), (2, 1)],
    "Mg": [(1, 0), (2, 0), (2, 1), (3, 0)],
    "Ar": [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1)],
    "Ca": [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (4, 0)],
    "Kr": [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1)],
    "Sr": [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1), (5, 0)],
    "Xe": [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1), (4, 2), (5, 0), (5, 1)],
}

#: The closed-shell ground configurations: symbol -> (Z, ((n, l), ...)), every subshell filled.
CLOSED_SHELL_CONFIGURATIONS: dict[str, tuple[int, tuple[tuple[int, int], ...]]] = {
    s: (_ATOMS[s], tuple(c)) for s, c in _CORE.items()}

#: Hartree-Fock-limit total energies and orbital energies (hartree) of S. L. Saito, At. Data Nucl. Data Tables 95, 836
#: (2009), as tabulated (with these digits) in Table 1 of arXiv:2108.05850 (the original table was not consulted).
#: Orbital energies are listed for the subshells used by the checks.
HF_REFERENCE: dict[str, dict[str, Any]] = {
    "He": {"E": -2.861679996, "eps": {(1, 0): -0.917956}},
    "Ne": {"E": -128.547098109, "eps": {(1, 0): -32.772443, (2, 0): -1.930391, (2, 1): -0.850410}},
    "Ar": {"E": -526.817512803, "eps": {(1, 0): -118.610351, (2, 0): -12.322153, (2, 1): -9.571466,
                                        (3, 0): -1.277353, (3, 1): -0.591017}},
    "Kr": {"E": -2752.054977350, "eps": {(3, 2): -3.825234, (4, 0): -1.152935, (4, 1): -0.524187}},
    "Xe": {"E": -7232.138363870, "eps": {(4, 2): -2.777881, (5, 0): -0.944414, (5, 1): -0.457290}},
}
_SOURCE = "S. L. Saito, At. Data Nucl. Data Tables 95, 836 (2009)"


# ------------------------------------------------------------------------------------------------ angular algebra
@lru_cache(maxsize=None)
def _w3j(tj1: int, tj2: int, tj3: int, tm1: int, tm2: int, tm3: int) -> float:
    """The 3j symbol with doubled arguments (Racah's formula in exact rational arithmetic, rounded once)."""
    if tm1 + tm2 + tm3 != 0:
        return 0.0
    for tj, tm in ((tj1, tm1), (tj2, tm2), (tj3, tm3)):
        if tj < 0 or abs(tm) > tj or (tj + tm) % 2:
            return 0.0
    if (tj1 + tj2 + tj3) % 2 or tj3 > tj1 + tj2 or tj3 < abs(tj1 - tj2):
        return 0.0
    f = math.factorial
    a1, a2, a3 = (tj1 + tj2 - tj3) // 2, (tj1 - tj2 + tj3) // 2, (-tj1 + tj2 + tj3) // 2
    pre = Fraction(f(a1) * f(a2) * f(a3), f((tj1 + tj2 + tj3) // 2 + 1))
    pre *= (f((tj1 + tm1) // 2) * f((tj1 - tm1) // 2) * f((tj2 + tm2) // 2) * f((tj2 - tm2) // 2)
            * f((tj3 + tm3) // 2) * f((tj3 - tm3) // 2))
    b1, b2 = (tj3 - tj2 + tm1) // 2, (tj3 - tj1 - tm2) // 2
    c1, c2 = (tj1 - tm1) // 2, (tj2 + tm2) // 2
    s = Fraction(0)
    for k in range(max(0, -b1, -b2), min(a1, c1, c2) + 1):
        s += Fraction((-1) ** k, f(k) * f(b1 + k) * f(b2 + k) * f(a1 - k) * f(c1 - k) * f(c2 - k))
    if s == 0:
        return 0.0
    sign = (-1) ** ((tj1 - tj2 - tm3) // 2) * (1 if s > 0 else -1)
    return float(sign * math.sqrt(float(s * s * pre)))


def _twice(x: float) -> int:
    t = round(2 * float(x))
    if abs(t - 2 * float(x)) > 1e-9:
        raise ValueError("angular momenta must be integers or half-integers")
    return int(t)


def wigner3j(j1: float, j2: float, j3: float, m1: float, m2: float, m3: float) -> float:
    """The Wigner 3j symbol (j1 j2 j3; m1 m2 m3) for integer or half-integer arguments (Condon-Shortley phases)."""
    return _w3j(_twice(j1), _twice(j2), _twice(j3), _twice(m1), _twice(m2), _twice(m3))


def gaunt(l1: int, m1: int, l2: int, m2: int, l3: int, m3: int) -> float:
    """int Y*_{l1 m1} Y_{l2 m2} Y_{l3 m3} dOmega = (-1)^m1 sqrt((2l1+1)(2l2+1)(2l3+1)/(4 pi))
    (l1 l2 l3; 0 0 0)(l1 l2 l3; -m1 m2 m3)."""
    if m2 + m3 != m1:
        return 0.0
    w0 = wigner3j(l1, l2, l3, 0, 0, 0)
    if w0 == 0.0:
        return 0.0
    pref = math.sqrt((2 * l1 + 1) * (2 * l2 + 1) * (2 * l3 + 1) / (4 * math.pi))
    return float((-1) ** (m1 % 2) * pref * w0 * wigner3j(l1, l2, l3, -m1, m2, m3))


def clebsch_gordan(j1: float, m1: float, j2: float, m2: float, J: float, M: float) -> float:
    """<j1 m1 j2 m2 | J M> = (-1)^(j1 - j2 + M) sqrt(2J + 1) (j1 j2 J; m1 m2 -M)."""
    ph = _twice(j1) - _twice(j2) + _twice(M)
    if ph % 2:
        raise ValueError("j1 - j2 + M must be an integer")
    return float((-1) ** ((ph // 2) % 2) * math.sqrt(2 * J + 1) * wigner3j(j1, j2, J, m1, m2, -M))


# ------------------------------------------------------------------------------------------------------ the grid
def atomic_grid(Z: float, r_max: float, *, order: int = 10, h_min: Optional[float] = None, growth: float = 1.25,
                h_max: float = 2.0) -> FEDVRGrid:
    """An FE-DVR grid for an atom of nuclear charge ``Z``: the first element h_min wide (default 0.01/Z), each next one
    ``growth`` times wider up to ``h_max`` (a.u.), then uniform up to ``r_max``; a last element narrower than a third of
    its neighbour is merged into it.  ``order`` Gauss-Lobatto points per element."""
    h = float(h_min) if h_min is not None else 0.01 / float(Z)
    b = [0.0]
    while b[-1] < r_max - 1e-12:
        b.append(min(float(r_max), b[-1] + h))
        h = min(float(h_max), h * float(growth))
    if len(b) > 2 and (b[-1] - b[-2]) < (b[-2] - b[-3]) / 3.0:
        del b[-2]
    return FEDVRGrid(np.asarray(b), int(order))


def inner_points(grid: FEDVRGrid, radius: float) -> int:
    """The number of grid points strictly inside the first elements that reach ``radius``: the region [0, R] with R
    the first element boundary at or beyond ``radius`` (the whole grid if none)."""
    b = grid.bounds
    e = int(np.searchsorted(b, float(radius) - 1e-12))
    if e >= b.size - 1:
        return int(grid.n)
    return int(e * (grid.order - 1) - 1)


def kinetic_matrix(grid: FEDVRGrid, n: Optional[int] = None) -> np.ndarray:
    """The dense FE-DVR kinetic matrix T_ab = 1/2 int chi_a' chi_b' dr on the first ``n`` points (default all)."""
    N = int(grid.n) if n is None else int(n)
    T = np.zeros((N, N))
    for d in range(grid.bandwidth + 1):
        i = np.arange(N - d)
        T[i, i + d] = grid.T_upper[: N - d, d]
        T[i + d, i] = grid.T_upper[: N - d, d]
    return T


def derivative_matrix(grid: FEDVRGrid) -> np.ndarray:
    """The dense FE-DVR first-derivative matrix D_ab = int chi_a chi_b' dr in the normalized basis (Gauss-Lobatto
    quadrature, exact for the polynomial products of an element; D + D^T = 0 with the Dirichlet ends): <u|v'> = c_u D c_v."""
    from ..tdse3d.fedvr import _lobatto_derivative
    n, b = grid.order, grid.bounds
    x, w = _gauss_lobatto(n)
    Dg = _lobatto_derivative(x)
    ne = b.size - 1
    Nf = ne * (n - 1) + 1
    Dm = np.zeros((Nf, Nf))
    W = np.zeros(Nf)
    for e in range(ne):
        idx = e * (n - 1) + np.arange(n)
        W[idx] += 0.5 * (b[e + 1] - b[e]) * w
        Dm[np.ix_(idx, idx)] += w[:, None] * Dg
    keep = np.arange(1, Nf - 1)
    s = 1.0 / np.sqrt(W[keep])
    return np.asarray(s[:, None] * Dm[np.ix_(keep, keep)] * s[None, :])


def fedvr_values(grid: FEDVRGrid, c: np.ndarray, r: Any) -> np.ndarray:
    """The function of coefficients ``c`` (last axis: grid points; c_a = f(r_a) sqrt(W_a)) at the radii ``r``: the
    Lagrange polynomial of each element on its Gauss-Lobatto nodes (zero at r = 0, at r_max and beyond)."""
    c = np.asarray(c)
    rr = np.atleast_1d(np.asarray(r, float))
    n, b = grid.order, grid.bounds
    x, _ = _gauss_lobatto(n)
    full = np.zeros(c.shape[:-1] + (grid.n + 2,), dtype=c.dtype)
    full[..., 1:-1] = c / np.sqrt(grid.W)
    out = np.zeros(c.shape[:-1] + (rr.size,), dtype=np.result_type(c.dtype, float))
    e = np.clip(np.searchsorted(b, rr, side="right") - 1, 0, b.size - 2)
    inside = (rr >= 0) & (rr <= b[-1])
    for ie in np.unique(e[inside]):
        sel = np.nonzero(inside & (e == ie))[0]
        h = 0.5 * (b[ie + 1] - b[ie])
        xr = (rr[sel] - b[ie]) / h - 1.0
        L = np.ones((sel.size, n))
        for j in range(n):
            for m in range(n):
                if m != j:
                    L[:, j] *= (xr - x[m]) / (x[j] - x[m])
        out[..., sel] = full[..., ie * (n - 1): ie * (n - 1) + n] @ L.T
    return out


# ---------------------------------------------------------------------------------------------- Poisson equation
class RadialPoisson:
    """Multipole potentials V_k(r) = Y^k(f, g; r)/r on an FE-DVR grid (module docstring).  ``n_inner`` restricts the
    solve to the first points (a region that ends at an element boundary R, from :func:`inner_points`); the sources must
    vanish beyond it, and outside the potential is the pure multipole Q_k/r^(k+1)."""

    def __init__(self, grid: FEDVRGrid, n_inner: Optional[int] = None) -> None:
        self.grid = grid
        self.n = int(grid.n) if n_inner is None else int(n_inner)
        if self.n == grid.n:
            self.R = float(grid.bounds[-1])
        else:
            if (self.n + 1) % (grid.order - 1) != 0:
                raise ValueError("the inner region must end at an element boundary (see inner_points)")
            self.R = float(grid.r[self.n])
        self.r = grid.r[: self.n]
        self.sqW = np.sqrt(grid.W[: self.n])
        self._fac: dict[int, np.ndarray] = {}
        self._ker: dict[int, np.ndarray] = {}
        self._pow: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._stack: dict[tuple[int, ...], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}

    def factor(self, k: int) -> np.ndarray:
        """The banded Cholesky factor of T + k(k+1)/(2r^2) on the region (upper form of scipy.linalg)."""
        k = int(k)
        if k not in self._fac:
            g, w, N = self.grid, self.grid.bandwidth, self.n
            ab = np.zeros((w + 1, N))
            for d in range(w + 1):
                ab[w - d, d:] = g.T_upper[: N - d, d]
            ab[w] += k * (k + 1) / (2 * self.r**2)
            self._fac[k] = cholesky_banded(ab, lower=False)
        return self._fac[k]

    def _plain(self, k: int) -> bool:
        """Whether R^(2k+1), and with it r^k on the region, stays well inside the double range: the boundary term
        Q_k r^k / R^(2k+1) is then formed from the plain powers.  Beyond (k of about 60 or more on a box of a few
        hundred bohr, where R^(2k+1) overflows: xenon at l_max 120) it is formed
        from the scaled powers (r/R)^k, as Q'_k (r/R)^k / R with Q'_k = int (s/R)^k f g ds."""
        return (2 * int(k) + 1) * abs(math.log10(self.R)) < 280.0

    def _powers(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """r^k (or (r/R)^k where :meth:`_plain` is false) and the source factor (2k + 1)/(2r sqrt(W)) on the region."""
        k = int(k)
        if k not in self._pow:
            p = self.r**k if self._plain(k) else (self.r / self.R) ** k
            self._pow[k] = (p, (2 * k + 1) / (2 * self.r) / self.sqW)
        return self._pow[k]

    def potential_of(self, rho_w: np.ndarray, k: int, *, full: bool = False) -> np.ndarray:
        """V_k at the points for sources given as rho_w = c_f c_g (the product of coefficients, rho(r_a) W_a; shape
        (..., n), real or complex); ``full`` extends the result to the whole grid with Q_k/r^(k+1).  Vectorized over the
        leading axes (one banded solve for all of them)."""
        k = int(k)
        rho_w = np.asarray(rho_w)
        lead = rho_w.shape[:-1]
        src = rho_w.reshape(-1, rho_w.shape[-1])[:, : self.n]
        cplx = np.iscomplexobj(src)
        if cplx:
            src = np.concatenate([src.real, src.imag])
        rk, fac = self._powers(k)
        plain = self._plain(k)
        y = cho_solve_banded((self.factor(k), False), (src * fac).T, check_finite=False).T
        Q = src @ rk                                         # Q_k, or Q_k / R^k with the scaled powers
        if plain:
            V = y / (self.sqW * self.r) + Q[:, None] * (rk / self.R ** (2 * k + 1))[None, :]
        else:
            V = y / (self.sqW * self.r) + Q[:, None] * (rk / self.R)[None, :]
        if full and self.n < self.grid.n:
            ro = self.grid.r[self.n:]
            outer = ro[None, :] ** (-k - 1.0) if plain else ((self.R / ro) ** (k + 1.0) / self.R)[None, :]
            V = np.concatenate([V, Q[:, None] * outer], axis=1)
        if cplx:
            h = V.shape[0] // 2
            V = V[:h] + 1j * V[h:]
        return np.asarray(V.reshape(lead + (V.shape[-1],)))

    def potentials(self, rho_w: np.ndarray, ks: Union[Sequence[int], np.ndarray]) -> np.ndarray:
        """V_k on the region for sources rho_w of shape (..., len(ks), n), one multipole k per row: all of them in one
        banded solve (the block-diagonal stack of the factors).  Real or complex."""
        key = tuple(int(k) for k in ks)
        if key not in self._stack:
            w = self.grid.bandwidth
            fs = []
            for k in key:
                f = self.factor(k).copy()
                for d in range(1, w + 1):
                    f[w - d, :d] = 0.0                              # no coupling across the blocks
                fs.append(f)
            rk = np.array([self.r**k if self._plain(k) else (self.r / self.R) ** k for k in key])
            fac = np.array([(2 * k + 1) / (2 * self.r) / self.sqW for k in key])
            Rk = np.array([self.R ** -(2.0 * k + 1) if self._plain(k) else 1.0 / self.R for k in key])
            self._stack[key] = (np.concatenate(fs, axis=1), rk, fac, Rk)
        F, rk, fac, Rk = self._stack[key]
        rho_w = np.asarray(rho_w)[..., : self.n]
        lead = rho_w.shape[:-2]
        nk, n = len(key), self.n
        src = rho_w.reshape(-1, nk, n)
        cplx = np.iscomplexobj(src)
        if cplx:
            src = np.concatenate([src.real, src.imag])
        y = cho_solve_banded((F, False), (src * fac[None]).reshape(-1, nk * n).T, check_finite=False).T.reshape(-1, nk, n)
        Q = np.einsum("bkn,kn->bk", src, rk)
        V = y / (self.sqW * self.r) + Q[:, :, None] * (rk * Rk[:, None])[None]
        if cplx:
            h = V.shape[0] // 2
            V = V[:h] + 1j * V[h:]
        return np.asarray(V.reshape(lead + (nk, n)))

    def potential(self, cf: np.ndarray, cg: np.ndarray, k: int, *, full: bool = False) -> np.ndarray:
        """V_k(r) = Y^k(f, g; r)/r at the grid points for coefficient vectors ``cf``, ``cg`` (broadcast; last axis the
        grid points)."""
        cf, cg = np.asarray(cf), np.asarray(cg)
        return self.potential_of(cf[..., : self.n] * cg[..., : self.n], k, full=full)

    def kernel(self, k: int) -> np.ndarray:
        """The dense kernel V^k_ab with V_k(r_a) = sum_b V^k_ab rho(r_b) W_b on the region (symmetric)."""
        k = int(k)
        if k not in self._ker:
            Linv = cho_solve_banded((self.factor(k), False), np.eye(self.n), check_finite=False)
            s = 1.0 / (self.r * self.sqW)
            if self._plain(k):
                bound = np.outer(self.r**k, self.r**k) / self.R ** (2 * k + 1)
            else:
                p = (self.r / self.R) ** k
                bound = np.outer(p, p) / self.R
            self._ker[k] = (2 * k + 1) / 2 * s[:, None] * Linv * s[None, :] + bound
        return self._ker[k]


# ------------------------------------------------------------------------------------------------ Hartree-Fock atom
def _exchange_weights(l: int, occupied_l: Sequence[int]) -> list[tuple[int, int, float]]:
    """(l_j, k, (2l_j + 1) (l k l_j; 0 0 0)^2) for the exchange of a partial wave l with closed shells l_j."""
    out = []
    for lj in sorted(set(int(x) for x in occupied_l)):
        for k in range(abs(l - lj), l + lj + 1):
            w = wigner3j(l, k, lj, 0, 0, 0)
            if w != 0.0:
                out.append((lj, k, (2 * lj + 1) * w * w))
    return out


class HFAtom:
    """A converged closed-shell Hartree-Fock atom on an FE-DVR grid (see the module docstring and
    :func:`hartree_fock`).  ``orbitals[(n, l)]`` are coefficient vectors (sum c^2 = 1, positive near the nucleus),
    ``energies[(n, l)]`` the orbital energies (hartree)."""

    def __init__(self, Z: float, grid: FEDVRGrid, configuration: Sequence[tuple[int, int]], orbitals: dict[tuple[int, int], np.ndarray],
                 *, symbol: str = "", info: Optional[dict[str, Any]] = None) -> None:
        self.Z = float(Z)
        self.grid = grid
        self.symbol = symbol
        self.configuration = tuple((int(n), int(l)) for n, l in configuration)
        self.orbitals = {k: np.asarray(v, float) for k, v in orbitals.items()}
        self.info = dict(info or {})
        self.r = grid.r
        self.l_occ = sorted({l for _, l in self.configuration})
        mx = np.max(np.abs(np.array(list(self.orbitals.values()))), axis=0)
        last = int(np.nonzero(mx > 1e-12 * mx.max())[0][-1])     # the core region: orbitals above 1e-12
        self.n_core = inner_points(grid, float(grid.r[min(last + 1, grid.n - 1)]))
        self._T = kinetic_matrix(grid)
        self._poisson_full = RadialPoisson(grid)
        self._poisson_core = RadialPoisson(grid, self.n_core)
        dens = sum(2 * (2 * l + 1) * self.orbitals[(n, l)] ** 2 for n, l in self.configuration)
        self._VH = self._poisson_core.potential_of(np.asarray(dens), 0, full=True)
        self.energies = {nl: float(self.orbitals[nl] @ self.fock_apply(self.orbitals[nl], nl[1])) for nl in self.configuration}
        self._totals()

    # -- operators
    def occupied(self, l: int) -> list[int]:
        """The principal numbers of the occupied orbitals of angular momentum l, ascending."""
        return sorted(n for n, ll in self.configuration if ll == int(l))

    def orbital_matrix(self, l: int) -> np.ndarray:
        """The occupied coefficient vectors of angular momentum l as columns (N, n_l)."""
        cols = [self.orbitals[(n, int(l))] for n in self.occupied(l)]
        return np.array(cols).T if cols else np.zeros((self.grid.n, 0))

    def nuclear_potential(self) -> np.ndarray:
        """-Z/r at the grid points."""
        return -self.Z / self.r

    def hartree_potential(self) -> np.ndarray:
        """V_H(r) of the total closed-shell density at the grid points."""
        return np.array(self._VH, float)

    def poisson(self, cf: np.ndarray, cg: np.ndarray, k: int) -> np.ndarray:
        """Y^k(f, g; r)/r at the grid points for coefficient vectors (vectorized over leading axes; the sources may extend
        over the whole grid)."""
        return self._poisson_full.potential(cf, cg, k)

    def exchange_matrix(self, l: int) -> np.ndarray:
        """The dense matrix of K_l on the grid (nonzero in the core region, where the occupied orbitals live)."""
        N, nc = self.grid.n, self.n_core
        K = np.zeros((N, N))
        for lj, k, w in _exchange_weights(int(l), self.l_occ):
            C = self.orbital_matrix(lj)[:nc]
            K[:nc, :nc] += w * self._poisson_core.kernel(k) * (C @ C.T)
        return K

    def exchange_apply(self, u: np.ndarray, l: int) -> np.ndarray:
        """(K_l u) as coefficients, for coefficient vectors u (..., N), by Poisson solves on the core region."""
        u = np.asarray(u)
        out = np.zeros(u.shape, dtype=np.result_type(u.dtype, float))
        nc = self.n_core
        for lj, k, w in _exchange_weights(int(l), self.l_occ):
            for n in self.occupied(lj):
                c = self.orbitals[(n, lj)][:nc]
                out[..., :nc] += w * self._poisson_core.potential_of(c * u[..., :nc], k) * c
        return out

    def local_potential(self, l: int) -> np.ndarray:
        """-Z/r + V_H + l(l+1)/(2r^2) at the grid points."""
        return np.asarray(-self.Z / self.r + self._VH + int(l) * (int(l) + 1) / (2 * self.r**2))

    def fock_apply(self, u: np.ndarray, l: int) -> np.ndarray:
        """F_l u (coefficients; vectorized over leading axes)."""
        u = np.asarray(u)
        return np.asarray(u @ self._T + self.local_potential(l) * u - self.exchange_apply(u, l))

    def fock_matrix(self, l: int) -> np.ndarray:
        """The dense symmetric matrix of F_l on the grid."""
        F = self._T + np.diag(self.local_potential(l)) - self.exchange_matrix(l)
        return np.asarray(0.5 * (F + F.T))

    def virtual_spectrum(self, l: int, *, e_max: Optional[float] = None, n: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
        """Eigenvalues and eigenvectors (columns) of F_l above the occupied orbitals of that l: all of them, those below
        ``e_max``, or the lowest ``n``."""
        k = len(self.occupied(l))
        F = self.fock_matrix(l)
        if n is not None:
            e, v = eigh(F, subset_by_index=[k, k + int(n) - 1])
        elif e_max is not None:
            e, v = eigh(F, subset_by_value=[-np.inf, float(e_max)])
            e, v = e[k:], np.array(v[:, k:], copy=True)         # a copy: v is a view of LAPACK's n x n array
        else:
            e, v = eigh(F)
            e, v = e[k:], v[:, k:]
        return e, v

    # -- energies
    def _totals(self) -> None:
        r = self.r
        E1 = Ekin = E2 = 0.0
        for n, l in self.configuration:
            c = self.orbitals[(n, l)]
            q = 2 * (2 * l + 1)
            t = float(c @ self._T @ c + np.sum(l * (l + 1) / (2 * r**2) * c * c))
            v1 = float(np.sum(-self.Z / r * c * c))
            Ekin += q * t
            E1 += q * (t + v1)
            E2 += 0.5 * q * float(np.sum(self._VH * c * c) - c @ self.exchange_apply(c, l))
        self.total_energy = E1 + E2
        self.kinetic_energy = Ekin
        self.potential_energy = self.total_energy - Ekin
        self.virial_ratio = -self.potential_energy / Ekin

    def radial_function(self, n: int, l: int) -> np.ndarray:
        """P_nl(r) at the grid points."""
        return self.orbitals[(int(n), int(l))] / np.sqrt(self.grid.W)

    def summary(self) -> dict[str, Any]:
        """Total, kinetic and potential energies, the virial ratio, orbital energies and the reference values when the
        atom is in :data:`HF_REFERENCE`."""
        out: dict[str, Any] = {"E": self.total_energy, "T": self.kinetic_energy, "V": self.potential_energy,
                               "virial_ratio": self.virial_ratio, "eps": dict(self.energies), "n_points": int(self.grid.n),
                               **self.info}
        ref = HF_REFERENCE.get(self.symbol)
        if ref is not None:
            out["E_reference"] = ref["E"]
            out["E_error"] = self.total_energy - ref["E"]
            out["reference"] = _SOURCE
        return out


def hartree_fock(atom: Union[str, float], *, configuration: Optional[Sequence[tuple[int, int]]] = None,
                 grid: Optional[FEDVRGrid] = None, r_max: float = 40.0, order: int = 10, growth: float = 1.25,
                 h_max: float = 2.0, tol: float = 1e-10, comm_tol: float = 1e-8, max_iter: int = 200, diis: int = 8,
                 initial: Optional[HFAtom] = None) -> HFAtom:
    """The closed-shell Hartree-Fock ground state of ``atom`` (a symbol of :data:`CLOSED_SHELL_CONFIGURATIONS`, or a
    nuclear charge with ``configuration``, a list of filled subshells (n, l)) on ``grid`` (default
    :func:`atomic_grid`(Z, r_max, order, growth, h_max)).  SCF by DIIS until the energy changes by less than ``tol``
    (hartree) and the commutators [F_l, D_l] fall below ``comm_tol``; ``initial`` (an :class:`HFAtom`, possibly on another
    grid) gives the starting orbitals.  Returns an :class:`HFAtom` (``info``: iterations, convergence)."""
    if isinstance(atom, str):
        Z, conf = CLOSED_SHELL_CONFIGURATIONS[atom]
        symbol = atom
        if configuration is not None:
            conf = tuple(configuration)
    else:
        if configuration is None:
            raise ValueError("a nuclear charge needs a configuration")
        Z, conf, symbol = int(atom), tuple(configuration), ""
    conf = tuple((int(n), int(l)) for n, l in conf)
    gr = grid if grid is not None else atomic_grid(Z, r_max, order=order, growth=growth, h_max=h_max)
    N, r = gr.n, gr.r
    l_occ = sorted({l for _, l in conf})
    nocc = {l: sum(1 for _, ll in conf if ll == l) for l in l_occ}
    for l in l_occ:
        if sorted(n for n, ll in conf if ll == l) != list(range(l + 1, l + 1 + nocc[l])):
            raise ValueError(f"the occupied l = {l} orbitals must be the lowest ones (n = l+1, l+2, ...)")
    T = kinetic_matrix(gr)
    pois = RadialPoisson(gr)
    h = {l: T + np.diag(-Z / r + l * (l + 1) / (2 * r**2)) for l in l_occ}
    xw = {l: _exchange_weights(l, l_occ) for l in l_occ}
    C: dict[int, np.ndarray] = {}
    if initial is not None:
        for l in l_occ:
            cols = []
            for n in range(l + 1, l + 1 + nocc[l]):
                v = fedvr_values(initial.grid, initial.orbitals[(n, l)], r) * np.sqrt(gr.W)
                cols.append(v)
            Q, _ = np.linalg.qr(np.array(cols).T)
            C[l] = Q
    else:
        for l in l_occ:
            C[l] = eigh(h[l], subset_by_index=[0, nocc[l] - 1])[1]
    hist_F: list[dict[int, np.ndarray]] = []
    hist_e: list[np.ndarray] = []
    E_old, E = np.inf, 0.0
    it, err = 0, np.inf
    converged = False
    F: dict[int, np.ndarray] = {}
    for it in range(1, int(max_iter) + 1):
        dens = sum(2 * (2 * l + 1) * np.sum(C[l] ** 2, axis=1) for l in l_occ)
        VH = pois.kernel(0) @ dens
        F = {}
        for l in l_occ:
            K = np.zeros((N, N))
            for lj, k, w in xw[l]:
                K += w * pois.kernel(k) * (C[lj] @ C[lj].T)
            F[l] = h[l] + np.diag(VH) - K
        E = 0.0
        for l in l_occ:
            q = 2 * (2 * l + 1)
            E += 0.5 * q * float(np.sum(C[l] * ((h[l] + F[l]) @ C[l])))
        errs = []
        for l in l_occ:
            D = C[l] @ C[l].T
            errs.append((F[l] @ D - D @ F[l]).ravel())
        e_vec = np.concatenate(errs)
        err = float(np.max(np.abs(e_vec)))
        if abs(E - E_old) < tol and err < comm_tol:
            converged = True
            break
        E_old = E
        hist_F.append(F)
        hist_e.append(e_vec)
        hist_F, hist_e = hist_F[-int(diis):], hist_e[-int(diis):]
        m = len(hist_F)
        Fx = F
        if m > 1:
            B = -np.ones((m + 1, m + 1))
            B[m, m] = 0.0
            for i in range(m):
                for j in range(i, m):
                    B[i, j] = B[j, i] = float(hist_e[i] @ hist_e[j])
            rhs = np.zeros(m + 1)
            rhs[m] = -1.0
            try:
                cd = np.linalg.solve(B, rhs)[:m]
                Fx = {l: sum(cd[i] * hist_F[i][l] for i in range(m)) for l in l_occ}
            except np.linalg.LinAlgError:
                Fx = F
        for l in l_occ:
            C[l] = eigh(Fx[l], subset_by_index=[0, nocc[l] - 1])[1]
    # canonical orbitals: the eigenvectors of the last Fock matrices
    orbitals: dict[tuple[int, int], np.ndarray] = {}
    for l in l_occ:
        _, v = eigh(0.5 * (F[l] + F[l].T), subset_by_index=[0, nocc[l] - 1])
        for i in range(nocc[l]):
            c = v[:, i]
            j = int(np.argmax(np.abs(c) > 1e-8 * np.max(np.abs(c))))
            orbitals[(l + 1 + i, l)] = c * (1.0 if c[j] > 0 else -1.0)
    info = {"iterations": it, "converged": converged, "energy_change": float(abs(E - E_old)), "commutator": err,
            "scf_energy": float(E)}
    return HFAtom(Z, gr, conf, orbitals, symbol=symbol, info=info)


# --------------------------------------------------------------------------------------- one-electron reference
class CentralPotentialReference:
    """One electron in a central potential with the interface of :class:`HFAtom`: the "Fock operator" is T + V(r) +
    l(l+1)/(2r^2) and the occupied set the ``occupied`` eigenstates (n, l) of it (default the ground state 1s). No
    two-electron terms: the reference of the single-orbital identity of TDCIS."""

    def __init__(self, potential: Any, grid: FEDVRGrid, occupied: Sequence[tuple[int, int]] = ((1, 0),)) -> None:
        self.potential = potential
        self.grid = grid
        self.r = grid.r
        self.Z = float(getattr(potential, "z_origin", 1.0) or 1.0)
        self.symbol = getattr(potential, "name", "central potential")
        self.configuration = tuple((int(n), int(l)) for n, l in occupied)
        self.l_occ = sorted({l for _, l in self.configuration})
        self._T = kinetic_matrix(grid)
        self._V = np.asarray(potential.V(grid.r), float)
        self.orbitals: dict[tuple[int, int], np.ndarray] = {}
        self.energies: dict[tuple[int, int], float] = {}
        for l in self.l_occ:
            ns = sorted(n for n, ll in self.configuration if ll == l)
            e, v = eigh(self.fock_matrix(l), subset_by_index=[0, ns[-1] - l - 1])
            for n in ns:
                c = v[:, n - l - 1]
                j = int(np.argmax(np.abs(c) > 1e-8 * np.max(np.abs(c))))
                self.orbitals[(n, l)] = c * (1.0 if c[j] > 0 else -1.0)
                self.energies[(n, l)] = float(e[n - l - 1])
        mx = np.max(np.abs(np.array(list(self.orbitals.values()))), axis=0)
        last = int(np.nonzero(mx > 1e-12 * mx.max())[0][-1])     # the core region: orbitals above 1e-12
        self.n_core = inner_points(grid, float(grid.r[min(last + 1, grid.n - 1)]))
        self.info: dict[str, Any] = {}

    def occupied(self, l: int) -> list[int]:
        """The principal numbers of the occupied orbitals of angular momentum l."""
        return sorted(n for n, ll in self.configuration if ll == int(l))

    def orbital_matrix(self, l: int) -> np.ndarray:
        """The occupied coefficient vectors of angular momentum l as columns."""
        cols = [self.orbitals[(n, int(l))] for n in self.occupied(l)]
        return np.array(cols).T if cols else np.zeros((self.grid.n, 0))

    def local_potential(self, l: int) -> np.ndarray:
        """V(r) + l(l+1)/(2r^2)."""
        return self._V + int(l) * (int(l) + 1) / (2 * self.r**2)

    def fock_matrix(self, l: int) -> np.ndarray:
        """T + V + l(l+1)/(2r^2), dense."""
        return np.asarray(self._T + np.diag(self.local_potential(l)))

    def fock_apply(self, u: np.ndarray, l: int) -> np.ndarray:
        """(T + V + l(l+1)/(2r^2)) u."""
        u = np.asarray(u)
        return np.asarray(u @ self._T + self.local_potential(l) * u)

    def virtual_spectrum(self, l: int, *, e_max: Optional[float] = None, n: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
        """Eigenpairs of the operator above the occupied orbitals of that l (all, below ``e_max``, or the lowest ``n``)."""
        k = len(self.occupied(l))
        F = self.fock_matrix(l)
        if n is not None:
            e, v = eigh(F, subset_by_index=[k, k + int(n) - 1])
            return e, v
        e, v = eigh(F) if e_max is None else eigh(F, subset_by_value=[-np.inf, float(e_max)])
        return e[k:], np.array(v[:, k:], copy=True)              # a copy, not a view that keeps the n x n array
