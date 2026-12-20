# SPDX-License-Identifier: MIT
"""Time propagation of the partial-wave expansion (length gauge; velocity gauge, :class:`VelocityPairs`).

State: phi[l - |m|, j] (reduced radial functions of l = |m| .. l_max).  One step of length dt is the Strang splitting
exp(-i H_at dt/2) exp(-i H_int(t + dt/2) dt) exp(-i H_at dt/2):

* atomic part: Crank-Nicolson per l, (M + i dt/4 H_l) phi+ = (M - i dt/4 H_l) phi (the Cayley transform of the
  symmetric H_eff, see :mod:`grid`); the left-hand factorization is computed once (the atomic part does not depend on
  time) and every step is two substitution sweeps;
* length-gauge interaction E(t) r cos(theta): tridiagonal in l at each radius with entries E r_j c_{l,m}; split into the
  pairs (l, l+1) with l - |m| even and odd (even dt/2, odd dt, even dt/2), each exponentiated exactly:
  cos(beta tau) - i sin(beta tau) sigma_x, beta = E r_j c_{l,m}.

Both kernels are written for numba (parallel over l, respectively over radius) with numpy references.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import numpy as np
import numpy.typing as npt

if TYPE_CHECKING:
    from .grid import RadialGrid

__all__ = ["coupling_coefficients", "AtomicPropagator", "length_gauge_step", "VelocityPairs", "HAVE_NUMBA"]


def coupling_coefficients(l_max: int, m: int = 0) -> np.ndarray:
    """c_{l,m} = sqrt([(l+1)^2 - m^2] / [(2l+1)(2l+3)]) for l = |m| .. l_max - 1 (the <l+1| cos theta |l> elements)."""
    l = np.arange(abs(m), l_max, dtype=float)
    return np.sqrt(((l + 1) ** 2 - m**2) / ((2 * l + 1) * (2 * l + 3)))


try:
    import numba as _nb

    @_nb.njit(parallel=True, cache=True)  # type: ignore[untyped-decorator, unused-ignore]  # untyped without numba
    def _cn_sweep_numba(phi: np.ndarray, r_lo: np.ndarray, r_d: np.ndarray, r_up: np.ndarray,  # pragma: no cover - numba
                        a_lo: np.ndarray, cp: np.ndarray, inv_den: np.ndarray) -> None:
        L, N = phi.shape
        for l in _nb.prange(L):
            d = np.empty(N, dtype=np.complex128)
            # right-hand side (M - i a H) phi
            for j in range(N):
                v = r_d[l, j] * phi[l, j]
                if j > 0:
                    v += r_lo[l, j - 1] * phi[l, j - 1]
                if j < N - 1:
                    v += r_up[l, j] * phi[l, j + 1]
                d[j] = v
            # forward substitution with the precomputed factorization of (M + i a H)
            d[0] = d[0] * inv_den[l, 0]
            for j in range(1, N):
                d[j] = (d[j] - a_lo[l, j - 1] * d[j - 1]) * inv_den[l, j]
            # back substitution
            phi[l, N - 1] = d[N - 1]
            for j in range(N - 2, -1, -1):
                d[j] = d[j] - cp[l, j] * d[j + 1]
                phi[l, j] = d[j]

    @_nb.njit(parallel=True, cache=True)  # type: ignore[untyped-decorator, unused-ignore]
    def _angular_numba(phi: np.ndarray, r: np.ndarray, c: np.ndarray, E: float, tau: float, start: int) -> None:  # pragma: no cover - numba
        L, N = phi.shape
        for j in _nb.prange(N):
            for k in range(start, L - 1, 2):
                b = E * r[j] * c[k] * tau
                cb, sb = np.cos(b), np.sin(b)
                x, y = phi[k, j], phi[k + 1, j]
                phi[k, j] = cb * x - 1j * sb * y
                phi[k + 1, j] = cb * y - 1j * sb * x
    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False


class AtomicPropagator:
    """The atomic Crank-Nicolson half step for all l, with the left-hand factorization precomputed."""

    def __init__(self, grid: RadialGrid, V_full: np.ndarray, l_values: np.ndarray, dt_half: float, backend: str = "auto") -> None:
        a = 0.5 * dt_half                                   # (M + i a H) phi+ = (M - i a H) phi, a = dt_half / 2
        L, N = len(l_values), grid.n
        self.r_lo = np.empty((L, N - 1), complex)
        self.r_d = np.empty((L, N), complex)
        self.r_up = np.empty((L, N - 1), complex)
        self.a_lo = np.empty((L, N - 1), complex)
        self.cp = np.empty((L, N - 1), complex)
        self.inv_den = np.empty((L, N), complex)
        for i, l in enumerate(l_values):
            Hl, Hd, Hu = grid.hamiltonian_bands(V_full[i], int(l))
            Ml, Md, Mu = grid.m_bands(int(l))
            self.r_lo[i], self.r_d[i], self.r_up[i] = Ml - 1j * a * Hl, Md - 1j * a * Hd, Mu - 1j * a * Hu
            lo, d, up = Ml + 1j * a * Hl, Md + 1j * a * Hd, Mu + 1j * a * Hu
            den = np.empty(N, complex)
            cpi = np.empty(N - 1, complex)
            den[0] = d[0]
            cpi[0] = up[0] / den[0]
            for j in range(1, N):
                den[j] = d[j] - lo[j - 1] * cpi[j - 1]
                if j < N - 1:
                    cpi[j] = up[j] / den[j]
            self.a_lo[i], self.cp[i], self.inv_den[i] = lo, cpi, 1.0 / den
        self.backend = "numba" if (backend in ("auto", "numba") and HAVE_NUMBA) else "numpy"

    def __call__(self, phi: np.ndarray) -> None:
        if self.backend == "numba":
            _cn_sweep_numba(phi, self.r_lo, self.r_d, self.r_up, self.a_lo, self.cp, self.inv_den)
            return
        d = self.r_d * phi
        d[:, 1:] += self.r_lo * phi[:, :-1]
        d[:, :-1] += self.r_up * phi[:, 1:]
        N = phi.shape[1]
        d[:, 0] *= self.inv_den[:, 0]
        for j in range(1, N):
            d[:, j] = (d[:, j] - self.a_lo[:, j - 1] * d[:, j - 1]) * self.inv_den[:, j]
        for j in range(N - 2, -1, -1):
            d[:, j] -= self.cp[:, j] * d[:, j + 1]
        phi[:] = d


def _angular_numpy(phi: np.ndarray, r: np.ndarray, c: np.ndarray, E: float, tau: float, start: int) -> None:
    k = np.arange(start, phi.shape[0] - 1, 2)
    if k.size == 0:
        return
    b = E * np.outer(c[k], r) * tau
    cb, sb = np.cos(b), np.sin(b)
    x, y = phi[k].copy(), phi[k + 1].copy()
    phi[k] = cb * x - 1j * sb * y
    phi[k + 1] = cb * y - 1j * sb * x


def length_gauge_step(phi: np.ndarray, r: np.ndarray, c: np.ndarray, E: float, dt: float, backend: str = "numba") -> None:
    """exp(-i E r cos(theta) dt) by the even-odd-even splitting of the l-pairs (in place)."""
    f = _angular_numba if (backend == "numba" and HAVE_NUMBA) else _angular_numpy
    f(phi, r, c, float(E), 0.5 * dt, 0)
    f(phi, r, c, float(E), dt, 1)
    f(phi, r, c, float(E), 0.5 * dt, 0)


# ---------------------------------------------------------------- velocity gauge without the angular/derivative split
# The pair block of H_int = -i A d/dz is A c_l [[0, i P^T], [-i P, 0]] with P = D4 - k/r (k = l + 1) acting on phi_l:
# P discretizes d/dr - k/r, and its discrete adjoint -P^T discretizes d/dr + k/r on phi_l+1, so the block is Hermitian by
# construction.  Near the origin phi_l ~ r^(l+1) and P phi_l ~ 0 (the derivative and k/r cancel); splitting the two terms
# into separate exponentials broke that cancellation and spoiled the acceleration (the first version: spectra 2 decades
# above the length gauge, depletion 3.9 % off).  The ghost value of D4 at r = -dr takes the parity of phi_l,
# phi(-r) = (-1)^(l+1) phi(r), which changes only P[0, 0]; the transpose keeps it, so -P^T carries the opposite parity,
# the one of phi_l+1.  Crank-Nicolson on the whole pair, with beta = A c_l tau / 2:
#     [[I, -beta P^T], [beta P, I]] x+ = [[I, beta P^T], [-beta P, I]] x,
# solved as (I + beta^2 P P^T) x2+ = b2 - beta P b1, x1+ = b1 + beta P^T x2+  (P P^T symmetric, half-bandwidth 4):
# exactly unitary.

def pair_operator_bands(N: int, dr: float, r: np.ndarray, kappa: float, l: int, z_origin: float = 0.0) -> np.ndarray:
    """P = D4 - kappa/r as five bands (offsets -2 .. 2), shape (5, N): bands[k + 2, j] = P[j, j + k].  The ghost value at
    r = -dr follows the behaviour of phi_l at the origin, phi_l ~ r^(l+1) (1 - Z r/(l+1)) (Kato's cusp):
    phi(-dr)/phi(dr) = (-1)^(l+1) (1 + Z dr/(l+1)) / (1 - Z dr/(l+1)); Z = 0 gives the pure parity."""
    b = np.zeros((5, N))
    b[3, :] = 8.0 / (12 * dr)         # P[j, j+1]
    b[4, :] = -1.0 / (12 * dr)        # P[j, j+2]
    b[1, :] = -8.0 / (12 * dr)        # P[j, j-1]
    b[0, :] = 1.0 / (12 * dr)         # P[j, j-2]
    b[2, :] = -kappa / r
    x = float(z_origin) * dr / (l + 1)
    ghost = ((-1.0) ** (l + 1)) * (1 + x) / (1 - x)
    b[2, 0] += ghost / (12 * dr)                   # D4 at r = dr: + phi(-dr)/(12 dr), phi(-dr) = ghost phi(dr)
    return b


def _band_mul(b: np.ndarray, x: np.ndarray) -> np.ndarray:
    """y = P x for the five bands of P."""
    y: np.ndarray = b[2] * x
    y[:-1] += b[3, :-1] * x[1:]
    y[:-2] += b[4, :-2] * x[2:]
    y[1:] += b[1, 1:] * x[:-1]
    y[2:] += b[0, 2:] * x[:-2]
    return y


def _band_mul_T(b: np.ndarray, x: np.ndarray) -> np.ndarray:
    """y = P^T x."""
    y: np.ndarray = b[2] * x
    y[1:] += b[3, :-1] * x[:-1]       # (P^T)[j, j-1] = P[j-1, j]
    y[2:] += b[4, :-2] * x[:-2]
    y[:-1] += b[1, 1:] * x[1:]
    y[:-2] += b[0, 2:] * x[2:]
    return y


def ppt_bands(b: np.ndarray) -> np.ndarray:
    """P P^T in the upper symmetric band storage of scipy.linalg.solveh_banded (half-bandwidth 4): out[4 - k, j] =
    (P P^T)[j - k, j]."""
    N = b.shape[1]
    Pd = np.zeros((N, 5))
    for k in range(-2, 3):
        Pd[:, k + 2] = b[k + 2]
    out = np.zeros((5, N))
    for k in range(0, 5):                    # (P P^T)[i, i+k] = sum_m P[i, m] P[i+k, m]
        for oi in range(-2, 3):
            m_off = oi                           # m = i + oi
            oj = m_off - k                       # P[i+k, m] with m - (i+k) = oi - k
            if -2 <= oj <= 2:
                i = np.arange(0, N - k)
                m = i + oi
                ok = (m >= 0) & (m < N)
                vals = np.zeros(N - k)
                vals[ok] = Pd[i[ok], oi + 2] * Pd[i[ok] + k, oj + 2]
                out[4 - k, k:] += vals
    return out


class VelocityPairs:
    """The pair operators of the velocity gauge for l = |m| .. l_max (time independent), and the exact unitary step of one
    set of pairs.

    ``mode="split"`` (default, Qprop's decomposition): the angular part A c_l (k/r) is exponentiated exactly (a rotation
    by s = A c_l k tau / (2r) before and after), and the derivative part by Crank-Nicolson on the pair with P = D4 (the
    ghost-corrected derivative of phi_l) and -P^T for phi_l+1.  ``mode="unsplit"``: Crank-Nicolson on the whole block with
    P = D4 - k/r.  The unsplit step is accurate near the origin but its Cayley transform mistreats the stiff k/r modes
    there at dt = 0.05 (rotations of about 2.5 rad per step for l ~ 20 at r = dr): the acceleration then carries a
    broadband floor that hides the cutoff (velocity minus length gauge, H40-H100: 2e-7 at dt 0.05, 1e-11 at 0.025).  The
    split step integrates the stiff part exactly."""

    # work arrays of the compiled step, set by _velocity_split_numba on first use
    _nb_key: tuple[int, int]
    _P5: np.ndarray
    _S5: np.ndarray
    _cw: np.ndarray
    _rw: np.ndarray
    _Lw: np.ndarray
    _rw_odd: np.ndarray
    _Lw_odd: np.ndarray
    _kap: np.ndarray

    def __init__(self, grid: RadialGrid, l_values: np.ndarray, c: npt.ArrayLike, mode: str = "split") -> None:
        self.N, self.dr, self.mode = grid.n, grid.dr, mode
        self.c = np.asarray(c, float)
        self.r = grid.r
        self.kappa = np.array([float(l + 1) for l in l_values[:-1]])
        kap_P: Callable[[int], float] = (lambda l: 0.0) if mode == "split" else (lambda l: float(l + 1))
        self.P = [pair_operator_bands(grid.n, grid.dr, grid.r, kap_P(l), int(l), grid.z_origin) for l in l_values[:-1]]
        self.PPT = [ppt_bands(b) for b in self.P]

    def _rotate(self, phi: np.ndarray, k: int, A: float, tau: float) -> None:
        s = A * self.c[k] * self.kappa[k] * 0.5 * tau / self.r
        cs, sn = np.cos(s), np.sin(s)
        x, y = phi[k].copy(), phi[k + 1].copy()
        phi[k], phi[k + 1] = cs * x - sn * y, sn * x + cs * y

    def apply(self, phi: np.ndarray, A: float, tau: float, start: int) -> None:
        from scipy.linalg import solveh_banded
        L = phi.shape[0]
        for k in range(start, L - 1, 2):
            beta = A * self.c[k] * tau / 2.0
            if beta == 0.0:
                continue
            if self.mode == "split":
                self._rotate(phi, k, A, tau)
            Pb = self.P[k]
            x1, x2 = phi[k], phi[k + 1]
            b1 = x1 + beta * _band_mul_T(Pb, x2)
            b2 = x2 - beta * _band_mul(Pb, x1)
            ab = beta**2 * self.PPT[k]
            ab[4] += 1.0
            x2n = solveh_banded(ab, b2 - beta * _band_mul(Pb, b1), lower=False, check_finite=False)
            phi[k + 1] = x2n
            phi[k] = b1 + beta * _band_mul_T(Pb, x2n)
            if self.mode == "split":
                self._rotate(phi, k, A, tau)

    def step(self, phi: np.ndarray, A: float, dt: float, backend: str = "auto") -> None:
        """exp(-i H_int dt): even pairs (dt/2), odd pairs (dt), even pairs (dt/2).  ``backend`` "auto"/"numba": the
        fast compiled kernel (the even sub-steps share their rotation and factor), "numba-reference" the plain
        compiled kernel (the same numbers bit for bit), "numpy" the reference in numpy."""
        if self.mode == "split" and backend in ("auto", "numba", "numba-reference") and globals().get("HAVE_NUMBA_VELOCITY", False):
            _velocity_split_numba(self, phi, A, dt, "reference" if backend == "numba-reference" else "fast")
            return
        self.apply(phi, A, 0.5 * dt, 0)
        self.apply(phi, A, dt, 1)
        self.apply(phi, A, 0.5 * dt, 0)


# ------------------------------------------------------------------------- compiled velocity-gauge pair step (numba)
try:
    import numba as _nb3

    @_nb3.njit(cache=True)  # type: ignore[untyped-decorator, unused-ignore]
    def _pmul(Pb: np.ndarray, x: np.ndarray, y: np.ndarray) -> None:  # pragma: no cover - numba
        """y = P x for the five bands Pb[k + 2, j] = P[j, j + k]."""
        N = x.size
        for j in range(N):
            v = Pb[2, j] * x[j]
            if j + 1 < N:
                v += Pb[3, j] * x[j + 1]
            if j + 2 < N:
                v += Pb[4, j] * x[j + 2]
            if j - 1 >= 0:
                v += Pb[1, j] * x[j - 1]
            if j - 2 >= 0:
                v += Pb[0, j] * x[j - 2]
            y[j] = v

    @_nb3.njit(cache=True)  # type: ignore[untyped-decorator, unused-ignore]
    def _pmul_T(Pb: np.ndarray, x: np.ndarray, y: np.ndarray) -> None:  # pragma: no cover - numba
        """y = P^T x."""
        N = x.size
        for j in range(N):
            v = Pb[2, j] * x[j]
            if j - 1 >= 0:
                v += Pb[3, j - 1] * x[j - 1]
            if j - 2 >= 0:
                v += Pb[4, j - 2] * x[j - 2]
            if j + 1 < N:
                v += Pb[1, j + 1] * x[j + 1]
            if j + 2 < N:
                v += Pb[0, j + 2] * x[j + 2]
            y[j] = v

    @_nb3.njit(cache=True)  # type: ignore[untyped-decorator, unused-ignore]
    def _chol_solve_banded(ab: np.ndarray, beta2: float, rhs: np.ndarray, Lb: np.ndarray, out: np.ndarray) -> None:  # pragma: no cover - numba
        """Solve (I + beta2 * S) out = rhs, S symmetric with upper band storage ab[4 - k, j] = S[j - k, j] (half-bandwidth
        4), by banded Cholesky (Lb[j, k] = L[j, j - k])."""
        N = rhs.size
        w = 4
        for j in range(N):
            for k in range(w + 1):
                Lb[j, k] = 0.0
        for j in range(N):
            # off-diagonal entries L[j, i] for i = j - w .. j - 1
            for k in range(w, 0, -1):
                i = j - k
                if i < 0:
                    continue
                t = beta2 * ab[4 - k, j]                     # M[i, j] = M[j, i]
                for q in range(1, w + 1):                    # sum_m L[j, m] L[i, m] over m < i
                    mi = i - q
                    if mi < 0:
                        break
                    kj = j - mi
                    if kj > w:
                        continue
                    t -= Lb[j, kj] * Lb[i, q]
                Lb[j, k] = t / Lb[i, 0]
            d = 1.0 + beta2 * ab[4, j]
            for k in range(1, w + 1):
                if j - k >= 0:
                    d -= Lb[j, k] ** 2
            Lb[j, 0] = np.sqrt(d)
        # forward L y = rhs, back L^T out = y
        for j in range(N):
            v = rhs[j]
            for k in range(1, w + 1):
                if j - k >= 0:
                    v -= Lb[j, k] * out[j - k]
            out[j] = v / Lb[j, 0]
        for j in range(N - 1, -1, -1):
            v = out[j]
            for k in range(1, w + 1):
                if j + k < N:
                    v -= Lb[j + k, k] * out[j + k]
            out[j] = v / Lb[j, 0]

    @_nb3.njit(parallel=True, cache=True)  # type: ignore[untyped-decorator, unused-ignore]
    def _vel_split_nb(phi: np.ndarray, r: np.ndarray, c: np.ndarray, kap: np.ndarray, A: float, tau: float,  # pragma: no cover - numba
                      start: int, P5: np.ndarray, S5: np.ndarray, cw: np.ndarray, rw: np.ndarray, Lw: np.ndarray) -> None:
        L, N = phi.shape
        npair = (L - start) // 2
        for p in _nb3.prange(npair):
            k = start + 2 * p
            if k + 1 >= L:
                continue
            beta = A * c[k] * tau / 2.0
            if beta == 0.0:
                continue
            b1, b2, t1, t2 = cw[p, 0], cw[p, 1], cw[p, 2], cw[p, 3]
            cs, sn = rw[p, 0], rw[p, 1]
            fac = A * c[k] * kap[k] * 0.5 * tau
            for j in range(N):                               # rotation by s = A c k tau / (2 r), computed once
                s = fac / r[j]
                cs[j], sn[j] = np.cos(s), np.sin(s)
                x, y = phi[k, j], phi[k + 1, j]
                phi[k, j] = cs[j] * x - sn[j] * y
                phi[k + 1, j] = sn[j] * x + cs[j] * y
            Pb = P5[k]
            _pmul_T(Pb, phi[k + 1], t1)
            _pmul(Pb, phi[k], t2)
            for j in range(N):
                b1[j] = phi[k, j] + beta * t1[j]
                b2[j] = phi[k + 1, j] - beta * t2[j]
            _pmul(Pb, b1, t2)
            for j in range(N):
                t1[j] = b2[j] - beta * t2[j]
            _chol_solve_banded(S5[k], beta * beta, t1, Lw[p], t2)          # t2 = x2+
            _pmul_T(Pb, t2, t1)
            for j in range(N):
                x1 = b1[j] + beta * t1[j]
                x2 = t2[j]
                phi[k, j] = cs[j] * x1 - sn[j] * x2
                phi[k + 1, j] = sn[j] * x1 + cs[j] * x2
    # ---- the fast kernel: the same arithmetic. The three sub-steps run in one call; the first and the third
    # (even pairs, tau = dt/2, the same A) share their rotation and their banded Cholesky factor, which the first
    # computes and the third reuses; the band products and the factorization run without branches away from the ends.
    # Every floating-point operation is that of _vel_split_nb in the same order, so the two kernels agree bit for bit.
    @_nb3.njit(inline="always", cache=True)  # type: ignore[untyped-decorator, unused-ignore]
    def _pmul_f(Pb: np.ndarray, x: np.ndarray, y: np.ndarray) -> None:  # pragma: no cover - numba
        N = x.size
        for j in range(N):
            if 2 <= j < N - 2:
                y[j] = Pb[2, j] * x[j] + Pb[3, j] * x[j + 1] + Pb[4, j] * x[j + 2] + Pb[1, j] * x[j - 1] + Pb[0, j] * x[j - 2]
            else:
                v = Pb[2, j] * x[j]
                if j + 1 < N:
                    v += Pb[3, j] * x[j + 1]
                if j + 2 < N:
                    v += Pb[4, j] * x[j + 2]
                if j - 1 >= 0:
                    v += Pb[1, j] * x[j - 1]
                if j - 2 >= 0:
                    v += Pb[0, j] * x[j - 2]
                y[j] = v

    @_nb3.njit(inline="always", cache=True)  # type: ignore[untyped-decorator, unused-ignore]
    def _pmul_T_f(Pb: np.ndarray, x: np.ndarray, y: np.ndarray) -> None:  # pragma: no cover - numba
        N = x.size
        for j in range(N):
            if 2 <= j < N - 2:
                y[j] = (Pb[2, j] * x[j] + Pb[3, j - 1] * x[j - 1] + Pb[4, j - 2] * x[j - 2] + Pb[1, j + 1] * x[j + 1]
                        + Pb[0, j + 2] * x[j + 2])
            else:
                v = Pb[2, j] * x[j]
                if j - 1 >= 0:
                    v += Pb[3, j - 1] * x[j - 1]
                if j - 2 >= 0:
                    v += Pb[4, j - 2] * x[j - 2]
                if j + 1 < N:
                    v += Pb[1, j + 1] * x[j + 1]
                if j + 2 < N:
                    v += Pb[0, j + 2] * x[j + 2]
                y[j] = v

    @_nb3.njit(inline="always", cache=True)  # type: ignore[untyped-decorator, unused-ignore]
    def _chol_factor_f(ab: np.ndarray, beta2: float, Lb: np.ndarray) -> None:  # pragma: no cover - numba
        """The factor of I + beta2 S of _chol_solve_banded (the same operations), unrolled for half-bandwidth 4."""
        N = Lb.shape[0]
        w = 4
        for j in range(min(N, w)):                            # the first rows: the general loop
            for k in range(w + 1):
                Lb[j, k] = 0.0
            for k in range(w, 0, -1):
                i = j - k
                if i < 0:
                    continue
                t = beta2 * ab[4 - k, j]
                for q in range(1, w + 1):
                    mi = i - q
                    if mi < 0:
                        break
                    kj = j - mi
                    if kj > w:
                        continue
                    t -= Lb[j, kj] * Lb[i, q]
                Lb[j, k] = t / Lb[i, 0]
            d = 1.0 + beta2 * ab[4, j]
            for k in range(1, w + 1):
                if j - k >= 0:
                    d -= Lb[j, k] ** 2
            Lb[j, 0] = np.sqrt(d)
        for j in range(w, N):
            l4 = beta2 * ab[0, j]
            l4 = l4 / Lb[j - 4, 0]
            l3 = beta2 * ab[1, j]
            l3 -= l4 * Lb[j - 3, 1]
            l3 = l3 / Lb[j - 3, 0]
            l2 = beta2 * ab[2, j]
            l2 -= l3 * Lb[j - 2, 1]
            l2 -= l4 * Lb[j - 2, 2]
            l2 = l2 / Lb[j - 2, 0]
            l1 = beta2 * ab[3, j]
            l1 -= l2 * Lb[j - 1, 1]
            l1 -= l3 * Lb[j - 1, 2]
            l1 -= l4 * Lb[j - 1, 3]
            l1 = l1 / Lb[j - 1, 0]
            d = 1.0 + beta2 * ab[4, j]
            d -= l1 ** 2
            d -= l2 ** 2
            d -= l3 ** 2
            d -= l4 ** 2
            Lb[j, 0] = np.sqrt(d)
            Lb[j, 1] = l1
            Lb[j, 2] = l2
            Lb[j, 3] = l3
            Lb[j, 4] = l4

    @_nb3.njit(inline="always", cache=True)  # type: ignore[untyped-decorator, unused-ignore]
    def _chol_subst_f(Lb: np.ndarray, rhs: np.ndarray, out: np.ndarray) -> None:  # pragma: no cover - numba
        N = rhs.size
        w = 4
        for j in range(N):
            v = rhs[j]
            if j >= w:
                v -= Lb[j, 1] * out[j - 1]
                v -= Lb[j, 2] * out[j - 2]
                v -= Lb[j, 3] * out[j - 3]
                v -= Lb[j, 4] * out[j - 4]
            else:
                for k in range(1, w + 1):
                    if j - k >= 0:
                        v -= Lb[j, k] * out[j - k]
            out[j] = v / Lb[j, 0]
        for j in range(N - 1, -1, -1):
            v = out[j]
            if j + w < N:
                v -= Lb[j + 1, 1] * out[j + 1]
                v -= Lb[j + 2, 2] * out[j + 2]
                v -= Lb[j + 3, 3] * out[j + 3]
                v -= Lb[j + 4, 4] * out[j + 4]
            else:
                for k in range(1, w + 1):
                    if j + k < N:
                        v -= Lb[j + k, k] * out[j + k]
            out[j] = v / Lb[j, 0]

    @_nb3.njit(parallel=True, cache=True)  # type: ignore[untyped-decorator, unused-ignore]
    def _vel_pairs_fast(phi: np.ndarray, r: np.ndarray, c: np.ndarray, kap: np.ndarray, A: float, tau: float,  # pragma: no cover - numba
                        start: int, P5: np.ndarray, S5: np.ndarray, cw: np.ndarray, rw: np.ndarray, Lw: np.ndarray,
                        reuse: bool) -> None:
        """One sub-step of _vel_split_nb; with ``reuse`` the rotation and the factor in rw, Lw are those of an earlier
        call with the same A, tau and start (not recomputed)."""
        L, N = phi.shape
        npair = (L - start) // 2
        for p in _nb3.prange(npair):
            k = start + 2 * p
            if k + 1 >= L:
                continue
            beta = A * c[k] * tau / 2.0
            if beta == 0.0:
                continue
            b1, b2, t1, t2 = cw[p, 0], cw[p, 1], cw[p, 2], cw[p, 3]
            cs, sn = rw[p, 0], rw[p, 1]
            if not reuse:
                fac = A * c[k] * kap[k] * 0.5 * tau
                for j in range(N):
                    s = fac / r[j]
                    cs[j], sn[j] = np.cos(s), np.sin(s)
            for j in range(N):
                x, y = phi[k, j], phi[k + 1, j]
                phi[k, j] = cs[j] * x - sn[j] * y
                phi[k + 1, j] = sn[j] * x + cs[j] * y
            Pb = P5[k]
            _pmul_T_f(Pb, phi[k + 1], t1)
            _pmul_f(Pb, phi[k], t2)
            for j in range(N):
                b1[j] = phi[k, j] + beta * t1[j]
                b2[j] = phi[k + 1, j] - beta * t2[j]
            _pmul_f(Pb, b1, t2)
            for j in range(N):
                t1[j] = b2[j] - beta * t2[j]
            if not reuse:
                _chol_factor_f(S5[k], beta * beta, Lw[p])
            _chol_subst_f(Lw[p], t1, t2)
            _pmul_T_f(Pb, t2, t1)
            for j in range(N):
                x1 = b1[j] + beta * t1[j]
                x2 = t2[j]
                phi[k, j] = cs[j] * x1 - sn[j] * x2
                phi[k + 1, j] = sn[j] * x1 + cs[j] * x2
    HAVE_NUMBA_VELOCITY = True
except Exception:  # pragma: no cover
    HAVE_NUMBA_VELOCITY = False


def _velocity_split_numba(vp: VelocityPairs, phi: np.ndarray, A: float, dt: float, kernel: str = "fast") -> None:
    """The compiled split step: ``kernel="fast"`` or ``"reference"`` (every sub-step from scratch); the two agree bit for
    bit."""
    L, N = phi.shape
    key = (L, N)
    if getattr(vp, "_nb_key", None) != key:
        vp._P5 = np.ascontiguousarray(np.array(vp.P))
        vp._S5 = np.ascontiguousarray(np.array(vp.PPT))
        m = L // 2 + 1
        vp._cw = np.empty((m, 4, N), np.complex128)
        vp._rw = np.empty((m, 2, N))
        vp._Lw = np.empty((m, N, 5))
        vp._rw_odd = np.empty((m, 2, N))
        vp._Lw_odd = np.empty((m, N, 5))
        vp._kap = np.ascontiguousarray(vp.kappa)
        vp._nb_key = key
    if kernel == "reference":
        for tau, start in ((0.5 * dt, 0), (dt, 1), (0.5 * dt, 0)):
            _vel_split_nb(phi, vp.r, vp.c, vp._kap, float(A), tau, start, vp._P5, vp._S5, vp._cw, vp._rw, vp._Lw)
        return
    A = float(A)
    _vel_pairs_fast(phi, vp.r, vp.c, vp._kap, A, 0.5 * dt, 0, vp._P5, vp._S5, vp._cw, vp._rw, vp._Lw, False)
    _vel_pairs_fast(phi, vp.r, vp.c, vp._kap, A, dt, 1, vp._P5, vp._S5, vp._cw, vp._rw_odd, vp._Lw_odd, False)
    _vel_pairs_fast(phi, vp.r, vp.c, vp._kap, A, 0.5 * dt, 0, vp._P5, vp._S5, vp._cw, vp._rw, vp._Lw, True)
