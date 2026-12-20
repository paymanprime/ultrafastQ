# SPDX-License-Identifier: MIT
"""The 3D atom in fields of any polarization: elliptical, circular and bicircular drivers.

**Basis.**  All partial waves (l, m), 0 <= l <= l_max, -l <= m <= l, on the FE-DVR radial basis of
:class:`fedvr.TDSE3DFEDVR` (the same elements, potential, absorber and initial state; the channel of (l, m) is
l^2 + l + m).  A central potential keeps every l block separately invariant under rotations.

**The dipole step** (length gauge).  For the field F(t) with direction F^ = R z^, R = R_z(alpha) R_y(beta),

    exp(-i h |F| r F^.r^) = D(R) exp(-i h |F| r cos theta) D(R)^dagger,

with D(R) the rotation of the angular functions, (D f)(r^) = f(R^-1 r^), which acts within each l block as the Wigner
matrix D^l_{m'm}(alpha, beta, 0) = e^{-i m' alpha} d^l_{m'm}(beta) (Condon-Shortley; d^l = exp(-i beta J_y) from the
eigenvectors of J_y, exact to round-off).  The step along z is the even-odd-even splitting of the l-pairs at every m
(``propagate``'s exact 2 x 2 rotations with the couplings c_{l,m}).  The rotations commute with the atomic step, so a
field along any fixed direction gives exactly the rotated run of a field along z.

**Steps.**  U = A G(F) A as in the linearly polarized solver: A the Crank-Nicolson half step of every channel (shared by
the 2l + 1 channels of an l), G the rotated dipole step with F at the step's midpoint.

**Observables.**  The dipole <r> and the acceleration -<r^ dV/dr> - F(t) (vectors) from the closed-form angular matrix
elements of cos theta and sin theta e^{+-i phi} (Condon-Shortley):

    cos theta Y_lm = a_{l,m} Y_{l+1,m} + a_{l-1,m} Y_{l-1,m},               a_{l,m} = sqrt(((l+1)^2 - m^2)/((2l+1)(2l+3))),
    sin theta e^{i phi} Y_lm = -b_{l,m} Y_{l+1,m+1} + b_{l-1,-m-1} Y_{l-1,m+1},  b_{l,m} = sqrt((l+m+1)(l+m+2)/((2l+1)(2l+3))),

and x +- i y from the second; a quadrature over the spheres checks them.

**Checks** (tests and the record ``tdse3d_polarization``): the field along z reproduces the linearly polarized solver;
along x it gives the z run rotated (round-off); the two helicities of a circular field are mirror images (d_y changes
sign); a circularly polarized field keeps the dynamical rotation symmetry, which forbids every harmonic but the
fundamental; a counter-rotating bicircular field (omega, 2 omega) has the three-fold symmetry that forbids the
harmonics 3k and gives 3k + 1 the helicity of omega and 3k + 2 that of 2 omega.
"""
from __future__ import annotations

from typing import Any, Callable, Optional, Sequence, Union, cast

import numpy as np
import numpy.typing as npt

from .propagate import HAVE_NUMBA, _angular_numpy

_pairs: Callable[[np.ndarray, np.ndarray, np.ndarray, float, float, int], None]
if HAVE_NUMBA:
    from .propagate import _angular_numba as _pairs
else:                                                                 # pragma: no cover
    _pairs = _angular_numpy

__all__ = ["wigner_small_d", "angular_matrices", "PolarizedPulse", "BicircularPulse", "TwoColourVectorPulse", "PolarizedAtom"]


def _jy(l: int) -> npt.NDArray[np.complex128]:
    m = np.arange(-l, l + 1)
    jp = np.zeros((2 * l + 1, 2 * l + 1))
    for i, mm in enumerate(m[:-1]):                                  # J_+ |l m> = sqrt(l(l+1) - m(m+1)) |l m+1>
        jp[i + 1, i] = np.sqrt(l * (l + 1) - mm * (mm + 1))
    return cast(npt.NDArray[np.complex128], (jp - jp.T) / 2j)


def wigner_small_d(l_max: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """For every l the eigen-decomposition (values, vectors) of J_y: d^l(beta) = V e^{-i beta lambda} V^dagger."""
    return [np.linalg.eigh(_jy(l)) for l in range(int(l_max) + 1)]


def _d_matrix(eig: tuple[np.ndarray, np.ndarray], beta: float) -> np.ndarray:
    lam, V = eig
    return np.real((V * np.exp(-1j * beta * lam)[None, :]) @ V.conj().T)


def angular_matrices(l_max: int) -> dict[str, Any]:
    """Sparse matrices of cos theta, sin theta e^{i phi} and sin theta e^{-i phi} over the channels (closed forms)."""
    import scipy.sparse as sp
    L = int(l_max)
    n = (L + 1) ** 2

    def idx(l: int, m: int) -> int:
        return l * l + l + m

    def a(l: int, m: int) -> float:
        return np.sqrt(((l + 1) ** 2 - m**2) / ((2 * l + 1) * (2 * l + 3))) if l >= 0 and abs(m) <= l else 0.0

    def b(l: int, m: int) -> float:
        return np.sqrt((l + m + 1) * (l + m + 2) / ((2 * l + 1) * (2 * l + 3))) if l >= 0 else 0.0
    rows: dict[str, tuple[list[int], list[int], list[float]]] = {"z": ([], [], []), "p": ([], [], []), "m": ([], [], [])}
    for l in range(L + 1):
        for m in range(-l, l + 1):
            j = idx(l, m)
            for key, terms in (("z", [(l + 1, m, a(l, m)), (l - 1, m, a(l - 1, m))]),
                               ("p", [(l + 1, m + 1, -b(l, m)), (l - 1, m + 1, b(l - 1, -m - 1))]),
                               ("m", [(l + 1, m - 1, b(l, -m)), (l - 1, m - 1, -b(l - 1, m - 1))])):
                for l2, m2, v in terms:
                    if 0 <= l2 <= L and abs(m2) <= l2 and v != 0.0:
                        rows[key][0].append(idx(l2, m2))
                        rows[key][1].append(j)
                        rows[key][2].append(v)
    return {k: sp.csr_matrix((v[2], (v[0], v[1])), shape=(n, n)) for k, v in rows.items()}


class PolarizedPulse:
    """E0 sin^2(pi t / tau) [cos(omega t + cep) x^ + eps * helicity * sin(omega t + cep) y^] / sqrt(1 + eps^2), tau = 2 pi
    n_cycles / omega: ``eps`` = 0 linear (along x), 1 circular; ``helicity`` +-1.  With ``axis="z"`` and eps = 0 the
    field is along z instead.  ``flat`` > 0 makes it a flat top with sin^2 ramps of ``flat`` cycles."""

    def __init__(self, E0: float, omega: float, n_cycles: float, *, eps: float = 0.0, helicity: int = 1, cep: float = 0.0,
                 axis: str = "x", flat: float = 0.0) -> None:
        self.E0, self.omega, self.n_cycles, self.eps, self.helicity = float(E0), float(omega), float(n_cycles), float(eps), int(helicity)
        self.cep, self.axis, self.flat = float(cep), axis, float(flat)

    @property
    def tau(self) -> float:
        return 2 * np.pi * self.n_cycles / self.omega

    def envelope(self, t: npt.ArrayLike) -> np.ndarray:
        t = np.asarray(t, float)
        if self.flat > 0:
            tr = 2 * np.pi * self.flat / self.omega
            up = np.sin(0.5 * np.pi * np.clip(t / tr, 0, 1)) ** 2
            down = np.sin(0.5 * np.pi * np.clip((self.tau - t) / tr, 0, 1)) ** 2
            return np.where((t >= 0) & (t <= self.tau), up * down, 0.0)
        return np.where((t >= 0) & (t <= self.tau), np.sin(np.pi * t / self.tau) ** 2, 0.0)

    def field_vector(self, t: npt.ArrayLike) -> np.ndarray:
        t = np.asarray(t, float)
        f = self.E0 * self.envelope(t) / np.sqrt(1 + self.eps**2)
        ph = self.omega * t + self.cep
        out = np.zeros(t.shape + (3,))
        if self.axis == "z":
            out[..., 2] = f * np.cos(ph)
        else:
            out[..., 0] = f * np.cos(ph)
            out[..., 1] = f * self.eps * self.helicity * np.sin(ph)
        return out


class BicircularPulse:
    """Counter-rotating circular fields at omega and 2 omega in the x-y plane (``ratio`` the 2 omega amplitude over the
    omega one), each E0 env(t) [cos, +-sin]: omega rotates with ``helicity``, 2 omega against it."""

    def __init__(self, E0: float, omega: float, n_cycles: float, *, ratio: float = 1.0, helicity: int = 1, flat: float = 2.0) -> None:
        self.E0, self.omega, self.n_cycles, self.ratio, self.helicity, self.flat = float(E0), float(omega), float(n_cycles), float(ratio), int(helicity), float(flat)

    @property
    def tau(self) -> float:
        return 2 * np.pi * self.n_cycles / self.omega

    def field_vector(self, t: npt.ArrayLike) -> np.ndarray:
        env = PolarizedPulse(self.E0, self.omega, self.n_cycles, flat=self.flat).envelope(t)
        t = np.asarray(t, float)
        w, s = self.omega, self.helicity
        out = np.zeros(t.shape + (3,))
        out[..., 0] = self.E0 * env * (np.cos(w * t) + self.ratio * np.cos(2 * w * t))
        out[..., 1] = self.E0 * env * s * (np.sin(w * t) - self.ratio * np.sin(2 * w * t))
        return out


class TwoColourVectorPulse:
    """Two colours of any relative polarization:

        F(t) = E0 env(t) [cos(omega t + cep) e1 + ratio cos(q omega t + q cep + phase) e2],

    e1 = x^, e2 = cos(angle) x^ + sin(angle) y^ (``angle`` 0: parallel, pi/2: orthogonal), q = ``frequency_ratio``;
    env the flat top of :class:`PolarizedPulse` (sin^2 ramps of ``flat`` cycles; 0: sin^2 over the pulse).  With
    ``axis="z"`` and angle 0 the field is along z (the linearly polarized solvers' axis); :meth:`field` is then the
    scalar field of :class:`pulses.TwoColourPulse` (eps = ratio, phi = phase) for those solvers.

    For orthogonal omega-2 omega fields the dynamical symmetry t -> t + T/2, x -> -x of the carrier (T = 2 pi / omega)
    gives the selection rules checked in ``tdse3d_kernels_and_fields``: harmonics polarized along e1 are odd, along e2 even."""

    def __init__(self, E0: float, omega: float, n_cycles: float, *, ratio: float = 0.5, phase: float = 0.0,
                 angle: float = 0.5 * np.pi, frequency_ratio: float = 2.0, cep: float = 0.0, flat: float = 2.0,
                 axis: str = "x") -> None:
        if axis == "z" and abs(float(angle)) > 0:
            raise ValueError("axis='z' is the parallel field along z: angle must be 0")
        self.E0, self.omega, self.n_cycles = float(E0), float(omega), float(n_cycles)
        self.ratio, self.phase, self.angle, self.q = float(ratio), float(phase), float(angle), float(frequency_ratio)
        self.cep, self.flat, self.axis = float(cep), float(flat), axis
        self.definition = "two-colour vector field"

    @property
    def tau(self) -> float:
        return 2 * np.pi * self.n_cycles / self.omega

    def envelope(self, t: npt.ArrayLike) -> np.ndarray:
        return PolarizedPulse(self.E0, self.omega, self.n_cycles, flat=self.flat).envelope(t)

    def components(self, t: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        """The two colours' scalar fields (along e1 and along e2)."""
        t = np.asarray(t, float)
        env = self.E0 * self.envelope(t)
        return (env * np.cos(self.omega * t + self.cep),
                env * self.ratio * np.cos(self.q * self.omega * t + self.q * self.cep + self.phase))

    def field(self, t: npt.ArrayLike) -> np.ndarray:
        """The scalar field of a parallel pulse (angle 0)."""
        if abs(self.angle) > 0:
            raise ValueError("a scalar field exists for parallel colours only (angle 0)")
        a, b = self.components(t)
        return np.asarray(a + b)

    def field_vector(self, t: npt.ArrayLike) -> np.ndarray:
        t = np.asarray(t, float)
        a, b = self.components(t)
        out = np.zeros(t.shape + (3,))
        if self.axis == "z":
            out[..., 2] = a + b
        else:
            out[..., 0] = a + b * np.cos(self.angle)
            out[..., 1] = b * np.sin(self.angle)
        return out


class PolarizedAtom:
    """The atom of :class:`fedvr.TDSE3DFEDVR` in all (l, m) channels, driven by a field vector (module docstring)."""

    m_rows: dict[int, np.ndarray]                                    # channels of one m, ordered by l
    m_c: dict[int, np.ndarray]                                       # their couplings

    def __init__(self, potential: Any = None, *, l_max: int = 20, bounds: Optional[Union[Sequence[float], np.ndarray]] = None, order: int = 10,
                 r_abs: float = 100.0, width: float = 100.0, imag_ampl: float = 100.0, n_bound: int = 6, l_bound: int = 4) -> None:
        from .fedvr import TDSE3DFEDVR
        base = TDSE3DFEDVR(potential, l_max=l_max, bounds=bounds, order=order, r_abs=r_abs, width=width, imag_ampl=imag_ampl, m=0,
                           n_bound=n_bound, l_bound=l_bound)
        self.base = base
        self.l_max = int(l_max)
        self.ls = np.concatenate([[l] * (2 * l + 1) for l in range(self.l_max + 1)])
        self.ms = np.concatenate([np.arange(-l, l + 1) for l in range(self.l_max + 1)])
        self.n_ch = self.ls.size
        self.r = base.grid.r
        self.eig = wigner_small_d(self.l_max)
        self.ang = angular_matrices(self.l_max)
        from .propagate import coupling_coefficients
        self.m_rows, self.m_c = {}, {}
        for m in range(-self.l_max, self.l_max + 1):                 # channels of one m, ordered by l, and their couplings
            self.m_rows[m] = np.array([l * l + l + m for l in range(abs(m), self.l_max + 1)])
            self.m_c[m] = coupling_coefficients(self.l_max + 1, m)

    def initial_state(self, m: int = 0) -> np.ndarray:
        b = self.base
        phi = np.zeros((self.n_ch, b.grid.n), complex)
        phi[b.l_init * b.l_init + b.l_init + int(m)] = b.phi_init
        return phi

    def _rotate(self, phi: np.ndarray, alpha: float, beta: float, inverse: bool) -> None:
        """phi <- D(R) phi (or D(R)^dagger phi) in place, R = R_z(alpha) R_y(beta)."""
        for l in range(1, self.l_max + 1):
            s = slice(l * l, (l + 1) ** 2)
            m = np.arange(-l, l + 1)
            d = _d_matrix(self.eig[l], beta) if beta != 0.0 else None
            if inverse:                                              # D^dagger = d^T e^{+i m alpha}
                block = phi[s] * np.exp(1j * m * alpha)[:, None]
                phi[s] = d.T @ block if d is not None else block
            else:                                                    # D = e^{-i m' alpha} d
                block = d @ phi[s] if d is not None else phi[s]
                phi[s] = block * np.exp(-1j * m * alpha)[:, None]

    def _z_step(self, phi: np.ndarray, F: float, h: float) -> None:
        r = self.r
        for m, rows in self.m_rows.items():
            if rows.size < 2:
                continue
            sub = np.ascontiguousarray(phi[rows])
            c = self.m_c[m]
            _pairs(sub, r, c, F, 0.5 * h, 0)
            _pairs(sub, r, c, F, h, 1)
            _pairs(sub, r, c, F, 0.5 * h, 0)
            phi[rows] = sub

    def dipole_step(self, phi: np.ndarray, Fvec: Union[Sequence[float], np.ndarray], h: float) -> None:
        """exp(-i h F.r) in place (module docstring)."""
        Fx, Fy, Fz = (float(x) for x in Fvec)
        F = float(np.sqrt(Fx * Fx + Fy * Fy + Fz * Fz))
        if F == 0.0:
            return
        beta = float(np.arccos(np.clip(Fz / F, -1.0, 1.0)))
        alpha = float(np.arctan2(Fy, Fx)) if beta > 1e-15 else 0.0
        if beta > 1e-15 or alpha != 0.0:
            self._rotate(phi, alpha, beta, inverse=True)
        self._z_step(phi, F, h)
        if beta > 1e-15 or alpha != 0.0:
            self._rotate(phi, alpha, beta, inverse=False)

    def expectation_vector(self, phi: np.ndarray, radial: np.ndarray) -> np.ndarray:
        """(<f(r) sin theta cos phi>, <f(r) sin theta sin phi>, <f(r) cos theta>) for the radial factor f."""
        fphi = phi * radial[None, :]
        z = np.vdot(phi, self.ang["z"] @ fphi)
        p = np.vdot(phi, self.ang["p"] @ fphi)                       # <sin theta e^{i phi}> = <x + i y> / r
        mm = np.vdot(phi, self.ang["m"] @ fphi)
        return np.array([np.real(0.5 * (p + mm)), np.real(-0.5j * (p - mm)), np.real(z)])

    def run(self, pulse: Any, *, dt: float = 0.05, pts_per_cycle: int = 100, m_init: int = 0, phi0: Optional[np.ndarray] = None,
            field: Optional[Callable[[np.ndarray], npt.ArrayLike]] = None) -> dict[str, Any]:
        """Propagate through ``pulse`` (a ``field_vector(t)``; or ``field`` = t -> (Fx, Fy, Fz)); returns t, the dipole
        and the acceleration vectors, the norm, and the final state."""
        from .fedvr import FEDVRAtomicPropagator
        fv = field if field is not None else pulse.field_vector
        omega = float(pulse.omega)
        n_t = int(round(pulse.n_cycles * pts_per_cycle))
        t = np.linspace(0.0, pulse.tau, n_t, endpoint=False)
        sample = t[1] - t[0]
        n_sub = int(np.ceil(sample / float(dt) - 1e-9))
        h = sample / n_sub
        b = self.base
        V_l = np.array([b.potential.V(self.r) + l * (l + 1) / (2 * self.r**2) + b.V_abs for l in range(self.l_max + 1)])
        ap_l = FEDVRAtomicPropagator(b.grid, V_l, 0.5 * h)
        lidx = self.ls.astype(np.int64)
        phi = self.initial_state(m_init) if phi0 is None else np.array(phi0, complex)

        def atomic(ph: np.ndarray) -> None:                            # the 2l + 1 channels of l share H_l
            _band_cn_sweep_mapped(ph, ap_l.LU, ap_l.Hb, ap_l.a, ap_l.w, lidx)
        dip, acc, norm = np.empty((n_t, 3)), np.empty((n_t, 3)), np.empty(n_t)
        dV = b.dVdr
        for k in range(n_t):
            dip[k] = self.expectation_vector(phi, self.r)
            acc[k] = -self.expectation_vector(phi, dV) - np.asarray(fv(np.array([t[k]])))[0]
            norm[k] = float(np.sum(np.abs(phi) ** 2))
            for s in range(n_sub):
                ts = t[k] + (s + 0.5) * h
                atomic(phi)
                self.dipole_step(phi, np.asarray(fv(np.array([ts])))[0], h)
                atomic(phi)
        return {"t": t, "dipole": dip, "acceleration": acc, "norm": norm, "phi": phi, "dt": h, "omega": omega,
                "channels": int(self.n_ch)}


try:
    import numba as _nb

    @_nb.njit(parallel=True, cache=True)  # type: ignore[untyped-decorator, unused-ignore]  # untyped without numba
    def _band_cn_sweep_mapped(phi: np.ndarray, LU: np.ndarray, Hb: np.ndarray, a: float, w: int, lidx: np.ndarray) -> None:  # pragma: no cover - numba
        """``fedvr._band_cn_sweep`` with the factorization of row i taken from LU[lidx[i]] (the channels of one l share
        it)."""
        L, N = phi.shape
        for row in _nb.prange(L):
            l = lidx[row]
            y = np.empty(N, np.complex128)
            for i in range(N):
                v = phi[row, i]
                for j in range(max(0, i - w), min(N, i + w + 1)):
                    v -= 1j * a * Hb[l, i, j - i + w] * phi[row, j]
                y[i] = v
            for i in range(N):
                v = y[i]
                for j in range(max(0, i - w), i):
                    v -= LU[l, i, j - i + w] * y[j]
                y[i] = v
            for i in range(N - 1, -1, -1):
                v = y[i]
                for j in range(i + 1, min(N, i + w + 1)):
                    v -= LU[l, i, j - i + w] * y[j]
                y[i] = v / LU[l, i, w]
            for i in range(N):
                phi[row, i] = y[i]
except Exception:                                                     # pragma: no cover
    _band_cn_sweep_mapped = None  # type: ignore[assignment, unused-ignore]  # a compiled kernel, or None without numba
