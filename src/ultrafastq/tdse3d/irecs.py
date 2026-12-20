# SPDX-License-Identifier: MIT
"""Infinite-range exterior complex scaling (irECS) for the 3D solver in the velocity gauge.

**Scaling.**  Beyond R0 the radial coordinate is continued into the complex plane, z(r) = R0 + e^{i theta} (r - R0)
(exterior complex scaling; McCurdy, Baertschy and Rescigno, J. Phys. B 37, R137 (2004)).  An outgoing wave e^{i k r}
becomes e^{i k cos(theta) (r - R0)} e^{-k sin(theta) (r - R0)} and decays; bound states and every observable of the
inner region r < R0 are unchanged, and the continuum rotates to the ray arg E = -2 theta.  The last element extends to
infinity with the functions l_j(x) e^{-alpha x} on the Gauss-Radau-Laguerre points of the weight e^{-2 alpha x}
(x = r - R1 its local coordinate): infinite-range ECS (Scrinzi, Phys. Rev. A 81, 053845 (2010)), which absorbs slow and
fast electrons with a few tens of functions.  Exterior scaling needs the velocity gauge: the length-gauge potential
E(t) r grows without bound and does not continue (Scrinzi 2010).

**Discretization.**  The FE-DVR of :mod:`fedvr` with complex element maps.  For a scaled element the node coordinates
and weights carry e^{i theta}, the kinetic matrix 1/2 int chi_a' chi_b' dz a factor e^{-i theta}, and the derivative
matrix int chi_a dchi_b/dz dz none; the infinite element's quadrature (n points: x = 0 and the zeros of the generalized
Laguerre polynomial L^(1)_{n-1} of 2 alpha x, weights from the Gauss rule of x e^{-2 alpha x}) is exact for its overlap,
kinetic and derivative integrals.  With c_a = phi(z_a) sqrt(W_a) (complex W, no conjugation) the Hamiltonian is complex
symmetric under the bilinear product sum_a c_a d_a; the derivative is antisymmetric.  ``theta = 0`` without the
infinite element is the ordinary FE-DVR box (Dirichlet at its end): the reference.

**Propagation** (velocity gauge, linear polarization along z, m conserved):

    U = A exp(-i h A(t) p_z) A,      A = Crank-Nicolson half step of T + V(z) + l(l+1)/(2 z^2) for every l,

with p_z = -i d/dz coupling l and l + 1 through P_l = d/dz - (l + 1)/z (the block A(t) c_l [[0, i P_l^T], [-i P_l, 0]]),
exponentiated by the Arnoldi (Krylov) step of :func:`~ultrafastq.numerics.propagators.arnoldi_expm` with its error
estimate. The A^2/2 term is a global phase and is dropped.

**Observables** of the inner region r < R0: the dipole <z>, the acceleration -<dV/dz> - E(t), the norm, and the
populations of bound states (the c-product eigenvectors of the scaled Hamiltonian).
"""
from __future__ import annotations

from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
from scipy.special import roots_genlaguerre

from .fedvr import _gauss_lobatto, _lobatto_derivative

__all__ = ["ECSRadialBasis", "ECSVelocityAtom", "radau_laguerre"]


def radau_laguerre(n: int, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """Nodes (x_0 = 0) and weights of the n-point Gauss-Radau rule for int_0^inf f(x) e^{-2 alpha x} dx (exact for
    polynomials of degree 2n - 2)."""
    y, wy = roots_genlaguerre(int(n) - 1, 1.0)                       # Gauss rule of y e^{-y}
    w_in = wy / y                                                     # f = y g: int f e^{-y} = sum (w / y) f(y)
    w0 = 1.0 - float(np.sum(w_in))
    y = np.concatenate([[0.0], y])
    w = np.concatenate([[w0], w_in])
    return y / (2 * alpha), w / (2 * alpha)


def _lagrange_derivative(x: np.ndarray) -> np.ndarray:
    """D[k, j] = l_j'(x_k) for the Lagrange polynomials on the nodes x (barycentric formula)."""
    n = x.size
    c = np.array([np.prod([x[j] - x[m] for m in range(n) if m != j]) for j in range(n)])
    D = np.zeros((n, n))
    for k in range(n):
        for j in range(n):
            if k != j:
                D[k, j] = c[k] / (c[j] * (x[k] - x[j]))
        D[k, k] = sum(1.0 / (x[k] - x[m]) for m in range(n) if m != k)
    return D


class ECSRadialBasis:
    """The radial FE-DVR with exterior complex scaling beyond ``R0`` (an element boundary) and, with ``n_inf`` > 0, an
    infinite last element starting at the last boundary (module docstring)."""

    def __init__(self, bounds: Union[Sequence[float], np.ndarray], order: int = 10, *, R0: float, theta: float = 0.0, n_inf: int = 0,
                 alpha: float = 0.5) -> None:
        b = np.asarray(bounds, float)
        if not np.any(np.isclose(b, R0)):
            raise ValueError("R0 must be an element boundary")
        if n_inf and b[-1] < R0 - 1e-12:
            raise ValueError("the infinite element starts at or beyond R0")
        self.R0, self.theta, self.n_inf, self.alpha, self.order = float(R0), float(theta), int(n_inf), float(alpha), int(order)
        self.bounds = np.asarray(bounds, float)                         # the inner elements
        ph = np.exp(1j * self.theta)
        n = self.order
        xg, wg = _gauss_lobatto(n)
        Dg = _lobatto_derivative(xg)
        ne = b.size - 1
        N = ne * (n - 1) + 1 + (self.n_inf - 1 if self.n_inf else 0)
        z = np.zeros(N, complex)
        W = np.zeros(N, complex)
        K = np.zeros((N, N), complex)
        Dm = np.zeros((N, N), complex)

        def zmap(r: float) -> complex:
            return r if r <= self.R0 + 1e-14 else self.R0 + ph * (r - self.R0)
        for e in range(ne):
            a, c = b[e], b[e + 1]
            h = 0.5 * (c - a)
            idx = e * (n - 1) + np.arange(n)
            scaled = a >= self.R0 - 1e-12
            f = ph if scaled else 1.0
            z[idx] = [zmap(a + h * (x + 1)) for x in xg]
            W[idx] += f * h * wg
            K[np.ix_(idx, idx)] += (0.5 / (h * f)) * (Dg.T * wg[None, :]) @ Dg
            Dm[np.ix_(idx, idx)] += wg[:, None] * Dg                      # int chi_i chi_j' (no scale factor)
        if self.n_inf:
            xi, wi = radau_laguerre(self.n_inf, self.alpha)
            Di = _lagrange_derivative(xi)
            idx = ne * (n - 1) + np.arange(self.n_inf)
            start = zmap(b[-1])
            z[idx] = start + ph * xi
            e2 = np.exp(2 * self.alpha * xi)                                # chi_j = l_j e^{-alpha (x - x_j)}
            W[idx] += ph * wi * e2
            G = Di - self.alpha * np.eye(self.n_inf)                       # chi_j'(x_k) e^{alpha (x_k - x_j)} = G[k, j]
            ex = np.exp(self.alpha * (xi[:, None] + xi[None, :]))
            K[np.ix_(idx, idx)] += (0.5 / ph) * ex * ((G.T * wi[None, :]) @ G)
            Dm[np.ix_(idx, idx)] += ex * (wi[:, None] * G)
        keep = np.arange(1, N) if self.n_inf else np.arange(1, N - 1)      # Dirichlet at 0 (and at r_max without irECS)
        s = 1.0 / np.sqrt(W[keep])
        self.z = z[keep]
        self.W = W[keep]
        self.n = keep.size
        self.T = (s[:, None] * K[np.ix_(keep, keep)]) * s[None, :]
        self.D = (s[:, None] * Dm[np.ix_(keep, keep)]) * s[None, :]
        self.inner = np.real(self.z) < self.R0 - 1e-12                   # the unscaled (physical) region
        nz = np.nonzero(np.abs(self.T) > 0)
        self.bandwidth = int(np.max(np.abs(nz[0] - nz[1]))) if nz[0].size else 0

    def band(self, M: np.ndarray) -> np.ndarray:
        """Full band storage B[i, j - i + w] of a matrix with half-width w = ``bandwidth``."""
        w, N = self.bandwidth, self.n
        B = np.zeros((N, 2 * w + 1), complex)
        for d in range(-w, w + 1):
            i = np.arange(max(0, -d), min(N, N - d))
            B[i, d + w] = M[i, i + d]
        return B


class ECSVelocityAtom:
    """One electron in a central potential, velocity gauge, linear polarization, on an :class:`ECSRadialBasis`."""

    E_init: Optional[complex]                                          # None when built with n_bound = 0
    phi_init: Optional[np.ndarray]

    def __init__(self, potential: Any = None, *, basis: ECSRadialBasis, l_max: int = 20, m: int = 0, l_init: int = 0,
                 n_bound: int = 4) -> None:
        from .potentials import Coulomb
        from .propagate import coupling_coefficients
        self.potential = potential if potential is not None else Coulomb(1.0)
        self.basis, self.m = basis, int(m)
        self.l_values = np.arange(abs(self.m), int(l_max) + 1)
        self.c = coupling_coefficients(int(l_max) + 1, self.m)[: len(self.l_values) - 1]
        z = basis.z
        self.V = np.array([self.potential.V(z) + l * (l + 1) / (2 * z**2) for l in self.l_values])
        self.H = [basis.T + np.diag(v) for v in self.V]
        self.P = [basis.D - (l + 1) * np.diag(1.0 / z) for l in self.l_values[:-1]]
        import scipy.sparse as sp
        self.Ps = [sp.csr_matrix(np.where(np.abs(P) > 0, P, 0)) for P in self.P]
        self.PTs = [sp.csr_matrix(np.where(np.abs(P.T) > 0, P.T, 0)) for P in self.P]
        self.l_init = int(l_init)
        self.n_bound = int(n_bound)                                      # the bound states kept
        self.bound: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.E_init, self.phi_init = None, None
        if int(n_bound) > 0:                                             # dense eigenproblems: skipped with n_bound = 0
            for l in range(abs(self.m), min(int(l_max), 3) + 1):
                E, vecs = self.eigenstates(l, k=max(int(n_bound) - l, 1))
                self.bound[l] = (E, vecs)
            E0, v0 = self.bound[self.l_init]
            self.E_init, self.phi_init = complex(E0[0]), v0[0]
        self.dVdz = self.potential.dVdr(z) if hasattr(self.potential, "dVdr") else None

    def eigenstates(self, l: int, k: int = 4) -> tuple[np.ndarray, np.ndarray]:
        """The k lowest bound states of H_l (complex symmetric), c-normalized (sum c^2 = 1) with real inner amplitudes."""
        H = self.H[l - abs(self.m)]
        E, V = np.linalg.eig(H)
        sel = np.flatnonzero((np.real(E) < 0) & (np.abs(np.imag(E)) < 1e-6))
        sel = sel[np.argsort(np.real(E[sel]))][: int(k)]
        out = []
        for j in sel:
            v = V[:, j] / np.sqrt(np.sum(V[:, j] ** 2))
            i = int(np.argmax(np.abs(v) * self.basis.inner))
            v = v * (np.abs(v[i]) / v[i])
            out.append(v)
        return E[sel], np.array(out)

    def spectrum(self, l: int) -> np.ndarray:
        """All eigenvalues of H_l (the rotated continuum lies on arg E = -2 theta)."""
        return np.linalg.eigvals(self.H[l - abs(self.m)])

    def _p_matvec(self, phi: np.ndarray) -> np.ndarray:
        """p_z phi = -i d/dz phi in the partial waves: (p phi)_l = i c_l P_l^T phi_{l+1}, (p phi)_{l+1} = -i c_l P_l phi_l."""
        out = np.zeros_like(phi)
        for i, (P, PT) in enumerate(zip(self.Ps, self.PTs)):
            out[i] += 1j * self.c[i] * (PT @ phi[i + 1])
            out[i + 1] += -1j * self.c[i] * (P @ phi[i])
        return out

    def _expv(self, phi: np.ndarray, coef: complex, m_max: int = 40, tol: float = 1e-12) -> np.ndarray:
        """exp(coef p_z) phi: :func:`~ultrafastq.numerics.propagators.arnoldi_expm` with A = p_z and tau = i coef (the
        a-posteriori estimate below ``tol`` |phi|; the substeps doubled where it does not converge within ``m_max``)."""
        from ..numerics.propagators import arnoldi_expm
        return arnoldi_expm(self._p_matvec, phi, 1j * coef, m_max=m_max, tol=tol)[0]

    def state_from_function(self, f: Callable[[np.ndarray], np.ndarray], l: int) -> np.ndarray:
        """Coefficients c_a = f(r_a) sqrt(W_a) of a reduced radial function f of the inner region in channel l (zero in
        the scaled region), as a full (channels, N) state."""
        bs = self.basis
        phi = np.zeros((len(self.l_values), bs.n), complex)
        r = np.real(bs.z)
        phi[l - abs(self.m)] = np.where(bs.inner, f(r) * np.sqrt(bs.W), 0.0)
        return phi

    def evolve_free(self, phi0: np.ndarray, duration: float, dt: float = 0.05, n_out: int = 20) -> dict[str, Any]:
        """Field-free propagation of ``phi0`` (the atomic Crank-Nicolson steps only); the inner norm at ``n_out`` times."""
        from .fedvr import _band_cn_sweep, _band_lu
        bs = self.basis
        n = int(np.ceil(float(duration) / float(dt)))
        h = float(duration) / n
        w = bs.bandwidth
        a = 0.5 * h                                                      # full steps: (1 + i h/2 H) phi+ = (1 - i h/2 H) phi
        Hb = np.array([bs.band(H) for H in self.H])
        LU = 1j * a * Hb
        LU[:, :, w] += 1.0
        for l in range(LU.shape[0]):
            _band_lu(LU[l], w)
        phi = np.array(phi0, complex)
        every = max(n // int(n_out), 1)
        t, norm = [], []
        for k in range(n):
            if k % every == 0:
                t.append(k * h)
                norm.append(float(np.sum(np.abs(phi[:, bs.inner]) ** 2)))
            _band_cn_sweep(phi, LU, Hb, a, w)
        return {"phi": phi, "t": np.array(t), "norm_inner": np.array(norm), "inner_norm_final": float(np.sum(np.abs(phi[:, bs.inner]) ** 2))}

    def run(self, pulse: Any, *, dt: float = 0.05, pts_per_cycle: int = 100, post_time: float = 0.0) -> dict[str, Any]:
        """Propagate the initial state through ``pulse`` (its ``vector_potential``; velocity gauge) and ``post_time``
        field-free; inner-region observables at the output times."""
        from .fedvr import _band_cn_sweep, _band_lu
        bs = self.basis
        omega = float(pulse.omega)
        n_t = int(round(pulse.n_cycles * pts_per_cycle))
        T_end = 2 * np.pi * pulse.n_cycles / omega + float(post_time)
        n_out = int(round(T_end / (2 * np.pi * pulse.n_cycles / omega) * n_t))
        t = np.linspace(0.0, T_end, n_out, endpoint=False)
        sample = t[1] - t[0]
        n_sub = int(np.ceil(sample / float(dt) - 1e-9))
        h = sample / n_sub
        w = bs.bandwidth
        a = 0.25 * h                                                     # half step h/2: (1 + i a H) phi+ = (1 - i a H) phi
        Hb = np.array([bs.band(H) for H in self.H])
        LU = 1j * a * Hb
        LU[:, :, w] += 1.0
        for l in range(LU.shape[0]):
            _band_lu(LU[l], w)
        if self.phi_init is None:
            raise ValueError("the atom was built with n_bound = 0: no initial state")
        phi = np.zeros((len(self.l_values), bs.n), complex)
        phi[self.l_init - abs(self.m)] = self.phi_init
        inner = bs.inner
        zr = np.real(bs.z)
        dV = np.real(self.dVdz) if self.dVdz is not None else None
        dip, acc, norm = np.empty(n_out), np.empty(n_out), np.empty(n_out)

        def expect_cos(f: np.ndarray) -> float:
            return float(2 * np.sum(self.c * np.real(np.sum(np.conj(phi[1:, inner]) * f[None, inner] * phi[:-1, inner], axis=1))))
        for k in range(n_out):
            dip[k] = expect_cos(zr)
            Ek = float(pulse.field(np.array([t[k]]))[0]) if t[k] <= pulse.tau else 0.0
            acc[k] = (-expect_cos(dV) - Ek) if dV is not None else np.nan
            norm[k] = float(np.sum(np.abs(phi[:, inner]) ** 2))
            for s in range(n_sub):
                ts = t[k] + (s + 0.5) * h
                _band_cn_sweep(phi, LU, Hb, a, w)
                A = float(pulse.vector_potential(np.array([ts]))[0])
                if A != 0.0:
                    phi = self._expv(phi, -1j * h * A)
                _band_cn_sweep(phi, LU, Hb, a, w)
        pops = {}
        for l, (E, vecs) in self.bound.items():
            pops[l] = [float(abs(np.sum(v * phi[l - abs(self.m)])) ** 2) for v in vecs]   # c-product projections
        return {"t": t, "dipole": dip, "acceleration": acc, "norm_inner": norm, "phi": phi, "dt": h, "populations": pops,
                "ground_population": pops[self.l_init][0], "inner_norm_final": float(np.sum(np.abs(phi[:, inner]) ** 2))}
