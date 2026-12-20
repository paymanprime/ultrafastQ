# SPDX-License-Identifier: MIT
"""Finite-element discrete-variable representation of the radial coordinate (first part).

The radial axis is cut into elements [r_e, r_e+1]; each carries the n Gauss-Lobatto points of its interval, and the basis
is the Lagrange polynomials on them, joined across element boundaries by bridge functions and normalized with the
Gauss-Lobatto weights (Rescigno and McCurdy, Phys. Rev. A 62, 032706 (2000)).  The basis is orthonormal to the
accuracy of the quadrature, potentials are diagonal (the DVR approximation), and the kinetic energy
T_ab = 1/2 int chi_a' chi_b' dr is exact for the polynomials: a symmetric band matrix of half-width n - 1.  The Dirichlet
conditions phi(0) = phi(r_max) = 0 drop the first and the last point.  Coefficients c_a = phi(r_a) sqrt(W_a), with
W_a the summed weight of point a; the norm is sum |c_a|^2.

Elements can be graded: small near the nucleus (the Coulomb singularity of the heavy model atoms) and large outside,
so that argon and xenon need a fraction of the points of the uniform Numerov grid.
"""
from __future__ import annotations

from typing import Any, Optional, Sequence, Union, cast

import numpy as np
from numpy.polynomial import legendre as _leg

__all__ = ["FEDVRGrid", "graded_elements", "fedvr_bound_states"]


def _real_roots(series: np.ndarray) -> np.ndarray:
    """The roots of a Legendre series whose roots are all real, sorted, as a real array. NumPy 2.5 returns the eigenvalues
    of every real non-symmetric matrix, hence every polynomial root, as complex even when their imaginary parts vanish;
    a nonzero imaginary part here would be a numerical failure, not a complex root, and is refused."""
    r = _leg.legroots(series)
    if np.iscomplexobj(r):
        worst = float(np.max(np.abs(r.imag))) if r.size else 0.0
        if worst > 1e-12:
            raise ArithmeticError(f"roots expected real came out complex (largest imaginary part {worst:.1e})")
        r = r.real
    return np.sort(r)


def _gauss_lobatto(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Lobatto points and weights on [-1, 1] (n points, endpoints included)."""
    c = np.zeros(n)
    c[-1] = 1.0                                                       # P_{n-1}
    inner = _real_roots(_leg.legder(c)) if n > 2 else np.array([])
    x = np.concatenate([[-1.0], inner, [1.0]])
    P = _leg.legval(x, c)
    w = 2.0 / (n * (n - 1) * P**2)
    return x, w


def _lobatto_derivative(x: np.ndarray) -> np.ndarray:
    """D[k, m] = d/dx L_m at x_k for the Lagrange polynomials on the Gauss-Lobatto points x."""
    n = x.size
    c = np.zeros(n)
    c[-1] = 1.0
    P = _leg.legval(x, c)
    D = np.zeros((n, n))
    for k in range(n):
        for m in range(n):
            if k != m:
                D[k, m] = P[k] / (P[m] * (x[k] - x[m]))
    D[0, 0] = -n * (n - 1) / 4.0
    D[-1, -1] = n * (n - 1) / 4.0
    return D


def graded_elements(r_max: float, *, inner: float = 2.0, h_inner: float = 0.2, h_outer: float = 2.0, growth: float = 1.3) -> np.ndarray:
    """Element boundaries: steps of h_inner up to ``inner``, then growing by ``growth`` up to h_outer, then uniform."""
    b = [0.0]
    while b[-1] < inner - 1e-12:
        b.append(min(inner, b[-1] + h_inner))
    h = h_inner
    while b[-1] < r_max - 1e-12:
        h = min(h_outer, h * growth)
        b.append(min(r_max, b[-1] + h))
    return np.asarray(b)


class FEDVRGrid:
    """The FE-DVR radial basis on the element boundaries ``bounds`` with ``order`` Gauss-Lobatto points per element."""

    def __init__(self, bounds: Union[Sequence[float], np.ndarray], order: int = 10) -> None:
        self.bounds = np.asarray(bounds, float)
        self.order = int(order)
        n, ne = self.order, self.bounds.size - 1
        x, w = _gauss_lobatto(n)
        D = _lobatto_derivative(x)
        N = ne * (n - 1) + 1
        r = np.zeros(N)
        W = np.zeros(N)
        K = np.zeros((N, n))                                           # upper band storage K[i, d] = K_full[i, i + d]
        for e in range(ne):
            a, b = self.bounds[e], self.bounds[e + 1]
            h = 0.5 * (b - a)
            idx = e * (n - 1) + np.arange(n)
            r[idx] = a + h * (x + 1)
            W[idx] += h * w
            Ke = 0.5 / h * (D.T * w[None, :]) @ D                       # 1/2 sum_k w_k D_km D_km' (2/(b-a))
            for i in range(n):
                for j in range(i, n):
                    K[idx[i], j - i] += Ke[i, j]
        keep = np.arange(1, N - 1)                                      # Dirichlet at 0 and r_max
        self.r = r[keep]
        self.W = W[keep]
        self.n = keep.size
        s = 1.0 / np.sqrt(W)
        T = np.zeros((self.n, n))
        for i_new, i in enumerate(keep):  # type: ignore[assignment]  # numpy ints (the stubs type i + d as float64)
            for d in range(n):
                j = i + d
                if j <= N - 2:
                    T[i_new, d] = K[i, d] * s[i] * s[j]
        self.T_upper = T                                                # T[i, d] = T_full[i, i + d], half-width n - 1
        self.bandwidth = n - 1

    def hamiltonian_dense(self, V_diag: np.ndarray) -> np.ndarray:
        """The full matrix T + diag(V) (for small grids and checks)."""
        H = np.diag(np.asarray(V_diag, complex))
        for d in range(self.bandwidth + 1):
            v = self.T_upper[: self.n - d, d]
            H[np.arange(self.n - d), np.arange(d, self.n)] += v
            if d:
                H[np.arange(d, self.n), np.arange(self.n - d)] += v
        return H

    def sparse_hamiltonian(self, V_diag: np.ndarray) -> Any:
        import scipy.sparse as sp
        diags, offs = [self.T_upper[:, 0] + np.asarray(V_diag)], [0]
        for d in range(1, self.bandwidth + 1):
            diags += [self.T_upper[: self.n - d, d], self.T_upper[: self.n - d, d]]
            offs += [d, -d]
        return sp.diags(diags, offs, format="csc")


def fedvr_bound_states(grid: FEDVRGrid, potential: Any, l: int, k: int = 1, sigma: Optional[float] = None) -> tuple[np.ndarray, np.ndarray]:
    """The k eigenstates of H_l nearest ``sigma`` (default: below the ground state): energies and coefficient vectors
    (orthonormal, sum |c|^2 = 1, sign fixed).  The default ``sigma`` is -1.2 times the potential's ionization
    potential, so for a single-active-electron potential such as Tong-Lin's the states found are the valence shell and
    those above it, not the deeper levels the model potential also binds: for argon (l = 1) -0.5797 (3p), -0.1047,
    -0.0475 by default, while ``sigma=-20`` finds a core-like level at -8.66 below them."""
    from scipy.sparse.linalg import eigsh
    V = potential.V(grid.r) + l * (l + 1) / (2 * grid.r**2)
    H = grid.sparse_hamiltonian(V)
    if sigma is None:
        sigma = -1.2 * float(getattr(potential, "ionization_potential", 0.5) or 0.5)
    vals, vecs = eigsh(H, k=int(k), sigma=float(sigma), which="LM", tol=1e-14,
                       v0=np.random.default_rng(0).standard_normal(H.shape[0]))  # a fixed start vector: without one ARPACK draws a random start, and the result repeats only to round-off
    o = np.argsort(vals)
    vals, vecs = vals[o], vecs[:, o].T
    vecs = np.array([v / np.linalg.norm(v) * np.sign(v[np.argmax(np.abs(v))]) for v in vecs])
    return vals, vecs


# ---------------------------------------------------------------------------------------------------- propagation
try:
    import numba as _nb

    @_nb.njit(cache=True)  # type: ignore[untyped-decorator, unused-ignore]  # untyped without numba
    def _band_lu(A: np.ndarray, w: int) -> None:  # pragma: no cover - numba
        """In-place LU of a band matrix without pivoting; A[i, j - i + w] = A_full[i, j] for |j - i| <= w."""
        N = A.shape[0]
        for k in range(N):
            piv = A[k, w]
            for i in range(k + 1, min(N, k + w + 1)):
                lik = A[i, k - i + w] / piv
                A[i, k - i + w] = lik
                for j in range(k + 1, min(N, k + w + 1)):
                    A[i, j - i + w] -= lik * A[k, j - k + w]

    @_nb.njit(parallel=True, cache=True)  # type: ignore[untyped-decorator, unused-ignore]
    def _band_cn_sweep(phi: np.ndarray, LU: np.ndarray, Hb: np.ndarray, a: float, w: int) -> None:  # pragma: no cover - numba
        """phi_l <- (I + i a H_l)^-1 (I - i a H_l) phi_l for every l, with the LU of (I + i a H_l) precomputed and H_l in
        full band storage Hb[l, i, j - i + w]."""
        L, N = phi.shape
        for l in _nb.prange(L):
            y = np.empty(N, np.complex128)
            for i in range(N):
                v = phi[l, i]
                for j in range(max(0, i - w), min(N, i + w + 1)):
                    v -= 1j * a * Hb[l, i, j - i + w] * phi[l, j]
                y[i] = v
            for i in range(N):                                   # L y = rhs (unit lower)
                v = y[i]
                for j in range(max(0, i - w), i):
                    v -= LU[l, i, j - i + w] * y[j]
                y[i] = v
            for i in range(N - 1, -1, -1):                       # U x = y
                v = y[i]
                for j in range(i + 1, min(N, i + w + 1)):
                    v -= LU[l, i, j - i + w] * y[j]
                y[i] = v / LU[l, i, w]
            for i in range(N):
                phi[l, i] = y[i]
    _HAVE_NB = True
except Exception:  # pragma: no cover
    _HAVE_NB = False


class FEDVRAtomicPropagator:
    """Crank-Nicolson half steps exp(-i H_l dt/2) on the FE-DVR basis for all l (length gauge), LU precomputed."""

    def __init__(self, grid: FEDVRGrid, V_full: np.ndarray, dt_half: float) -> None:
        if not _HAVE_NB:
            raise RuntimeError("the FE-DVR propagator needs numba")
        a = 0.5 * dt_half
        w, N, L = grid.bandwidth, grid.n, V_full.shape[0]
        Hb = np.zeros((L, N, 2 * w + 1), complex)
        for d in range(w + 1):
            v = grid.T_upper[: N - d, d]
            Hb[:, np.arange(N - d), w + d] += v[None, :]
            if d:                                                   # the diagonal once (it was added twice before)
                Hb[:, np.arange(d, N), w - d] += v[None, :]
        Hb[:, :, w] += V_full
        LU = np.zeros_like(Hb)
        LU[:] = 1j * a * Hb
        LU[:, :, w] += 1.0
        for l in range(L):
            _band_lu(LU[l], w)
        self.Hb, self.LU, self.a, self.w = Hb, LU, a, w

    def __call__(self, phi: np.ndarray) -> None:
        _band_cn_sweep(phi, self.LU, self.Hb, self.a, self.w)


class TDSE3DFEDVR:
    """The 3D solver on the FE-DVR radial basis (length gauge; first part), with the observables of
    :class:`solver.TDSE3D` (coefficients c_a = phi(r_a) sqrt(W_a): no radial weight in the sums)."""

    def __init__(self, potential: Any = None, *, l_max: int = 60, bounds: Optional[Union[Sequence[float], np.ndarray]] = None, order: int = 10,
                 r_abs: float = 100.0, width: float = 100.0, imag_ampl: float = 100.0, m: int = 0, n_bound: int = 8, l_bound: int = 7) -> None:
        from .potentials import Coulomb
        from .propagate import coupling_coefficients
        self.potential = potential if potential is not None else Coulomb(1.0)
        self.m = int(m)
        self.l_values = np.arange(abs(self.m), int(l_max) + 1)
        if bounds is None:
            bounds = graded_elements(float(r_abs) + float(width), inner=2.0, h_inner=0.2, h_outer=2.0)
        self.grid = FEDVRGrid(bounds, order)
        self.r_abs, self.width, self.imag_ampl = float(r_abs), float(width), float(imag_ampl)
        self.c = coupling_coefficients(int(l_max) + 1, self.m)[: len(self.l_values) - 1]
        r = self.grid.r
        x = np.clip((r - self.r_abs) / self.width, 0.0, None)
        self.V_abs = -1j * self.imag_ampl * x**16 * (r > self.r_abs)
        valence: Any = getattr(self.potential, "valence", None)
        self.sae = valence is not None
        ip = float(self.potential.ionization_potential)
        self.l_init = int(valence[1]) if self.sae else 0
        if self.l_init < abs(self.m):
            raise ValueError(f"the initial l = {self.l_init} does not support m = {self.m}")
        E, vec = fedvr_bound_states(self.grid, self.potential, self.l_init, k=1, sigma=-ip if self.sae else -1.2 * ip)
        self.E_init, self.phi_init = float(E[0]), vec[0]
        self.n_bound, self.l_bound = int(n_bound), int(l_bound)         # the bound states kept
        self.bound: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for l in range(abs(self.m), min(int(l_bound), int(l_max)) + 1):
            k = int(n_bound) - l
            if k >= 1:
                self.bound[l] = fedvr_bound_states(self.grid, self.potential, l, k=k, sigma=-1.02 * ip)
        self.dVdr = self.potential.dVdr(r)

    def _expect_cos(self, phi: np.ndarray, f: np.ndarray) -> float:
        return float(2 * np.sum(self.c * np.real(np.sum(np.conj(phi[1:]) * f[None, :] * phi[:-1], axis=1))))

    def surface_weights(self, R: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The full-grid indices of the element that contains R strictly inside, and the Lagrange weights u, u' with
        phi(R) = sum_j u_j phi(r_j) and phi'(R) = sum_j u'_j phi(r_j) on that element's Gauss-Lobatto nodes (exact within
        the element's polynomial space; an element boundary is avoided, where the derivative jumps)."""
        g = self.grid
        b = g.bounds
        e = int(np.searchsorted(b, R) - 1)
        if e < 0 or e >= b.size - 1 or not (b[e] < R < b[e + 1]):
            raise ValueError("the surface must lie strictly inside an element of the grid")
        x, _ = _gauss_lobatto(g.order)
        h = 0.5 * (b[e + 1] - b[e])
        xr = (R - b[e]) / h - 1.0
        n = x.size
        u = np.ones(n)
        up = np.zeros(n)
        for j in range(n):
            others = [k for k in range(n) if k != j]
            den = np.prod([x[j] - x[k] for k in others])
            u[j] = np.prod([xr - x[k] for k in others]) / den
            up[j] = sum(np.prod([xr - x[k] for k in others if k != i]) for i in others) / den
        idx = e * (n - 1) + np.arange(n) - 1                         # kept indices (the Dirichlet point r = 0 is removed)
        return idx, u, up / h

    def run(self, pulse: Any, *, dt: float = 0.05, pts_per_cycle: int = 200, record_ground: bool = False,
            surface: Optional[float] = None, post_time: float = 0.0, stop_after: Optional[int] = None,
            resume: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        """Propagate through ``pulse`` (length gauge). ``surface=R`` records phi_l(R), d phi_l/dr(R) and A at every step
        for the length-gauge tSURFF (:func:`tsurff.tsurff_spectrum`); R must lie inside an element and before the
        absorber. ``post_time`` continues field-free so that slow electrons pass R.

        Checkpointed segments: ``stop_after=k`` stops after the steps of k output
        samples (k x the steps per sample, through the pulse and then through the field-free continuation) and returns a
        checkpoint (``"complete": False``: the state, the position, the records so far); ``resume=checkpoint`` continues
        it with the same arguments. A run split into segments gives the uninterrupted run's result exactly.
        :func:`tdse3d.checkpoint.save_checkpoint` writes one atomically.

        ``partial_wave_tail`` of the result is the diagnostic of the angular cutoff: the largest population, over the
        output samples, of the highest tenth of the partial waves (from ``l_from`` on), and with a surface the share
        of the time-integrated |phi_l(R)|^2 that these waves carry.  Both fall as l_max grows when the cutoff is
        adequate; a spectrum read at a surface R holds momenta up to about l_max / R. (the photoelectron and bunching runs of 2026-10-10: the strong 3D shots of the photoelectron and bunching runs
        needed one to several days on one core and were lost to the wall-time limit with nothing kept.)"""
        from .propagate import length_gauge_step
        omega = float(pulse.omega) if pulse.omega > 0 else 1.0
        T = 2 * np.pi / omega
        n_t = int(round(pulse.n_cycles * pts_per_cycle))
        t = np.linspace(0.0, pulse.n_cycles * T, n_t, endpoint=False)
        sample = t[1] - t[0]
        n_sub = int(np.ceil(sample / float(dt) - 1e-9))
        h = sample / n_sub
        r = self.grid.r
        V_full = np.array([self.potential.V(r) + l * (l + 1) / (2 * r**2) + self.V_abs for l in self.l_values])
        ap = FEDVRAtomicPropagator(self.grid, V_full, 0.5 * h)
        i0 = self.l_init - abs(self.m)
        n_post = int(np.ceil(post_time / h)) if (surface is not None and post_time > 0) else 0
        if resume is None:
            phi = np.zeros((len(self.l_values), self.grid.n), complex)
            phi[i0] = self.phi_init
            dip, acc, norm = np.empty(n_t), np.empty(n_t), np.empty(n_t)
            ground_t = np.empty(n_t) if record_ground else None
            k_start, p_start = 0, 0
            tail = 0.0
        else:
            tail = float(resume.get("partial_wave_tail", 0.0))
            phi = np.array(resume["phi"], complex)
            dip, acc, norm = (np.array(resume[x], float) for x in ("dipole", "acceleration", "norm"))
            if dip.size != n_t or abs(float(resume["dt"]) - h) > 1e-15 or int(resume.get("n_post", 0)) != n_post:
                raise ValueError("the checkpoint belongs to a different time grid")
            k_start, p_start = int(resume["next_sample"]), int(resume.get("post_done", 0))
            ground_t = None
            if record_ground:
                if resume.get("ground_population_t") is None:
                    raise ValueError("the checkpoint was made without record_ground")
                ground_t = np.array(resume["ground_population_t"], float)
        n_top = max(1, len(self.l_values) // 10)                               # the highest tenth of the partial waves
        budget = None if stop_after is None else int(stop_after) * n_sub        # propagation steps of this call
        steps = 0
        srf: Optional[dict[str, Any]] = None
        if surface is not None:
            if float(surface) >= self.r_abs:
                raise ValueError("the surface must lie before the absorber")
            sidx, su, sdu = self.surface_weights(float(surface))
            valid = sidx >= 0
            sq = np.where(valid, 1.0 / np.sqrt(self.grid.W[np.clip(sidx, 0, None)]), 0.0)
            if resume is not None and resume.get("surface") is not None:      # continue the record of a checkpoint
                rs = resume["surface"]
                srf = {"R": float(rs["R"]), "t": list(np.asarray(rs["t"], float)), "phi": list(np.asarray(rs["phi"], complex)),
                       "dphi": list(np.asarray(rs["dphi"], complex)), "A": list(np.asarray(rs["A"], float))}
            else:
                srf = {"R": float(surface), "t": [], "phi": [], "dphi": [], "A": []}

            def rec(tt: float, Avec: Optional[float] = None) -> None:
                vals = np.where(valid[None, :], phi[:, np.clip(sidx, 0, None)], 0.0) * sq[None, :]   # phi(r_j) = c_j / sqrt(W_j)
                srf["t"].append(tt)
                srf["phi"].append(vals @ su)
                srf["dphi"].append(vals @ sdu)
                srf["A"].append(float(pulse.vector_potential(np.array([tt]))[0]) if Avec is None else Avec)
            if resume is None or resume.get("surface") is None:
                rec(0.0)

        def checkpoint(k: int, p: int) -> dict[str, Any]:
            ck: dict[str, Any] = {"complete": False, "next_sample": int(k), "post_done": int(p), "n_post": n_post, "phi": phi, "dipole": dip,
                  "acceleration": acc, "norm": norm, "dt": h, "t": t, "gauge": "length",
                  "ground_population_t": ground_t, "surface": None, "partial_wave_tail": tail}
            if srf is not None:
                ck["surface"] = {"R": srf["R"], "t": np.array(srf["t"], float), "phi": np.array(srf["phi"], complex),
                                 "dphi": np.array(srf["dphi"], complex), "A": np.array(srf["A"], float)}
            return ck
        for k in range(k_start, n_t):
            if budget is not None and steps >= budget:
                return checkpoint(k, 0)
            dip[k] = self._expect_cos(phi, r)
            acc[k] = -self._expect_cos(phi, self.dVdr) - float(pulse.field(np.array([t[k]]))[0])
            norm[k] = float(np.sum(np.abs(phi) ** 2))
            tail = max(tail, float(np.sum(np.abs(phi[-n_top:]) ** 2)))
            if record_ground:
                cast(np.ndarray, ground_t)[k] = float(abs(np.vdot(self.phi_init, phi[i0])) ** 2)
            for s in range(n_sub):
                ts = t[k] + (s + 0.5) * h
                ap(phi)
                length_gauge_step(phi, r, self.c, float(pulse.field(np.array([ts]))[0]), h)
                ap(phi)
                if srf is not None:
                    rec(t[k] + (s + 1) * h)
            steps += n_sub
        if n_post:                                              # field-free continuation (the length-gauge field is zero)
            t_end = t[n_t - 1] + n_sub * h                      # the last recorded time of the pulse
            A_end = float(pulse.vector_potential(np.array([t_end]))[0])
            for s in range(p_start, n_post):
                if budget is not None and steps >= budget:
                    return checkpoint(n_t, s)
                ap(phi)
                ap(phi)
                rec(t_end + (s + 1) * h, A_end)
                steps += 1
        p_ground = float(abs(np.vdot(self.phi_init, phi[i0])) ** 2)
        p_bound, per_l = 0.0, {}
        for l, (E, vecs) in self.bound.items():
            vecs = vecs[E < 0]
            per_l[l] = float(np.sum(np.abs(vecs.conj() @ phi[l - abs(self.m)]) ** 2))
            p_bound += per_l[l]
        inside = float(np.sum(np.abs(phi[:, r < 20.0]) ** 2))
        out = {"complete": True, "t": t, "dipole": dip, "acceleration": acc, "norm": norm, "phi": phi, "dt": h,
               "ground_population": p_ground, "bound_population": p_bound, "bound_population_per_l": per_l,
               "ground_state_depletion": 1 - p_ground, "ionization_fraction": 1 - p_bound, "ionization_r20": 1 - inside,
               "norm_inside_r20": inside, "norm_final": float(np.sum(np.abs(phi) ** 2)),
               "partial_wave_tail": {"l_from": int(self.l_values[-n_top]), "largest_population": tail}}
        if record_ground:
            out["ground_population_t"] = ground_t
        if srf is not None:
            w_l = np.sum(np.abs(np.array(srf["phi"])) ** 2, axis=0)
            out["partial_wave_tail"]["surface_share"] = float(np.sum(w_l[-n_top:]) / np.sum(w_l)) if np.sum(w_l) > 0 else 0.0
            out["surface_record"] = {"R": srf["R"], "t": np.array(srf["t"]), "phi": np.array(srf["phi"]), "dphi": np.array(srf["dphi"]),
                                     "A": np.array(srf["A"]), "m": self.m, "l_values": self.l_values.copy(), "c": self.c.copy(), "dt": h,
                                     "gauge": "length"}
        return out
