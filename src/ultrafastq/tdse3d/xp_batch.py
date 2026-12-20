# SPDX-License-Identifier: MIT
"""Batched 3D runs in any array namespace with the NumPy API: NumPy on the CPU, CuPy on a GPU.

:func:`run_batch_xp` is the scheme of :func:`batch.run_batch` (Strang splitting: the atomic Crank-Nicolson half step,
the length-gauge pair rotations even-odd-even, the atomic half step) written with array operations only, so the same
code runs on ``numpy`` and on ``cupy`` (or any module with the NumPy API: ``xp="cupy"`` or the module itself).

**The Crank-Nicolson sweeps** are tridiagonal solves with matrices that do not change in time.  A substitution sweep
(the Thomas algorithm of the numba path) is sequential in the radius; here they are solved by parallel cyclic
reduction: at stride s = 1, 2, 4, ... every equation eliminates its neighbours i - s and i + s, and after
ceil(log2 N) levels each equation holds one unknown.  The elimination factors of every level depend on the matrix
only, so they are computed once (:class:`PCRSolver`) and a solve is ceil(log2 N) shifted multiply-adds of the
right-hand side over all shots and partial waves at once, which is what a GPU does well.  Cyclic reduction is stable for
diagonally dominant matrices; the Numerov matrices M + i a H are, and the solver checks its own residual on a random
right-hand side when it is built (it refuses above 1e-12).

**Verification.** With ``xp=numpy`` the run agrees with the numba batch to round-off (the record
``tdse3d_kernels_and_fields``); with ``xp=cupy`` the same code runs on a GPU, where it agrees with the compiled
batch to 1e-13 in the dipole and 5e-12 in the acceleration and takes 0.8 (l_max 20) to 1.7 (l_max 60) times its speed
(the check ``reproduction_at_scale/gpu_batch_matches_the_compiled_batch``, an A100 against four threads)."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Sequence, Union

import numpy as np

from .batch import _check, _time_grid
from .states import radial_potential

if TYPE_CHECKING:
    from .solver import TDSE3D

__all__ = ["PCRSolver", "run_batch_xp", "array_namespace"]


def array_namespace(xp: Union[None, str, Any] = None) -> Any:
    """``None`` or "numpy": numpy; "cupy": cupy (an optional dependency); a module: itself."""
    if xp is None or xp == "numpy":
        return np
    if xp == "cupy":
        try:
            import cupy
        except ImportError as exc:                                     # pragma: no cover - no GPU here
            raise ImportError("xp='cupy' needs CuPy (pip install cupy-cuda12x) and a CUDA device") from exc
        return cupy
    if isinstance(xp, str):
        raise ValueError(f"unknown array namespace {xp!r} (numpy, cupy or a module)")
    return xp


class PCRSolver:
    """Solves of the fixed tridiagonal systems lo[l, i] x[i-1] + di[l, i] x[i] + up[l, i] x[i+1] = d[..., l, i] by parallel
    cyclic reduction (module docstring), batched over any leading axes of d.  ``lo[:, 0]`` and ``up[:, -1]`` are ignored."""

    def __init__(self, lo: np.ndarray, di: np.ndarray, up: np.ndarray, xp: Any = None) -> None:
        self.xp = array_namespace(xp)
        a = np.array(lo, complex)
        b = np.array(di, complex)
        c = np.array(up, complex)
        a[:, 0] = 0.0
        c[:, -1] = 0.0
        self.N = N = b.shape[-1]
        self.levels: list[tuple[int, Any, Any]] = []
        s = 1
        while s < N:
            alpha = np.zeros_like(b)
            gamma = np.zeros_like(b)
            alpha[:, s:] = -a[:, s:] / b[:, :-s]
            gamma[:, :-s] = -c[:, :-s] / b[:, s:]
            a_new = np.zeros_like(a)
            c_new = np.zeros_like(c)
            b_new = b.copy()
            a_new[:, s:] = alpha[:, s:] * a[:, :-s]
            b_new[:, s:] += alpha[:, s:] * c[:, :-s]
            c_new[:, :-s] = gamma[:, :-s] * c[:, s:]
            b_new[:, :-s] += gamma[:, :-s] * a[:, s:]
            self.levels.append((s, self.xp.asarray(alpha[:, s:]), self.xp.asarray(gamma[:, :-s])))
            a, b, c = a_new, b_new, c_new
            s *= 2
        self.inv_b = self.xp.asarray(1.0 / b)
        self._A = (np.array(lo, complex), np.array(di, complex), np.array(up, complex))
        self.residual = self._self_check()
        if not self.residual < 1e-12:
            raise ValueError(f"cyclic reduction is inaccurate for these matrices (residual {self.residual:.1e}): "
                             "they are not diagonally dominant enough")

    def solve(self, d: Any) -> Any:
        """x with A x = d, d of shape (..., L, N) in the solver's namespace (a new array)."""
        x = d
        for s, alpha, gamma in self.levels:
            y = x.copy()
            y[..., s:] += alpha * x[..., :-s]
            y[..., :-s] += gamma * x[..., s:]
            x = y
        return x * self.inv_b

    def _self_check(self) -> float:
        lo, di, up = self._A
        rng = np.random.default_rng(0)
        d = rng.normal(size=di.shape) + 1j * rng.normal(size=di.shape)
        x = np.asarray(_to_numpy(self.solve(self.xp.asarray(d))))
        r = di * x
        r[:, 1:] += lo[:, 1:] * x[:, :-1]
        r[:, :-1] += up[:, :-1] * x[:, 1:]
        return float(np.abs(r - d).max() / np.abs(d).max())


def _to_numpy(a: Any) -> np.ndarray:
    get = getattr(a, "get", None)                                       # cupy arrays
    return np.asarray(get() if callable(get) else a)


def run_batch_xp(solver: TDSE3D, pulses: Sequence[Any], *, dt: float = 0.05, pts_per_cycle: int = 200,
                 xp: Union[None, str, Any] = None) -> list[dict[str, Any]]:
    """:func:`batch.run_batch` in the array namespace ``xp`` (module docstring): the shots ``pulses`` (same omega and
    number of cycles) on the grid of the length-gauge ``solver``.  Returns one result per shot with the keys of
    :meth:`solver.TDSE3D.run` (no checkpoints) and ``backend``."""
    X = array_namespace(xp)
    pulses = list(pulses)
    _check(solver, pulses)
    t, n_sub, h = _time_grid(pulses[0], dt, pts_per_cycle)
    g = solver.grid
    a = 0.25 * h                                                       # the half step h/2: (M + i a H) phi+ = (M - i a H) phi
    L, N, S = len(solver.l_values), g.n, len(pulses)
    lo, di, up = (np.zeros((L, N), complex) for _ in range(3))
    rlo, rdi, rup = (np.zeros((L, N), complex) for _ in range(3))
    for i, l in enumerate(solver.l_values):
        V = radial_potential(g, solver.potential, int(l)) + solver.V_abs
        Hl, Hd, Hu = g.hamiltonian_bands(V, int(l))
        Ml, Md, Mu = g.m_bands(int(l))
        lo[i, 1:], di[i], up[i, :-1] = Ml + 1j * a * Hl, Md + 1j * a * Hd, Mu + 1j * a * Hu
        rlo[i, 1:], rdi[i], rup[i, :-1] = Ml - 1j * a * Hl, Md - 1j * a * Hd, Mu - 1j * a * Hu
    pcr = PCRSolver(lo, di, up, X)
    RLO, RDI, RUP = X.asarray(rlo), X.asarray(rdi), X.asarray(rup)
    r = X.asarray(g.r)
    c = np.asarray(solver.c, float)
    ev, od = np.arange(0, L - 1, 2), np.arange(1, L - 1, 2)
    c_ev, c_od = X.asarray(c[ev]), X.asarray(c[od])
    cX, dV = X.asarray(c), X.asarray(solver.dVdr)

    def cn(phi: Any) -> Any:
        rhs = RDI * phi
        rhs[..., 1:] += RLO[:, 1:] * phi[..., :-1]
        rhs[..., :-1] += RUP[:, :-1] * phi[..., 1:]
        return pcr.solve(rhs)

    def pairs(phi: Any, E: Any, tau: float, first: int, cc: Any) -> None:
        n = int(cc.shape[0])
        if n == 0:
            return
        b = (E[:, None, None] * tau) * cc[None, :, None] * r[None, None, :]
        cb, sb = X.cos(b), X.sin(b)
        x = phi[:, first:first + 2 * n:2].copy()
        y = phi[:, first + 1:first + 1 + 2 * n:2].copy()
        phi[:, first:first + 2 * n:2] = cb * x - 1j * sb * y
        phi[:, first + 1:first + 1 + 2 * n:2] = cb * y - 1j * sb * x

    def expect(phi: Any, f: Any) -> Any:
        inner = X.real(X.sum(X.conj(phi[:, 1:]) * f[None, None, :] * phi[:, :-1], axis=2))
        return 2 * X.sum(cX[None, :] * inner, axis=1) * g.dr

    phi = X.zeros((S, L, N), dtype=complex)
    phi[:, solver.l_init - abs(solver.m)] = X.asarray(solver.phi_init)
    Ek = np.array([[float(p.field(np.array([tk]))[0]) for p in pulses] for tk in t])
    n_t = t.size
    dip, acc, nrm = (np.empty((S, n_t)) for _ in range(3))
    for k in range(n_t):
        dip[:, k] = _to_numpy(expect(phi, r))
        acc[:, k] = -_to_numpy(expect(phi, dV)) - Ek[k]
        nrm[:, k] = _to_numpy(X.sum(X.abs(phi) ** 2, axis=(1, 2))) * g.dr
        for s in range(n_sub):
            ts = t[k] + (s + 0.5) * h
            Es = X.asarray(np.array([float(p.field(np.array([ts]))[0]) for p in pulses]))
            phi = cn(phi)
            pairs(phi, Es, 0.5 * h, 0, c_ev)
            pairs(phi, Es, h, 1, c_od)
            pairs(phi, Es, 0.5 * h, 0, c_ev)
            phi = cn(phi)
    phi_h = _to_numpy(phi)
    name = getattr(X, "__name__", str(X))
    return [{"complete": True, "t": t, "dipole": dip[i], "acceleration": acc[i], "norm": nrm[i], "phi": phi_h[i], "dt": h,
             "backend": f"xp:{name}", "pcr_residual": pcr.residual, **solver._final(phi_h[i])} for i in range(S)]


def default_namespace() -> Optional[str]:
    """"cupy" when CuPy and a CUDA device are present, else None (numpy)."""
    try:                                                               # pragma: no cover - no GPU here
        import cupy
        return "cupy" if cupy.cuda.runtime.getDeviceCount() > 0 else None
    except Exception:
        return None
