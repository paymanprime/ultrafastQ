# SPDX-License-Identifier: MIT
"""Batched 3D runs: many shots of one grid in one state, on numba or on JAX.

**Batching.**  The nodes of an ensemble level (or the shots of a quantum driver) share the grid, the potential and the
time grid of :class:`solver.TDSE3D`; only the field differs.  :func:`run_batch` propagates them together as one array
phi[s, l, j]: the atomic Crank-Nicolson sweeps run over all (shot, l) rows and the length-gauge pair rotations over all
(shot, radius) columns in one parallel kernel each, with the field of every shot.  The arithmetic of every shot is that
of :meth:`solver.TDSE3D.run`, so a batch reproduces the single runs to round-off (the check of the tests and of the
record).  ``media.tdse3d.TDSEAtom3D.response_batch`` uses it for the members of an intensity band.

**JAX** (:func:`run_batch_jax`, optional).  The same scheme in ``jax.numpy``: the Crank-Nicolson sweeps by
``jax.lax.linalg.tridiagonal_solve`` (the Numerov system (M + i a H) phi+ = (M - i a H) phi is tridiagonal), the pair
rotations by array updates, the steps of a sample by ``lax.fori_loop`` and the samples by ``lax.scan``, compiled once by
``jax.jit``.  It runs on whatever device JAX selects (CPU here; a GPU when one is installed).  Double precision is
switched on (``jax_enable_x64``) when the function is first called.  It agrees with the numba path to round-off; no GPU
timing is claimed (none was available).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence, cast

import numpy as np

from .propagate import HAVE_NUMBA, AtomicPropagator
from .states import radial_potential

if TYPE_CHECKING:
    from .solver import TDSE3D

__all__ = ["run_batch", "run_batch_jax", "JAX_AVAILABLE"]

try:
    import jax  # noqa: F401
    JAX_AVAILABLE = True
except Exception:                                                    # pragma: no cover
    JAX_AVAILABLE = False

try:                                                                 # the batched kernels need numba (an extra)
    import numba as _nb
    _NUMBA_OK = True
except ImportError:                                                  # pragma: no cover
    _NUMBA_OK = False

if HAVE_NUMBA and _NUMBA_OK:

    @_nb.njit(parallel=True, cache=True)  # type: ignore[untyped-decorator, unused-ignore]  # untyped without numba
    def _cn_sweep_batch(phi: np.ndarray, r_lo: np.ndarray, r_d: np.ndarray, r_up: np.ndarray,  # pragma: no cover - numba
                        a_lo: np.ndarray, cp: np.ndarray, inv_den: np.ndarray) -> None:
        S, L, N = phi.shape
        for q in _nb.prange(S * L):
            s, l = q // L, q % L
            d = np.empty(N, dtype=np.complex128)
            for j in range(N):
                v = r_d[l, j] * phi[s, l, j]
                if j > 0:
                    v += r_lo[l, j - 1] * phi[s, l, j - 1]
                if j < N - 1:
                    v += r_up[l, j] * phi[s, l, j + 1]
                d[j] = v
            d[0] = d[0] * inv_den[l, 0]
            for j in range(1, N):
                d[j] = (d[j] - a_lo[l, j - 1] * d[j - 1]) * inv_den[l, j]
            phi[s, l, N - 1] = d[N - 1]
            for j in range(N - 2, -1, -1):
                d[j] = d[j] - cp[l, j] * d[j + 1]
                phi[s, l, j] = d[j]

    @_nb.njit(parallel=True, cache=True)  # type: ignore[untyped-decorator, unused-ignore]
    def _angular_batch(phi: np.ndarray, r: np.ndarray, c: np.ndarray, E: np.ndarray, tau: float, start: int) -> None:  # pragma: no cover - numba
        S, L, N = phi.shape
        for q in _nb.prange(S * N):
            s, j = q // N, q % N
            for k in range(start, L - 1, 2):
                b = E[s] * r[j] * c[k] * tau
                cb, sb = np.cos(b), np.sin(b)
                x, y = phi[s, k, j], phi[s, k + 1, j]
                phi[s, k, j] = cb * x - 1j * sb * y
                phi[s, k + 1, j] = cb * y - 1j * sb * x


def _time_grid(pulse: Any, dt: float, pts_per_cycle: int) -> tuple[np.ndarray, int, float]:
    omega = float(pulse.omega) if float(pulse.omega) > 0 else 1.0
    n_t = int(round(pulse.n_cycles * pts_per_cycle))
    t = np.linspace(0.0, pulse.n_cycles * 2 * np.pi / omega, n_t, endpoint=False)
    sample = t[1] - t[0]
    n_sub = int(np.ceil(sample / float(dt) - 1e-9))
    return t, n_sub, sample / n_sub


def _check(solver: TDSE3D, pulses: Sequence[Any]) -> None:
    if solver.gauge != "length":
        raise NotImplementedError("batched runs are in the length gauge")
    first = (float(pulses[0].omega), float(pulses[0].n_cycles))
    if any((float(p.omega), float(p.n_cycles)) != first for p in pulses):
        raise ValueError("the shots of a batch share omega and the number of cycles (the time grid)")


def _expect_cos(solver: TDSE3D, phi: np.ndarray, f: np.ndarray) -> np.ndarray:
    """<cos(theta) f(r)> of every shot, phi[s, l, j]."""
    return cast(np.ndarray, 2 * np.sum(solver.c[None, :] * np.real(np.sum(np.conj(phi[:, 1:]) * f[None, None, :] * phi[:, :-1], axis=2)), axis=1)
                * solver.grid.dr)


def run_batch(solver: TDSE3D, pulses: Sequence[Any], *, dt: float = 0.05, pts_per_cycle: int = 200) -> list[dict[str, Any]]:
    """Propagate the shots ``pulses`` (same omega and number of cycles) together on the grid of ``solver`` (a length-gauge
    :class:`solver.TDSE3D`); returns one result per shot with the keys of :meth:`solver.TDSE3D.run` (no checkpoints)."""
    if not HAVE_NUMBA:                                                 # pragma: no cover
        return [solver.run(p, dt=dt, pts_per_cycle=pts_per_cycle) for p in pulses]
    pulses = list(pulses)
    _check(solver, pulses)
    t, n_sub, h = _time_grid(pulses[0], dt, pts_per_cycle)
    V_full = np.array([radial_potential(solver.grid, solver.potential, int(l)) + solver.V_abs for l in solver.l_values])
    ap = AtomicPropagator(solver.grid, V_full, solver.l_values, 0.5 * h, backend="numba")
    S, L, N = len(pulses), len(solver.l_values), solver.grid.n
    phi = np.zeros((S, L, N), complex)
    phi[:, solver.l_init - abs(solver.m)] = solver.phi_init
    r = solver.grid.r
    n_t = t.size
    dip, acc, norm = np.empty((S, n_t)), np.empty((S, n_t)), np.empty((S, n_t))
    for k in range(n_t):
        Ek = np.array([float(p.field(np.array([t[k]]))[0]) for p in pulses])
        dip[:, k] = _expect_cos(solver, phi, r)
        acc[:, k] = -_expect_cos(solver, phi, solver.dVdr) - Ek
        norm[:, k] = np.sum(np.abs(phi) ** 2, axis=(1, 2)) * solver.grid.dr
        for s in range(n_sub):
            ts = t[k] + (s + 0.5) * h
            Es = np.array([float(p.field(np.array([ts]))[0]) for p in pulses])
            _cn_sweep_batch(phi, ap.r_lo, ap.r_d, ap.r_up, ap.a_lo, ap.cp, ap.inv_den)
            _angular_batch(phi, r, solver.c, Es, 0.5 * h, 0)
            _angular_batch(phi, r, solver.c, Es, h, 1)
            _angular_batch(phi, r, solver.c, Es, 0.5 * h, 0)
            _cn_sweep_batch(phi, ap.r_lo, ap.r_d, ap.r_up, ap.a_lo, ap.cp, ap.inv_den)
    return [{"complete": True, "t": t, "dipole": dip[i], "acceleration": acc[i], "norm": norm[i], "phi": phi[i], "dt": h,
             **solver._final(phi[i])} for i in range(S)]


_JAX_RUN: Optional[Callable[..., Any]] = None


def _jax_runner() -> Callable[..., Any]:
    """The jitted propagation (built once; JAX caches its compilations by the shapes and the static arguments)."""
    global _JAX_RUN
    if _JAX_RUN is not None:
        return _JAX_RUN
    import jax
    import jax.numpy as jnp
    from jax import lax

    def run(phi0: Any, Ek: Any, Es: Any, LO: Any, DI: Any, UP: Any, RLO: Any, RDI: Any, RUP: Any, r: Any, c: Any, dV: Any,
            h: float, dr: float, n_sub: int, L: int) -> Any:                # arrays: JAX arrays
        ev = np.arange(0, L - 1, 2)
        od = np.arange(1, L - 1, 2)

        def cn(phi: Any) -> Any:
            rhs = RDI[None] * phi
            rhs = rhs.at[:, :, 1:].add(RLO[None] * phi[:, :, :-1])
            rhs = rhs.at[:, :, :-1].add(RUP[None] * phi[:, :, 1:])
            return lax.linalg.tridiagonal_solve(LO, DI, UP, rhs[..., None])[..., 0]

        def pairs(phi: Any, E: Any, tau: float, k: np.ndarray) -> Any:
            if k.size == 0:
                return phi
            b = E[:, None, None] * c[k][None, :, None] * r[None, None, :] * tau
            cb, sb = jnp.cos(b), jnp.sin(b)
            x, y = phi[:, k], phi[:, k + 1]
            phi = phi.at[:, k].set(cb * x - 1j * sb * y)
            return phi.at[:, k + 1].set(cb * y - 1j * sb * x)

        def expect(phi: Any, f: Any) -> Any:
            return 2 * jnp.sum(c[None, :] * jnp.real(jnp.sum(jnp.conj(phi[:, 1:]) * f[None, None, :] * phi[:, :-1], axis=2)), axis=1) * dr

        def sample_step(phi: Any, inp: tuple[Any, Any]) -> tuple[Any, tuple[Any, Any, Any]]:
            ek, es = inp
            obs = (expect(phi, r), -expect(phi, dV) - ek, jnp.sum(jnp.abs(phi) ** 2, axis=(1, 2)) * dr)

            def body(s: Any, ph: Any) -> Any:
                ph = cn(ph)
                ph = pairs(ph, es[s], 0.5 * h, ev)
                ph = pairs(ph, es[s], h, od)
                ph = pairs(ph, es[s], 0.5 * h, ev)
                return cn(ph)
            return lax.fori_loop(0, n_sub, body, phi), obs
        return lax.scan(sample_step, phi0, (Ek, Es))
    _JAX_RUN = jax.jit(run, static_argnames=("n_sub", "L"))
    return _JAX_RUN


def run_batch_jax(solver: TDSE3D, pulses: Sequence[Any], *, dt: float = 0.05, pts_per_cycle: int = 200,
                  device: Optional[str] = None) -> list[dict[str, Any]]:
    """:func:`run_batch` on JAX (module docstring); ``device`` a JAX platform name ("cpu", "gpu") or None for JAX's
    default.  The compiled propagation is reused by later calls with the same shapes."""
    if not JAX_AVAILABLE:                                              # pragma: no cover
        raise ImportError("JAX is an optional dependency: pip install jax")
    import jax
    jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call, unused-ignore]  # untyped in JAX itself
    import jax.numpy as jnp
    pulses = list(pulses)
    _check(solver, pulses)
    t, n_sub, h = _time_grid(pulses[0], dt, pts_per_cycle)
    g = solver.grid
    a = 0.25 * h                                                       # half step h/2: (M + i a H) phi+ = (M - i a H) phi
    lo, di, up, rlo, rdi, rup = ([] for _ in range(6))
    for l in solver.l_values:
        V = radial_potential(g, solver.potential, int(l)) + solver.V_abs
        Hl, Hd, Hu = g.hamiltonian_bands(V, int(l))
        Ml, Md, Mu = g.m_bands(int(l))
        lo.append(np.concatenate([[0.0], Ml + 1j * a * Hl]))
        di.append(Md + 1j * a * Hd)
        up.append(np.concatenate([Mu + 1j * a * Hu, [0.0]]))
        rlo.append(Ml - 1j * a * Hl)
        rdi.append(Md - 1j * a * Hd)
        rup.append(Mu - 1j * a * Hu)
    S, L, N = len(pulses), len(solver.l_values), g.n
    dev = jax.devices(device)[0] if device else jax.devices()[0]

    def put(x: np.ndarray) -> Any:
        return jax.device_put(jnp.asarray(x), dev)
    LO, DI, UP = (put(np.broadcast_to(np.array(x), (S, L, N)).copy()) for x in (lo, di, up))
    RLO, RDI, RUP = (put(np.array(x)) for x in (rlo, rdi, rup))
    Ek = np.array([[float(p.field(np.array([tk]))[0]) for p in pulses] for tk in t])
    Es = np.array([[[float(p.field(np.array([tk + (s + 0.5) * h]))[0]) for p in pulses] for s in range(n_sub)] for tk in t])
    phi0 = np.zeros((S, L, N), complex)
    phi0[:, solver.l_init - abs(solver.m)] = solver.phi_init
    phi, (dip, acc, nrm) = _jax_runner()(put(phi0), put(Ek), put(Es), LO, DI, UP, RLO, RDI, RUP, put(g.r), put(solver.c), put(solver.dVdr),
                                         float(h), float(g.dr), n_sub=int(n_sub), L=int(L))
    phi = np.asarray(phi)
    dip, acc, nrm = np.asarray(dip).T, np.asarray(acc).T, np.asarray(nrm).T
    return [{"complete": True, "t": t, "dipole": dip[i], "acceleration": acc[i], "norm": nrm[i], "phi": phi[i], "dt": h,
             "backend": f"jax:{dev.platform}", **solver._final(phi[i])} for i in range(S)]
