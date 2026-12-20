# SPDX-License-Identifier: MIT
"""Backpropagation of a photoelectron wave packet along classical trajectories: tunnel exits and the attoclock.

Ni, Saalmann and Rost (Phys. Rev. Lett. 117, 023002 (2016); Phys. Rev. A 97, 013426 (2018)) read the tunnel exit off
the ionized wave packet itself: after the pulse the packet psi = R exp(iS) becomes the phase-space density
R^2 delta(p - grad S) (the local momentum), every point is propagated backward in time with the classical equations of
the same Hamiltonian (laser plus Coulomb), and a trajectory has tunnelled at the time tau where its velocity along the
instantaneous field vanishes,

    v(tau) . F(tau) = 0          (the velocity criterion; PRL Eq. 2, PRA Eq. 7),

the border between the classically forbidden and allowed motion.  A trajectory can meet the criterion several times;
the event closest to the ion is the exit (PRA: gamma(t_gamma) = {gamma(t_j) | min_j r_j}), and over-barrier
trajectories that circle the nucleus are discarded.  The distribution of tau, weighted with R^2, is the exit-time
distribution; Ni et al. found its mean at the field maximum for hydrogen at small intensities (zero delay; 2D model,
2-cycle circular 800 nm pulses).  Sainadh et al. (Nature 568, 75 (2019); 770 nm, 6 fs, ellipticity 0.84,
1.65-3.9e14 W/cm^2) reached the same conclusion from the attoclock of atomic hydrogen: the measured offsets agree with the
3D TDSE, whose short-range (Yukawa) counterpart has no offset (< 0.25 deg, 7.13 as per degree), an upper limit of 1.8 as
on a tunnelling delay.  The position criteria of Ni et al. (PRA Table I, e.g. |r| = I_p/F) are not implemented.

**Equations** (atomic units, electron charge -1, length gauge): dr/dt = v, dv/dt = -F(t) - (dV/dr) r^, and the vector
potential is carried along, dA/dt = -F, from its value after the pulse (zero by default), so that every exit also gives
the momentum it would end with without the ion, p_drift = v(tau) - A(tau) (exact for V = 0).  Integration: Dormand and
Prince's 5(4) pair with per-trajectory adaptive steps (all trajectories advanced together in NumPy), steps capped by
``max_step``; an exit inside a step is located on the cubic Hermite interpolant of the velocity by bisection and
polished by Newton's method on direct sub-steps from the step's start, so it is exact up to the integrator's tolerance.

**Attoclock.**  After the pulse a trajectory in the pure Coulomb tail -Z/r keeps its energy E, angular momentum
L = r x v and Runge-Lenz vector a = v x L - Z r^, and its asymptotic momentum is (Kepler; Ni et al. PRA 97, Eq. 12)

    p_inf = k [k (L x a) - Z a] / (k^2 L^2 + Z^2),     k = sqrt(2E)

(:func:`asymptotic_momentum`; bound trajectories, E <= 0, give nan).  The offset angle of a trajectory is the signed
angle in the polarization plane from p_drift to p_inf, positive in the rotation sense of the field: zero without the
ion, the Coulomb part of the attoclock angle with it.  :func:`attoclock_analysis` gives the exit-time distribution, its
mean against the field maximum (the delay), the angles of the final momenta from -A(t_peak) (the zero-delay,
zero-velocity reference), and tau_fit = <tau> - <theta>/omega (Ni et al. PRA 97, Eqs. 13 and D3: the delay the angles
imply, against t_peak).

**Initial conditions.**  :func:`wavefunction_sample` turns a state of :class:`~ultrafastq.tdse3d.polarized.PolarizedAtom`
into the weighted sample (positions, local momenta Im(grad psi / psi), |psi|^2 dV) beyond a radius r_c (Ni et al.
remove the bound part by r > r_c = 12 a.u.); :func:`spectrum_trajectories` turns a momentum amplitude b(k) of a
field-free packet (e.g. tSURFF) into positions by stationary phase, r(t) = k (t - t_0) + d - grad_k arg b(k).

**Closed-form checks** (tests): trajectories propagated forward from known exits (zero velocity along the field) are
backpropagated to the same exit times and points within the integrator tolerance, with and without the Coulomb force;
without it every offset angle vanishes, and zero-velocity exits symmetric about the field maximum give zero delay;
the Kepler momentum is the long-time limit of the velocity (approached as 1/T); the local momentum of a sum of partial
waves equals central differences of psi.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional, Union

import numpy as np
import numpy.typing as npt

__all__ = ["ExitResult", "propagate", "backpropagate", "asymptotic_momentum", "vector_potential_from_field",
           "field_peak_time", "rotation_sense", "offset_angle", "exit_time_distribution", "attoclock_analysis",
           "wavefunction_sample", "spectrum_trajectories", "AU_TIME_AS"]

#: the atomic unit of time in attoseconds (CODATA 2018: 2.4188843265857e-17 s)
AU_TIME_AS = 24.188843265857

FieldFunction = Callable[[np.ndarray], np.ndarray]

# Dormand-Prince 5(4) (Dormand and Prince, J. Comput. Appl. Math. 6, 19 (1980))
_C = (0.0, 1.0 / 5.0, 3.0 / 10.0, 4.0 / 5.0, 8.0 / 9.0, 1.0, 1.0)
_A = ((),
      (1.0 / 5.0,),
      (3.0 / 40.0, 9.0 / 40.0),
      (44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0),
      (19372.0 / 6561.0, -25360.0 / 2187.0, 64448.0 / 6561.0, -212.0 / 729.0),
      (9017.0 / 3168.0, -355.0 / 33.0, 46732.0 / 5247.0, 49.0 / 176.0, -5103.0 / 18656.0))
_B = (35.0 / 384.0, 0.0, 500.0 / 1113.0, 125.0 / 192.0, -2187.0 / 6784.0, 11.0 / 84.0)
_E = (71.0 / 57600.0, 0.0, -71.0 / 16695.0, 71.0 / 1920.0, -17253.0 / 339200.0, 22.0 / 525.0, -1.0 / 40.0)


def _as_field(field: Any) -> FieldFunction:
    """A function t (n,) -> F (n, 3) from a callable or an object with ``field_vector`` (``PolarizedPulse``)."""
    fn: Callable[[np.ndarray], Any] = field.field_vector if hasattr(field, "field_vector") else field
    if not callable(fn):
        raise TypeError("field must be callable or have a field_vector method")

    def F(t: np.ndarray) -> np.ndarray:
        out = np.asarray(fn(np.asarray(t, float)), float)
        if out.shape[-1] == 2:
            out = np.concatenate([out, np.zeros(out.shape[:-1] + (1,))], axis=-1)
        return out.reshape(np.shape(t) + (3,))
    return F


class _Dynamics:
    """The right-hand side of (r, v, A) under the field and the central potential."""

    def __init__(self, field: Any, charge: float, potential: Any) -> None:
        self.F = _as_field(field)
        self.charge = float(charge)
        self.potential = potential

    def acceleration_potential(self, r: np.ndarray) -> np.ndarray:
        rr = np.sqrt(np.sum(r * r, axis=1))
        rs = np.maximum(rr, 1e-300)
        if self.potential is None:
            if self.charge == 0.0:
                return np.zeros_like(r)
            return np.asarray(-self.charge * r / (rs**3)[:, None], float)
        dV = np.asarray(self.potential.dVdr(rs), float)
        return np.asarray(-(dV / rs)[:, None] * r, float)

    def energy(self, r: np.ndarray, v: np.ndarray) -> np.ndarray:
        rr = np.maximum(np.sqrt(np.sum(r * r, axis=1)), 1e-300)
        V = -self.charge / rr if self.potential is None else np.asarray(self.potential.V(rr), float)
        return np.asarray(0.5 * np.sum(v * v, axis=1) + V, float)

    def __call__(self, t: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        F = self.F(t)
        dy = np.empty_like(y)
        dy[:, 0:3] = y[:, 3:6]
        dy[:, 3:6] = -F + self.acceleration_potential(y[:, 0:3])
        dy[:, 6:9] = -F
        return dy, F


def _dopri_step(f: _Dynamics, t: np.ndarray, y: np.ndarray, h: np.ndarray, k1: np.ndarray,
                with_error: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """One Dormand-Prince step for every row: the fifth-order state, its derivative and field at t + h (FSAL) and the
    scaled error estimate's raw vector."""
    hc = h[:, None]
    ks = [k1]
    for i in range(1, 6):
        yi = y + hc * sum(a * k for a, k in zip(_A[i], ks))
        ki, _ = f(t + _C[i] * h, yi)
        ks.append(ki)
    y5 = y + hc * sum(b * k for b, k in zip(_B, ks))
    k7, F7 = f(t + h, y5)
    if not with_error:
        return y5, k7, F7, np.zeros_like(y5)
    ks.append(k7)
    err = hc * sum(e * k for e, k in zip(_E, ks))
    return y5, k7, F7, err


def _hermite(y0: np.ndarray, y1: np.ndarray, k0: np.ndarray, k1: np.ndarray, h: np.ndarray, th: np.ndarray) -> np.ndarray:
    """The cubic Hermite interpolant at the fractions ``th`` of the steps (rows) from the values and derivatives at
    both ends."""
    s = th[:, None]
    h00 = 2 * s**3 - 3 * s**2 + 1
    h10 = s**3 - 2 * s**2 + s
    h01 = -2 * s**3 + 3 * s**2
    h11 = s**3 - s**2
    hc = h[:, None]
    return np.asarray(h00 * y0 + h10 * hc * k0 + h01 * y1 + h11 * hc * k1, float)


def _locate(f: _Dynamics, t0: np.ndarray, y0: np.ndarray, y1: np.ndarray, k0: np.ndarray, k1: np.ndarray,
            h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The zero of g = v.F inside the steps (rows) that bracket one: 16 bisections on the Hermite interpolant of v
    (from v and dv/dt at both ends), then Newton's method on direct sub-steps from the step's start (quadratic
    convergence from 1.5e-5 of the step).  Returns the times, states and fields there."""
    lo = np.zeros(t0.size)
    hi = np.ones(t0.size)
    v0, v1, a0, a1 = y0[:, 3:6], y1[:, 3:6], k0[:, 3:6], k1[:, 3:6]
    g_lo = np.sum(v0 * f.F(t0), axis=1)
    for _ in range(16):
        mid = 0.5 * (lo + hi)
        gm = np.sum(_hermite(v0, v1, a0, a1, h, mid) * f.F(t0 + mid * h), axis=1)
        left = np.sign(gm) == np.sign(g_lo)
        lo = np.where(left, mid, lo)
        g_lo = np.where(left, gm, g_lo)
        hi = np.where(left, hi, mid)
    ts = t0 + 0.5 * (lo + hi) * h
    for _ in range(3):                                              # Newton on the integrated trajectory
        ys, ky, Fs, _ = _dopri_step(f, t0, y0, ts - t0, k0, with_error=False)
        g = np.sum(ys[:, 3:6] * Fs, axis=1)
        dt = 1e-5 * np.maximum(1.0, np.abs(ts))
        dF = (f.F(ts + dt) - f.F(ts - dt)) / (2 * dt)[:, None]
        dg = np.sum(ky[:, 3:6] * Fs, axis=1) + np.sum(ys[:, 3:6] * dF, axis=1)
        step = np.where(np.abs(dg) > 0, g / np.where(np.abs(dg) > 0, dg, 1.0), 0.0)
        step = np.clip(step, -np.abs(h), np.abs(h))
        ts = ts - step
    ys, _, Fs, _ = _dopri_step(f, t0, y0, ts - t0, k0, with_error=False)
    return ts, ys, Fs


def _integrate(f: _Dynamics, y0: np.ndarray, t_from: float, t_to: float, *, rtol: float, atol: float, max_step: float,
               first_step: float, events: bool, select: str, r_min: float,
               max_iterations: int) -> dict[str, np.ndarray]:
    n = y0.shape[0]
    direction = 1.0 if t_to >= t_from else -1.0
    t = np.full(n, float(t_from))
    y = np.array(y0, float)
    h = np.full(n, direction * min(float(first_step), float(max_step), abs(t_to - t_from) or 1.0))
    k, F = f(t, y)
    g = np.sum(y[:, 3:6] * F, axis=1)
    active = np.full(n, abs(t_to - t_from) > 0)
    best_t = np.full(n, np.nan)
    best_y = np.full((n, 9), np.nan)
    best_F = np.full((n, 3), np.nan)
    best_r = np.full(n, np.inf)
    best_w = np.zeros(n)
    n_events = np.zeros(n, int)
    winding = np.zeros(n)
    collided = np.zeros(n, bool)
    steps = np.zeros(n, int)
    for _ in range(int(max_iterations)):
        idx = np.nonzero(active)[0]
        if idx.size == 0:
            break
        rem = t_to - t[idx]
        hh = np.sign(rem) * np.minimum(np.abs(h[idx]), np.abs(rem))
        y_new, k_new, F_new, err_vec = _dopri_step(f, t[idx], y[idx], hh, k[idx])
        scale = atol + rtol * np.maximum(np.abs(y[idx]), np.abs(y_new))
        err = np.sqrt(np.mean((err_vec / scale) ** 2, axis=1))
        ok = err <= 1.0
        fac = np.where(err > 0, 0.9 * np.maximum(err, 1e-300) ** -0.2, 5.0)
        fac = np.where(ok, np.clip(fac, 0.2, 5.0), np.clip(fac, 0.1, 0.9))
        h_next = np.sign(hh) * np.minimum(np.abs(hh) * fac, max_step)
        a = idx[ok]
        if a.size:
            ya, yb = y[a], y_new[ok]
            g_new = np.sum(yb[:, 3:6] * F_new[ok], axis=1)
            dphi = np.angle((yb[:, 0] + 1j * yb[:, 1]) * np.conj(ya[:, 0] + 1j * ya[:, 1]))
            if events:
                cross = g[a] * g_new < 0                                # a strict sign change (g = 0 where F = 0)
                if np.any(cross):
                    e = a[cross]
                    sub = np.nonzero(cross)[0]
                    te, ye, Fe = _locate(f, t[e], ya[sub], yb[sub], k[e], k_new[ok][sub], hh[ok][sub])
                    re = np.sqrt(np.sum(ye[:, 0:3] ** 2, axis=1))
                    if select == "closest":
                        better = re < best_r[e]
                    elif select == "first":
                        better = n_events[e] == 0
                    else:
                        better = np.ones(e.size, bool)
                    u = e[better]
                    best_t[u], best_y[u], best_F[u], best_r[u] = te[better], ye[better], Fe[better], re[better]
                    best_w[u] = winding[u]
                    n_events[e] += 1
            t[a] = t[a] + hh[ok]
            y[a] = yb
            k[a] = k_new[ok]
            g[a] = g_new
            winding[a] += dphi
            steps[a] += 1
            rr = np.sqrt(np.sum(yb[:, 0:3] ** 2, axis=1))
            hit = rr < r_min
            collided[a[hit]] = True
            done = (np.abs(t_to - t[a]) <= 1e-12 * max(1.0, abs(t_to))) | hit
            active[a[done]] = False
        h[idx] = h_next
    else:
        raise RuntimeError("the integration did not finish within max_iterations")
    return {"t": t, "y": y, "best_t": best_t, "best_y": best_y, "best_F": best_F, "best_w": best_w, "n_events": n_events,
            "collided": collided, "steps": steps}


def _initial(positions: npt.ArrayLike, velocities: npt.ArrayLike, vector_potential: Optional[npt.ArrayLike]) -> np.ndarray:
    r = np.atleast_2d(np.asarray(positions, float))
    v = np.atleast_2d(np.asarray(velocities, float))
    if r.shape != v.shape or r.shape[1] != 3:
        raise ValueError("positions and velocities must both have shape (N, 3)")
    A = np.zeros_like(r) if vector_potential is None else np.broadcast_to(np.asarray(vector_potential, float), r.shape)
    return np.concatenate([r, v, A], axis=1)


def propagate(positions: npt.ArrayLike, velocities: npt.ArrayLike, t0: float, t1: float, field: Any, *, charge: float = 1.0,
              potential: Any = None, vector_potential: Optional[npt.ArrayLike] = None, rtol: float = 1e-10,
              atol: float = 1e-12, max_step: float = 1.0, first_step: float = 0.01, r_min: float = 1e-3,
              max_iterations: int = 10**6) -> dict[str, np.ndarray]:
    """Classical trajectories from (``positions``, ``velocities``) at ``t0`` to ``t1`` (forward or backward) in the
    field (a callable t -> F(t) of shape (n, 3), or an object with ``field_vector``) and the potential -``charge``/r (or
    ``potential`` with ``V`` and ``dVdr``), with A carried from ``vector_potential`` at t0 (default 0).  Returns
    ``position``, ``velocity``, ``vector_potential`` at t1, ``time`` (where each stopped), ``collided`` (r < ``r_min``)
    and ``steps``."""
    f = _Dynamics(field, charge, potential)
    out = _integrate(f, _initial(positions, velocities, vector_potential), float(t0), float(t1), rtol=rtol, atol=atol,
                     max_step=max_step, first_step=first_step, events=False, select="closest", r_min=r_min,
                     max_iterations=max_iterations)
    y = out["y"]
    return {"position": y[:, 0:3], "velocity": y[:, 3:6], "vector_potential": y[:, 6:9], "time": out["t"],
            "collided": out["collided"], "steps": out["steps"]}


@dataclass(frozen=True)
class ExitResult:
    """The exits found by :func:`backpropagate` (N trajectories): exit time ``time`` (nan where none), ``position``,
    ``velocity``, ``vector_potential`` A(tau) and ``field`` F(tau) there, the number of zeros of v.F met, the angle
    ``winding`` swept about the nucleus in the polarization plane between the start and the exit, ``collided``
    (r < r_min), the state where each trajectory stopped, the accepted steps and the selection rule."""
    time: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    vector_potential: np.ndarray
    field: np.ndarray
    n_events: np.ndarray
    winding: np.ndarray
    collided: np.ndarray
    stop_time: np.ndarray
    stop_state: np.ndarray
    steps: np.ndarray
    select: str

    @property
    def found(self) -> np.ndarray:
        return np.isfinite(self.time)

    @property
    def circled(self) -> np.ndarray:
        """Trajectories that went around the nucleus before the exit (discarded by Ni et al.)."""
        return np.asarray(np.abs(self.winding) >= 2 * np.pi)

    @property
    def valid(self) -> np.ndarray:
        return np.asarray(self.found & ~self.circled & ~self.collided)

    @property
    def radius(self) -> np.ndarray:
        return np.asarray(np.sqrt(np.sum(self.position**2, axis=1)))

    @property
    def drift_momentum(self) -> np.ndarray:
        """v(tau) - A(tau): the final momentum of the exit without the ion."""
        return np.asarray(self.velocity - self.vector_potential)


def backpropagate(positions: npt.ArrayLike, velocities: npt.ArrayLike, t_final: float, field: Any, *, t_stop: float,
                  charge: float = 1.0, potential: Any = None, vector_potential_final: Optional[npt.ArrayLike] = None,
                  rtol: float = 1e-10, atol: float = 1e-12, max_step: float = 1.0, first_step: float = 0.01,
                  select: str = "closest", r_min: float = 1e-3, max_iterations: int = 10**6) -> ExitResult:
    """Propagate (``positions``, ``velocities``) at ``t_final`` (after the pulse) backward to ``t_stop`` (its start) and
    record where v . F(t) = 0 (module docstring).  ``select``: ``"closest"`` (the event nearest the ion, Ni et al.),
    ``"first"`` (the first met going backward) or ``"last"`` (the earliest).  ``vector_potential_final``: A at t_final
    (default 0).  Other arguments as :func:`propagate`."""
    if select not in ("closest", "first", "last"):
        raise ValueError("select must be 'closest', 'first' or 'last'")
    f = _Dynamics(field, charge, potential)
    out = _integrate(f, _initial(positions, velocities, vector_potential_final), float(t_final), float(t_stop), rtol=rtol,
                     atol=atol, max_step=max_step, first_step=first_step, events=True, select=select, r_min=r_min,
                     max_iterations=max_iterations)
    b = out["best_y"]
    return ExitResult(out["best_t"], b[:, 0:3], b[:, 3:6], b[:, 6:9], out["best_F"], out["n_events"], out["best_w"],
                      out["collided"], out["t"], out["y"], out["steps"], select)


def asymptotic_momentum(positions: npt.ArrayLike, velocities: npt.ArrayLike, charge: float = 1.0) -> np.ndarray:
    """The momentum at t -> inf of electrons moving in -``charge``/r alone (after the pulse), from Kepler's invariants
    (module docstring); nan for bound ones (E <= 0).  ``charge`` = 0 returns the velocities."""
    r = np.atleast_2d(np.asarray(positions, float))
    v = np.atleast_2d(np.asarray(velocities, float))
    Z = float(charge)
    if Z == 0.0:
        return np.array(v, float)
    rr = np.sqrt(np.sum(r * r, axis=1))
    E = 0.5 * np.sum(v * v, axis=1) - Z / rr
    k = np.sqrt(np.maximum(2 * E, 0.0))
    L = np.cross(r, v)
    a = np.cross(v, L) - Z * r / rr[:, None]
    L2 = np.sum(L * L, axis=1)
    p = k[:, None] * (k[:, None] * np.cross(L, a) - Z * a) / (k * k * L2 + Z * Z)[:, None]
    return np.asarray(np.where((E > 0)[:, None], p, np.nan), float)


def vector_potential_from_field(field: Any, t: npt.ArrayLike, t_start: float, *, panel: float = 1.0, nodes: int = 8) -> np.ndarray:
    """A(t) = -int_{t_start}^t F (shape (n, 3)) by Gauss-Legendre panels of at most ``panel`` a.u. with ``nodes``
    nodes each (exact to round-off for the smooth fields of the library's pulses)."""
    F = _as_field(field)
    tt = np.atleast_1d(np.asarray(t, float))
    x, w = np.polynomial.legendre.leggauss(int(nodes))
    out = np.zeros((tt.size, 3))
    for i, ti in enumerate(tt):
        m = max(1, int(math.ceil(abs(ti - t_start) / panel)))
        edges = np.linspace(t_start, ti, m + 1)
        a, b = edges[:-1, None], edges[1:, None]
        s = (0.5 * (b - a) * x[None, :] + 0.5 * (a + b)).ravel()
        ww = (0.5 * (b - a) * w[None, :]).ravel()
        out[i] = -np.sum(ww[:, None] * F(s), axis=0)
    return out


def field_peak_time(field: Any, t0: float, t1: float, n: int = 20001) -> float:
    """The time of the largest |F| on [t0, t1] (grid of ``n`` points, refined by a parabola through the three
    largest samples and two golden-section passes)."""
    F = _as_field(field)
    t = np.linspace(float(t0), float(t1), int(n))
    a2 = np.sum(F(t) ** 2, axis=1)
    i = int(np.clip(np.argmax(a2), 1, t.size - 2))
    lo, hi = float(t[i - 1]), float(t[i + 1])
    gr = (math.sqrt(5.0) - 1) / 2

    def m(x: float) -> float:
        return -float(np.sum(F(np.array([x])) ** 2))
    c, d = hi - gr * (hi - lo), lo + gr * (hi - lo)
    fc, fd = m(c), m(d)
    for _ in range(200):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - gr * (hi - lo)
            fc = m(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + gr * (hi - lo)
            fd = m(d)
        if hi - lo < 1e-13 * max(1.0, abs(hi)):
            break
    return 0.5 * (lo + hi)


def rotation_sense(field: Any, t: float, dt: float = 1e-3) -> int:
    """+1 if the field turns counterclockwise in the x-y plane at ``t`` ((F x dF/dt)_z > 0), -1 otherwise."""
    F = _as_field(field)
    a, b = F(np.array([t - dt, t + dt]))
    Fm = 0.5 * (a + b)
    dF = (b - a) / (2 * dt)
    return 1 if Fm[0] * dF[1] - Fm[1] * dF[0] >= 0 else -1


def offset_angle(momenta: npt.ArrayLike, reference: npt.ArrayLike, sense: int = 1) -> np.ndarray:
    """The signed angle (rad) in the x-y plane from ``reference`` to ``momenta`` (rows, or one reference for all),
    positive in the rotation sense ``sense`` (+1 counterclockwise)."""
    p = np.atleast_2d(np.asarray(momenta, float))
    q = np.broadcast_to(np.atleast_2d(np.asarray(reference, float)), p.shape)
    cross = q[:, 0] * p[:, 1] - q[:, 1] * p[:, 0]
    dot = q[:, 0] * p[:, 0] + q[:, 1] * p[:, 1]
    return np.asarray(int(sense) * np.arctan2(cross, dot), float)


def exit_time_distribution(times: npt.ArrayLike, weights: Optional[npt.ArrayLike] = None, bins: Union[int, np.ndarray] = 64,
                           t_range: Optional[tuple[float, float]] = None) -> dict[str, Any]:
    """The weighted distribution of exit times (nan entries left out): the normalized histogram ``density`` over
    ``centers``, the ``mean``, ``std`` and ``median``, and the ``peak`` (vertex of the parabola through the largest bin
    and its neighbours)."""
    t = np.asarray(times, float)
    w = np.ones_like(t) if weights is None else np.asarray(weights, float)
    ok = np.isfinite(t) & np.isfinite(w)
    t, w = t[ok], w[ok]
    if t.size == 0:
        raise ValueError("no exit times")
    rng = (float(t.min()), float(t.max())) if t_range is None else t_range
    hist, edges = np.histogram(t, bins=bins, range=rng, weights=w, density=True)
    centers = 0.5 * (edges[1:] + edges[:-1])
    mean = float(np.sum(w * t) / np.sum(w))
    std = float(np.sqrt(np.sum(w * (t - mean) ** 2) / np.sum(w)))
    o = np.argsort(t)
    cw = np.cumsum(w[o]) / np.sum(w)
    median = float(t[o][np.searchsorted(cw, 0.5)])
    i = int(np.argmax(hist))
    peak = float(centers[i])
    if 0 < i < hist.size - 1:
        y0, y1, y2 = hist[i - 1], hist[i], hist[i + 1]
        den = y0 - 2 * y1 + y2
        if den < 0:
            peak = float(centers[i] + 0.5 * (y0 - y2) / den * (centers[1] - centers[0]))
    return {"centers": centers, "density": hist, "mean": mean, "std": std, "median": median, "peak": peak,
            "total_weight": float(np.sum(w))}


def attoclock_analysis(result: ExitResult, final_momenta: npt.ArrayLike, field: Any, *, t_start: float, t_end: float,
                       omega: float, weights: Optional[npt.ArrayLike] = None, bins: int = 64) -> dict[str, Any]:
    """The attoclock read-out of backpropagated trajectories (module docstring): the field maximum ``t_peak`` on
    [``t_start``, ``t_end``] and its rotation sense, the exit-time distribution of the valid trajectories with its mean
    ``delay`` = <tau> - t_peak (a.u. and as), the angles ``theta`` of the final momenta from -A(t_peak), the
    trajectory-resolved Coulomb offsets (from p_drift to the final momenta), and ``tau_fit`` - t_peak with
    tau_fit = <tau> - <theta>/omega."""
    p = np.atleast_2d(np.asarray(final_momenta, float))
    w = np.ones(p.shape[0]) if weights is None else np.asarray(weights, float)
    ok = result.valid & np.all(np.isfinite(p), axis=1) & np.isfinite(w)
    t_peak = field_peak_time(field, t_start, t_end)
    sense = rotation_sense(field, t_peak)
    A_peak = vector_potential_from_field(field, [t_peak], t_start)[0]
    theta = offset_angle(p, -A_peak, sense)
    coul = offset_angle(p, result.drift_momentum, sense)
    tau = result.time
    ww = w[ok]
    dist = exit_time_distribution(tau[ok], ww, bins)
    mean_theta = float(np.sum(ww * theta[ok]) / np.sum(ww))
    tau_fit = dist["mean"] - mean_theta / float(omega)
    return {"t_peak": t_peak, "sense": sense, "exit_times": dist, "delay": dist["mean"] - t_peak,
            "delay_as": (dist["mean"] - t_peak) * AU_TIME_AS, "peak_delay": dist["peak"] - t_peak, "theta": theta,
            "mean_theta": mean_theta, "coulomb_offset": coul,
            "mean_coulomb_offset": float(np.sum(ww * coul[ok]) / np.sum(ww)), "tau_fit_delay": tau_fit - t_peak,
            "tau_fit_delay_as": (tau_fit - t_peak) * AU_TIME_AS, "used": ok, "reference_momentum": -A_peak}


# -------------------------------------------------------------------------------------------- initial conditions
def _radial_derivative(grid: Any, u_kept: np.ndarray) -> np.ndarray:
    """du/dr at the kept nodes of an FE-DVR grid from the nodal values (rows: channels): the derivative of each
    element's Lagrange polynomial, averaged where two elements meet."""
    from .fedvr import _gauss_lobatto, _lobatto_derivative
    n = int(grid.order)
    b = np.asarray(grid.bounds, float)
    x, _ = _gauss_lobatto(n)
    D = _lobatto_derivative(x)
    ne = b.size - 1
    N = ne * (n - 1) + 1
    u = np.zeros((u_kept.shape[0], N), u_kept.dtype)
    u[:, 1:N - 1] = u_kept
    du = np.zeros_like(u)
    cnt = np.zeros(N)
    for e in range(ne):
        idx = e * (n - 1) + np.arange(n)
        h = 0.5 * (b[e + 1] - b[e])
        du[:, idx] += (u[:, idx] @ D.T) / h
        cnt[idx] += 1
    return np.asarray((du / cnt[None, :])[:, 1:N - 1])


def wavefunction_sample(atom: Any, phi: np.ndarray, *, r_min: float = 12.0, r_max: Optional[float] = None, n_theta: int = 48,
                        n_phi: int = 96, min_density: float = 0.0, radial_stride: int = 1,
                        vector_potential: Optional[npt.ArrayLike] = None) -> dict[str, np.ndarray]:
    """The phase-space sample of Ni et al. from a state ``phi`` (channels l^2 + l + m, FE-DVR coefficients) of a
    :class:`~ultrafastq.tdse3d.polarized.PolarizedAtom`: at the radial nodes in [``r_min``, ``r_max``] (default the start
    of the absorber) times Gauss-Legendre nodes in cos theta and ``n_phi`` angles, the positions, the local momenta
    Im(grad psi / psi) and the weights |psi|^2 dV (points below ``min_density`` times the largest density are dropped; ``radial_stride`` k keeps every k-th node, its weights scaled to the shell's).
    psi = sum (u_lm / r) Y_lm; the angular derivative from d_theta Y_lm = [sqrt((l-m)(l+m+1)) e^(-i phi) Y_l,m+1 -
    sqrt((l+m)(l-m+1)) e^(i phi) Y_l,m-1] / 2 (Condon-Shortley).  The local momentum is the velocity in the length gauge
    (``PolarizedAtom``); for a state in the velocity gauge pass A at the state's time as ``vector_potential`` (the
    velocities are then Im(grad psi / psi) + A).

    In the length gauge the state carries exp(i A(t).r) during the pulse and needs partial waves up to about |A| r at
    radius r (l ~ 100 at 100 a.u. for |A| ~ 1 a.u.): ``top_l_share``, the share of the shell's probability in the three
    highest l of the basis, measures the truncation (a share of a few percent or more means that the sample, and the
    propagation that produced it, are not converged in l_max)."""
    from scipy.special import sph_harm_y
    grid = atom.base.grid
    r = np.asarray(grid.r, float)
    W = np.asarray(grid.W, float)
    r_hi = float(atom.base.r_abs) if r_max is None else float(r_max)
    sel = (r >= float(r_min)) & (r <= r_hi)
    ls = np.asarray(atom.ls, int)
    ms = np.asarray(atom.ms, int)
    u_all = np.asarray(phi, complex) / np.sqrt(W)[None, :]
    du_all = _radial_derivative(grid, u_all)
    idx = np.nonzero(sel)[0][:: max(int(radial_stride), 1)]
    u, du, rs, Ws = u_all[:, idx], du_all[:, idx], r[idx], W[idx] * float(np.sum(W[sel]) / np.sum(W[idx]))
    x, wx = np.polynomial.legendre.leggauss(int(n_theta))
    th = np.arccos(x)
    ph = 2 * np.pi * np.arange(int(n_phi)) / int(n_phi)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    ang = TH.ravel(), PH.ravel()
    n_ch = ls.size
    Y = np.empty((n_ch, ang[0].size), complex)
    dY = np.zeros_like(Y)
    for i, (l, m) in enumerate(zip(ls, ms)):
        Y[i] = np.asarray(sph_harm_y(int(l), int(m), ang[0], ang[1]), complex)
    chan = {(int(l), int(m)): i for i, (l, m) in enumerate(zip(ls, ms))}
    for i, (l, m) in enumerate(zip(ls, ms)):
        up = chan.get((int(l), int(m) + 1))
        dn = chan.get((int(l), int(m) - 1))
        if up is not None:
            dY[i] += 0.5 * math.sqrt((l - m) * (l + m + 1)) * np.exp(-1j * ang[1]) * Y[up]
        if dn is not None:
            dY[i] -= 0.5 * math.sqrt((l + m) * (l - m + 1)) * np.exp(1j * ang[1]) * Y[dn]
    st = np.sin(ang[0])
    psi = (u / rs[None, :]).T @ Y                                        # (n_r, n_ang)
    d_r = ((du / rs[None, :] - u / rs[None, :] ** 2).T) @ Y
    d_t = ((u / rs[None, :] ** 2).T) @ dY
    d_p = ((u / rs[None, :] ** 2).T) @ (1j * ms[:, None] * Y) / st[None, :]
    dens = np.abs(psi) ** 2
    safe = np.where(dens > 0, psi, 1.0)
    kr, kt, kp = (np.imag(d / safe) for d in (d_r, d_t, d_p))
    ct, cp, sp = np.cos(ang[0]), np.cos(ang[1]), np.sin(ang[1])
    rhat = np.stack([st * cp, st * sp, ct], -1)
    that = np.stack([ct * cp, ct * sp, -st], -1)
    phat = np.stack([-sp, cp, np.zeros_like(cp)], -1)
    mom = kr[..., None] * rhat[None] + kt[..., None] * that[None] + kp[..., None] * phat[None]
    pos = rs[:, None, None] * rhat[None]
    wang = np.repeat(wx, int(n_phi)) * (2 * np.pi / int(n_phi))
    weight = dens * (Ws * rs**2)[:, None] * wang[None, :]
    if vector_potential is not None:
        mom = mom + np.asarray(vector_potential, float).reshape(1, 1, 3)
    keep = (dens > float(min_density) * float(np.max(dens))) & (dens > 0)
    shell = np.sum(np.abs(u) ** 2 * Ws[None, :], axis=1)
    top = float(np.sum(shell[ls >= int(ls.max()) - 2]) / max(float(np.sum(shell)), 1e-300))
    return {"positions": pos[keep], "momenta": mom[keep], "weights": weight[keep], "density": dens[keep],
            "probability": np.asarray(float(np.sum(weight))), "top_l_share": np.asarray(top)}


def spectrum_trajectories(momenta: npt.ArrayLike, phase_gradient: npt.ArrayLike, t: float, *, t0: float = 0.0,
                          displacement: Optional[npt.ArrayLike] = None) -> dict[str, np.ndarray]:
    """Positions and velocities at time ``t`` of the free packet psi = int b(k) exp(i k.r - i k^2 (t - t0)/2) d^3k (2 pi)^-3/2
    by stationary phase: r = k (t - t0) + d - grad_k arg b(k) (``phase_gradient``, (N, 3)), v = k.  ``displacement`` d is the
    k-independent shift of the convention of b (for tSURFF's Volkov waves the drift int A dt of the pulse)."""
    k = np.atleast_2d(np.asarray(momenta, float))
    gphi = np.atleast_2d(np.asarray(phase_gradient, float))
    d = np.zeros(3) if displacement is None else np.asarray(displacement, float)
    return {"positions": np.asarray(k * (float(t) - float(t0)) + d[None, :] - gphi), "velocities": np.array(k)}
