# SPDX-License-Identifier: MIT
"""Two-colour quantum orbits and their cusp.

A second harmonic r E_1 cos(2 omega t + phi) added to the driver E_1 cos(omega t) reshapes the return-energy map of each
half-cycle family of trajectories. For r = 0.5 the family born in the second half-cycle of the fundamental gains, for
relative phases between about 2.062 and 2.190 rad, a maximum-minimum pair of its return energy; at the two ends of that
window the pair is born and dies at an inflection point, where three orbits coalesce: a cusp of the harmonic orbits,
whose uniform treatment is the Pearcey form of :mod:`~ultrafastq.semiclassical.pearcey`. This module holds the
two-colour Lewenstein model in its periodic steady state (Lewenstein et al., PRA 49, 2117 (1994); Lewenstein's Gaussian
bound state), its classical map, its complex saddles, the harmonic line with the excursion integral done at its saddle,
and the comparison of the uniform cluster with the grid lines of the same model (consistency cell
uniform-sfa-two-colour-cusp).

* :class:`TwoColourField` -- E(t) = E_1 [cos(omega t) + r cos(2 omega t + phi)], A = -int E dt, alpha = int A dt and
  int A^2 dt in closed form, the stationary momentum p_s = -(alpha(t) - alpha(t'))/(t - t'), the action
  S(t, t') = int_{t'}^{t} [(p_s + A)^2/2 + I_p] dt'' and the saddle equations (p_s + A(t'))^2/2 + I_p = 0 and
  (p_s + A(t))^2/2 + I_p = Omega.
* :func:`return_map`, :func:`classical_cusp` -- first returns of electrons born at rest, and the relative phase at which
  a family's return energy gains a maximum-minimum pair (bisection on the number of its extrema).
* :func:`family_saddles`, :func:`track_saddles` -- the complex saddles (t', t) of a family, seeded from its classical
  returns and followed in the harmonic energy with :func:`~ultrafastq.semiclassical.saddles.continue_roots`.
* :class:`ReducedLine` -- the line a_q = (q omega)^2 T^{-1} int_0^T x(t) e^{i q omega t} dt of the dipole
  x(t) = i int_0^inf (pi/(eps + i tau/2))^{3/2} d*(p_s + A(t)) E(t') d(p_s + A(t')) e^{-i S} dtau with the excursion
  integral done at its saddle t'(t): a_q ~ int G(t) e^{i f(t)} dt with f = q omega t - S(t, t'(t)) and
  G = (q omega)^2 T^{-1} i (pi/(eps + i tau/2))^{3/2} d*(p_s + A(t)) E(t') d(p_s + A(t')) (2 pi/(i S_t't'))^{1/2},
  S_t't' = -v'^2/tau + v' E(t') (v' = p_s + A(t')), the recombination element continued analytically,
  d*(v) -> conj(d(conj v)).  f and G are analytic in t, so three coalescing saddles map onto the Pearcey form
  (:func:`~ultrafastq.semiclassical.pearcey.uniform_three_saddle`) and an isolated one gives the plain term
  G e^{i f} d (2 pi/|f''|)^{1/2} with f'' = -(S_tt - S_tt'^2/S_t't') (:func:`orbit_term`): together the two Gaussian
  factors are the two-dimensional one of :func:`~ultrafastq.semiclassical.uniform.orbit_terms`.
* :func:`periodic_lines` -- the grid reference: the same lines on a (t, tau) grid over one period, the births and the
  excursions restricted by smooth windows (erf edges of width ``edge`` in rad).  A window edge is suppressed only by
  e^{-I_p^2 sigma^2/2} (the phase of e^{-iS} advances at least at I_p along it), so ``edge`` should be at least
  sqrt(2) omega sigma with sigma = sqrt(2 (kappa + ln 10^3))/I_p, kappa = (2 I_p)^{3/2}/(3 0.6 E_1), the width of
  :func:`~ultrafastq.semiclassical.sfa.orbit_partition` (:func:`window_edge`).  For r = 0 the lines are those of
  :func:`~ultrafastq.semiclassical.sfa.periodic_sfa_amplitudes` with the same excursion weight.
* :func:`cusp_comparison` -- cell uniform-sfa-two-colour-cusp: the cluster's uniform sum plus the plain terms of the family's other orbits
  against the grid lines through the cusp, and the plain sum of all orbits on the same measure, the complex deviation
  of each line over the local rms amplitude of five lines (the measure of cell uniform-sfa-cutoff, :func:`line_deviations`).

The excursion integral at its saddle neglects relative corrections of order E_1/(2 I_p)^{3/2} (the tunnelling step's
own large parameter), which do not fall with U_p/omega: against the grid they leave a residual proportional to the
lines themselves, about 0.1 of the local amplitude at 2 x 10^14 W/cm^2 in hydrogen, whatever the treatment of the cusp.
Atomic units throughout; phases omega t in rad.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
from scipy.optimize import root
from scipy.special import erf

__all__ = ["TwoColourField", "return_map", "classical_cusp", "family_saddles", "track_saddles", "ReducedLine",
           "orbit_term", "periodic_lines", "window_edge", "line_deviations", "cusp_comparison"]


def _dipole(p: Any, Ip: float) -> Any:
    """Lewenstein's Gaussian bound state, d(p) = i (pi a)^{-3/4} (p/a) e^{-p^2/(2a)}, a = 2 I_p (as sfa._dip)."""
    a = 2.0 * Ip
    return 1j * (np.pi * a) ** (-0.75) * (p / a) * np.exp(-p**2 / (2 * a))


def _dipole_rec(v: Any, Ip: float) -> Any:
    """conj(d(conj v)): the recombination element continued analytically."""
    a = 2.0 * Ip
    return -1j * (np.pi * a) ** (-0.75) * (v / a) * np.exp(-v**2 / (2 * a))


@dataclass(frozen=True)
class TwoColourField:
    """E(t) = E1 [cos(omega t) + ratio cos(2 omega t + phase)] (a.u.); A = -int E dt (A(0) for phase = 0 is 0)."""
    E1: float
    omega: float
    ratio: float
    phase: float

    @property
    def period(self) -> float:
        return float(2 * np.pi / self.omega)

    @property
    def Up(self) -> float:
        """The ponderomotive energy of the fundamental, E1^2/(4 omega^2)."""
        return float(self.E1**2 / (4 * self.omega**2))

    def E(self, t: Any) -> Any:
        w = self.omega
        return self.E1 * (np.cos(w * t) + self.ratio * np.cos(2 * w * t + self.phase))

    def A(self, t: Any) -> Any:
        w = self.omega
        return -(self.E1 / w) * np.sin(w * t) - (self.ratio * self.E1 / (2 * w)) * np.sin(2 * w * t + self.phase)

    def alpha(self, t: Any) -> Any:
        """int A dt."""
        w = self.omega
        return (self.E1 / w**2) * np.cos(w * t) + (self.ratio * self.E1 / (4 * w**2)) * np.cos(2 * w * t + self.phase)

    def A2(self, t: Any) -> Any:
        """int A^2 dt."""
        w, ph = self.omega, self.phase
        a1, a2 = self.E1 / w, self.ratio * self.E1 / (2 * w)
        return (a1**2 * (t / 2 - np.sin(2 * w * t) / (4 * w)) + a2**2 * (t / 2 - np.sin(4 * w * t + 2 * ph) / (8 * w))
                + a1 * a2 * (np.sin(w * t + ph) / w - np.sin(3 * w * t + ph) / (3 * w)))

    def momentum(self, t: Any, tp: Any) -> Any:
        """The stationary momentum p_s = -(alpha(t) - alpha(t'))/(t - t')."""
        return -(self.alpha(t) - self.alpha(tp)) / (t - tp)

    def action(self, t: Any, tp: Any, Ip: float) -> Any:
        """S(t, t') = int_{t'}^{t} [(p_s + A)^2/2 + I_p] dt''."""
        p = self.momentum(t, tp)
        tau = t - tp
        return 0.5 * p**2 * tau + p * (self.alpha(t) - self.alpha(tp)) + 0.5 * (self.A2(t) - self.A2(tp)) + Ip * tau

    def hessian(self, t: Any, tp: Any) -> tuple[Any, Any, Any]:
        """S_tt = -v^2/tau - v E(t), S_tt' = v v'/tau, S_t't' = -v'^2/tau + v' E(t') (v = p_s + A(t), v' = p_s + A(t'))."""
        tau = t - tp
        p = self.momentum(t, tp)
        v, vp = p + self.A(t), p + self.A(tp)
        return -v**2 / tau - v * self.E(t), v * vp / tau, -vp**2 / tau + vp * self.E(tp)

    def residual(self, x: Sequence[float] | np.ndarray, Omega: float, Ip: float) -> list[float]:
        """The saddle equations at harmonic energy ``Omega`` for x = (Re t', Im t', Re t, Im t), as a real 4-vector."""
        tp, t = x[0] + 1j * x[1], x[2] + 1j * x[3]
        p = self.momentum(t, tp)
        f1 = 0.5 * (p + self.A(tp)) ** 2 + Ip
        f2 = 0.5 * (p + self.A(t)) ** 2 + Ip - Omega
        return [float(f1.real), float(f1.imag), float(f2.real), float(f2.imag)]


# ------------------------------------------------------------------------------------------------- classical map
def return_map(field: TwoColourField, births: Any, *, cycles: float = 1.2, n_grid: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    """First returns of electrons born at rest at the times ``births`` (a.u.): x(t) = alpha(t) - alpha(t_b) - A(t_b)
    (t - t_b) = 0 for the first t > t_b within ``cycles`` periods (the first sign change on a grid of ``n_grid``
    points, refined by 60 bisections), and the return energies (A(t_r) - A(t_b))^2/2.  NaN where there is none."""
    b = np.atleast_1d(np.asarray(births, float))
    off = np.linspace(1e-3, 2 * np.pi * cycles, int(n_grid)) / field.omega
    T = b[:, None] + off[None, :]
    ab, Ab = field.alpha(b)[:, None], field.A(b)[:, None]
    x = field.alpha(T) - ab - Ab * (T - b[:, None])
    change = np.sign(x[:, 1:]) != np.sign(x[:, :-1])
    has = change.any(axis=1)
    k = np.argmax(change, axis=1)
    rows = np.arange(b.size)
    lo, hi = T[rows, k], T[rows, k + 1]
    flo = x[rows, k]
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        fm = field.alpha(mid) - ab[:, 0] - Ab[:, 0] * (mid - b)
        left = np.sign(fm) == np.sign(flo)
        lo, flo = np.where(left, mid, lo), np.where(left, fm, flo)
        hi = np.where(left, hi, mid)
    tr = np.where(has, 0.5 * (lo + hi), np.nan)
    return tr, 0.5 * (field.A(tr) - field.A(b)) ** 2


def _extrema(field: TwoColourField, births: np.ndarray) -> np.ndarray:
    E = return_map(field, births)[1]
    ok = np.isfinite(E)
    d = np.diff(E[ok])
    idx: np.ndarray = np.nonzero(np.sign(d[1:]) != np.sign(d[:-1]))[0] + 1
    return idx


def classical_cusp(ratio: float, lo: float, hi: float, births: tuple[float, float] = (3.35, 3.75), n: int = 801,
                   iterations: int = 30) -> dict[str, Any]:
    """The relative phase in (``lo``, ``hi``) (rad) at which the return energy of the births ``births`` (birth phases
    omega t_b, rad) gains or loses a maximum-minimum pair: bisection on the number of its interior extrema (one and
    three at the two ends).  The map depends on the phases only (E1 = omega = 1 here).  Returns the phase, the birth
    phase of the inflection (the mean of the two extrema closest to merging) and its return energy in units of U_p."""
    b = np.linspace(births[0], births[1], int(n))

    def count(ph: float) -> int:
        return int(_extrema(TwoColourField(1.0, 1.0, ratio, ph), b).size)
    c_lo, c_hi = count(lo), count(hi)
    if c_lo == c_hi:
        raise ValueError("the number of extrema is the same at both ends of the bracket")
    for _ in range(int(iterations)):
        mid = 0.5 * (lo + hi)
        if count(mid) == c_lo:
            lo = mid
        else:
            hi = mid
    three = hi if count(hi) > count(lo) else lo
    f = TwoColourField(1.0, 1.0, ratio, three)
    ext = _extrema(f, b)
    E = return_map(f, b)[1]
    pair = min(((ext[i], ext[i + 1]) for i in range(ext.size - 1)), key=lambda z: abs(E[z[0]] - E[z[1]]))
    k = int(round(0.5 * (pair[0] + pair[1])))
    return {"phase": float(0.5 * (lo + hi)), "birth_phase": float(b[k]), "return_energy_over_Up": float(4 * E[k]),
            "bracket": [float(lo), float(hi)]}


# ------------------------------------------------------------------------------------------------- complex saddles
def family_saddles(field: TwoColourField, Ip: float, Omega: float, births: Any, *, window: Optional[tuple[float, float]] = None,
                   imag_t: Sequence[float] = (0.0, 0.3, -0.3), tau_max: float = 2 * np.pi) -> np.ndarray:
    """The distinct complex saddles (t', t) of a family at harmonic energy ``Omega``: Newton (scipy's hybrid method)
    from the classical returns of the ``births`` (a.u.), with Im t' = sqrt(2 I_p)/|E(t_b)| and Im t = ``imag_t``/omega,
    kept where Im t' > 0, omega Re t' lies in ``window`` (rad) and 0 < omega Re(t - t') < ``tau_max``.  Returns an
    array (n, 2) of complex (t', t), sorted by Re t."""
    b = np.atleast_1d(np.asarray(births, float))
    tr = return_map(field, b)[0]
    w = field.omega
    found: list[np.ndarray] = []
    for t0, r0 in zip(b, tr):
        if not np.isfinite(r0):
            continue
        for it in imag_t:
            sol = root(field.residual, [t0, math.sqrt(2 * Ip) / max(abs(float(field.E(t0))), 1e-12), r0, it / w],
                       args=(Omega, Ip), method="hybr", tol=1e-13)
            if not (sol.success and np.max(np.abs(sol.fun)) < 1e-10 and sol.x[1] > 0):
                continue
            z = sol.x
            exc = w * (z[2] - z[0])
            if window is not None and not (window[0] <= w * z[0] <= window[1]):
                continue
            if not (0.0 < exc < tau_max):
                continue
            if all(np.max(np.abs(z - y)) > 1e-4 * (1 + np.max(np.abs(y))) for y in found):
                found.append(z)
    found.sort(key=lambda z: z[2])
    return np.array([[z[0] + 1j * z[1], z[2] + 1j * z[3]] for z in found], complex).reshape(-1, 2)


def track_saddles(field: TwoColourField, Ip: float, saddles: np.ndarray, seed_omega: float, omegas: Any, *,
                  max_step: Optional[float] = None) -> tuple[np.ndarray, np.ndarray]:
    """Each saddle (t', t) of ``saddles`` (found at ``seed_omega``) followed to every harmonic energy of ``omegas``
    (secant continuation with step control, :func:`~ultrafastq.semiclassical.saddles.continue_roots`, on a path with
    steps of at most ``max_step``, default omega/4; energies closer than 1e-9 ``max_step`` share one path point).
    Returns t' and t, each (n_saddles, len(omegas)), NaN where the continuation stopped."""
    from .saddles import continue_roots
    om = np.atleast_1d(np.asarray(omegas, float))
    step = float(max_step) if max_step is not None else 0.25 * field.omega
    nodes = np.unique(np.concatenate([om, [float(seed_omega)]]))      # the requested energies and the seed, each once
    nodes = nodes[np.concatenate([[True], np.diff(nodes) > 1e-9 * step])]
    pieces = [nodes[:1]]
    for a, b in zip(nodes[:-1], nodes[1:]):                           # gaps subdivided: no step above max_step and no
        m = max(1, int(np.ceil((b - a) / step)))                      # near-duplicate points (a secant over a step of
        pieces.append(np.linspace(a, b, m + 1)[1:])                   # round-off size would derail the predictor)
    path = np.concatenate(pieces)
    i0 = int(np.argmin(np.abs(path - float(seed_omega))))
    idx = np.argmin(np.abs(path[None, :] - om[:, None]), axis=1)
    tp = np.full((len(saddles), path.size), np.nan + 0j)
    t = np.full((len(saddles), path.size), np.nan + 0j)

    def res(x: np.ndarray, s: float) -> list[float]:
        return field.residual(x, s, Ip)
    for k, (a, c) in enumerate(saddles):
        x0 = np.array([a.real, a.imag, c.real, c.imag])
        for sub in (np.arange(i0, path.size), np.arange(i0, -1, -1)):
            xs, ok = continue_roots(res, x0.tolist(), path[sub].tolist(), max_halvings=16)
            for j, xv, good in zip(sub, xs, ok):
                if good:
                    tp[k, j], t[k, j] = xv[0] + 1j * xv[1], xv[2] + 1j * xv[3]
    return tp[:, idx], t[:, idx]


# ------------------------------------------------------------------------------------------------- reduced line
class ReducedLine:
    """The harmonic line of order ``order`` with the excursion integral done at its saddle (module docstring):
    ``f(t)``, ``g(t)`` (vectorized, analytic in complex t) and ``ionization_time(t)``, the saddle t'(t) by Newton from
    the line through the reference saddles (``t_ref``, ``tp_ref``).  ``eps`` regularizes the spreading factor as in the
    grid."""

    def __init__(self, field: TwoColourField, Ip: float, order: float, t_ref: Any, tp_ref: Any, eps: float = 1e-3):
        self.field, self.Ip, self.order, self.eps = field, float(Ip), float(order), float(eps)
        tr, tpr = np.atleast_1d(np.asarray(t_ref, complex)), np.atleast_1d(np.asarray(tp_ref, complex))
        if tr.size > 1:
            M = np.column_stack([np.ones(tr.size), tr])
            self._line = np.linalg.lstsq(M, tpr, rcond=None)[0]
        else:
            self._line = np.array([tpr[0], 0.0], complex)
        tc = np.array([np.mean(tr)])
        self._sref = complex(np.sqrt(2 * np.pi / (1j * self.field.hessian(tc, self.ionization_time(tc))[2]))[0])

    def _h(self, t: np.ndarray, tp: np.ndarray) -> np.ndarray:
        f = self.field
        return np.asarray((f.momentum(t, tp) + f.A(tp)) ** 2 + 2 * self.Ip)

    def ionization_time(self, t: Any) -> np.ndarray:
        t = np.asarray(t, complex)
        tp = self._line[0] + self._line[1] * t
        for _ in range(40):
            dh = 1e-6 * (1 + np.abs(tp))
            step = self._h(t, tp) / ((self._h(t, tp + dh) - self._h(t, tp - dh)) / (2 * dh))
            tp = tp - step
            if np.max(np.abs(step)) < 1e-13 * (1 + np.max(np.abs(tp))):
                break
        return np.asarray(tp)

    def f(self, t: Any) -> np.ndarray:
        t = np.asarray(t, complex)
        return np.asarray(self.order * self.field.omega * t - self.field.action(t, self.ionization_time(t), self.Ip))

    def f2(self, t: Any) -> np.ndarray:
        """f''(t) = -(S_tt - S_tt'^2/S_t't') along t'(t)."""
        t = np.asarray(t, complex)
        a, b, c = self.field.hessian(t, self.ionization_time(t))
        return np.asarray(-(a - b * b / c))

    def g(self, t: Any) -> np.ndarray:
        fl = self.field
        t = np.asarray(t, complex)
        tp = self.ionization_time(t)
        tau = t - tp
        p = fl.momentum(t, tp)
        s = np.sqrt(2 * np.pi / (1j * fl.hessian(t, tp)[2]))
        s = np.where(np.abs(s - self._sref) <= np.abs(-s - self._sref), s, -s)
        qw = self.order * fl.omega
        return np.asarray(qw**2 / fl.period * 1j * (np.pi / (self.eps + 0.5j * tau)) ** 1.5 * _dipole_rec(p + fl.A(t), self.Ip)
                          * fl.E(tp) * _dipole(p + fl.A(tp), self.Ip) * s)


def orbit_term(field: TwoColourField, Ip: float, order: float, t: complex, tp: complex, eps: float = 1e-3) -> complex:
    """The plain stationary-phase term of one isolated saddle (t', t) of the reduced line, G e^{i f} d (2 pi/|f''|)^{1/2}
    with d the descent direction of i f at t oriented along +Re t."""
    R = ReducedLine(field, Ip, order, [t], [tp], eps)
    tt = np.array([complex(t)])
    f2 = complex(R.f2(tt)[0])
    d = np.exp(0.5j * (np.pi - np.angle(1j * f2)))
    d = d if d.real >= 0 else -d
    return complex(R.g(tt)[0] * np.exp(1j * R.f(tt)[0]) * d * np.sqrt(2 * np.pi / abs(f2)))


# ------------------------------------------------------------------------------------------------- grid reference
def window_edge(field: TwoColourField, Ip: float, suppression: float = 1e-3, birth_field: float = 0.6) -> float:
    """The erf edge width (rad) sqrt(2) omega sigma, sigma = sqrt(2 (kappa + ln(1/suppression)))/I_p,
    kappa = (2 I_p)^{3/2}/(3 birth_field E1): the edge suppressed ``suppression`` below the tunnelling factor at the
    field birth_field E1 (the prescription of :func:`~ultrafastq.semiclassical.sfa.orbit_partition`)."""
    kappa = (2 * Ip) ** 1.5 / (3 * birth_field * field.E1)
    sigma = math.sqrt(2 * (kappa + math.log(1 / suppression))) / Ip
    return float(math.sqrt(2) * field.omega * sigma)


def periodic_lines(field: TwoColourField, Ip: float, orders: Any, *, birth: Optional[tuple[float, float]] = None,
                   tau_max: float = 5.6, edge: float = 0.34, pts_per_cycle: int = 1024, n_tau: int = 5000,
                   eps: float = 1e-3, block: int = 64) -> np.ndarray:
    """(q omega)^2 d_q of the periodic two-colour model on a grid: ``pts_per_cycle`` times t over one period and
    ``n_tau`` excursions up to (``tau_max`` + 4 ``edge``)/omega, the excursion weight (1 - erf((omega tau -
    ``tau_max``)/``edge``))/2 and, with ``birth`` = (lo, hi) (rad), the birth weight
    (1 + erf((phi - lo)/edge)) (1 + erf((hi - phi)/edge))/4 with phi = omega t' taken within pi of lo.  d = 2 Re x as in
    :func:`~ultrafastq.semiclassical.sfa.periodic_sfa_amplitudes`."""
    w = field.omega
    T = field.period
    t = np.arange(int(pts_per_cycle)) * T / int(pts_per_cycle)
    tau = (np.arange(1, int(n_tau) + 1) / int(n_tau)) * (tau_max + 4 * edge) / w
    dtau = tau[1] - tau[0]
    w_tau = 0.5 * (1 - erf((w * tau - tau_max) / edge))
    x = np.zeros(t.size, complex)
    for lo in range(0, t.size, int(block)):
        tt, TT = np.meshgrid(t[lo:lo + int(block)], tau, indexing="ij")
        tp = tt - TT
        if birth is None:
            wb: Any = 1.0
        else:
            ph = np.mod(w * tp - birth[0] + np.pi, 2 * np.pi) - np.pi + birth[0]
            wb = 0.25 * (1 + erf((ph - birth[0]) / edge)) * (1 + erf((birth[1] - ph) / edge))
        p = field.momentum(tt, tp)
        integ = ((np.pi / (eps + 0.5j * TT)) ** 1.5 * np.conj(_dipole(p + field.A(tt), Ip)) * field.E(tp)
                 * _dipole(p + field.A(tp), Ip) * np.exp(-1j * field.action(tt, tp, Ip)))
        x[lo:lo + int(block)] = 1j * np.sum(integ * wb * w_tau[None, :], axis=1) * dtau
    d = 2 * np.real(x)
    return np.array([(q * w) ** 2 * np.mean(d * np.exp(1j * q * w * t)) for q in np.atleast_1d(orders)])


def line_deviations(orders: Any, model: Any, grid: Any) -> np.ndarray:
    """|c - c_grid| over the local rms amplitude of the grid lines (five consecutive orders, as cell uniform-sfa-cutoff)."""
    g = np.asarray(grid)
    loc = np.sqrt(np.convolve(np.abs(g) ** 2, np.ones(5) / 5.0, mode="same"))
    return np.asarray(np.abs(np.asarray(model) - g) / loc)


# ------------------------------------------------------------------------------------------------- cell
# uniform-sfa-two-colour-cusp
def cusp_comparison(field: TwoColourField, Ip: float, orders: Any, seed_order: float, *,
                    births: tuple[float, float] = (3.36, 3.80), window: tuple[float, float] = (3.3, 3.85),
                    birth: Optional[tuple[float, float]] = None, tau_max: Optional[float] = None,
                    edge: Optional[float] = None, pts_per_cycle: int = 1024, n_tau: int = 5000,
                    eps: float = 1e-3, grid: bool = True) -> dict[str, Any]:
    """Cell uniform-sfa-two-colour-cusp for the family born in ``window`` (rad): its saddles at ``seed_order`` (seeded
    from 80 births in ``births``, rad; the three with the latest returns are the cusp cluster), followed to every order
    of ``orders``; at each order the cluster's uniform sum (orders 0 and 1 of
    :func:`~ultrafastq.semiclassical.pearcey.uniform_three_saddle`) and the plain sum over the cluster (its intersection
    numbers), each plus the plain terms of the family's other orbits; with ``grid`` the lines of :func:`periodic_lines`
    with the birth window ``birth`` (default: the saddles' birth phases widened by three edges), the excursion cut
    ``tau_max`` (default: their largest excursion plus three edges) and the edge of :func:`window_edge`. Returns the
    orders, the model lines (``"uniform"``, ``"leading"``, ``"spa"``), the grid lines, the normal-form X and Y, the
    root-continuation ``"ambiguity"`` per order and the saddles at the seed."""
    from .pearcey import uniform_three_saddle
    q = np.atleast_1d(np.asarray(orders, float))
    w = field.omega
    seeds = family_saddles(field, Ip, seed_order * w, np.linspace(births[0], births[1], 80) / w, window=window)
    if len(seeds) < 3:
        raise RuntimeError(f"{len(seeds)} saddles of the family at the seed order; three are needed")
    tp, t = track_saddles(field, Ip, seeds, seed_order * w, q * w)
    cl = [len(seeds) - 3, len(seeds) - 2, len(seeds) - 1]
    rest = [k for k in range(len(seeds)) if k not in cl]
    out: dict[str, Any] = {k: np.full(q.size, np.nan + 0j) for k in ("uniform", "leading", "spa", "X", "Y")}
    out["ambiguity"] = np.full(q.size, np.inf)
    for i, qq in enumerate(q):
        if not (np.all(np.isfinite(t[:, i])) and np.all(np.isfinite(tp[:, i]))):
            continue
        R = ReducedLine(field, Ip, qq, t[cl, i], tp[cl, i], eps)
        u = uniform_three_saddle(R.f, R.g, t[cl, i].tolist(), 1.0, d2f=R.f2, order=1)
        other = sum((orbit_term(field, Ip, qq, t[k, i], tp[k, i], eps) for k in rest), 0j)
        out["uniform"][i] = u["uniform"][0] + other
        out["leading"][i] = u["leading"][0] + other
        out["spa"][i] = u["spa"][0] + other
        out["X"][i], out["Y"][i] = u["X"][0], u["Y"][0]
        out["ambiguity"][i] = u["normal_form"]["ambiguity"]
    out.update({"orders": q, "seeds": seeds, "cluster": cl, "t_ion": tp, "t_rec": t})
    if grid:
        ed = window_edge(field, Ip) if edge is None else float(edge)
        bph = w * tp.real[np.isfinite(tp)]
        exc = w * (t - tp).real[np.isfinite(t)]
        bw = birth if birth is not None else (float(np.min(bph)) - 3 * ed, float(np.max(bph)) + 3 * ed)
        tm = float(tau_max) if tau_max is not None else float(np.max(exc)) + 3 * ed
        out["grid"] = periodic_lines(field, Ip, q, birth=bw, tau_max=tm, edge=ed, pts_per_cycle=pts_per_cycle,
                                     n_tau=n_tau, eps=eps)
        out.update({"birth_window": list(bw), "tau_max": tm, "edge": ed})
    return out
