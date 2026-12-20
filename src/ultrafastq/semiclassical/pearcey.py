# SPDX-License-Identifier: MIT
"""Three coalescing saddles: the Pearcey integral, Picard-Lefschetz thimbles and the uniform cusp approximation.

Two-colour drivers bring three quantum orbits together at a cusp of the harmonic orbits, where the Airy pair of
:func:`~ultrafastq.semiclassical.saddles.uniform_pair` fails.  The canonical integral of a cusp is Pearcey's (Pearcey,
Phil. Mag. 37, 311 (1946)),

    P(x, y) = int_R exp(i (t^4 + x t^2 + y t)) dt,

the function Psi_2(x, y) of DLMF section 36.2 (phase Phi_2(t; x, y) = t^4 + x t^2 + y t; Berry and Howls, NIST DLMF
chapter 36); a convention with exp(-i(...)) is its complex conjugate at conjugate arguments.  P is entire in x and y;
for complex arguments the integral runs from the valley of exp(i t^4) at arg t = 9 pi/8 to the one at pi/8.  This module
computes it, the exact decomposition of any polynomial-phase integral into steepest-descent thimbles, and the uniform
approximation of an integral with three nearby saddles that maps them onto P.  Atomic units do not enter: the module is
pure mathematics, and ``lam`` is the large parameter.

* :func:`pearcey` -- P, dP/dx and dP/dy, vectorized, for real or complex arguments, by three independent methods.
  ``"quad"``: the contour rotated onto t = s e^{i pi/8}, where exp(i t^4) = exp(-s^4),
  P = e^{i pi/8} int_R exp(-s^4 + i x e^{i pi/4} s^2 + i y e^{i pi/8} s) ds, by the trapezoidal rule, which converges
  faster than any power for this entire, super-exponentially decaying integrand; its round-off grows as the largest
  value of the rotated integrand, so it is used where that stays below e^7 (about x > -7.5 and |y| < 12 for real
  arguments), with errors below 1e-12 there (1e-15 near the origin).  ``"thimble"``: the Picard-Lefschetz sum below,
  for any argument.  ``"series"``: the Taylor series at the origin, d^n/dx^n d^{2j}/dy^{2j} P(0, 0) =
  (i^n (-1)^j / 2) Gamma((2n + 2j + 1)/4) e^{i pi (2n + 2j + 1)/8} (odd y-derivatives vanish), for |x|, |y| up to
  about 3.  The closed forms at the origin are
  P(0, 0) = Gamma(1/4) e^{i pi/8} / 2, dP/dx(0, 0) = (i/2) Gamma(3/4) e^{3 i pi/8}, dP/dy(0, 0) = 0.  Differentiating
  under the integral and integrating by parts gives the equations of DLMF section 36.10 for this convention,

      dP/dx = -i d^2P/dy^2,     4 d^3P/dy^3 - 2x dP/dy - i y P = 0,     4 d^2P/dx^2 + 2i x dP/dx + i y dP/dy + i P = 0,

  and P(x, -y) = P(x, y).  Two of the three saddles of the phase coalesce on the caustic 8 x^3 + 27 y^2 = 0 (the
  discriminant of 4t^3 + 2xt + y); inside it (x < 0) all three are real.
* :func:`thimble_integral` -- int_C g(t) exp(i S(t)) dt for a polynomial S of degree n >= 2 with complex coefficients
  and an entire amplitude g, C the real line (or any chain of valleys).  With F = i S, the Morse function is
  h = Re F = -Im S; the saddles t_k are the roots of S'.  The thimble J_k is the union of the two steepest-descent paths
  of h from t_k (the flow dt/du = -2u / F'(t), along which F falls as F(t_k) - u^2 and Im F = Re S stays constant);
  each ends in one of the n valleys at infinity, the sectors around arg t = (pi/2 - arg a_n + 2 pi v)/n where
  Re(i a_n t^n) -> -infinity.  The real line runs from the valley of its -infinity end to that of its +infinity end
  (an end on a valley boundary, as for a real leading coefficient, converges conditionally and is rotated into the
  adjacent valley; an end inside a hill makes the real-line integral diverge, and the valley-to-valley integral is its
  analytic continuation in the coefficients).  The decomposition C = sum_k n_k J_k (Witten, AMS/IP Stud. Adv. Math. 50,
  347 (2011); Berry and Howls, Proc. R. Soc. A 434, 657 (1991)) has the intersection numbers n_k = <C, K_k>: the
  signed number of crossings of the real line by the steepest-ascent path K_k of t_k, oriented so that
  <J_k, K_k> = +1.  They are confirmed by the boundaries: the critical points and the valleys form a tree whose edges
  are the descent paths, and the coefficients are the unique flow of the chain [v_+] - [v_-] through it (saddles closer
  than ``merge_tol`` are merged into one degenerate critical point with m + 1 descent paths).  Each path is a straight
  segment from the critical point followed by the flow, integrated (vectorized over all paths of a batch) by a
  Dormand-Prince 5(4) method with tolerance 1e-6, until F has fallen by 42; the integral along it is Gauss-Legendre
  quadrature on the cubic Hermite interpolant of the computed path.  By Cauchy's theorem this is the exact integral
  along a continuous path from the critical point into the valley, whatever the accuracy of the path, so the result is
  limited by the quadrature (about 1e-15 relative to the largest thimble).  On a Stokes line (for real coefficients
  the descent path of a complex saddle that meets the real axis runs into its conjugate) a path that comes closer to
  another saddle than 0.02/sqrt|S''| is restarted from a direction rotated by 0.02 (then -0.05, 0.15) rad, which is
  again exact.
* :func:`uniform_three_saddle` -- the uniform approximation of I(lam) = int g(t) exp(i lam f(t)) dt over a contour
  through three nearby saddles of an analytic f (Chester, Friedman and Ursell, Proc. Camb. Phil. Soc. 53, 599 (1957); for the cusp Connor and Farrelly, J. Chem. Phys. 75, 2831 (1981); review: Berry and Mount, Rep. Prog. Phys. 35, 315
  (1972)).  The conformal map f(t) = A + u^4 + x u^2 + y u sends the saddles t_k onto the roots u_k of
  phi'(u) = 4u^3 + 2xu + y.  The phases fix A, x, y: with the centred phases psi_k = f(t_k) - mean,
  Q2 = sum psi_k^2 = x^4/24 - (9/8) x y^2, Q3 = psi_1 psi_2 psi_3 = x^6/864 + (5/64) x^3 y^2 - (27/256) y^4 and
  A = mean f(t_k) + x^2/6, so s = x^2 solves s^4 - 16 Q2 s^2 - 256 Q3 s - (64/3) Q2^2 = 0 and
  y^2 = (x^4 - 24 Q2)/(27 x) (derived here).  Of the four solutions (each up to u -> i^m u) the conformal one makes the
  triangle of the u_k most similar to that of the t_k; the orientation u ~ kappa (t - t_c) with arg kappa closest to
  pi/8 maps the real t-line onto the real u-line.  The amplitude G(u) = g(t(u)) dt/du = p0 + p1 u + p2 u^2 + phi' H is
  split by its remainder modulo phi' (Hermite interpolation at the u_k), computed as contour integrals on a circle
  around the cluster, p0 = (1/2 pi i) oint g (4u^2 + 2x)/phi'(u) dt, p1 = (1/2 pi i) oint g 4u/phi'(u) dt,
  p2 = (1/2 pi i) oint g 4/phi'(u) dt with u = u(t) the root of u^4 + x u^2 + y u = f(t) - A followed around the circle
  (trapezoidal rule, points doubled until converged; :func:`cusp_normal_form` returns this lam-independent part):
  finite through the coalescence, where the saddle-by-saddle values dt/du = sqrt(phi''/f'') are 0/0.  Then

      I ~ e^{i lam A} [p0 lam^{-1/4} P(X, Y) - i p1 lam^{-1/2} P_y(X, Y) - i p2 lam^{-3/4} P_x(X, Y)],
      X = lam^{1/2} x,  Y = lam^{3/4} y.

  The neglected term (i/lam) int H'(u) e^{i lam phi} du makes the relative error O(1/lam) uniformly through the cusp;
  ``order=1`` adds it in the same form (the remainder of H' modulo phi'), leaving O(1/lam^2).  Far from the caustic
  the result reduces to the plain sum over the saddles, sum_k n_k g(t_k) e^{i lam f(t_k)} d_k sqrt(2 pi/(lam |f''|))
  (d_k the oriented descent direction), which the function also returns and which diverges on the caustic.  A fourth
  saddle joining the cluster (a swallowtail) is outside the three-saddle form: the root continuation around the circle
  then no longer closes (``ambiguity`` infinite), and the approximation must not be used there.

Checks (tests/test_pearcey.py): P, dP/dx, dP/dy and the second derivatives at the origin in closed form; the three
differential equations at random complex points with derivatives from Cauchy integrals of P alone; quadrature, series
and thimbles against each other and against mpmath; thimbles at large arguments against an integral along the real
segment between the outer saddles (no cancellation) and through the Pearcey equations; Airy's function from
S = t^3/3 + x t through the Stokes line x > 0, with the intersection numbers of the ascent paths equal to those of the
valley tree; chains of valleys (the imaginary axis gives i P(-x, iy)); the uniform approximation exact for a quartic
phase; and, for int (1 + 0.3 t) exp(i lam (t^4/4 + a t^2/2 + b t + eps t^5)) dt through the cusp against the exact
thimble value of the cluster, an error falling as 1/lam (1/lam^2 with ``order=1``) while the plain sum does not
converge near the caustic and is undefined at the cusp.
"""
from __future__ import annotations

import math
import warnings
from typing import Any, Callable, Optional, Sequence, Union

import numpy as np
from scipy.special import gammaln

__all__ = ["pearcey", "thimble_integral", "uniform_three_saddle", "cusp_normal_form", "PEARCEY_ORIGIN",
           "PEARCEY_X_ORIGIN"]

#: P(0, 0) = Gamma(1/4) e^{i pi/8} / 2
PEARCEY_ORIGIN = complex(0.5 * math.gamma(0.25) * np.exp(1j * np.pi / 8))
#: dP/dx(0, 0) = (i/2) Gamma(3/4) e^{3 i pi/8}
PEARCEY_X_ORIGIN = complex(0.5j * math.gamma(0.75) * np.exp(3j * np.pi / 8))

_THETA_P = np.pi / 8 + np.arange(4) * np.pi / 2           # valley centres of exp(i u^4)
_REAL_LINE_P = np.array([1, 0, -1, 0])                     # the real line: from the valley at 9 pi/8 to the one at pi/8
_GL8 = np.polynomial.legendre.leggauss(8)
_GL16 = np.polynomial.legendre.leggauss(16)
_DP_C = (0.0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0)
_DP_A = ((), (1 / 5,), (3 / 40, 9 / 40), (44 / 45, -56 / 15, 32 / 9),
         (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729),
         (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656),
         (35 / 384, 0.0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84))
_DP_E = (71 / 57600, 0.0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40)
_T_INT = 42.0                    # a path is integrated until F has fallen by this much (exp(-42) = 6e-19)
_QUAD_LIMIT = 7.0                # "auto" uses the quadrature where the rotated integrand stays below e^7


# ------------------------------------------------------------------------------------------------------ the quadrature
def _max_exponent(x: np.ndarray, y: np.ndarray, theta: float = np.pi / 8) -> np.ndarray:
    """The largest real part of the exponent -s^4 + i x e^{2i theta} s^2 + i y e^{i theta} s on the line
    t = s e^{i theta} (s real): the size of the rotated integrand, which sets the round-off of the quadrature."""
    s = np.linspace(-6.0, 6.0, 481)
    a = np.real(1j * x * np.exp(2j * theta))[:, None]
    b = np.real(1j * y * np.exp(1j * theta))[:, None]
    return np.max(-s**4 + a * s**2 + b * s, axis=1)


def _trapezoid_nodes(xm: float, ym: float) -> tuple[np.ndarray, float]:
    """Nodes and step of the trapezoidal rule on the rotated line for |x| <= xm, |y| <= ym: the step from the strip of
    analyticity (error ~ max_strip |f| exp(-2 pi delta / h) below e^-40 for the best delta), the range from the decay
    of exp(-s^4 + xm s^2 + ym |s|) below e^-40."""
    sig = np.linspace(0.0, 8.0, 801)
    best = 0.0
    for d in np.linspace(0.2, 3.0, 15):
        L = np.max(-sig**4 + 6 * sig**2 * d**2 - d**4 + xm * (sig + d) ** 2 + ym * (sig + d))
        best = max(best, 2 * np.pi * d / (max(L, 0.0) + 40.0))
    s = 0.5
    while -(s**4) + xm * s**2 + ym * s > -40.0:
        s += 0.05
    n = int(np.ceil(s / best))
    h = s / n
    return np.arange(-n, n + 1) * h, h


def _pearcey_quad(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The moments M_m = int t^m exp(i(t^4 + x t^2 + y t)) dt (m = 0, 1, 2) over the real line by the trapezoidal rule
    on t = s e^{i pi/8}; P = M_0, dP/dy = i M_1, dP/dx = i M_2."""
    if x.size == 0:
        return x.astype(complex), x.astype(complex), x.astype(complex)
    s, h = _trapezoid_nodes(float(np.max(np.abs(x))), float(np.max(np.abs(y))))
    w = np.exp(1j * np.pi / 8)
    out = [np.zeros(x.size, complex) for _ in range(3)]
    for lo in range(0, x.size, 512):                       # blocks keep the work array small
        sl = slice(lo, lo + 512)
        E = np.exp(-s[None, :] ** 4 + 1j * x[sl, None] * w**2 * s[None, :] ** 2 + 1j * y[sl, None] * w * s[None, :])
        for m in range(3):
            out[m][sl] = h * w ** (m + 1) * np.sum(E * s[None, :] ** m, axis=1)
    return out[0], out[1], out[2]


def _pearcey_rays(x: np.ndarray, y: np.ndarray, c: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The moments m = 0, 1, 2 over the chain sum_v c_v (ray from 0 to the valley v of exp(i u^4)) by composite
    Gauss-Legendre quadrature on each ray (the general contours of the uniform approximation)."""
    xm, ym = float(np.max(np.abs(x))) if x.size else 0.0, float(np.max(np.abs(y))) if y.size else 0.0
    smax = 0.5
    while -(smax**4) + xm * smax**2 + ym * smax > -42.0:
        smax += 0.05
    width = min(0.25, 6.0 / (2 * xm * smax + ym + 1.0))
    npan = int(np.ceil(smax / width))
    g, wg = _GL16
    edges = np.linspace(0.0, smax, npan + 1)
    s = ((edges[:-1, None] + edges[1:, None]) / 2 + (edges[1:, None] - edges[:-1, None]) / 2 * g[None, :]).ravel()
    ws = ((edges[1:, None] - edges[:-1, None]) / 2 * wg[None, :]).ravel()
    out = [np.zeros(x.size, complex) for _ in range(3)]
    for v in range(4):
        if c[v] == 0:
            continue
        e = np.exp(1j * _THETA_P[v])
        E = np.exp(-s[None, :] ** 4 + 1j * x[:, None] * e**2 * s[None, :] ** 2 + 1j * y[:, None] * e * s[None, :])
        for m in range(3):
            out[m] += c[v] * e ** (m + 1) * np.sum(E * (ws * s**m)[None, :], axis=1)
    return out[0], out[1], out[2]


def _pearcey_series(x: np.ndarray, y: np.ndarray, n_terms: int = 90) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The Taylor series at the origin (module docstring) and its term-by-term derivatives; P, dP/dx, dP/dy."""
    n = np.arange(n_terms)[:, None]
    j = np.arange(n_terms // 2)[None, :]
    k = 2 * n + 2 * j + 1
    logmag = gammaln(k / 4.0) - gammaln(n + 1.0) - gammaln(2 * j + 1.0)
    c = 0.5 * np.exp(logmag) * (1j**n) * ((-1.0) ** j) * np.exp(1j * np.pi * k / 8)
    xp = x[:, None] ** np.arange(n_terms)[None, :]
    yp = y[:, None] ** (2 * np.arange(n_terms // 2))[None, :]
    P = np.einsum("mn,nj,mj->m", xp, c, yp)
    xd = np.concatenate([np.zeros((x.size, 1), complex), xp[:, :-1] * np.arange(1, n_terms)[None, :]], axis=1)
    Px = np.einsum("mn,nj,mj->m", xd, c, yp)
    jj = 2 * np.arange(n_terms // 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        yd = np.where(jj[None, :] > 0, jj[None, :] * y[:, None] ** np.maximum(jj - 1, 0)[None, :], 0.0)
    Py = np.einsum("mn,nj,mj->m", xp, c, yd)
    return P, Px, Py


# ------------------------------------------------------------------------------------------------- thimble machinery
def _rows_polyval(coef: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Polynomials ``coef[b]`` (highest power first) at ``t[b, ...]``."""
    shape = (-1,) + (1,) * (t.ndim - 1)
    acc: np.ndarray = np.zeros(t.shape, complex) + coef[:, 0].reshape(shape)
    for k in range(1, coef.shape[1]):
        acc = acc * t + coef[:, k].reshape(shape)
    return acc


def _taylor(coef_h: Sequence[complex], t0: complex, k: int) -> list[complex]:
    """p(t0), p'(t0), ..., p^(k)(t0) of the polynomial ``coef_h`` (highest power first) by repeated synthetic
    division (the remainders are p^(j)(t0)/j!)."""
    c = [complex(v) for v in coef_h]
    out = []
    fact = 1.0
    for j in range(k + 1):
        if not c:
            out.append(0j)
            continue
        acc, new = 0j, []
        for v in c:
            acc = acc * t0 + v
            new.append(acc)
        out.append(new[-1] * fact)
        c = new[:-1]
        fact *= j + 1
    return out


_STAGES = tuple(tuple((j, a) for j, a in enumerate(_DP_A[i]) if a != 0.0) for i in range(7))
_ERR = tuple((j, e) for j, e in enumerate(_DP_E) if e != 0.0)


def _flows(Fh: np.ndarray, t0: np.ndarray, sign: np.ndarray, u_rec: np.ndarray, u_need: np.ndarray,
           r_class: np.ndarray, theta_ref: np.ndarray, n_deg: int, length: np.ndarray, others: np.ndarray,
           near: np.ndarray, *, rtol: float = 1e-6, max_iter: int = 3000, max_steps: int = 800) -> dict[str, Any]:
    """Integrate dt/du = sign 2u / F'(t) from u = 0 at ``t0`` for a batch of branches (``Fh``: rows of F, highest power
    first) with a Dormand-Prince 5(4) step per branch (error per step below rtol (|t| + ``length``)).  Points with
    u <= ``u_rec`` are recorded; below a finite ``u_rec`` the steps keep 2u h <= 2 (so that the integrand changes by
    at most e^2 per step) and land on it, beyond it they may grow by half of u.  A branch stops when u >= ``u_need``,
    |t| >= ``r_class`` and arg t lies within pi/(4n) of a centre theta_ref + 2 pi v/n, whose index v it returns.
    Returns the records (sorted by branch), the end points, the sector indices and success flags (False after a stall:
    the path closer than ``near`` to one of the critical points ``others`` (rows, NaN-padded), as where it runs into
    another saddle on a Stokes line; the flow invariant F(t(u)) = F(t0) + sign u^2 broken by more than 1e-3 (1 + u^2); a step below 1e-10 (1 + u); or more than ``max_steps`` steps)."""
    B = t0.size
    dF = Fh[:, :-1] * np.arange(Fh.shape[1] - 1, 0, -1)[None, :]
    F0 = _rows_polyval(Fh, t0.astype(complex))
    u = np.zeros(B)
    t = t0.astype(complex).copy()
    k1 = np.zeros(B, complex)
    u_cap = np.where(np.isfinite(u_rec), u_rec, 0.0)
    h = np.full(B, 0.05)
    active = np.ones(B, bool)
    ok = np.zeros(B, bool)
    sector = np.full(B, -1)
    steps = np.zeros(B, int)
    rec_b, rec_u, rec_t, rec_k = [np.arange(B)], [u.copy()], [t.copy()], [k1.copy()]
    n_iter = 0
    for n_iter in range(int(max_iter)):
        a = np.nonzero(active)[0]
        if a.size == 0:
            break
        ua, ta, ha, sg, cf = u[a], t[a], h[a], sign[a], dF[a]
        below = ua < u_cap[a] - 1e-14
        lim = np.where(below, np.minimum(np.minimum(0.5, 1.0 / np.maximum(ua, 1e-3)), u_cap[a] - ua),
                       np.maximum(0.5 * ua, 0.25))
        ha = np.minimum(ha, lim)
        ks = [k1[a]]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for i in range(1, 7):
                inc = ks[0] * 0.0
                for j, c in _STAGES[i]:
                    inc = inc + c * ks[j]
                ti = ta + ha * inc
                if i == 6:
                    tn = ti
                ks.append(sg * 2.0 * (ua + _DP_C[i] * ha) / _rows_polyval(cf, ti))
            er = ks[0] * 0.0
            for j, c in _ERR:
                er = er + c * ks[j]
            en = np.abs(ha * er) / (rtol * (np.maximum(np.abs(ta), np.abs(tn)) + length[a]))
        good = np.isfinite(en) & np.isfinite(tn) & np.isfinite(ks[6]) & (en <= 1.0)
        fac = np.where(np.isfinite(en), np.clip(0.9 * np.maximum(en, 1e-10) ** -0.2, 0.2, 5.0), 0.1)
        h[a] = ha * np.where(good, fac, np.minimum(fac, 0.5))
        steps[a] += 1
        acc = a[good]
        if acc.size:
            u[acc] = ua[good] + ha[good]
            t[acc] = tn[good]
            k1[acc] = ks[6][good]
            drift = np.abs(_rows_polyval(Fh[acc], t[acc]) - F0[acc] - sign[acc] * u[acc] ** 2)
            held = drift <= 1e-3 * (1.0 + u[acc] ** 2)
            with np.errstate(invalid="ignore"):
                held &= ~np.any(np.abs(t[acc][:, None] - others[acc]) < near[acc], axis=1)
            active[acc[~held]] = False
            acc = acc[held]
            keep = u[acc] <= u_rec[acc] + 1e-12
            if keep.any():
                rec_b.append(acc[keep])
                rec_u.append(u[acc[keep]])
                rec_t.append(t[acc[keep]])
                rec_k.append(k1[acc[keep]])
            phi = (np.angle(t[acc]) - theta_ref[acc]) * n_deg / (2 * np.pi)
            frac = phi - np.round(phi)
            done = (u[acc] >= u_need[acc] - 1e-12) & (np.abs(t[acc]) >= r_class[acc]) & (np.abs(frac) < 0.125)
            fin = acc[done]
            ok[fin] = True
            sector[fin] = np.mod(np.round(phi[done]).astype(int), n_deg)
            active[fin] = False
        dead = a[(h[a] < 1e-10 * (1.0 + u[a])) | (steps[a] > max_steps)]
        active[dead] = False
    rb = np.concatenate(rec_b)
    order = np.argsort(rb, kind="stable")
    return {"branch": rb[order], "u": np.concatenate(rec_u)[order], "t": np.concatenate(rec_t)[order],
            "dt": np.concatenate(rec_k)[order], "end": t, "sector": sector, "ok": ok, "iterations": n_iter}


def _path_integrals(rec: dict[str, Any], branches: np.ndarray, Fh: np.ndarray, F_ref: np.ndarray,
                    amp: Callable[[np.ndarray], np.ndarray], n_amp: int) -> np.ndarray:
    """int G(t) exp(F(t) - F_ref) dt along the recorded paths of ``branches`` (sorted; the cubic Hermite interpolant of
    each path, 8-point Gauss-Legendre on each step).  ``Fh``, ``F_ref``: per branch.  Returns (n_amp, len(branches))."""
    out = np.zeros((n_amp, branches.size), complex)
    b = rec["branch"]
    sel = np.nonzero((b[1:] == b[:-1]) & np.isin(b[1:], branches))[0]
    if sel.size == 0:
        return out
    pos = np.searchsorted(branches, b[sel])
    u0, u1 = rec["u"][sel], rec["u"][sel + 1]
    t0, t1, m0, m1 = rec["t"][sel], rec["t"][sel + 1], rec["dt"][sel], rec["dt"][sel + 1]
    H = (u1 - u0)[:, None]
    xg, wg = _GL8
    s = 0.5 * (xg + 1.0)
    h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
    d00, d10, d01, d11 = 6 * s**2 - 6 * s, 3 * s**2 - 4 * s + 1, -6 * s**2 + 6 * s, 3 * s**2 - 2 * s
    tq = h00 * t0[:, None] + h10 * H * m0[:, None] + h01 * t1[:, None] + h11 * H * m1[:, None]
    dq = d00 * t0[:, None] + d10 * H * m0[:, None] + d01 * t1[:, None] + d11 * H * m1[:, None]   # = H dt/du
    with np.errstate(under="ignore", over="ignore", invalid="ignore"):
        wq = np.exp(_rows_polyval(Fh[pos], tq) - F_ref[pos][:, None]) * dq * (0.5 * wg)[None, :]
    G = amp(tq)
    for i in range(n_amp):
        v = np.sum(G[i] * wq, axis=1)
        out[i] = np.bincount(pos, v.real, branches.size) + 1j * np.bincount(pos, v.imag, branches.size)
    return out


def _segment_integrals(ta: np.ndarray, tb: np.ndarray, Fh: np.ndarray, F_ref: np.ndarray,
                       amp: Callable[[np.ndarray], np.ndarray], n_amp: int) -> np.ndarray:
    """int G(t) exp(F(t) - F_ref) dt on the straight segments ta -> tb (16-point Gauss-Legendre); (n_amp, B)."""
    xg, wg = _GL16
    s = 0.5 * (xg + 1.0)
    d = (tb - ta)[:, None]
    tq = ta[:, None] + d * s[None, :]
    with np.errstate(under="ignore", over="ignore", invalid="ignore"):
        wq = np.exp(_rows_polyval(Fh, tq) - F_ref[:, None]) * d * (0.5 * wg)[None, :]
    G = amp(tq)
    return np.stack([np.sum(G[i] * wq, axis=1) for i in range(n_amp)])


def _batch_roots(D: np.ndarray) -> np.ndarray:
    """Roots of the rows of D (highest power first, nonzero leading coefficient) from companion matrices, polished by
    three Newton steps that are kept where they lower the residual."""
    M, k = D.shape
    if k == 2:
        r = -D[:, 1:] / D[:, :1]
    else:
        C = np.zeros((M, k - 1, k - 1), complex)
        C[:, 0, :] = -D[:, 1:] / D[:, :1]
        C[:, np.arange(1, k - 1), np.arange(k - 2)] = 1.0
        r = np.asarray(np.linalg.eigvals(C))
    D1 = D[:, :-1] * np.arange(k - 1, 0, -1)[None, :]
    for _ in range(3):
        with np.errstate(divide="ignore", invalid="ignore"):
            f0 = _rows_polyval(D, r)
            step = f0 / _rows_polyval(D1, r)
            better = np.isfinite(step) & (np.abs(_rows_polyval(D, r - step)) <= np.abs(f0))
        r = np.where(better, r - step, r)
    return np.asarray(r)


def _cluster(roots: np.ndarray, tol: float) -> list[list[complex]]:
    """Group roots closer than ``tol`` (single linkage): a list of member lists."""
    groups: list[list[complex]] = []
    for z in roots:
        hit = [g for g in groups if min(abs(z - w) for w in g) < tol]
        merged = [complex(z)]
        for g in hit:
            merged += g
            groups.remove(g)
        groups.append(merged)
    return groups


def _valley_geometry(coef_h: np.ndarray) -> tuple[int, float, float]:
    """Degree n, the reference angle theta_0 of the valleys of exp(i S) (centres theta_0 + 2 pi v/n) and the radius
    beyond which the leading term dominates, max_k |a_k/a_n|^{1/(n-k)} (``coef_h``: highest power first)."""
    n = coef_h.size - 1
    an = coef_h[0]
    theta0 = (np.pi / 2 - np.angle(an)) / n
    r_dom = max([abs(coef_h[n - k] / an) ** (1.0 / (n - k)) for k in range(n) if coef_h[n - k] != 0] + [0.0])
    return n, float(theta0), float(r_dom)


def _end_valley(n: int, theta0: float, an: complex, direction: float) -> int:
    """The valley of the end of the real line at angle ``direction`` (0 or pi): inside a valley, or rotated into the
    adjacent one from a boundary; ValueError inside a hill."""
    c = math.cos(np.pi / 2 + np.angle(an) + n * direction)
    if c > 1e-9:
        raise ValueError("the real-line integral diverges at this end (it lies inside a hill of exp(i S)); "
                         "give the contour as a chain of valleys")
    phi = (direction - theta0) * n / (2 * np.pi)
    return int(np.mod(np.round(phi), n))


def _real_line_chain(coef_h: np.ndarray) -> np.ndarray:
    """The real line as a chain of valleys: +1 at the valley of the +infinity end, -1 at that of the -infinity end."""
    n, theta0, _ = _valley_geometry(coef_h)
    chain = np.zeros(n)
    chain[_end_valley(n, theta0, coef_h[0], 0.0)] += 1.0
    chain[_end_valley(n, theta0, coef_h[0], np.pi)] -= 1.0
    return chain


def _decompose(coefs: np.ndarray, amp: Callable[[np.ndarray], np.ndarray], n_amp: int, chains: np.ndarray, *,
               merge_tol: float = 1e-4, ascent: bool = False, integrals: bool = True,
               rtol: float = 1e-6) -> list[dict[str, Any]]:
    """The Picard-Lefschetz decomposition of a batch of polynomial phases (rows ``coefs``: increasing powers, one
    degree n) for the valley chains ``chains`` (one row of n coefficients per phase).  One dict per phase: ``value``
    (n_amp,), ``ok``, ``nodes`` (critical points: centre, multiplicity, F = i S there, descent directions), ``flow``
    and ``branch_*`` (per descent path: node, direction, valley, integral), ``n`` (coefficient of each simple saddle's
    thimble), ``thimbles``, ``ascent_n`` (from the ascent paths), ``directions`` (d_k of each simple saddle)."""
    M, n1 = coefs.shape
    n = n1 - 1
    CH = coefs[:, ::-1].astype(complex)                            # highest power first
    FH = 1j * CH
    D = CH[:, :-1] * np.arange(n, 0, -1)[None, :]                    # S'
    roots = _batch_roots(D)
    items: list[dict[str, Any]] = []
    keys = ("item", "node", "dir", "t_node", "t_start", "sign", "r_class", "theta", "kind", "length")
    cols: dict[str, list[Any]] = {k: [] for k in keys}
    for m in range(M):
        _, theta0, r_dom = _valley_geometry(CH[m])
        groups = _cluster(roots[m], merge_tol * max(1.0, r_dom))
        centres = np.array([np.mean(g) for g in groups])
        r_class = 4.0 * r_dom + 2.0 * float(np.max(np.abs(centres)))
        nodes = []
        for q, g in enumerate(groups):
            c = complex(centres[q])
            mult = len(g)
            r_clu = max(abs(np.array(g) - c)) if mult > 1 else 0.0
            gaps = [abs(c - centres[q2]) - (max(abs(np.array(g2) - centres[q2])) if len(g2) > 1 else 0.0)
                    for q2, g2 in enumerate(groups) if q2 != q]
            r_sep = min(gaps) if gaps else np.inf
            der = _taylor(FH[m], c, mult + 2)
            if mult == 1:
                d = complex(np.exp(0.5j * (np.pi - np.angle(der[2]))))
                delta = math.sqrt(0.5 / max(abs(der[2]), 1e-300))
                if abs(der[3]) > 0:
                    delta = min(delta, 0.3 * abs(der[2]) / abs(der[3]))
                dirs, asc = [d, -d], [1j * d, -1j * d]
            else:
                cc = der[mult + 1] / math.factorial(mult + 1)
                base = (np.pi - np.angle(cc)) / (mult + 1)
                dirs = [complex(np.exp(1j * (base + 2 * np.pi * j / (mult + 1)))) for j in range(mult + 1)]
                delta = max((0.25 / max(abs(cc), 1e-300)) ** (1.0 / (mult + 1)), 10.0 * r_clu)
                asc = []
            delta = max(min(delta, 0.2 * r_sep), 1e-12 * (1.0 + abs(c)))
            # a path closer than this to the point has run into it (a Stokes line): 1 % of its distance to the other
            # points, and for a simple saddle 0.02 / sqrt|F''| (a restart rotated by 0.02 passes it ~7 times farther)
            near_q = 0.01 * r_sep if np.isfinite(r_sep) else np.inf
            if mult == 1:
                near_q = min(near_q, 0.02 / math.sqrt(max(abs(der[2]), 1e-300)))
            nodes.append({"centre": c, "mult": mult, "members": g, "F": der[0], "dirs": dirs, "delta": delta,
                          "r_sep": r_sep, "near": near_q})
            for kind, ds, sg, th in ((0, dirs, -1.0, theta0), (1, asc if ascent else [], 1.0, theta0 + np.pi / n)):
                for j, d in enumerate(ds):
                    for key, val in (("item", m), ("node", q), ("dir", j), ("t_node", c), ("t_start", c + delta * d),
                                     ("sign", sg), ("r_class", r_class), ("theta", th), ("kind", kind),
                                     ("length", r_dom + abs(c) + 10 * delta)):
                        cols[key].append(val)
        items.append({"theta0": theta0, "nodes": nodes})
    A = {k: np.asarray(v) for k, v in cols.items()}
    A["t_node"], A["t_start"] = A["t_node"].astype(complex), A["t_start"].astype(complex)
    nb = A["item"].size
    Fh_all = FH[A["item"]]
    F_ref = np.array([items[m]["nodes"][q]["F"] for m, q in zip(A["item"], A["node"])], complex)
    descent = A["kind"] == 0
    tau_s = np.maximum(np.real(F_ref - _rows_polyval(Fh_all, A["t_start"])), 0.0)
    u_rec = np.where(descent, np.sqrt(np.maximum(_T_INT - tau_s, 0.25)) if integrals else 0.0, np.inf)
    u_need = np.where(descent, u_rec, 0.0)
    pert = np.zeros(nb)
    P_max = max(len(it["nodes"]) for it in items)
    others = np.full((nb, P_max), np.nan + 0j)
    near = np.zeros((nb, P_max))
    for b in range(nb):
        nds = items[A["item"][b]]["nodes"]
        js = [q for q in range(len(nds)) if q != A["node"][b]]
        others[b, :len(js)] = [nds[q]["centre"] for q in js]
        near[b, :len(js)] = [nds[q]["near"] for q in js]
    rec = _flows(Fh_all, A["t_start"], A["sign"], u_rec, u_need, A["r_class"], A["theta"], n, A["length"], others, near,
                 rtol=rtol)
    for eps in (2e-2, -5e-2, 0.15):                              # Stokes lines: restart from rotated directions
        bad = np.nonzero(~rec["ok"])[0]
        if bad.size == 0:
            break
        A["t_start"][bad] = A["t_node"][bad] + (A["t_start"][bad] - A["t_node"][bad]) * np.exp(1j * eps)
        pert[bad] += eps
        sub = _flows(Fh_all[bad], A["t_start"][bad], A["sign"][bad], u_rec[bad], u_need[bad], A["r_class"][bad],
                     A["theta"][bad], n, A["length"][bad], others[bad], near[bad], rtol=rtol)
        keep = ~np.isin(rec["branch"], bad)
        for key in ("branch", "u", "t", "dt"):
            rec[key] = np.concatenate([rec[key][keep], bad[sub["branch"]] if key == "branch" else sub[key]])
        order = np.argsort(rec["branch"], kind="stable")
        for key in ("branch", "u", "t", "dt"):
            rec[key] = rec[key][order]
        for key in ("end", "sector", "ok"):
            rec[key][bad] = sub[key]
    desc = np.nonzero(descent)[0]
    branch_int = np.zeros((n_amp, nb), complex)
    if integrals and desc.size:
        seg = _segment_integrals(A["t_node"][desc], A["t_start"][desc], Fh_all[desc], F_ref[desc], amp, n_amp)
        branch_int[:, desc] = seg + _path_integrals(rec, desc, Fh_all[desc], F_ref[desc], amp, n_amp)
    asc_paths: dict[int, np.ndarray] = {}
    if ascent:
        asc_idx = np.nonzero(~descent)[0]
        rb = rec["branch"]
        for b in asc_idx:
            asc_paths[int(b)] = rec["t"][rb == b]
    results = []
    for m in range(M):
        nodes = items[m]["nodes"]
        sel = desc[A["item"][desc] == m]
        p = len(nodes)
        G = np.zeros((n + p, sel.size))
        for e, b in enumerate(sel):
            if rec["sector"][b] >= 0:
                G[rec["sector"][b], e] = 1.0
            G[n + A["node"][b], e] = 1.0
        rhs = np.concatenate([np.asarray(chains[m], float), np.zeros(p)])
        flow, *_ = np.linalg.lstsq(G, rhs, rcond=None)
        fl = np.round(flow)
        tree = bool(np.all(rec["ok"][sel]) and np.allclose(flow, fl, atol=1e-6) and np.allclose(G @ fl, rhs, atol=1e-9)
                    and np.linalg.matrix_rank(G) == sel.size)
        logw = np.array([nodes[A["node"][b]]["F"] for b in sel], complex)
        with np.errstate(over="ignore", invalid="ignore"):
            bint = branch_int[:, sel] * np.exp(logw)[None, :]
        used = fl != 0
        value = (bint[:, used] @ fl[used]) if used.any() else np.zeros(n_amp, complex)
        n_k: list[Optional[int]] = []
        asc_n: list[Optional[int]] = []
        J: list[np.ndarray] = []
        dk: list[complex] = []
        for q, nd in enumerate(nodes):
            es = np.nonzero(A["node"][sel] == q)[0]
            if nd["mult"] == 1:
                ep, em = es[A["dir"][sel[es]] == 0][0], es[A["dir"][sel[es]] == 1][0]
                n_k.append(int(fl[ep]))
                J.append(bint[:, ep] - bint[:, em])
                dk.append(nd["dirs"][0])
            else:
                n_k.append(None)
                J.append(np.full(n_amp, np.nan + 0j))
                dk.append(complex(np.nan, np.nan))
            asc_n.append(None)
            if ascent and nd["mult"] == 1:
                ia = np.nonzero((A["item"] == m) & (A["kind"] == 1) & (A["node"] == q))[0]
                bp, bm = int(ia[A["dir"][ia] == 0][0]), int(ia[A["dir"][ia] == 1][0])
                if rec["ok"][bp] and rec["ok"][bm]:
                    poly = np.concatenate([asc_paths[bm][::-1], [nd["centre"]], asc_paths[bp]])
                    up = np.imag(poly) >= 0
                    cross = np.nonzero(up[1:] != up[:-1])[0]
                    asc_n[-1] = int(np.sum(np.where(up[cross + 1], 1, -1)))
            # orientation convention: n_k >= 0, and Re d_k >= 0 for a thimble the contour does not use
            nq = n_k[-1]
            if nq is not None and (nq < 0 or (nq == 0 and (dk[-1].real, dk[-1].imag) < (0.0, 0.0))):
                n_k[-1], J[-1], dk[-1] = -nq, -J[-1], -dk[-1]
                aq = asc_n[-1]
                asc_n[-1] = None if aq is None else -aq
        results.append({"value": value, "ok": tree, "valleys": items[m]["theta0"] + 2 * np.pi * np.arange(n) / n,
                        "nodes": nodes, "flow": fl, "branch_node": A["node"][sel], "branch_dir": A["dir"][sel],
                        "branch_valley": rec["sector"][sel], "branch_integral": bint, "perturbed": pert[sel],
                        "perturbed_any": bool(np.any(pert[A["item"] == m] != 0)),
                        "n": n_k, "thimbles": J, "ascent_n": asc_n, "directions": dk})
    return results


def _amplitude(amplitude: Any) -> tuple[Callable[[np.ndarray], np.ndarray], Callable[[complex], complex]]:
    """The amplitude as a function returning shape (1,) + t.shape, and as a scalar function."""
    if amplitude is None:
        return (lambda t: np.ones((1,) + np.shape(t), complex)), (lambda t: 1.0 + 0j)
    if callable(amplitude):
        fn = amplitude
        return (lambda t: (np.asarray(fn(t), complex) * np.ones(np.shape(t)))[None, ...]), \
            (lambda t: complex(np.asarray(fn(np.asarray([t], complex)), complex).ravel()[0]))
    c = np.asarray(amplitude, complex)
    return (lambda t: np.polynomial.polynomial.polyval(t, c)[None, ...]), \
        (lambda t: complex(np.polynomial.polynomial.polyval(t, c)))


def thimble_integral(phase: Any, amplitude: Union[None, Sequence[complex], Callable[..., Any]] = None, *,
                     contour: Optional[Sequence[float]] = None, ascent: bool = True, merge_tol: float = 1e-4,
                     rtol: float = 1e-6) -> Union[dict[str, Any], list[dict[str, Any]]]:
    """The integral int_C g(t) exp(i S(t)) dt and its Picard-Lefschetz decomposition (module docstring).

    Parameters
    ----------
    phase : sequence of complex, or 2-D array
        Coefficients (a_0, a_1, ..., a_n) of S(t) = sum a_k t^k, increasing powers, n >= 2, a_n != 0; a 2-D array is a
        batch of phases of one degree (one row each), decomposed together, and a list of results is returned.
    amplitude : None, sequence or callable
        g = 1 (None), a polynomial (coefficients in increasing powers) or a vectorized entire function of t.
    contour : sequence, optional
        The contour as a chain of valleys (one coefficient per valley, in the order of ``"valleys"``, summing to
        zero); default the real line.
    ascent : bool
        Also count the crossings of the real line by the steepest-ascent paths (``"ascent_n"``, ``"consistent"``).
    merge_tol : float
        Saddles closer than this (times max(1, the radius where the leading term dominates)) form one critical point.
    rtol : float
        Tolerance of the path integration (the value does not depend on it; see the module docstring).

    Returns
    -------
    dict (or list of dict)
        ``"value"``; ``"saddles"`` (critical points), ``"multiplicity"``, ``"phase_values"`` S(t_k); ``"n"`` (the
        coefficient of each thimble, from the valley tree; None for a merged point) and ``"ascent_n"`` (from the ascent
        paths), ``"consistent"`` (they agree); ``"thimbles"`` (the integral over J_k, oriented so that n_k >= 0, and
        with Re d_k >= 0 where n_k = 0), ``"contributions"`` (each critical point's part of the value),
        ``"directions"`` d_k (the oriented descent direction at t_k); ``"spa_terms"``
        (n_k g(t_k) e^{i S(t_k)} d_k sqrt(2 pi/|S''(t_k)|)) and their sum ``"spa"``; ``"valleys"`` (centre angles),
        ``"chain"``, ``"ok"`` (the descent paths reached valleys and form a tree) and ``"perturbed"`` (a path was
        restarted off a Stokes line).
    """
    coefs = np.atleast_2d(np.asarray(phase, complex))
    batch = np.ndim(phase) == 2
    while coefs.shape[1] > 1 and np.all(coefs[:, -1] == 0):
        coefs = coefs[:, :-1]
    if coefs.shape[1] < 3 or np.any(coefs[:, -1] == 0):
        raise ValueError("the phase must be a polynomial of degree 2 or more (one degree for a batch)")
    n = coefs.shape[1] - 1
    amp, amp1 = _amplitude(amplitude)
    if contour is None:
        chains = np.array([_real_line_chain(c[::-1]) for c in coefs])
    else:
        chain = np.asarray(contour, float)
        if chain.size != n or abs(chain.sum()) > 1e-12:
            raise ValueError("contour: one coefficient per valley, summing to zero")
        chains = np.tile(chain, (coefs.shape[0], 1))
    res = _decompose(coefs, amp, 1, chains, merge_tol=merge_tol, ascent=ascent, rtol=rtol)
    out = []
    for r, c, chain in zip(res, coefs, chains):
        ch = c[::-1]
        nodes = r["nodes"]
        S = np.array([complex(np.polyval(ch, nd["centre"])) for nd in nodes])
        S2 = np.polyder(ch, 2)
        contrib, spa = [], []
        for q, nd in enumerate(nodes):
            used = (r["branch_node"] == q) & (r["flow"] != 0)
            contrib.append(complex(np.sum(r["branch_integral"][0, used] * r["flow"][used])) if used.any() else 0j)
            if nd["mult"] == 1:
                nk = r["n"][q]
                spa.append(0j if nk == 0 else nk * amp1(nd["centre"]) * np.exp(1j * S[q]) * r["directions"][q]
                           * math.sqrt(2 * np.pi / abs(complex(np.polyval(S2, nd["centre"])))))
            else:
                spa.append(complex(np.nan, np.nan))
        simple = [q for q, nd in enumerate(nodes) if nd["mult"] == 1]
        out.append({"value": complex(r["value"][0]), "saddles": np.array([nd["centre"] for nd in nodes]),
                    "multiplicity": np.array([nd["mult"] for nd in nodes]), "phase_values": S, "n": r["n"],
                    "ascent_n": r["ascent_n"],
                    "consistent": bool(ascent and all(r["ascent_n"][q] == r["n"][q] for q in simple)),
                    "thimbles": np.array([complex(J[0]) for J in r["thimbles"]]), "contributions": np.array(contrib),
                    "directions": np.array(r["directions"], complex), "spa_terms": np.array(spa, complex),
                    "spa": complex(np.sum(spa)), "valleys": r["valleys"], "chain": chain, "ok": r["ok"],
                    "perturbed": bool(r["perturbed_any"])})
    if not all(o["ok"] for o in out):
        warnings.warn("a descent path did not reach a valley or the paths do not form a tree: the value is not the "
                      "integral (see 'ok')", RuntimeWarning, stacklevel=2)
    return out if batch else out[0]


# ------------------------------------------------------------------------------------------------------- the function
def _pearcey_thimble(x: np.ndarray, y: np.ndarray, chain: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The moments m = 0, 1, 2 by the thimble decomposition of t^4 + x t^2 + y t (batch)."""
    M = x.size
    if M == 0:
        return x.astype(complex), x.astype(complex), x.astype(complex)
    coefs = np.zeros((M, 5), complex)
    coefs[:, 1], coefs[:, 2], coefs[:, 4] = y, x, 1.0

    def amp(t: np.ndarray) -> np.ndarray:
        return np.stack([np.ones_like(t), t, t * t])
    res = _decompose(coefs, amp, 3, np.tile(chain.astype(float), (M, 1)))
    bad = [i for i, r in enumerate(res) if not r["ok"]]
    if bad:
        raise RuntimeError(f"thimble decomposition failed at {len(bad)} point(s), e.g. x={x[bad[0]]}, y={y[bad[0]]}")
    vals = np.array([r["value"] for r in res])
    return vals[:, 0], vals[:, 1], vals[:, 2]


def pearcey(x: Any, y: Any, *, derivatives: bool = False, method: str = "auto",
            contour: Optional[Union[Sequence[int], np.ndarray]] = None
            ) -> Union[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Pearcey's integral P(x, y) = int exp(i (t^4 + x t^2 + y t)) dt (DLMF Psi_2), vectorized over broadcast real or
    complex ``x``, ``y``.

    ``method``: ``"auto"`` (quadrature where the rotated integrand stays below e^7, thimbles elsewhere), ``"quad"``,
    ``"thimble"`` or ``"series"`` (module docstring).  ``contour``: a chain of the valleys of exp(i t^4) at
    pi/8 + v pi/2 (v = 0..3, coefficients summing to zero) instead of the real line (1, 0, -1, 0); evaluated on rays
    from the origin ("quad", or "auto" in its range) or by thimbles.  Returns P, or (P, dP/dx, dP/dy) with
    ``derivatives`` (for a chain, its integral and the same derivatives)."""
    xb, yb = np.broadcast_arrays(np.asarray(x, complex), np.asarray(y, complex))
    shape = xb.shape
    xf, yf = xb.ravel(), yb.ravel()
    chain = _REAL_LINE_P if contour is None else np.asarray(contour, int)
    if chain.size != 4 or chain.sum() != 0:
        raise ValueError("contour: four valley coefficients summing to zero")
    real_line = bool(np.array_equal(chain, _REAL_LINE_P))
    if method == "series":
        if not real_line:
            raise ValueError("the series is that of the real-line integral")
        out = _pearcey_series(xf, yf)
    else:
        M0, M1, M2 = (np.zeros(xf.size, complex) for _ in range(3))
        if method == "auto":
            use_quad = np.ones(xf.size, bool)
            for v in ([0] if real_line else [v for v in range(4) if chain[v]]):
                use_quad &= _max_exponent(xf, yf, _THETA_P[v]) <= _QUAD_LIMIT
        elif method in ("quad", "thimble"):
            use_quad = np.full(xf.size, method == "quad")
        else:
            raise ValueError("method must be 'auto', 'quad', 'thimble' or 'series'")
        iq, it = np.nonzero(use_quad)[0], np.nonzero(~use_quad)[0]
        if iq.size:
            vals = _pearcey_quad(xf[iq], yf[iq]) if real_line else _pearcey_rays(xf[iq], yf[iq], chain)
            M0[iq], M1[iq], M2[iq] = vals
        if it.size:
            M0[it], M1[it], M2[it] = _pearcey_thimble(xf[it], yf[it], chain)
        out = (M0, 1j * M2, 1j * M1)
    if derivatives:
        return out[0].reshape(shape), out[1].reshape(shape), out[2].reshape(shape)
    return out[0].reshape(shape)


# ------------------------------------------------------------------------------------------- the uniform approximation
def _invariants_to_xy(Q2: complex, Q3: complex) -> list[tuple[complex, complex]]:
    """The solutions (x, y) of Q2 = x^4/24 - (9/8) x y^2, Q3 = x^6/864 + (5/64) x^3 y^2 - (27/256) y^4, one per root s
    of s^4 - 16 Q2 s^2 - 256 Q3 s - (64/3) Q2^2 = 0 (s = x^2; the others follow by u -> i^m u)."""
    out = []
    for s in np.roots([1.0, 0.0, -16.0 * Q2, -256.0 * Q3, -(64.0 / 3.0) * Q2**2]) if (Q2 != 0 or Q3 != 0) else [0j] * 4:
        x = complex(np.sqrt(complex(s)))
        scale = abs(Q2) ** 0.25 + abs(Q3) ** (1.0 / 6.0)
        if abs(x) > 1e-7 * scale:
            w = (x**4 - 24.0 * Q2) / (27.0 * x)
        else:
            x, w = 0j, complex(np.sqrt(complex(-256.0 * Q3 / 27.0)))
        out.append((x, complex(np.sqrt(complex(w)))))
    return out


def _refine_xy(psi: np.ndarray, x: complex, y: complex, up: np.ndarray) -> tuple[complex, complex, np.ndarray]:
    """Newton steps on the paired phases phi(u_k) - mean = psi_k (u_k the roots of 4u^3 + 2xu + y followed from
    ``up``), with d phi(u_k)/dx = u_k^2 and d phi(u_k)/dy = u_k (phi'(u_k) = 0): linear in y, where the invariants give
    only y^2 (whose rounding would leave y wrong by the square root of it near y = 0).  Kept while the residual
    falls."""
    perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]

    def resid(xv: complex, yv: complex, prev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        r = np.roots([4.0, 0.0, 2.0 * xv, yv]).astype(complex) if (xv != 0 or yv != 0) else np.zeros(3, complex)
        uk = min((r[list(p)] for p in perms), key=lambda v: float(np.sum(np.abs(v - prev))))
        ph = 0.5 * xv * uk**2 + 0.75 * yv * uk
        return psi - (ph - np.mean(ph)), uk
    res, uk = resid(x, y, up)
    for _ in range(8):
        J = -np.column_stack([uk**2 - np.mean(uk**2), uk - np.mean(uk)])
        step, *_ = np.linalg.lstsq(J, -res, rcond=None)
        xn, yn = x + step[0], y + step[1]
        rn, un = resid(xn, yn, uk)
        if not np.linalg.norm(rn) < np.linalg.norm(res):
            break
        x, y, res, uk = complex(xn), complex(yn), rn, un
    return x, y, uk


def _circle_roots(F: np.ndarray, x: complex, y: complex, start: complex, ratio: np.ndarray) -> tuple[np.ndarray, float]:
    """The root u of u^4 + x u^2 + y u = F followed along the samples F (closest to ``start`` at the first, then to the
    previous root times ``ratio``); also the worst ratio of the chosen root's distance from the prediction to that of
    the next root (small = unambiguous)."""
    N = F.size
    C = np.zeros((N, 4, 4), complex)
    C[:, 0, 1], C[:, 0, 2], C[:, 0, 3] = -x, -y, F
    C[:, 1, 0], C[:, 2, 1], C[:, 3, 2] = 1.0, 1.0, 1.0
    R = np.linalg.eigvals(C)
    u = np.zeros(N, complex)
    worst = 0.0
    pred = start
    for m in range(N):
        d = np.abs(R[m] - pred)
        o = np.argsort(d)
        u[m] = R[m, o[0]]
        worst = max(worst, float(d[o[0]] / max(d[o[1]], 1e-300)))
        pred = u[m] * ratio[(m + 1) % N]
    d = np.abs(R[0] - pred)
    closed = bool(np.argmin(d) == np.argmin(np.abs(R[0] - u[0])))
    return u, (worst if closed else np.inf)


def _contour_coefficients(tau: np.ndarray, u: np.ndarray, gv: np.ndarray, x: complex, y: complex,
                          tc: complex) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """p (remainder of G modulo phi'), q (the same for H'), the coefficients of G = 1, du/dt and phi'(u) from equally
    spaced samples on the circle (trapezoidal rule; du/dt by spectral differentiation of u(theta))."""
    N = tau.size
    k = np.fft.fftfreq(N, 1.0 / N)
    k = np.where(np.abs(k) == N // 2, 0.0, k) if N % 2 == 0 else k
    du = np.fft.ifft(1j * k * np.fft.fft(u)) / (1j * (tau - tc))
    d1 = 4 * u**3 + 2 * x * u + y
    d2 = 12 * u**2 + 2 * x
    wts = (tau - tc) / N                                  # (1/2 pi i) oint h dt -> sum h (t - t_c) / N
    w = [4 * u**2 + 2 * x, 4 * u, 4 + 0 * u]
    wd = [8 * u, 4 + 0 * u, 0 * u]
    p = np.array([np.sum(wts * gv * wk / d1) for wk in w])
    unit = np.array([np.sum(wts * du * wk / d1) for wk in w])
    Hs = (gv / du - (p[0] + p[1] * u + p[2] * u**2)) / d1
    q = np.array([-np.sum(wts * du * Hs * (wd[i] * d1 - w[i] * d2) / d1**2) for i in range(3)])
    return p, q, unit, du, d1


def cusp_normal_form(f: Callable[..., Any], saddles: Sequence[complex], *, g: Optional[Callable[..., Any]] = None,
                     radius: Optional[float] = None, n_contour: int = 128, max_contour: int = 4096) -> dict[str, Any]:
    """The lam-independent part of the uniform approximation (module docstring): the map f(t) = A + u^4 + x u^2 + y u
    of the cluster of three ``saddles`` of ``f`` (vectorized, analytic), and the amplitude coefficients of ``g``
    (vectorized, analytic; default 1).

    The circle of the contour integrals has its centre at the mean of the saddles and radius at least 1.6 times the
    largest distance of a saddle from it (or ``radius``), doubled until |f - A| on it exceeds 1e-4 max(1, |A|) (the
    roots u(t) are then accurate to about 1e-12).  The trapezoidal rule starts with ``n_contour`` points (128 resolve
    the poles at the saddles to (1/1.6)^128 ~ 1e-26) and doubles them, up to ``max_contour``, until the coefficients
    from N and N/2 points agree to 1e-10 (``quadrature_error``), which a rapidly varying g needs.  The circle must not
    enclose another saddle or a singularity of f or g.

    Returns ``A``, ``x``, ``y``, ``kappa`` (u ~ kappa (t - t_c)), ``u`` (the u_k of the input saddles, in their
    order), ``p`` (p0, p1, p2), ``q`` (the same for H', the order-1 term), ``t_c``, ``radius``, the circle data
    (``tau``, ``u_circle``, ``du_dt``) and the checks ``similarity`` (relative residual of u_k ~ kappa (t_k - t_c)),
    ``phase_mismatch`` (max |f(t_k) - A - phi(u_k)|), ``winding`` (of phi'(u(t)) around the circle; 3),
    ``ambiguity`` (worst ratio in the root continuation; < 0.5), ``unit_check`` (the coefficients of G = 1: (1, 0, 0)
    to the accuracy of the circle quadrature), ``n_contour`` (the points used) and ``quadrature_error`` (the relative
    difference of p from N and N/2 points)."""
    t = np.asarray(saddles, complex).ravel()
    if t.size != 3:
        raise ValueError("three saddles are needed")
    gfun: Callable[..., Any] = (lambda z: np.ones_like(z)) if g is None else g
    fk = np.asarray(f(t), complex)
    tc = complex(np.mean(t))
    psi = fk - np.mean(fk)
    Q2, Q3 = complex(np.sum(psi**2)), complex(np.prod(psi))
    best = None
    dt = t - tc
    norm_t = float(np.sum(np.abs(dt) ** 2))
    perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    for x, y in _invariants_to_xy(Q2, Q3):
        uk = np.roots([4.0, 0.0, 2.0 * x, y]).astype(complex) if (x != 0 or y != 0) else np.zeros(3, complex)
        A = complex(np.mean(fk) + x**2 / 6.0)
        ph = 0.5 * x * uk**2 + 0.75 * y * uk
        mis, perm = min((max(abs(fk[k] - A - ph[p[k]]) for k in range(3)), p) for p in perms)
        up = uk[list(perm)]
        kappa = complex(np.sum(np.conj(dt) * up) / norm_t) if norm_t > 0 else 0j
        nu = float(np.sum(np.abs(up) ** 2))
        sim = float(np.sqrt(np.sum(np.abs(up - kappa * dt) ** 2) / nu)) if nu > 0 else 0.0
        key = (round(sim, 3), mis)
        if best is None or key < best[0]:
            best = (key, x, y, A, up, kappa, sim, mis)
    assert best is not None
    _, x, y, A, up, kappa, sim, mis = best
    x, y, up = _refine_xy(psi, x, y, up)
    A = complex(np.mean(fk) + x**2 / 6.0)
    mis = float(np.max(np.abs(fk - A - (0.5 * x * up**2 + 0.75 * y * up))))
    r_cl = float(np.max(np.abs(dt)))
    R = max(1.6 * r_cl, float(radius) if radius else 0.0, 1e-9 * (1.0 + abs(tc)))
    N = int(n_contour)
    th = 2 * np.pi * np.arange(N) / N
    for _ in range(80):
        tau = tc + R * np.exp(1j * th)
        Fc = np.asarray(f(tau), complex) - A
        if np.mean(np.abs(Fc)) > 1e-4 * max(1.0, abs(A)):
            break
        R *= 2.0
    if kappa == 0 or sim > 0.3:                       # a degenerate or ill-shaped cluster: kappa from the Taylor term
        a4 = complex(np.mean(Fc * np.exp(-4j * th))) / R**4
        kappa = complex(a4 ** 0.25) if a4 != 0 else 1.0 + 0j
    # orientation: u -> i^{-m} u with arg(kappa) closest to pi/8 (the real t-line onto the real u-line)
    m = int(np.argmin([abs(np.angle(kappa * 1j ** (-j) * np.exp(-1j * np.pi / 8))) for j in range(4)]))
    rot = 1j ** (-m)
    x, y, up, kappa = x * (-1) ** m, y * 1j**m, up * rot, kappa * rot
    # the trapezoidal rule on N points, doubled until the coefficients from N and N/2 points agree to 1e-10 (the
    # rule converges geometrically, so the N-point error is about the square of that difference)
    while True:
        th = 2 * np.pi * np.arange(N) / N
        tau = tc + R * np.exp(1j * th)
        Fc = np.asarray(f(tau), complex) - A
        u, amb = _circle_roots(Fc, x, y, kappa * (tau[0] - tc), np.exp(1j * (th - np.roll(th, 1))))
        gv = np.asarray(gfun(tau), complex) * np.ones(N)
        p, q, unit, du, d1 = _contour_coefficients(tau, u, gv, x, y, tc)
        p_half, q_half, _, _, _ = _contour_coefficients(tau[::2], u[::2], gv[::2], x, y, tc)
        quad_err = float(np.max(np.abs(p - p_half)) / max(float(np.max(np.abs(p))), 1e-300))
        q_err = float(np.max(np.abs(q - q_half)) / max(float(np.max(np.abs(q))), float(np.max(np.abs(p))), 1e-300))
        if (quad_err < 1e-10 and q_err < 1e-8) or N >= int(max_contour):
            break
        N *= 2
    dphase = np.angle(np.roll(d1, -1) / d1)
    winding = float(np.sum(dphase) / (2 * np.pi))
    # pair the input saddles with the u_k (the permutation found above) and refine the u_k as roots of phi'
    uk = np.roots([4.0, 0.0, 2.0 * x, y]).astype(complex) if (x != 0 or y != 0) else np.zeros(3, complex)
    u_in = np.array([uk[int(np.argmin(np.abs(uk - z)))] for z in up])
    return {"A": A, "x": complex(x), "y": complex(y), "kappa": kappa, "u": u_in, "t": t, "t_c": tc, "p": p, "q": q,
            "radius": R, "tau": tau, "u_circle": u, "du_dt": du, "similarity": sim, "phase_mismatch": float(mis),
            "winding": winding, "ambiguity": amb, "unit_check": unit, "phases": fk, "n_contour": N,
            "quadrature_error": quad_err}


def uniform_three_saddle(f: Callable[..., Any], g: Optional[Callable[..., Any]], saddles: Sequence[complex], lam: Any,
                         *, d2f: Optional[Callable[..., Any]] = None, contour: Union[str, Sequence[int]] = "real",
                         radius: Optional[float] = None, n_contour: int = 128, max_contour: int = 4096,
                         order: int = 0, spa: bool = True) -> dict[str, Any]:
    """The uniform (Pearcey) approximation of int g(t) exp(i lam f(t)) dt over a contour through three nearby saddles
    of ``f`` (module docstring), with the plain sum over the saddles.

    Parameters
    ----------
    f, g : callable
        Vectorized analytic functions of complex t (``g`` None for 1).
    saddles : sequence of 3 complex
        The saddles of f in the cluster (e.g. followed in a parameter with
        :func:`~ultrafastq.semiclassical.saddles.continue_roots`).
    lam : float or array
        The large parameter(s) (> 0); the map is computed once.
    d2f : callable, optional
        f''; default from a Cauchy integral on the circle of :func:`cusp_normal_form`.
    contour : "real" or sequence of 4 int
        The image of the contour in the u-plane: the real line (a contour that crosses the cluster from left to right
        along the real axis) or a chain of the valleys of exp(i u^4) at pi/8 + v pi/2.
    order : int
        0 (relative error O(1/lam)) or 1 (with the next term, O(1/lam^2)).
    spa : bool
        Also return the plain sum over the saddles (intersection numbers from the thimbles of the normal form).

    Returns
    -------
    dict
        ``"lam"``, ``"uniform"`` (of the requested order), ``"leading"`` and ``"correction"`` (the order-0 value and
        the order-1 term), ``"spa"`` (NaN where two saddles of the normal form merge), ``"spa_terms"`` (3 x len(lam),
        in the order of ``saddles``), ``"n"`` (their intersection numbers), ``"X"``, ``"Y"``, ``"pearcey"``
        (P, P_x, P_y at (X, Y)) and ``"normal_form"`` (:func:`cusp_normal_form`).
    """
    nf = cusp_normal_form(f, saddles, g=g, radius=radius, n_contour=n_contour, max_contour=max_contour)
    lam_a = np.atleast_1d(np.asarray(lam, float))
    if np.any(lam_a <= 0):
        raise ValueError("lam must be positive")
    chain = _REAL_LINE_P if (isinstance(contour, str) and contour == "real") else np.asarray(contour, int)
    X, Y = np.sqrt(lam_a) * nf["x"], lam_a**0.75 * nf["y"]
    P, Px, Py = pearcey(X, Y, derivatives=True, contour=chain)
    p, q, A = nf["p"], nf["q"], nf["A"]
    l4 = lam_a**-0.25
    with np.errstate(over="ignore", invalid="ignore"):
        ph = np.exp(1j * lam_a * A)
        lead = ph * (p[0] * l4 * P - 1j * p[1] * l4**2 * Py - 1j * p[2] * l4**3 * Px)
        corr = (1j / lam_a) * ph * (q[0] * l4 * P - 1j * q[1] * l4**2 * Py - 1j * q[2] * l4**3 * Px)
    out = {"lam": lam_a, "uniform": lead + corr if order >= 1 else lead, "leading": lead, "correction": corr, "X": X,
           "Y": Y, "pearcey": (P, Px, Py), "normal_form": nf, "order": int(order)}
    if spa:
        t, tc, tau = nf["t"], nf["t_c"], nf["tau"]
        wts = (tau - tc) / tau.size
        fv = np.asarray(f(tau), complex)
        if d2f is not None:
            f2 = np.asarray(d2f(t), complex)
        else:
            f2 = np.array([2.0 * np.sum(wts * fv / (tau - z) ** 3) for z in t])
        dudt = np.array([np.sum(wts * nf["u_circle"] / (tau - z) ** 2) for z in t])
        gk = np.ones(3, complex) if g is None else np.asarray(g(t), complex) * np.ones(3)
        coefs = np.zeros((lam_a.size, 5), complex)
        coefs[:, 1], coefs[:, 2], coefs[:, 4] = Y, X, 1.0
        dec = _decompose(coefs, lambda z: np.ones((1,) + z.shape, complex), 1,
                         np.tile(chain.astype(float), (lam_a.size, 1)), integrals=False)
        terms = np.full((3, lam_a.size), np.nan + 0j)
        nk = np.zeros((3, lam_a.size))
        for i, r in enumerate(dec):
            U = lam_a[i] ** 0.25 * nf["u"]
            for nd, n_, d_ in zip(r["nodes"], r["n"], r["directions"]):
                if nd["mult"] != 1 or not r["ok"]:
                    continue
                k = int(np.argmin(np.abs(U - nd["centre"])))
                dt_dir = d_ / dudt[k]
                nk[k, i] = n_
                terms[k, i] = (n_ * gk[k] * np.exp(1j * lam_a[i] * nf["phases"][k]) * dt_dir / abs(dt_dir)
                               * np.sqrt(2 * np.pi / (lam_a[i] * abs(f2[k]))))
        out.update({"spa_terms": terms, "spa": np.sum(terms, axis=0), "n": nk, "f2": f2, "du_dt_saddles": dudt})
    return out
