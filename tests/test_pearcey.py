"""The Pearcey integral, Picard-Lefschetz thimbles and the uniform cusp approximation.

Every check is a closed form, an exact identity or a convergence rate; each tolerance is stated in the test's docstring
with the reason for it.
"""
import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import airy, gamma

from ultrafastq.semiclassical.pearcey import (
    PEARCEY_ORIGIN,
    PEARCEY_X_ORIGIN,
    cusp_normal_form,
    pearcey,
    thimble_integral,
    uniform_three_saddle,
)


def _cauchy(fun, z0, r=0.6, n=48, k_max=3):
    """The derivatives 0..k_max of an entire function at z0 from Cauchy integrals on a circle of radius r (trapezoidal
    rule with n points: exact for the Taylor terms below degree n)."""
    th = 2 * np.pi * np.arange(n) / n
    F = fun(z0 + r * np.exp(1j * th))
    return [np.mean(F * np.exp(-1j * k * th)) * math.factorial(k) / r**k for k in range(k_max + 1)]


def _pearcey_derivatives(x0, y0, method="quad", r=0.6, n=48):
    """P, P_x, P_xx (circle in x) and P_y, P_yy, P_yyy (circle in y) at (x0, y0); the Pearcey equations need no mixed
    derivatives."""
    dx = _cauchy(lambda z: pearcey(z, y0 + 0 * z, method=method), x0, r, n, 2)
    dy = _cauchy(lambda z: pearcey(x0 + 0 * z, z, method=method), y0, r, n, 3)
    return {"P": dy[0], "x": dx[1], "xx": dx[2], "y": dy[1], "yy": dy[2], "yyy": dy[3]}


def _rotated_size(x, y):
    """The largest exponent of the rotated integrand, max_s (-s^4 - x s^2/sqrt 2 - y s sin(pi/8))."""
    s = np.linspace(-6, 6, 2001)[None, :]
    return np.max(-s**4 - np.asarray(x)[:, None] * s**2 / np.sqrt(2) - np.asarray(y)[:, None] * s * np.sin(np.pi / 8),
                  axis=1)


def test_closed_forms_at_the_origin():
    """P(0,0) = Gamma(1/4) e^{i pi/8}/2, dP/dx(0,0) = (i/2) Gamma(3/4) e^{3 i pi/8}, dP/dy(0,0) = 0 by all three methods
    (round-off of an O(1) sum: 1e-14); the second derivatives d2P/dx2 = -(1/2) Gamma(5/4) e^{5 i pi/8} and
    d2P/dy2 = -(1/2) Gamma(3/4) e^{3 i pi/8} (the general closed form at n = 2, j = 0 and n = 0, j = 1) from Cauchy
    integrals of the quadrature (amplification 2/r^2 of the 1e-15 round-off: 1e-12)."""
    for method in ("quad", "series", "thimble"):
        P, Px, Py = pearcey(0.0, 0.0, derivatives=True, method=method)
        assert abs(P - 0.5 * gamma(0.25) * np.exp(1j * np.pi / 8)) < 1e-14
        assert abs(P - PEARCEY_ORIGIN) < 1e-14 and abs(Px - PEARCEY_X_ORIGIN) < 1e-14 and abs(Py) < 1e-14
    d = _pearcey_derivatives(0.0, 0.0)
    assert abs(d["xx"] + 0.5 * gamma(1.25) * np.exp(5j * np.pi / 8)) < 1e-12
    assert abs(d["yy"] + 0.5 * gamma(0.75) * np.exp(3j * np.pi / 8)) < 1e-12


def test_differential_equations_at_random_complex_points():
    """dP/dx = -i d2P/dy2, 4 d3P/dy3 - 2x dP/dy - i y P = 0 and 4 d2P/dx2 + 2ix dP/dx + iy dP/dy + iP = 0 (DLMF 36.10
    for Psi_2, derived in the module) at random complex points, with every derivative from Cauchy integrals of P
    alone (48 nodes, radius 0.6: Taylor truncation far below 1e-14, round-off amplified at most 3!/0.6^3 = 28 times),
    to 1e-11 of the largest term; the returned dP/dx, dP/dy equal the Cauchy ones to the same tolerance."""
    rng = np.random.default_rng(7)
    for _ in range(5):
        x0 = complex(rng.uniform(-3, 3), rng.uniform(-1, 1))
        y0 = complex(rng.uniform(-3, 3), rng.uniform(-1, 1))
        d = _pearcey_derivatives(x0, y0)
        P = d["P"]
        scale = max(abs(P), abs(d["x"]), abs(4 * d["yyy"]), abs(x0 * d["y"]), abs(4 * d["xx"]), abs(y0 * P))
        assert abs(d["x"] + 1j * d["yy"]) < 1e-11 * scale
        assert abs(4 * d["yyy"] - 2 * x0 * d["y"] - 1j * y0 * P) < 1e-11 * scale
        assert abs(4 * d["xx"] + 2j * x0 * d["x"] + 1j * y0 * d["y"] + 1j * P) < 1e-11 * scale
        P1, Px, Py = pearcey(x0, y0, derivatives=True, method="quad")
        assert abs(P1 - P) < 1e-11 * scale and abs(Px - d["x"]) < 1e-11 * scale and abs(Py - d["y"]) < 1e-11 * scale


def test_quadrature_series_and_thimbles_agree():
    """Three independent evaluations: the series against the quadrature for |x|, |y| <= 2.5 (series cancellation below
    e^{x^2/4} 1e-16: 1e-13); the thimble sum against the quadrature where the rotated integrand stays below e^7
    (the quadrature's round-off bound e^7 1e-16 times the node count ~ 200: 1e-11); P(x, -y) = P(x, y) (1e-13)."""
    g = np.linspace(-2.5, 2.5, 6)
    X, Y = np.meshgrid(g, g)
    X = X + 0.3j * np.sin(3 * Y)
    for a, b in zip(pearcey(X, Y, derivatives=True, method="series"), pearcey(X, Y, derivatives=True, method="quad")):
        assert np.max(np.abs(a - b)) < 1e-13
    rng = np.random.default_rng(3)
    x, y = rng.uniform(-7, 7, 30), rng.uniform(-11, 11, 30)
    keep = _rotated_size(x, y) <= 7.0
    x, y = x[keep], y[keep]
    for a, b in zip(pearcey(x, y, derivatives=True, method="thimble"), pearcey(x, y, derivatives=True, method="quad")):
        assert np.max(np.abs(a - b)) < 1e-11
    assert np.max(np.abs(pearcey(x, -y) - pearcey(x, y))) < 1e-13
    assert np.max(np.abs(pearcey(x, -y, method="thimble") - pearcey(x, y, method="thimble"))) < 1e-13


def test_against_mpmath():
    """The quadrature and the thimble sum against mpmath on the rotated contour at 30 digits (1e-13)."""
    mp = pytest.importorskip("mpmath")
    mp.mp.dps = 30
    w = mp.exp(1j * mp.pi / 8)
    for x, y in ((0.3, -0.7), (-5.0, 0.5), (2.5 + 0.5j, -1 + 0.3j)):
        ref = complex(w * mp.quad(lambda s: mp.exp(-s**4 + 1j * x * w**2 * s**2 + 1j * y * w * s),
                                  [-mp.inf, -2, -1, 0, 1, 2, mp.inf]))
        assert abs(pearcey(x, y, method="quad") - ref) < 1e-13
        assert abs(pearcey(x, y, method="thimble") - ref) < 1e-13


def test_thimbles_at_large_arguments():
    """Inside the cusp (three real saddles t1 < t2 < t3) P equals the integral along the ray from t1 into the valley at
    9 pi/8, the real segment [t1, t3] and the ray from t3 into the valley at pi/8, where |exp(iS)| <= 1: a reference
    without cancellation (scipy quad to 1e-12 on a segment of length < 8: 1e-10).  Outside it, at large arguments
    (where the thimble of the dominant complex saddle meets the Stokes set of the real Pearcey function), the thimble
    sum satisfies the Pearcey equations with Cauchy derivatives of thimble values (radius 0.3, 32 nodes: 1e-9 of the
    largest term)."""
    w = np.exp(1j * np.pi / 8)
    for x, y in ((-25.0, 49.0), (-20.0, 5.0), (-12.0, 3.0)):
        assert 8 * x**3 + 27 * y**2 < 0
        t1, _, t3 = np.sort(np.roots([4.0, 0.0, 2 * x, y]).real)

        def S(t, x=x, y=y):
            return t**4 + x * t**2 + y * t
        right = quad(lambda s: np.exp(1j * S(t3 + s * w)) * w, 0, 8, complex_func=True, limit=400, epsabs=1e-13)[0]
        left = quad(lambda s: np.exp(1j * S(t1 - s * w)) * w, 0, 8, complex_func=True, limit=400, epsabs=1e-13)[0]
        seg = quad(lambda t: np.exp(1j * S(t)), t1, t3, complex_func=True, limit=2000, epsabs=1e-13, epsrel=1e-13)[0]
        ref = right + left + seg
        r = thimble_integral([0, y, x, 0, 1])
        assert r["ok"] and r["n"] == [1, 1, 1] and abs(r["value"] - ref) < 1e-10
        assert abs(pearcey(x, y) - ref) < 1e-10
    x0, y0 = 14.0, -70.0
    d = _pearcey_derivatives(x0, y0, method="thimble", r=0.3, n=24)
    scale = max(abs(d["P"]), abs(d["x"]), abs(4 * d["yyy"]), abs(x0 * d["y"]), abs(4 * d["xx"]), abs(y0 * d["P"]))
    assert abs(d["x"] + 1j * d["yy"]) < 1e-9 * scale
    assert abs(4 * d["yyy"] - 2 * x0 * d["y"] - 1j * y0 * d["P"]) < 1e-9 * scale
    assert abs(4 * d["xx"] + 2j * x0 * d["x"] + 1j * y0 * d["y"] + 1j * d["P"]) < 1e-9 * scale


def test_thimbles_give_airy_through_the_stokes_line():
    """Ai(x) = (1/2 pi) int exp(i (t^3/3 + x t)) dt (relative 1e-13, the quadrature's level) for x < 0 (two real
    saddles, both on the contour), x = 0 (a double saddle, merged), x > 0 (the positive axis is a Stokes line: the
    descent path of the subdominant saddle runs into the dominant one and is restarted off it) and complex x; the
    intersection numbers from the ascent paths equal those of the valley tree, and for x > 0 only the saddle
    i sqrt(x) contributes."""
    for x in (-6.0, -1.5, -0.2, 0.0, 0.4, 1.0, 3.0, 1.0 + 1.0j):
        r = thimble_integral([0, x, 0, 1 / 3])
        ai = airy(x)[0]
        assert r["ok"] and abs(r["value"] / (2 * np.pi) - ai) < 1e-13 * abs(ai)
        if x == 0:
            assert r["n"] == [None] and list(r["multiplicity"]) == [2]
            continue
        assert r["consistent"] and r["ascent_n"] == r["n"]
        if np.isreal(x) and x < 0:
            assert r["n"] == [1, 1]
        elif np.isreal(x):
            k = int(np.argmax(r["saddles"].imag))
            assert r["n"][k] == 1 and r["n"][1 - k] == 0 and abs(r["saddles"][k] - 1j * np.sqrt(x)) < 1e-12
            assert r["perturbed"]


def test_decomposition_of_the_pearcey_integral():
    """thimble_integral of t^4 + x t^2 + y t is P(x, y) (1e-13); inside the cusp the three real saddles each carry
    n = 1, outside one real saddle does; the contributions add up to the value (1e-14); along a scaled ray
    (x, y) = (lam^{1/2} X0, lam^{3/4} Y0) outside the cusp, where a single saddle contributes, the stationary-phase sum
    approaches P with a relative error O(1/lam): the error ratio between lam and 4 lam lies in [4^0.8, 4^1.2].  (Inside
    the cusp the three terms interfere and the relative error of their sum oscillates with lam, so the clean rate is
    a single-saddle statement.)"""
    for x, y in ((-3.0, 1.0), (2.0, -1.5), (-1.0, 3.0)):
        r = thimble_integral([0, y, x, 0, 1])
        assert abs(r["value"] - pearcey(x, y)) < 1e-13 and abs(np.sum(r["contributions"]) - r["value"]) < 1e-14
        real = np.abs(r["saddles"].imag) < 1e-12
        if 8 * x**3 + 27 * y**2 < 0:
            assert real.all() and r["n"] == [1, 1, 1]
        else:
            assert real.sum() == 1 and r["n"][int(np.nonzero(real)[0][0])] == 1
        assert r["consistent"]
    errs = []
    for lam in (25.0, 100.0, 400.0):
        rs = thimble_integral([0, -lam**0.75 * 0.5, lam**0.5 * 2.0, 0, 1], ascent=False)
        assert rs["n"].count(1) == 1
        errs.append(abs(rs["spa"] - rs["value"]) / abs(rs["value"]))
    for e1, e2 in zip(errs[:-1], errs[1:]):
        assert 4**0.8 <= e1 / e2 <= 4**1.2


def test_contour_chains():
    """A chain of valleys: the imaginary axis (0, 1, 0, -1) gives i P(-x, i y) (substitute u = i v) by the ray
    quadrature and by thimbles (1e-12); an adjacent chain (1, -1, 0, 0) by rays and by thimbles (1e-12); the four
    adjacent chains add up to zero and two of them to the real line (linearity of the rays, 1e-13)."""
    for x, y in ((0.7, -1.2), (-2.0 + 0.5j, 0.8)):
        lhs = pearcey(x, y, contour=(0, 1, 0, -1))
        assert abs(lhs - 1j * pearcey(-x, 1j * y)) < 1e-12
        assert abs(pearcey(x, y, contour=(0, 1, 0, -1), method="thimble") - lhs) < 1e-12
        adj = pearcey(x, y, contour=(1, -1, 0, 0), derivatives=True)
        for a, b in zip(adj, pearcey(x, y, contour=(1, -1, 0, 0), derivatives=True, method="thimble")):
            assert abs(a - b) < 1e-12
        rest = pearcey(x, y, contour=(0, 1, -1, 0)) + pearcey(x, y, contour=(0, 0, 1, -1))
        assert abs(adj[0] + rest + pearcey(x, y, contour=(-1, 0, 0, 1))) < 1e-13
        assert abs(adj[0] + pearcey(x, y, contour=(0, 1, -1, 0)) - pearcey(x, y)) < 1e-13


def test_uniform_is_exact_for_a_quartic_phase():
    """For f = t^4/4 + a t^2/2 + b t the map is linear, t = sqrt(2) u: x = a, y = sqrt(2) b, A = 0,
    kappa = 2^{-1/2}, and g = 1 + 0.3 t gives G(u) = sqrt(2) + 0.6 u exactly, so p = (sqrt 2, 0.6, 0), q = 0 and the
    uniform formula is exact for every lam (1e-11 against the thimble sum; map 1e-10), at the cusp point and on the
    symmetric line y = 0 included; the winding is 3 and the coefficients of G = 1 are (1, 0, 0) (1e-12)."""
    lam = np.array([5.0, 50.0, 400.0])
    for a, b in ((-1.0, 0.2), (0.0, 0.0), (0.5, -0.3), (-1.0, 0.0)):
        r = np.roots([1.0, 0.0, a, b])
        u = uniform_three_saddle(lambda t, a=a, b=b: t**4 / 4 + a * t**2 / 2 + b * t, lambda t: 1 + 0.3 * t, r, lam,
                                 order=1)
        ex = np.array([s["value"] for s in thimble_integral(np.outer(lam, [0, b, a / 2, 0, 0.25]), [1, 0.3],
                                                             ascent=False)])
        assert np.max(np.abs(u["uniform"] - ex) / np.abs(ex)) < 1e-11
        nf = u["normal_form"]
        assert abs(nf["x"] - a) < 1e-10 and abs(nf["y"] - np.sqrt(2) * b) < 1e-10 and abs(nf["A"]) < 1e-10
        assert abs(nf["kappa"] - 2**-0.5) < 1e-10
        assert np.max(np.abs(nf["p"] - [np.sqrt(2), 0.6, 0.0])) < 1e-10 and np.max(np.abs(nf["q"])) < 1e-10
        assert abs(nf["winding"] - 3) < 1e-9 and np.max(np.abs(nf["unit_check"] - [1, 0, 0])) < 1e-12


def _model(a, b, lam, eps=0.05):
    """int (1 + 0.3 t) exp(i lam (t^4/4 + a t^2/2 + b t + eps t^5)) dt: its three cluster saddles (the fourth sits
    near -1/(5 eps)) and the phase coefficients."""
    r = np.roots([5 * eps, 1.0, 0.0, a, b])
    return r[np.argsort(np.abs(r))][:3], lam * np.array([0.0, b, a / 2, 0.0, 0.25, eps])


def test_uniform_through_the_cusp_against_thimbles():
    """The quintic model on the scaled grid a = X0 lam^{-1/2}, b = Y0 lam^{-3/4}/sqrt(2) through the cusp region
    (inside, on the caustic side, at the cusp point, outside), against the exact contribution of the cluster (the
    thimble sum minus the far saddle's thimble).  Theory (module docstring): the order-0 relative error is O(1/lam)
    and the order-1 error O(1/lam^2), uniformly: their worst values over the grid fall by factors in
    [4^0.85, 4^1.15] and [4^1.7, 4^2.3] per factor 4 in lam, and the order-0 error stays below 1/lam (an O(1)
    constant).  The plain sum does not converge at a fixed scaled point near the caustic (its error at lam = 640 is
    at least half that at lam = 40) and is undefined (NaN, merged saddles) at the cusp point."""
    grid = ((-4.0, 1.0), (-2.0, 2.0), (0.0, 0.0), (1.0, -1.0), (-3.0, 2.8))
    worst0, worst1, spa_near = [], [], []
    for lam in (40.0, 160.0, 640.0):
        ab = [(X0 / np.sqrt(lam), Y0 / (np.sqrt(2) * lam**0.75)) for X0, Y0 in grid]
        exact = thimble_integral(np.array([_model(a, b, lam)[1] for a, b in ab]), [1, 0.3], ascent=False)
        e0, e1 = [], []
        for (X0, Y0), (a, b), th in zip(grid, ab, exact):
            assert th["ok"]
            far = int(np.argmin(np.abs(th["saddles"] + 4.0)))
            ref = th["value"] - th["contributions"][far]
            u = uniform_three_saddle(lambda t, a=a, b=b: t**4 / 4 + a * t**2 / 2 + b * t + 0.05 * t**5,
                                     lambda t: 1 + 0.3 * t, _model(a, b, lam)[0], lam, order=1)
            e0.append(abs(u["leading"][0] - ref) / abs(ref))
            e1.append(abs(u["uniform"][0] - ref) / abs(ref))
            if (X0, Y0) == (-2.0, 2.0):
                spa_near.append(abs(u["spa"][0] - ref) / abs(ref))
            if (X0, Y0) == (0.0, 0.0):
                assert np.isnan(u["spa"][0])
        worst0.append(max(e0))
        worst1.append(max(e1))
        assert worst0[-1] < 1.0 / lam
    for k in range(2):
        assert 4**0.85 <= worst0[k] / worst0[k + 1] <= 4**1.15
        assert 4**1.7 <= worst1[k] / worst1[k + 1] <= 4**2.3
    assert spa_near[-1] >= 0.5 * spa_near[0]


def test_normal_form_checks_and_inputs():
    """The normal form of a cluster off the origin with complex saddles reproduces the three phases (1e-12 of the
    phase scale) and passes its own checks; bad inputs raise."""
    f = lambda t: (t - 1) ** 4 / 4 + 0.2 * (t - 1) ** 2 + 0.05 * (t - 1) + 0.03 * (t - 1) ** 5 + 2.0  # noqa: E731
    r = np.roots(np.polyder(np.poly1d([0.03, 0.25, 0, 0.2, 0.05, 2.0])))
    sad = 1 + r[np.argsort(np.abs(r))][:3]
    nf = cusp_normal_form(f, sad)
    phi = nf["u"] ** 4 + nf["x"] * nf["u"] ** 2 + nf["y"] * nf["u"]
    assert np.max(np.abs(nf["A"] + phi - f(sad))) < 1e-12
    assert abs(nf["winding"] - 3) < 1e-9 and nf["ambiguity"] < 0.5
    with pytest.raises(ValueError):
        thimble_integral([1.0, 2.0])
    with pytest.raises(ValueError):
        thimble_integral([0, 0, -1j])                              # exp(t^2): the real line diverges
    with pytest.raises(ValueError):
        pearcey(1.0, 1.0, contour=(1, 1, 0, 0))
