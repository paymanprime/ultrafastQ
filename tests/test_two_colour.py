"""The omega + 2 omega Lewenstein model, its classical cusp, complex saddles, reduced line and grid lines
(semiclassical.two_colour).

Every check is an exact identity, a reduction to the monochromatic modules of the library or a published value; each
tolerance is stated in the test's docstring with the reason for it.
"""
import numpy as np
import pytest
from scipy.special import erf

from ultrafastq.semiclassical.saddlepoint import GaussianBound, quantum_orbits
from ultrafastq.semiclassical.sfa import periodic_sfa_amplitudes
from ultrafastq.semiclassical.two_colour import (
    ReducedLine,
    TwoColourField,
    classical_cusp,
    family_saddles,
    line_deviations,
    orbit_term,
    periodic_lines,
    return_map,
    track_saddles,
    window_edge,
)
from ultrafastq.semiclassical.uniform import orbit_terms

IP = 0.5
E1_C4B = float(np.sqrt(2e14 / 3.50944758e16))            # 2e14 W/cm^2
W_C4B = 1239.84193 / 2000 / 27.211386245988               # 2000 nm


def _cs(fun, t, h=1e-20):
    """The complex-step derivative Im f(t + i h)/h of a function real on the real axis: exact to round-off."""
    return np.imag(fun(np.asarray(t, float) + 1j * h)) / h


def _gauss(a, b, n=64):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (b - a) * x + 0.5 * (a + b), 0.5 * (b - a) * w


@pytest.fixture(scope="module")
def c4b():
    """The field of cell uniform-sfa-two-colour-cusp (E2/E1 = 0.5 at the relative phase 2.0621 rad, 2000 nm, 2e14
    W/cm^2) and the saddles of the second half-cycle family at order 286."""
    F = TwoColourField(E1_C4B, W_C4B, 0.5, 2.0621)
    s = family_saddles(F, IP, 286 * W_C4B, np.linspace(3.36, 3.80, 24) / W_C4B, window=(3.3, 3.85))
    return F, s


def test_field_integrals_and_action():
    """A' = -E, alpha' = A and (int A^2)' = A^2 by complex steps (round-off: 1e-12 of the scale), and the action
    S(t, t') against a 64-point Gauss-Legendre quadrature of (p_s + A)^2/2 + I_p over the excursion (an entire
    integrand over at most a period: round-off, 1e-11 relative), with int (p_s + A) = 0 (the electron returns)."""
    F = TwoColourField(E1_C4B, W_C4B, 0.5, 2.0621)
    t = 3.0 + np.linspace(0.0, F.period, 7)[:-1]
    a1 = F.E1 / F.omega
    assert np.max(np.abs(_cs(F.A, t) + F.E(t))) <= 1e-12 * F.E1
    assert np.max(np.abs(_cs(F.alpha, t) - F.A(t))) <= 1e-12 * a1
    assert np.max(np.abs(_cs(F.A2, t) - F.A(t) ** 2)) <= 1e-12 * a1**2
    for tp, tr in ((3.5 / F.omega, 7.9 / F.omega), (0.4 / F.omega, 4.6 / F.omega), (2.0 / F.omega, 8.2 / F.omega)):
        p = F.momentum(tr, tp)
        x, wq = _gauss(tp, tr)
        S = np.sum(wq * (0.5 * (p + F.A(x)) ** 2 + IP))
        assert abs(F.action(tr, tp, IP) - S) <= 1e-11 * abs(S)
        assert abs(np.sum(wq * (p + F.A(x)))) <= 1e-12 * a1 * (tr - tp)


def test_saddle_equations_and_hessian():
    """dS/dt = (p_s + A(t))^2/2 + I_p and dS/dt' = -((p_s + A(t'))^2/2 + I_p) (the saddle equations of ``residual``),
    and the three second derivatives of ``hessian``, by complex steps at real (t, t'): round-off, 1e-10 of the
    largest term."""
    F = TwoColourField(E1_C4B, W_C4B, 0.5, 2.0621)
    for tp, tr in ((3.5 / F.omega, 7.9 / F.omega), (0.4 / F.omega, 4.6 / F.omega), (5.0 / F.omega, 9.1 / F.omega)):
        def up(t, tp_):
            return 0.5 * (F.momentum(t, tp_) + F.A(t)) ** 2 + IP

        def down(t, tp_):
            return -(0.5 * (F.momentum(t, tp_) + F.A(tp_)) ** 2 + IP)
        St = _cs(lambda z: F.action(z, tp, IP), tr)
        Stp = _cs(lambda z: F.action(tr, z, IP), tp)
        assert abs(St - up(tr, tp)) <= 1e-10 * abs(up(tr, tp))
        assert abs(Stp - down(tr, tp)) <= 1e-10 * abs(up(tr, tp))
        Stt, Sttp, Stptp = F.hessian(tr, tp)
        scale = max(abs(Stt), abs(Sttp), abs(Stptp))
        assert abs(_cs(lambda z: up(z, tp), tr) - Stt) <= 1e-10 * scale
        assert abs(_cs(lambda z: up(tr, z), tp) - Sttp) <= 1e-10 * scale
        assert abs(_cs(lambda z: down(tr, z), tp) - Stptp) <= 1e-10 * scale
        Om = up(tr, tp)
        r = F.residual([tp, 0.0, tr, 0.0], Om, IP)
        assert abs(r[0] - (-down(tr, tp))) <= 1e-12 * abs(Om) and max(abs(r[1]), abs(r[2]), abs(r[3])) <= 1e-12 * abs(Om)


def test_monochromatic_return_energy():
    """Without the second harmonic the largest return energy of electrons born at rest is 3.17 U_p (Corkum, PRL 71,
    1994 (1993)); within the rounding of the published value (0.005)."""
    F = TwoColourField(1.0, 1.0, 0.0, 0.0)
    E = return_map(F, np.linspace(0.02, np.pi / 2 - 0.02, 400))[1]
    assert abs(np.nanmax(E) / F.Up - 3.17) < 0.005


def test_monochromatic_orbits_and_plain_terms():
    """For r = 0 the saddles of a family are those of saddlepoint.quantum_orbits (both solve the same equations to a
    residual of 1e-10: 1e-8 in phase), and the plain term of the reduced line is (q omega)^2/T g e^{i phi} of
    uniform.orbit_terms with eps = 0 (the two Gaussian factors are its two-dimensional one; round-off, 1e-9)."""
    E0, w, order = 0.0534, 0.0285, 61.0
    F = TwoColourField(E0, w, 0.0, 0.0)
    orbs = [o for o in quantum_orbits(E0, w, IP, order) if o["converged"]]
    assert len(orbs) == 2
    for o in orbs:
        s = family_saddles(F, IP, order * w, [o["t_ion"].real])
        k = int(np.argmin(np.abs(s[:, 1] - o["t_rec"])))
        assert w * (abs(s[k, 1] - o["t_rec"]) + abs(s[k, 0] - o["t_ion"])) < 1e-8
        ours = orbit_term(F, IP, order, o["t_rec"], o["t_ion"], eps=0.0)
        ot = orbit_terms(o["t_ion"], o["t_rec"], E0, w, GaussianBound(IP), order, eps=0.0)
        ref = (order * w) ** 2 / F.period * ot["g"] * np.exp(1j * ot["phi"])
        assert abs(ours / ref - 1) < 1e-9


def test_grid_lines_reduce_to_periodic_sfa_amplitudes():
    """For r = 0 and no birth window the grid lines are sfa.periodic_sfa_amplitudes with the same excursion weight
    and grid (the same sum in another order: round-off, 1e-10 of the largest line)."""
    E0, w, tau_max, edge = 0.0534, 0.057, 5.6, 0.3
    q = np.arange(11, 31, 2)
    g1 = periodic_lines(TwoColourField(E0, w, 0.0, 0.0), IP, q, tau_max=tau_max, edge=edge, pts_per_cycle=256,
                        n_tau=1500)
    g2 = periodic_sfa_amplitudes(E0, w, IP, q, tau_max=(tau_max + 4 * edge) / w, pts_per_cycle=256, n_tau=1500,
                                 excursion_weight=lambda tau: 0.5 * (1 - erf((w * np.asarray(tau) - tau_max) / edge)),
                                 matrix_element="gaussian")
    assert np.max(np.abs(g1 - g2)) <= 1e-10 * np.max(np.abs(g2))


def test_tracked_saddles_solve_the_saddle_equations(c4b):
    """The four saddles of the family followed from order 286 through the cusp (orders 270-294, with one requested
    energy 1e-11 a.u. from another: a near-duplicate path point) solve the saddle equations at every requested energy
    (Newton's relative step tolerance 1e-12 on times of a few hundred a.u. with derivatives below 0.1: 1e-9), stay
    distinct (1e-3 in omega t), and return to the seeds when followed back (1e-9 in omega t)."""
    F, s = c4b
    w = F.omega
    assert len(s) == 4
    om = np.array([270.0, 278.0, 286.0, 294.0, 286.0]) * w
    om[-1] += 1e-11
    tp, t = track_saddles(F, IP, s, 286 * w, om)
    assert np.all(np.isfinite(tp)) and np.all(np.isfinite(t))
    for j, O in enumerate(om):
        for k in range(len(s)):
            r = F.residual([tp[k, j].real, tp[k, j].imag, t[k, j].real, t[k, j].imag], O, IP)
            assert max(abs(x) for x in r) < 1e-9
        d = np.abs(t[:, j][:, None] - t[:, j][None, :]) + np.abs(tp[:, j][:, None] - tp[:, j][None, :])
        assert np.min(w * d[~np.eye(len(s), dtype=bool)]) > 1e-3
    back = track_saddles(F, IP, np.column_stack([tp[:, 3], t[:, 3]]), 294 * w, [286 * w])
    assert np.max(w * (np.abs(back[0][:, 0] - s[:, 0]) + np.abs(back[1][:, 0] - s[:, 1]))) < 1e-9


def test_reduced_line_is_stationary_at_the_saddles(c4b):
    """On the reduced line of the cusp cluster at order 286: h(t, t'(t)) = 0 off the saddles (Newton: 1e-12 of the
    scale 2 I_p), f'(t_k) = 0 at each saddle and f''(t_k) the Schur complement of ``f2``, from Cauchy integrals on a
    circle of radius 0.02/omega (32 points: geometric convergence, round-off amplified by 1/r and 2/r^2; 1e-10 of
    q omega and 1e-8 of |f''|), and g analytic on the circle (int g dz = 0 within 1e-10 of max |g|: no sign flip of
    the square root)."""
    F, s = c4b
    w = F.omega
    cl = [1, 2, 3]
    R = ReducedLine(F, IP, 286.0, s[cl, 1], s[cl, 0])
    th = 2 * np.pi * np.arange(32) / 32
    r = 0.02 / w
    for k in cl:
        z = s[k, 1] + r * np.exp(1j * th)
        tpz = R.ionization_time(z)
        assert np.max(np.abs((F.momentum(z, tpz) + F.A(tpz)) ** 2 + 2 * IP)) < 1e-12 * 2 * IP
        fz = R.f(z)
        d1 = np.mean(fz * np.exp(-1j * th)) / r
        d2 = 2 * np.mean(fz * np.exp(-2j * th)) / r**2
        assert abs(d1) < 1e-10 * 286 * w
        f2 = R.f2(np.array([s[k, 1]]))[0]
        assert abs(d2 - f2) < 1e-8 * abs(f2)
        gz = R.g(z)
        assert abs(np.mean(gz * np.exp(1j * th))) < 1e-10 * np.max(np.abs(gz))


def test_classical_cusp_is_where_the_inflection_slope_vanishes():
    """The phase of classical_cusp (bisection on the number of extrema of the return energy, bracket 6e-6 rad) is
    where the slope of the return energy at its inflection changes sign: a cubic fit over +-0.02 rad of birth phase
    (bias from the quartic term about 1e-7) gives slopes of opposite signs 1e-3 rad on either side; the inflection
    lies within 5 grid spacings (5e-3 rad) of the reported birth phase."""
    c = classical_cusp(0.5, 2.0, 2.1, n=401, iterations=14)
    lo, hi = c["bracket"]
    assert 2.0 < lo < c["phase"] < hi < 2.1 and hi - lo < 1e-5
    s = np.linspace(-1.0, 1.0, 201)
    slopes = []
    for ph in (lo - 1e-3, hi + 1e-3, c["phase"]):
        E = return_map(TwoColourField(1.0, 1.0, 0.5, ph), c["birth_phase"] + 0.02 * s)[1]
        c3, c2, c1, _ = np.polyfit(s, E, 3)
        slopes.append((c1 - c2**2 / (3 * c3), -c2 / (3 * c3)))
    assert slopes[0][0] * slopes[1][0] < 0
    assert abs(0.02 * slopes[2][1]) < 5e-3


def test_window_edge_and_line_deviations():
    """window_edge is sqrt(2) omega sigma with sigma = sqrt(2 (kappa + ln 10^3))/I_p and kappa = (2 I_p)^{3/2}/
    (1.8 E_1) (exact formula); line_deviations is zero for the grid itself and 0.1 for 1.1 times lines of constant
    modulus away from the ends (exact arithmetic)."""
    F = TwoColourField(E1_C4B, W_C4B, 0.5, 2.0621)
    kappa = 1.0 / (1.8 * E1_C4B)
    assert abs(window_edge(F, IP) - np.sqrt(2) * W_C4B * np.sqrt(2 * (kappa + np.log(1e3))) / IP) < 1e-14
    g = 3.0 * np.exp(1j * np.arange(12.0))
    q = np.arange(12)
    assert np.max(line_deviations(q, g, g)) == 0.0
    assert np.max(np.abs(line_deviations(q, 1.1 * g, g)[2:-2] - 0.1)) < 1e-14
