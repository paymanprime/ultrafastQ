""""""
import numpy as np
import pytest
from scipy.special import airy

from ultrafastq.semiclassical.saddles import (
    continue_roots,
    continuous_power,
    continuous_sign,
    focal_crossings,
    stokes_multiplier,
    uniform_pair,
)
from ultrafastq.semiclassical.uniform import complex_cutoff, uniform_spectrum, uniform_vs_grid

AU_EV = 27.211386245988


def test_uniform_pair_is_exact_for_the_airy_integral_through_the_coalescence():
    """I(x) = int (1 + a u) exp(i(u^3/3 - x u)) du = 2 pi [Ai(-x) - i a Ai'(-x)] exactly; the uniform pair built from the
    two stationary-phase terms alone reproduces it along a path from far below the coalescence (x = 8) through it and
    beyond (x = -4, where one saddle grows and must be dropped), with branches followed continuously."""
    a = 0.3
    xs = np.linspace(8.0, -4.0, 1201) + 0.05j
    state, r_p, r_m, worst = None, None, None, 0.0
    for x in xs:
        up = np.sqrt(x)                                           # continuous along the path (Im x > 0)
        um = -up
        r_p = continuous_sign(np.sqrt(2 * np.pi / (-2j * up)), r_p)
        r_m = continuous_sign(np.sqrt(2 * np.pi / (-2j * um)), r_m)
        g_p, g_m = (1 + a * up) * r_p, (1 + a * um) * r_m
        phi_p, phi_m = up**3 / 3 - x * up, um**3 / 3 - x * um
        val, state = uniform_pair(g_p, g_m, phi_p, phi_m, state)
        ai, aip, _, _ = airy(-x)
        exact = 2 * np.pi * (ai - 1j * a * aip)
        worst = max(worst, abs(val - exact) / max(abs(exact), 1e-3))
    assert state["match"] < 1e-2                                  # the stationary-phase error at x = 8, where the branches are fixed
    assert worst < 1e-10


def test_stokes_multiplier_switches_the_subdominant_airy_term():
    """Ai(z) ~ z^{-1/4}/(2 sqrt(pi)) [e^{-xi} + i S e^{xi}] on |z| = 6 for 0 <= arg z <= pi, with Berry's multiplier
    S of the singulant F = -2 xi: the leading-order error stays at the 1 % level of the dominant term at every angle,
    while dropping the subdominant term fails on the negative axis."""
    th = np.linspace(0.0, np.pi, 181)
    z = 6.0 * np.exp(1j * th)
    xi = (2.0 / 3.0) * z**1.5
    S = stokes_multiplier(-2 * xi)
    pref = z ** (-0.25) / (2 * np.sqrt(np.pi))
    scale = np.abs(pref * np.exp(-xi)) + np.abs(pref * np.exp(xi)) * (th > 2 * np.pi / 3)
    with_s = pref * (np.exp(-xi) + 1j * S * np.exp(xi))
    without = pref * np.exp(-xi)
    exact = airy(z)[0]
    assert np.max(np.abs(with_s - exact) / scale) < 0.012
    assert np.abs(without - exact)[-1] / scale[-1] > 0.3
    assert abs(stokes_multiplier(4.0 + 0j) - 0.5) < 1e-12        # on the Stokes line


def test_continuation_branches_and_focal_points():
    """A root of z^3 = s e^{i pi s} followed from s = 0.2 to 2 stays on its branch (the principal cube root jumps);
    continuous powers and signs follow the analytic branch; sign changes count focal points."""
    def res(x, s):
        z = x[0] + 1j * x[1]
        f = z**3 - s * np.exp(1j * np.pi * s)
        return [f.real, f.imag]
    path = np.linspace(0.2, 2.0, 37)
    z0 = 0.2 ** (1 / 3) * np.exp(1j * np.pi * 0.2 / 3)
    xs, ok = continue_roots(res, [z0.real, z0.imag], path)
    assert ok.all()
    z = xs[:, 0] + 1j * xs[:, 1]
    assert np.allclose(z, path ** (1 / 3) * np.exp(1j * np.pi * path / 3), atol=1e-10)
    prev = None
    for s in path:
        prev = continuous_power(s * np.exp(1j * np.pi * s), 1 / 3, prev)
    assert abs(prev - 2 ** (1 / 3) * np.exp(2j * np.pi / 3)) < 1e-10
    assert continuous_sign(-1 + 0.01j, 1.0) == pytest.approx(1 - 0.01j)
    assert focal_crossings([1.0, 0.5, -0.2, -1.0, 0.3, 2.0]) == 2


def test_complex_cutoff_reproduces_the_lewenstein_cutoff_law():
    """The coalescence of the short and long saddles lies at Re Omega_c = I_p F(I_p/U_p) + 3.17 U_p with F -> 1.32 as
    I_p/U_p -> 0, falling slowly with I_p/U_p (Lewenstein et al. 1994)."""
    w, Ip = 0.057, 0.5
    F = []
    for ratio in (0.05, 0.5, 2.0):
        Up = Ip / ratio
        c = complex_cutoff(np.sqrt(4 * w**2 * Up), w, Ip)
        assert c["converged"] and c["Omega_c"].imag > 0
        F.append(c["F"])
    assert 1.31 < F[0] < 1.335
    assert F[0] > F[1] > F[2] > 1.2


@pytest.fixture(scope="module")
def kr1600():
    E0 = np.sqrt(1e14 / 3.50944758e16)
    w = 1239.84193 / 1600 / AU_EV
    return uniform_vs_grid(E0, w, 0.5145)


def test_uniform_lines_follow_the_grid_through_the_cutoff(kr1600):
    """Cell uniform-sfa-cutoff (Kr, 1600 nm, 1e14 W/cm^2, U_p/omega = 31): the uniform pair reproduces the grid lines of
    the same periodic Lewenstein model within 15 % rms (complex deviation over the local amplitude) from 1.8 U_p through
    the cutoff to 30 dB below the plateau; the stationary-phase pair diverges at the cutoff and grows beyond it."""
    r = kr1600
    assert r["uniform"]["window"]["rms"] < 0.15 and r["uniform"]["cutoff"]["max"] < 0.2
    assert r["uniform"]["window"]["n"] >= 20 and r["uniform"]["cutoff"]["n"] >= 6
    assert r["spa"]["cutoff"]["max"] > 1.0
    assert r["match"] < 0.02


def test_uniform_equals_the_stationary_phase_pair_on_the_plateau():
    E0 = np.sqrt(1e14 / 3.50944758e16)
    w = 1239.84193 / 1600 / AU_EV
    q = np.arange(81.0, 104.0, 2.0)
    u = uniform_spectrum(E0, w, 0.5145, q)
    assert u["ok"].all()
    # the difference is the next asymptotic order of each orbit: measured against the two orbits' sizes, not their sum
    # (which interference can make small)
    assert np.max(np.abs(u["uniform"] - u["spa"]) / (np.abs(u["short"]) + np.abs(u["long"]))) < 0.02
    assert np.all(np.real(u["zeta"]) > 3)


def test_orbit_model_with_uniform_tails():
    """The orbit model's half-cycle tails from the uniform pair: the default (Airy) path is unchanged, the uniform tail
    moves c by about a per cent, and the tail table reaches the model's Airy tail at large U_p/omega."""
    from ultrafastq.semiclassical.clamp_theory import clamp_factor_orbit, uniform_tail_table
    a = clamp_factor_orbit(0.5, 0.057, 8.0, "adk", measure="peak-envelope", i_sat_wcm2=3.31122e14, n_grid=120, n_quantiles=200)
    u = clamp_factor_orbit(0.5, 0.057, 8.0, "adk", measure="peak-envelope", i_sat_wcm2=3.31122e14, n_grid=120, n_quantiles=200,
                           tail="uniform")
    assert a["tail"] == "airy" and abs(u["c"] / a["c"] - 1) < 0.03
    tab = uniform_tail_table(0.5, 0.057)
    X, row = tab["x"], tab["rows"][-1]
    x25 = X[np.nonzero(20 * np.log10(np.maximum(row, 1e-300)) >= -25)[0][-1]]
    assert abs(x25 - (1.5 * 25 * np.log(10.0) / 20.0) ** (2.0 / 3.0)) < 0.1
