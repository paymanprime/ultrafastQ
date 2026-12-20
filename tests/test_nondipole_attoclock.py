# SPDX-License-Identifier: MIT
"""The nondipole strong-field approximation (strong_field.nondipole) and the attoclock by backpropagation
(tdse3d.attoclock).

Every tolerance is stated in the test's docstring with its origin: round-off for closed-form identities, the analytic
next term of an expansion for asymptotic limits, the expected order for convergence checks, and the integrator's
tolerance for trajectories."""
import math

import numpy as np
import pytest

from ultrafastq.strong_field.nondipole import (
    PlaneWavePulse,
    circular_ridge_exponent,
    direct_amplitude,
    distribution_peak,
    light_front_ridge,
    linear_offset_exponent,
    longitudinal_peak,
    prefactor_shift,
    saddle_points,
)
from ultrafastq.strong_field.radiation_pressure import C_LIGHT, radiation_pressure_coherent
from ultrafastq.tdse3d.attoclock import (
    asymptotic_momentum,
    attoclock_analysis,
    backpropagate,
    field_peak_time,
    offset_angle,
    propagate,
    rotation_sense,
    vector_potential_from_field,
    wavefunction_sample,
)

IP, KAPPA = 0.5, 1.0


# ------------------------------------------------------------------------------------------- the nondipole SFA
def _circular_closed_form(p, A, w, c):
    """The saddle of A = A (cos wt, sin wt) with the 1/c terms (module docstring): cos(wt - phi_p) = -X."""
    pp, phip, pz = math.hypot(p[0], p[1]), math.atan2(p[1], p[0]), p[2]
    g = 1 + (0.0 if c is None else pz / c)
    X = (pp**2 + pz**2 + KAPPA**2 + g * A * A) / (2 * g * pp * A)
    y = math.acosh(X)
    t = (phip + math.pi + 1j * y) / w
    t = (t.real % (2 * math.pi / w)) + 1j * t.imag
    S = (pp**2 + pz**2 + KAPPA**2) / 2 * t + g * (A * A / 2 * t + pp * A / w * (np.sin(w * t - phip) + math.sin(phip)))
    S2 = 1j * g * pp * A * w * math.sinh(y)
    amp = 1j * math.sqrt(KAPPA / (2 * math.pi)) * (-1j * S2) ** -0.5 * np.exp(1j * S)
    return t, S, S2, amp


def test_dipole_limit_and_one_over_c_terms_are_the_closed_forms():
    """c = None and c = inf give the dipole saddle-point SFA: the saddle time, action, S'' and amplitude of a
    monochromatic circular field equal their closed forms, and at c = 137 the closed forms with the 1/c terms; the
    linear saddles satisfy Klaiber et al.'s Eq. 11, sin(w t_s) = -p_E/A0 + i sqrt(gamma^2 + p_perp^2/A0^2) (PRA 87,
    023417).  Tolerance 1e-11 (relative; round-off of the companion matrix and three Newton steps)."""
    w, F = 0.057, 0.06
    Ac = F / w
    pul = PlaneWavePulse.monochromatic(Ac * math.sqrt(2), w, ellipticity=1.0)
    for c in (None, math.inf, 137.0):
        cc = None if c is None or math.isinf(c) else c
        for p in ([0.9, 0.2, 0.05], [1.3, -0.4, -0.1], [-0.5, 0.8, 0.2]):
            ss = saddle_points(pul, np.array(p), IP, c=c)
            assert ss.valid.sum() == 1                                     # one saddle per cycle
            t, S, S2, amp = _circular_closed_form(p, Ac, w, cc)
            assert abs(ss.times[ss.valid][0] - t) < 1e-11 * abs(t)
            assert abs(ss.action[ss.valid][0] - S) < 1e-11 * abs(S)
            assert abs(ss.s2[ss.valid][0] - S2) < 1e-11 * abs(S2)
            M = direct_amplitude(pul, np.array(p), IP, c=c)["amplitude"][0]
            assert abs(M - amp) < 1e-11 * abs(amp)
    A0 = 1.2
    lin = PlaneWavePulse.monochromatic(A0, w, cep=-math.pi / 2)              # A = A0 sin(wt) x
    for p in ([0.3, 0.2, 0.1], [-0.6, 0.0, -0.2]):
        ss = saddle_points(lin, np.array(p), IP, c=None, window=(-math.pi / w, math.pi / w))
        assert ss.valid.sum() == 2                                         # two per cycle
        gamma = KAPPA / A0
        target = -p[0] / A0 + 1j * math.sqrt(gamma**2 + (p[1] ** 2 + p[2] ** 2) / A0**2)
        s = np.sin(w * ss.times[ss.valid])
        s = s[np.argsort(s.imag)]                                          # one saddle on each branch of Eq. 11
        assert abs(s[0] - np.conj(target)) < 1e-11 and abs(s[1] - target) < 1e-11


def test_amplitude_converges_to_the_dipole_one_at_first_order_in_one_over_c():
    """sin^2 pulses (linear, elliptical, circular; defined by the field and by A): c = inf is the dipole amplitude
    exactly, and |M(c) - M(inf)| halves when c doubles (first order in 1/c; ratio 2 within 0.02 for c >= 1000, the
    second-order remainder being of relative size 1/c)."""
    rng = np.random.default_rng(1)
    P = np.column_stack([rng.uniform(-1.0, 1.0, 12), rng.uniform(-1.0, 1.0, 12), rng.uniform(-0.3, 0.3, 12)])
    for eps, how, amp in ((0.0, "field", 0.08), (0.5, "vector_potential", 0.08 / 0.057), (1.0, "field", 0.08)):
        pul = PlaneWavePulse.sin2(amp, 0.057, 3, ellipticity=eps, defined_by=how)
        M0 = direct_amplitude(pul, P, IP, c=None)["amplitude"]
        assert np.array_equal(direct_amplitude(pul, P, IP, c=math.inf)["amplitude"], M0)
        e1, e2 = (np.max(np.abs(direct_amplitude(pul, P, IP, c=c)["amplitude"] - M0) / np.abs(M0)) for c in (1e3, 2e3))
        assert abs(e1 / e2 - 2) < 0.02


def test_field_defined_pulse_is_the_polarized_pulse():
    """PlaneWavePulse.sin2(defined_by="field") is the field of tdse3d.polarized.PolarizedPulse (any ellipticity,
    helicity and carrier-envelope phase), and its closed-form A is attoclock.vector_potential_from_field's quadrature
    of that field (round-off: 1e-13)."""
    from ultrafastq.tdse3d.polarized import PolarizedPulse
    for eps, h, cep in ((0.0, 1, 0.0), (0.6, -1, 0.7), (1.0, 1, 1.3)):
        a = PlaneWavePulse.sin2(0.08, 0.057, 3, ellipticity=eps, helicity=h, cep=cep, defined_by="field")
        b = PolarizedPulse(0.08, 0.057, 3, eps=eps, helicity=h, cep=cep)
        t = np.linspace(0.0, b.tau, 301)
        assert np.max(np.abs(np.real(a.field(t)) - b.field_vector(t)[:, :2])) < 1e-13
        tt = np.linspace(0.0, b.tau, 7)
        assert np.max(np.abs(np.real(a.vector_potential(tt)) - vector_potential_from_field(b, tt, 0.0)[:, :2])) < 1e-13


def test_polynomial_and_newton_saddles_agree():
    """The companion-matrix zeros of the saddle equation and Newton's method from real times find the same saddles of
    an elliptical sin^2 pulse (1e-8 of a cycle: Newton's stopping rule): two per cycle and two at the edges, where the
    field is weak (Im S larger by 20 or more)."""
    pul = PlaneWavePulse.sin2(0.08, 0.057, 3, ellipticity=0.6, defined_by="field")
    P = np.array([[0.3, -0.7, 0.02], [-0.9, 0.1, -0.1]])
    a = saddle_points(pul, P, IP, method="polynomial")
    b = saddle_points(pul, P, IP, method="newton")
    for i in range(2):
        ta, tb = np.sort_complex(a.times[i][a.valid[i]]), np.sort_complex(b.times[i][b.valid[i]])
        assert ta.size == tb.size == 8 and np.max(np.abs(ta - tb)) < 1e-8 * 2 * math.pi / 0.057


def test_zero_range_amplitude_gives_the_static_rate():
    """The normalization: the probability per cycle of a monochromatic circular field (dipole limit, one saddle per
    momentum) divided by the cycle is the static rate F/(2 kappa) exp(-2 kappa^3/3F) of the zero-range s state (Klaiber
    et al., PRA 87, 023417, Eq. 15 without its cycle average) times exp((2 kappa^3/3F) gamma^2/15), the nonadiabatic
    term of the exponent (2 kappa^3/3F)(1 - gamma^2/15) at the radial maximum.  The remainder is of first order in
    F/kappa^3, gamma^2 and gamma^4 kappa^3/F: halving F and gamma^2 together halves it (1/2 within 0.1), and it stays
    below 0.1."""
    devs = []
    for F, gam in ((0.04, 0.1), (0.02, 0.1 / math.sqrt(2))):
        w = gam * F / KAPPA
        Ac = F / w
        pul = PlaneWavePulse.monochromatic(Ac * math.sqrt(2), w, ellipticity=1.0)
        wid = math.sqrt(F / (2 * KAPPA))
        x, wx = np.polynomial.legendre.leggauss(41)
        pp, pz = Ac + 8 * wid * x, 8 * wid * x
        Pp, Pz = np.meshgrid(pp, pz, indexing="ij")
        dens = direct_amplitude(pul, np.stack([Pp.ravel(), 0 * Pp.ravel(), Pz.ravel()], 1), IP, c=None)["density"].reshape(Pp.shape)
        rate = 2 * math.pi * np.sum(dens * Pp * (8 * wid * wx)[:, None] * (8 * wid * wx)[None, :]) / (2 * math.pi / w)
        expected = F / (2 * KAPPA) * math.exp(-2 * KAPPA**3 / (3 * F) * (1 - gam**2 / 15))
        devs.append(rate / expected - 1)
    assert abs(devs[0]) < 0.1 and abs(devs[1] / devs[0] - 0.5) < 0.1


def test_circular_longitudinal_maximum_is_the_coherent_law():
    """Circular polarization, |p_perp| = |A|, first order in 1/c (c = 1e6): (a) the maximum of the tunnelling exponent
    over p_z equals the closed form of circular_ridge_exponent (1e-14 in p_z: ten times Brent's xtol); (b) c p_z = A^2/2 +
    (I_p/3)(1 - gamma^2/30) within (I_p/3) 0.005 gamma^4 (the next term of the expansion is +0.003968 gamma^4); (c) it
    agrees with radiation_pressure_coherent(2 omega^2 A^2, I_p, omega), scaled to the same c, within gamma^2/25 of
    I_p/(3c) (the deviation is gamma^2/30 - O(gamma^4)); (d) with the prefactor the maximum moves by prefactor_shift,
    -F/(3 kappa c), up to a remainder of first order in F/kappa^3 and gamma^2: halving both halves it (1/2 within 0.1)."""
    c = 1e6
    for gam in (0.4, 0.2):
        F = 0.05
        w = gam * F / KAPPA
        A = F / w
        pul = PlaneWavePulse.monochromatic(A * math.sqrt(2), w, ellipticity=1.0)
        pz = longitudinal_peak(pul, [A, 0.0], IP, c=c, prefactor=False)
        off = IP / (3 * c)
        assert abs(pz - circular_ridge_exponent(A, A, IP, c)) < 1e-14
        assert abs(c * pz - A * A / 2 - (IP / 3) * (1 - gam**2 / 30)) < (IP / 3) * 0.005 * gam**4
        coherent = radiation_pressure_coherent(2 * w**2 * A**2, IP, w) * C_LIGHT / c
        assert abs(pz - coherent) < gam**2 / 25 * off
    rel = []
    for F, gam in ((0.04, 0.2), (0.02, 0.2 / math.sqrt(2))):
        w = gam * F / KAPPA
        A = F / w
        pul = PlaneWavePulse.monochromatic(A * math.sqrt(2), w, ellipticity=1.0)
        pz0 = longitudinal_peak(pul, [A, 0.0], IP, c=c, prefactor=False)
        pz1 = longitudinal_peak(pul, [A, 0.0], IP, c=c, prefactor=True)
        rel.append((pz1 - pz0) / prefactor_shift(IP, F, c) - 1)
    assert abs(rel[1] / rel[0] - 0.5) < 0.1


def test_circular_joint_maximum_carries_another_third():
    """The maximum of the circular distribution in (|p_perp|, p_z) (tunnelling exponent, c = 1e6) lies at
    p^2 = A^2 + (2 I_p/3)(1 - 4 gamma^2/45 + O(gamma^4)) (the radial maximum p = A sinh(y)/y of the nonadiabatic theory),
    where c p_z = p^2/(1 + p_z/c) - A^2/2 (the two stationarity conditions of the closed form) = A^2/2 + 2 I_p/3: the
    light-front ridge p^2/(2c) + I_p/(3c) of the electron's own energy, one I_p/(3c) above the coherent law at |A|.
    Tolerances: gamma^2/10 for the limit (the coefficient is 4/45), 1e-14 in p_z for the identity (ten times Brent's
    xtol)."""
    c = 1e6
    gam, F = 0.2, 0.05
    w = gam * F / KAPPA
    A = F / w
    pul = PlaneWavePulse.monochromatic(A * math.sqrt(2), w, ellipticity=1.0)
    d = distribution_peak(pul, 0.3, IP, c=c, prefactor=False)
    p, pz = d["p_perp"], d["pz"]
    assert abs((p * p - A * A) / (2 * IP / 3) - 1) < gam**2 / 10
    assert abs(pz - (p * p / (1 + pz / c) - A * A / 2) / c) < 1e-14
    assert abs(pz - light_front_ridge(p, IP, c)) < gam**2 / 10 * IP / (3 * c)


def test_linear_offset_is_klaiber_ip_over_3c():
    """Linear polarization at p_x = p_y = 0 (c = 1e6): (a) the exponent's maximum equals linear_offset_exponent (1e-14 in
    p_z); (b) c p_z = (I_p/3)(1 - 2 gamma^2/15) within (I_p/3) 0.07 gamma^4 (next term +4/63 gamma^4): the I_p/(3c) of
    Klaiber et al. (PRA 87, 023418, after Eq. 74) in the tunnelling limit; (c) the ridge p_E^2/(2c) + I_p/(3c) off the
    crest (p_E = 0.3 A0) with an O(gamma^2) deviation (ratio 4 within 0.4 from gamma = 0.2 to 0.1); (d) the prefactor
    shift -F/(3 kappa c) with a remainder of first order in F/kappa^3 and gamma^2 (halving both: 1/2 within 0.1)."""
    c = 1e6
    devs = []
    for gam in (0.2, 0.1):
        F = 0.05
        w = gam * F / KAPPA
        A0 = F / w
        pul = PlaneWavePulse.monochromatic(A0, w, cep=-math.pi / 2)
        T = 2 * math.pi / w
        win = (-0.25 * T, 0.25 * T)
        pz = longitudinal_peak(pul, [0.0, 0.0], IP, c=c, prefactor=False, window=win)
        assert abs(pz - linear_offset_exponent(A0, IP, c)) < 1e-14
        assert abs(c * pz - (IP / 3) * (1 - 2 * gam**2 / 15)) < (IP / 3) * 0.07 * gam**4
        pE = 0.3 * A0
        devs.append((c * longitudinal_peak(pul, [pE, 0.0], IP, c=c, prefactor=False, window=win) - pE**2 / 2) / (IP / 3) - 1)
    assert abs(devs[0] / devs[1] - 4) < 0.4
    rel = []
    for F, gam in ((0.04, 0.2), (0.02, 0.2 / math.sqrt(2))):
        w = gam * F / KAPPA
        pul = PlaneWavePulse.monochromatic(F / w, w, cep=-math.pi / 2)
        win = (-0.5 * math.pi / w, 0.5 * math.pi / w)
        pz0 = longitudinal_peak(pul, [0.0, 0.0], IP, c=c, prefactor=False, window=win)
        pz1 = longitudinal_peak(pul, [0.0, 0.0], IP, c=c, window=win)
        rel.append((pz1 - pz0) / prefactor_shift(IP, F, c) - 1)
    assert abs(rel[1] / rel[0] - 0.5) < 0.1


def test_elliptical_ridge_converges_as_gamma_squared():
    """Elliptical polarization (eps = 0.6), the crest of the major axis, zero exit velocity (p_perp = -A(t_crest)):
    the exponent's maximum approaches p_perp^2/(2c) + I_p/(3c) with a deviation of order gamma^2 (ratio 4 within 0.25
    from gamma = 0.2 to 0.1); the helicity mirrors p_y."""
    c, eps, F = 1e6, 0.6, 0.05
    devs = []
    for gam in (0.2, 0.1):
        w = gam * F / KAPPA
        pul = PlaneWavePulse.monochromatic(F / w * math.sqrt(1 + eps**2), w, ellipticity=eps)
        T = 2 * math.pi / w
        pperp = -np.real(pul.vector_potential(np.array([0.25 * T]))[0])
        pz = longitudinal_peak(pul, pperp, IP, c=c, prefactor=False, window=(0.0, 0.5 * T))
        devs.append((pz - light_front_ridge(np.linalg.norm(pperp), IP, c)) / (IP / (3 * c)))
    assert abs(devs[0] / devs[1] - 4) < 0.25
    a = PlaneWavePulse.sin2(0.08, 0.057, 2, ellipticity=0.6, helicity=1, defined_by="field")
    b = PlaneWavePulse.sin2(0.08, 0.057, 2, ellipticity=0.6, helicity=-1, defined_by="field")
    P = np.array([[0.4, 0.7, 0.05], [-0.8, -0.3, -0.02]])
    Q = P * np.array([1.0, -1.0, 1.0])
    da, db = direct_amplitude(a, P, IP)["density"], direct_amplitude(b, Q, IP)["density"]
    assert np.max(np.abs(da / db - 1)) < 1e-10


# --------------------------------------------------------------------------------------------- the attoclock
def _circular_pulse():
    from ultrafastq.tdse3d.polarized import PolarizedPulse
    return PolarizedPulse(0.0755, 0.057, 2, eps=1.0)


def _forward_from_exits(pulse, Z, te, ve):
    """Trajectories from exits at te: r = -(I_p/|F|) F^, the given velocities, A(te), propagated to after the pulse by
    scipy's DOP853 (rtol = atol = 1e-13): an integrator independent of the module's."""
    from scipy.integrate import solve_ivp
    F = pulse.field_vector(te)
    re = -(IP / np.linalg.norm(F, axis=1))[:, None] * F / np.linalg.norm(F, axis=1)[:, None]

    def rhs(t, y):
        Fv = pulse.field_vector(np.array([t]))[0]
        r = y[:3]
        return np.concatenate([y[3:6], -Fv - Z * r / np.linalg.norm(r) ** 3, -Fv])
    t_end = pulse.tau + 40.0
    out = []
    for i in range(te.size):
        A = vector_potential_from_field(pulse, [te[i]], 0.0)[0]
        sol = solve_ivp(rhs, (te[i], t_end), np.concatenate([re[i], ve[i], A]), method="DOP853", rtol=1e-13, atol=1e-13)
        out.append(sol.y[:, -1])
    return re, np.array(out), t_end


@pytest.mark.parametrize("Z", [0.0, 1.0])
def test_backpropagation_recovers_known_exits(Z):
    """Trajectories started at known exits (velocity perpendicular to the field, so v.F = 0) and propagated forward
    through a 2-cycle circular pulse, with (Z = 1) and without (Z = 0) the Coulomb force, are backpropagated to the same
    exit times and points: within 1e-7 a.u., a hundred times the global error the tolerances allow (rtol 1e-11 over
    about 400 steps backward, 1e-13 forward).  Without the ion every offset angle (from v - A at the exit to the final
    momentum) vanishes within 1e-9 rad; with it they are positive (the rotation sense of the field)."""
    pulse = _circular_pulse()
    tp = field_peak_time(pulse, 0.0, pulse.tau)
    rng = np.random.default_rng(3)
    te = tp + np.array([-20.0, -7.0, 0.0, 6.0, 18.0])
    F = pulse.field_vector(te)
    perp = np.cross(np.array([0.0, 0.0, 1.0]), F / np.linalg.norm(F, axis=1)[:, None])
    ve = rng.uniform(-0.2, 0.2, te.size)[:, None] * perp + rng.uniform(-0.1, 0.1, te.size)[:, None] * np.array([0.0, 0.0, 1.0])
    re, fin, t_end = _forward_from_exits(pulse, Z, te, ve)
    res = backpropagate(fin[:, :3], fin[:, 3:6], t_end, pulse, t_stop=0.0, charge=Z, rtol=1e-11, atol=1e-13,
                        vector_potential_final=fin[:, 6:9])
    assert res.valid.all()
    assert np.max(np.abs(res.time - te)) < 1e-7
    assert np.max(np.linalg.norm(res.position - re, axis=1)) < 1e-7
    assert np.max(np.linalg.norm(res.velocity - ve, axis=1)) < 1e-7
    p_inf = asymptotic_momentum(fin[:, :3], fin[:, 3:6], Z)
    theta = offset_angle(p_inf, res.drift_momentum, rotation_sense(pulse, tp))
    if Z == 0.0:
        assert np.max(np.abs(theta)) < 1e-9
    else:
        assert np.all(theta > 0)


def test_coulomb_free_attoclock_has_zero_offset_and_delay():
    """Zero-velocity exits symmetric about the field maximum, without the ion: the backpropagated mean exit time is the
    field maximum (delay below 1e-7 a.u.), the mean trajectory offset is zero (1e-9 rad), and so is tau_fit - t_peak of
    Ni et al. (1e-6 a.u.: the angles of a 2-cycle sin^2 pulse are symmetric about -A(t_peak))."""
    pulse = _circular_pulse()
    tp = field_peak_time(pulse, 0.0, pulse.tau)
    te = tp + np.array([-15.0, -5.0, 5.0, 15.0])
    re, fin, t_end = _forward_from_exits(pulse, 0.0, te, np.zeros((4, 3)))
    res = backpropagate(fin[:, :3], fin[:, 3:6], t_end, pulse, t_stop=0.0, charge=0.0, rtol=1e-11, atol=1e-13,
                        vector_potential_final=fin[:, 6:9])
    out = attoclock_analysis(res, fin[:, 3:6], pulse, t_start=0.0, t_end=pulse.tau, omega=0.057, bins=8)
    assert abs(out["t_peak"] - pulse.tau / 2) < 1e-6 and out["sense"] == 1
    assert abs(out["delay"]) < 1e-7
    assert abs(out["mean_coulomb_offset"]) < 1e-9
    assert abs(out["tau_fit_delay"]) < 1e-6


def test_kepler_asymptotic_momentum():
    """The Kepler momentum p_inf = k [k (L x a) - Z a] / (k^2 L^2 + Z^2) is the limit of the velocity in -Z/r: the
    distance |v(T) - p_inf| falls as 1/T (ratio 10 within 0.5 from T = 1e4 to 1e5); Z = 0 returns v."""
    rng = np.random.default_rng(5)
    r, v = rng.normal(size=(4, 3)) * 20, rng.normal(size=(4, 3)) * 0.7
    zero = lambda t: np.zeros(np.shape(t) + (3,))                                       # noqa: E731
    p = asymptotic_momentum(r, v, 1.0)
    assert np.all(np.isfinite(p))
    errs = [np.max(np.linalg.norm(propagate(r, v, 0.0, T, zero, charge=1.0, rtol=1e-12, atol=1e-12, max_step=np.inf)["velocity"] - p, axis=1))
            for T in (1e4, 1e5)]
    assert abs(errs[0] / errs[1] - 10) < 0.5
    assert np.array_equal(asymptotic_momentum(r, v, 0.0), v)
    assert np.all(np.isnan(asymptotic_momentum(np.array([[5.0, 0, 0]]), np.array([[0.0, 0.1, 0]]), 1.0)))


def test_wavefunction_sample_local_momentum():
    """The sample of a partial-wave state: the local momentum Im(grad psi / psi) of sum_lm u_lm(r)/r Y_lm with
    u = exp(-((r - 30)/8)^2 + i k_l r) equals central differences of psi evaluated directly (1e-6 a.u.: the FE-DVR
    derivative of order-12 elements of 1 a.u. and the difference step), the density equals |psi|^2 (1e-12) and the
    shell probability equals sum |c_lm|^2 int exp(-2((r - 30)/8)^2) over the sampled nodes (1e-10); with a basis up to
    l = 6 and the state in l <= 3 the truncation share of the three highest l is zero, and a velocity-gauge state's
    velocities are the local momenta plus A (exact)."""
    from types import SimpleNamespace

    from scipy.special import sph_harm_y

    from ultrafastq.tdse3d.fedvr import FEDVRGrid
    L = 6
    ls = np.concatenate([[l] * (2 * l + 1) for l in range(L + 1)])
    ms = np.concatenate([np.arange(-l, l + 1) for l in range(L + 1)])
    grid = FEDVRGrid(np.arange(0.0, 51.0, 1.0), 12)
    atom = SimpleNamespace(base=SimpleNamespace(grid=grid, r_abs=40.0), ls=ls, ms=ms)
    coef = {(1, 1): 1.0, (2, 0): 0.4 - 0.3j, (3, -2): 0.25j}

    def u(l, m, r):
        return coef.get((l, m), 0.0) * np.exp(-(((r - 30) / 8) ** 2) + 1j * (1.1 + 0.05 * l) * r)
    phi = np.array([u(l, m, grid.r) * np.sqrt(grid.W) for l, m in zip(ls, ms)])
    s = wavefunction_sample(atom, phi, r_min=24.0, r_max=36.0, n_theta=8, n_phi=12)

    def psi(x):
        r = np.linalg.norm(x, axis=-1)
        th, ph = np.arccos(x[..., 2] / r), np.arctan2(x[..., 1], x[..., 0])
        return sum(u(l, m, r) / r * sph_harm_y(l, m, th, ph) for (l, m) in coef)
    X = s["positions"]
    h = 1e-5
    grad = np.stack([(psi(X + h * e) - psi(X - h * e)) / (2 * h) for e in np.eye(3)], -1)
    assert np.max(np.abs(s["momenta"] - np.imag(grad / psi(X)[:, None]))) < 1e-6
    assert np.max(np.abs(s["density"] - np.abs(psi(X)) ** 2)) < 1e-12 * np.max(s["density"])
    sel = (grid.r >= 24.0) & (grid.r <= 36.0)
    expected = sum(abs(v) ** 2 for v in coef.values()) * np.sum(grid.W[sel] * np.exp(-2 * ((grid.r[sel] - 30) / 8) ** 2))
    assert abs(float(s["probability"]) / expected - 1) < 1e-10
    assert float(s["top_l_share"]) == 0.0
    A = np.array([0.1, -0.2, 0.3])
    sv = wavefunction_sample(atom, phi, r_min=24.0, r_max=36.0, n_theta=8, n_phi=12, vector_potential=A)
    assert np.array_equal(sv["momenta"], s["momenta"] + A)


def test_spectrum_trajectories_follow_the_wave_packet():
    """r = k (t - t0) + d - grad_k arg b(k): for a free packet with a cubic spectral phase, the |b|^2-weighted mean of
    these positions is <x>(t) of the packet built by Fourier synthesis (Ehrenfest), x0 + k0 (t - t0) + 3 beta sigma^2/2
    = 67.35 a.u. here; tolerance 1e-4 a.u. (the phase gradient by central differences on a grid of 6e-4 a.u.)."""
    from ultrafastq.tdse3d.attoclock import spectrum_trajectories
    k0, s, x0, beta, t0, t = 1.2, 0.15, -30.0, 40.0, 5.0, 85.0
    k = np.linspace(k0 - 8 * s, k0 + 8 * s, 4001)
    dk = k[1] - k[0]
    b = np.exp(-((k - k0) ** 2) / (2 * s * s)) * np.exp(1j * (-k * x0 - beta * (k - k0) ** 3))
    gphi = np.gradient(np.unwrap(np.angle(b)), dk)
    z = np.zeros_like(k)
    tr = spectrum_trajectories(np.column_stack([k, z, z]), np.column_stack([gphi, z, z]), t, t0=t0)
    w = np.abs(b) ** 2
    x = np.linspace(-200.0, 400.0, 3001)
    psi = (b[None, :] * np.exp(1j * (k[None, :] * x[:, None] - 0.5 * k[None, :] ** 2 * (t - t0)))).sum(1) * dk / np.sqrt(2 * np.pi)
    rho = np.abs(psi) ** 2
    exact = x0 + k0 * (t - t0) + 3 * beta * s * s / 2
    assert abs(np.sum(rho * x) / np.sum(rho) - exact) < 1e-4
    assert abs(np.sum(w * tr["positions"][:, 0]) / np.sum(w) - exact) < 1e-4
    assert np.array_equal(tr["velocities"][:, 0], k)
