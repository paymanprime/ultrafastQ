"""Molecular multichannel quantitative rescattering with Dyson orbitals and channel phases. Every check is a closed
form, an exact identity or a convergence order; the tolerances are stated in the docstrings and follow from the accuracy
of the methods compared, not from the values obtained."""
import math

import numpy as np
import pytest
from scipy.optimize import brentq

from ultrafastq.semiclassical import qrs_molecular as qm
from ultrafastq.semiclassical.qrs import backscatter_map, qrs_factor, qrs_response
from ultrafastq.semiclassical.saddlepoint import GaussianBound, Hydrogenic1s, classical_return_map, quantum_orbits
from ultrafastq.semiclassical.sfa import adk_rate_absolute, orbit_partition, periodic_sfa_amplitudes
from ultrafastq.tdse3d.continuum import continuum_grid, recombination_dipole
from ultrafastq.tdse3d.potentials import Coulomb

W800 = 0.057
E0_2E14 = 0.0755                               # 2e14 W/cm^2


def _hydrogen_1s():
    return qm.LCAOOrbital([qm.Primitive((0.0, 0.0, 0.0), 1.0, "s", "slater")])


def _gaussian_lcao():
    """Four Gaussian primitives of every angular type on four centres, one complex coefficient."""
    return qm.LCAOOrbital([qm.Primitive((0.1, -0.2, 0.9), 0.7, "s", "gaussian", 1.0),
                           qm.Primitive((0.0, 0.3, -1.1), 1.3, "pz", "gaussian", 0.6),
                           qm.Primitive((0.4, 0.0, 0.2), 0.5, "px", "gaussian", -0.4 + 0.2j),
                           qm.Primitive((0.0, 0.0, 0.0), 2.0, "py", "gaussian", 0.3)])


def test_one_centre_plane_wave_dipoles_are_the_atomic_closed_forms():
    """Hydrogen 1s (Slater, a = 1) gives Hydrogenic1s(0.5).dipole at every orientation, with no perpendicular part, and
    half of it in the velocity form (i k <1s|k> / omega = d/2 for plane waves), and exp(-I_p r^2) gives
    GaussianBound(I_p).dipole: closed forms, to 1e-13.  The Slater 2p_z of a = 1/2 is hydrogen's 2p0:
    its dipole equals the plane waves on the FE-DVR quadrature (continuum.recombination_dipole), whose own hydrogen 1s
    check holds to 1e-10; tolerance 1e-9 (up to the arbitrary sign of the grid eigenvector)."""
    k = np.linspace(0.1, 3.0, 9)
    th = np.array([0.0, 0.7, 2.0, np.pi])
    par, perp = qm.channel_dipole(_hydrogen_1s(), k, th)
    ref = Hydrogenic1s(0.5).dipole(k)
    assert np.max(np.abs(par / ref[:, None] - 1)) < 1e-13
    assert np.max(np.abs(perp)) < 1e-13 * np.max(np.abs(ref))
    vel, _ = qm.channel_dipole(_hydrogen_1s(), k, th, form="velocity", Ip=0.5)     # plane waves: d_v = d / 2 for 1s
    assert np.max(np.abs(vel / ref[:, None] - 0.5)) < 1e-13
    for Ip in (0.5792, 0.9036):
        g = qm.LCAOOrbital([qm.Primitive((0.0, 0.0, 0.0), Ip, "s", "gaussian")])
        pg, _ = qm.channel_dipole(g, k, [0.3])
        assert np.max(np.abs(pg[:, 0] / GaussianBound(Ip).dipole(k) - 1)) < 1e-13
    E = np.array([0.1, 0.4, 1.0, 2.0])
    pw = recombination_dipole(Coulomb(1.0), 2, 1, E, plane_wave=True)["d"]
    p2, _ = qm.channel_dipole(qm.LCAOOrbital([qm.Primitive((0.0, 0.0, 0.0), 0.5, "pz", "slater")]), np.sqrt(2 * E), [0.0])
    ratio = p2[:, 0] / pw
    assert min(np.max(np.abs(ratio - 1)), np.max(np.abs(ratio + 1))) < 1e-9


def test_analytic_transform_against_gauss_hermite_quadrature():
    """F(k) = int psi* e^{ik.r} and <psi|r|k> of a Gaussian LCAO (s, px, py, pz on four centres, a complex coefficient)
    against a 90-node Gauss-Hermite product rule around each primitive, exact to round-off for these entire integrands
    at |k|^2/a < 10: tolerance 1e-12 of the largest component."""
    orb = _gaussian_lcao()
    t, wt = np.polynomial.hermite.hermgauss(90)

    def one_d(n, a, kx):                                     # int x^n exp(-a x^2) exp(i kx x) dx
        x = t / np.sqrt(a)
        return np.sum(wt * x**n * np.exp(1j * kx * x)) / np.sqrt(a)

    def quadrature(kv):
        F, d = 0j, np.zeros(3, complex)
        for p, n, c in zip(orb.primitives, orb._norms, orb._coef):
            A, a, ax = np.asarray(p.centre), p.exponent, qm._AXIS[p.angular]
            pref = np.conj(c) * n * np.exp(1j * kv @ A)
            base = [one_d(1 if j == ax else 0, a, kv[j]) for j in range(3)]
            F += pref * base[0] * base[1] * base[2]
            for comp in range(3):                            # int chi(r') (r'_comp + A_comp) e^{i k.r'} d^3r'
                lin = [one_d((1 if j == ax else 0) + (1 if j == comp else 0), a, kv[j]) for j in range(3)]
                d[comp] += pref * (lin[0] * lin[1] * lin[2] + A[comp] * base[0] * base[1] * base[2])
        return orb._scale * F, orb._scale * d * (2 * np.pi) ** -1.5

    for kv in (np.array([0.3, -0.5, 1.1]), np.array([1.2, 0.4, -0.7]), np.array([0.0, 0.0, 2.0])):
        F_ref, d_ref = quadrature(kv)
        assert abs(orb.transform(kv[None, :])[0] - F_ref) < 1e-12 * abs(F_ref)
        d = qm.plane_wave_dipole(orb, kv[None, :])[0]
        assert np.max(np.abs(d - d_ref)) < 1e-12 * np.max(np.abs(d_ref))


def test_normalization_closed_forms_and_prolate_quadrature():
    """Overlaps: two Slater 1s, 2 + 2 e^{-aR}(1 + aR + (aR)^2/3), and two Gaussians, 2 + 2 e^{-aR^2/2} (1e-13); the
    Gaussian expansion of e^{-ar} pointwise, 1e-13 relative for a r <= 20 and 1e-13 absolute to r = 40 (its trapezoid
    errors e^{-pi^2/h} and 2 e^{-2 pi^2/(a r h^2)} are below 1e-40 for a r <= 20 at h = 0.1, the sum's round-off of
    ~460 terms near 1e-14); and the norm of normalized
    two-centre Slater sigma_g (pz), pi_u (px) and sigma_u (s) orbitals by a position-space quadrature in prolate
    spheroidal coordinates (Gauss-Laguerre x Gauss-Legendre x uniform, exact to round-off for these entire integrands):
    one to 1e-12."""
    for a, R in ((1.0, 2.0), (1.24, 2.0), (0.8, 3.5), (2.5, 0.4)):
        o = qm.LCAOOrbital([qm.Primitive((0.0, 0.0, R / 2), a, "s", "slater"), qm.Primitive((0.0, 0.0, -R / 2), a, "s", "slater")])
        assert abs(o.overlap / (2 + 2 * math.exp(-a * R) * (1 + a * R + (a * R) ** 2 / 3)) - 1) < 1e-13
        g = qm.LCAOOrbital([qm.Primitive((0.0, 0.0, R / 2), a, "s"), qm.Primitive((0.0, 0.0, -R / 2), a, "s")])
        assert abs(g.overlap / (2 + 2 * math.exp(-a * R * R / 2)) - 1) < 1e-13
    r = np.geomspace(0.05, 40.0, 60)
    for a in (0.5, 1.0, 2.7):
        s, w = qm._gaussian_expansion(qm.Primitive((0.0, 0.0, 0.0), a, "s", "slater"))
        approx = np.sum(w[:, None] * np.exp(-s[:, None] * r[None, :] ** 2), axis=0)
        near = a * r <= 20.0
        assert np.max(np.abs(approx[near] / np.exp(-a * r[near]) - 1)) < 1e-13
        assert np.max(np.abs(approx - np.exp(-a * r))) < 1e-13
    zeta, R = 1.1, 2.2
    t, wt = np.polynomial.laguerre.laggauss(60)
    xi, w_xi = 1 + t / (zeta * R), wt * np.exp(t) / (zeta * R)
    eta, w_eta = np.polynomial.legendre.leggauss(60)
    phi = 2 * np.pi * np.arange(8) / 8
    XI, ETA, PHI = np.meshgrid(xi, eta, phi, indexing="ij")
    rho = R / 2 * np.sqrt((XI**2 - 1) * (1 - ETA**2))
    pts = np.stack([rho * np.cos(PHI), rho * np.sin(PHI), R / 2 * XI * ETA], axis=-1).reshape(-1, 3)
    W = (w_xi[:, None, None] * w_eta[None, :, None] * (2 * np.pi / 8) * (R / 2) ** 3 * (XI**2 - ETA**2)).ravel()
    for parity, ang in (("g", "pz"), ("u", "px"), ("u", "s")):
        orb = qm.two_centre_orbital(R, zeta, parity=parity, angular=ang, radial="slater")
        assert abs(np.sum(W * np.abs(orb.value(pts)) ** 2) - 1) < 1e-12


def test_c5_plane_wave_identity_for_every_channel_and_orientation():
    """Cell qrs-sfa-identity for molecules: with the plane-wave dipole as the 'exact' one the QRS factor is one for
    every channel (a Gaussian sigma_g and a Slater pi_u), harmonic above threshold and orientation, parallel and
    perpendicular, in both forms, and the multichannel response equals its plane-wave part: identity to round-off
    (1e-14)."""
    q = np.arange(11.0, 41.0, 4.0)
    th = np.linspace(0.05, 3.0, 7)
    chans = [qm.Channel(qm.two_centre_orbital(2.0, 0.6, parity="g", radial="gaussian"), 0.6),
             qm.Channel(qm.two_centre_orbital(2.2, 1.1, parity="u", angular="px", radial="slater"), 0.8)]
    for c in chans:
        for form in ("length", "velocity"):
            f = qm.molecular_qrs_factor(c, q, W800, th, qm.plane_wave_dipole_function(c.orbital, form=form, Ip=c.Ip), form=form)
            assert f["above"].sum() >= 6
            assert np.max(np.abs(f["C"][f["above"]] - 1)) < 1e-14
            perp = f["C_perp"][f["above"]]
            ok = np.isfinite(perp)                              # 0/0 where the perpendicular dipole vanishes by symmetry
            assert np.max(np.abs(perp[ok] - 1)) < 1e-14
    r = qm.multichannel_response(chans, q, W800, E0_2E14, th, dipoles=[qm.plane_wave_dipole_function(c.orbital) for c in chans])
    assert np.max(np.abs(r["D"] - r["D_sfa"])) <= 1e-14 * np.max(np.abs(r["D_sfa"]))
    assert np.max(np.abs(r["D_perp"])) > 0


def test_one_centre_hydrogen_reduces_to_the_atomic_qrs():
    """One channel with the one-centre hydrogen 1s Dyson orbital and the exact Coulomb continuum of tdse3d.continuum
    (atomic_exact_dipole, on the same grid) gives qrs.qrs_factor (hydrogenic SFA dipole) at every orientation, and the
    one-channel response gives qrs.qrs_response: the same continuum states and two closed forms of the plane-wave
    dipole, so only round-off differs (tolerance 1e-10)."""
    q = np.arange(11.0, 41.0, 4.0)
    th = np.array([0.0, 0.7, 2.0])
    grid = continuum_grid(Coulomb(1.0), q * W800 - 0.5, lmax=1)
    exact = qm.atomic_exact_dipole(Coulomb(1.0), 1, 0, grid=grid)
    ch = qm.Channel(_hydrogen_1s(), 0.5)
    f = qm.molecular_qrs_factor(ch, q, W800, th, exact)
    a = qrs_factor(Coulomb(1.0), 1, 0, q, W800, Ip=0.5, grid=grid)
    assert f["above"].all() and np.max(np.abs(f["C"] / a["C"][:, None] - 1)) < 1e-10
    r = qm.multichannel_response([ch], q, W800, E0_2E14, th, dipoles=[exact])
    ref = qrs_response(q, r["D_sfa"][:, 0], W800, Coulomb(1.0), 1, 0, Ip=0.5, grid=grid)["spectrum"]
    assert np.max(np.abs(r["D"] / ref[:, None] - 1)) < 1e-10


def _g_ratio(radial, a):
    """g'(k)/g(k) of the s-type primitive's transform."""
    return (lambda k: -k / (2 * a)) if radial == "gaussian" else (lambda k: -4 * k / (k * k + a * a))


def test_two_centre_interference_conditions():
    """Zeros of the parallel plane-wave dipole of chi(r - R/2) +- chi(r + R/2) (s-type, Gaussian a = 0.6 and Slater
    a = 1.2, R = 2, theta = 0, 0.4, 0.8), x = k R cos(theta)/2: velocity form at cos x = 0 (sigma_g, k R cos theta = pi)
    and sin x = 0 (sigma_u, 2 pi) exactly; length form at tan x = 2 g'/(R cos theta g) (sigma_g, x in (pi/2, pi)) and
    tan x = -R cos theta g/(2 g') (sigma_u, x in (0, pi/2)), the atomic form factor g entering through g'/g.  Both
    roots are found by Brent's method to 1e-14: tolerance 1e-10 in k."""
    R = 2.0
    for radial, a in (("gaussian", 0.6), ("slater", 1.2)):
        gr = _g_ratio(radial, a)
        for parity in ("g", "u"):
            orb = qm.two_centre_orbital(R, a, parity=parity, radial=radial)
            for th in (0.0, 0.4, 0.8):
                Rp = R * math.cos(th)
                k_hi = 1.9 * 2 * np.pi / Rp
                zl = qm.dipole_zeros(orb, th, (0.05, k_hi), form="length")
                zv = qm.dipole_zeros(orb, th, (0.05, k_hi), form="velocity", Ip=0.6)
                if parity == "g":
                    x0 = brentq(lambda x: math.sin(x) - 2 * gr(2 * x / Rp) / Rp * math.cos(x), np.pi / 2 + 1e-12, np.pi - 1e-12, xtol=1e-15)
                    assert abs(zv[0] * Rp - np.pi) < 1e-10 * Rp
                else:
                    x0 = brentq(lambda x: 2 * gr(2 * x / Rp) / Rp * math.sin(x) + math.cos(x), 1e-9, np.pi / 2 - 1e-12, xtol=1e-15)
                    assert abs(zv[0] * Rp - 2 * np.pi) < 1e-10 * Rp
                assert abs(zl[0] - 2 * x0 / Rp) < 1e-10
                if parity == "g":                             # the length form's zero lies beyond the double-slit one
                    assert zl[0] > zv[0]


def test_mo_adk_closed_forms():
    """Hydrogen 1s: C_00 = 2 at any radius and the MO-ADK rate is the Landau-Lifshitz rate of sfa.adk_rate_absolute at
    every orientation; hydrogen 2p0 (I_p = 1/8): C_10 = 1/(2 sqrt 6) and w(theta)/w(0) = cos^2 + sin^2 F/(2 kappa^3);
    Wigner's d against d^l_{m0}(b) = sqrt(4 pi/(2l + 1)) Y*_lm(b, 0) and unitarity, l <= 6.  Closed forms and
    quadratures exact for these integrands: tolerance 1e-13."""
    H = _hydrogen_1s()
    for r in (5.0, 12.0):
        C = qm.asymptotic_coefficients(H, 0.5, r, l_max=4)
        assert abs(C[(0, 0)] - 2) < 1e-13 and max(abs(v) for key, v in C.items() if key != (0, 0)) < 1e-13
    for F in (0.03, 0.05, 0.1):
        w = qm.mo_adk_rate(F, 0.5, {(0, 0): 2.0}, [0.0, 1.0, 2.5])
        assert np.max(np.abs(w / adk_rate_absolute(np.array([F]), 0.5) - 1)) < 1e-13
    P = qm.LCAOOrbital([qm.Primitive((0.0, 0.0, 0.0), 0.5, "pz", "slater")])
    C2 = qm.asymptotic_coefficients(P, 0.125, 9.0, l_max=3)
    assert abs(C2[(1, 0)] - 1 / (2 * math.sqrt(6))) < 1e-13
    th = np.linspace(0.0, np.pi, 9)
    w2 = qm.mo_adk_rate(0.02, 0.125, C2, th)
    assert np.max(np.abs(w2 / w2[0] - (np.cos(th) ** 2 + np.sin(th) ** 2 * 0.02 / (2 * 0.5**3)))) < 1e-13
    b = np.linspace(0.1, 3.0, 5)
    for l in range(7):
        for m in range(-l, l + 1):
            y = qm._ylm(l, m, np.cos(b), np.array([0.0]))[:, 0]
            assert np.max(np.abs(qm.wigner_small_d(l, m, 0, b) - math.sqrt(4 * np.pi / (2 * l + 1)) * np.conj(y))) < 1e-13
            assert np.max(np.abs(sum(qm.wigner_small_d(l, mp, m, b) ** 2 for mp in range(-l, l + 1)) - 1)) < 1e-13


def test_return_map_and_excursion_times():
    """The short-orbit phases against the rescattering map of qrs.backscatter_map (Brent, xtol 1e-13) at its own return
    energies: birth phases and omega tau to 1e-11; the return condition x(phi_r) = 0 and the energy 2 (sin phi_r -
    sin phi_b)^2 on both branches to 1e-12; tau -> 0 at zero energy on the short branch."""
    m = backscatter_map(1001)
    birth_at_up = qm.return_phases([1.0])["phi_birth"]          # a point of the short branch: born after the cutoff orbit
    sel = (m["phi_b"] > float(qm._cutoff_orbit()[0]) + 1e-3) & (m["phi_b"] < np.pi / 2 - 1e-3)
    s = qm.return_phases(m["E_return"][sel])
    assert np.max(np.abs(s["phi_birth"] - m["phi_b"][sel])) < 1e-11
    assert np.max(np.abs(s["omega_tau"] - (m["phi_r"][sel] - m["phi_b"][sel]))) < 1e-11
    assert birth_at_up[0] > qm._cutoff_orbit()[0]
    eps = np.linspace(0.05, 3.1, 25)
    for orbit in ("short", "long"):
        o = qm.return_phases(eps, orbit=orbit)
        x = np.cos(o["phi_return"]) - np.cos(o["phi_birth"]) + o["omega_tau"] * np.sin(o["phi_birth"])
        assert np.max(np.abs(x)) < 1e-12 and np.max(np.abs(o["eps"] - eps)) < 1e-12
    assert qm.return_phases([0.0])["omega_tau"][0] < 1e-6
    t = qm.excursion_time(np.array([0.3, 0.9]), 0.5, W800)
    assert np.all(np.diff(t) > 0)


def test_channel_phase_is_the_first_order_action_change():
    """At fixed omega the SFA phase omega t - S of the short quantum orbit changes with I_p by -(t - t') (stationarity):
    central differences converge at second order (error ratio 3.5-4.5 when delta halves) to below 1e-8 relative at
    delta = 1e-4 (estimate delta^2 |Phi'''| / (6 |tau|) ~ 1e-9); excursion_time(model='quantum') is Re(t - t') (1e-12)."""
    E0, w, Ip, q = E0_2E14, W800, 0.5792, 23.0
    rmap = classical_return_map()

    def phase(Ipv):
        o = [o for o in quantum_orbits(E0, w, Ipv, q, rmap) if o["label"] == "short"][0]
        t, tp, p = o["t_rec"], o["t_ion"], o["p"]
        al = (E0 / w**2) * (np.cos(w * t) - np.cos(w * tp))
        S = 0.5 * p * p * (t - tp) + p * al + 0.5 * (E0 / w) ** 2 * ((t - tp) / 2 - (np.sin(2 * w * t) - np.sin(2 * w * tp)) / (4 * w)) + Ipv * (t - tp)
        return q * w * t - S, t - tp
    _, tau = phase(Ip)
    errs = []
    for d in (2e-4, 1e-4):
        der = (phase(Ip + d)[0] - phase(Ip - d)[0]) / (2 * d)
        errs.append(abs(der + tau) / abs(tau))
    assert 3.5 < errs[0] / errs[1] < 4.5 and errs[1] < 1e-8
    tq = qm.excursion_time(np.array([q * w - Ip]), E0**2 / (4 * w * w), w, model="quantum", Ip=Ip, E0=E0)
    assert abs(tq[0] - tau.real) < 1e-12 * abs(tau)


def _first_return(b):
    return brentq(lambda p: math.cos(p) - math.cos(b) + (p - b) * math.sin(b), np.pi - b, 2 * np.pi, xtol=1e-15)


def _return_energy(b):
    return 2 * (math.sin(_first_return(b)) - math.sin(b)) ** 2


def _short_birth(target, f, cutoff_birth):
    """Birth phase on the short branch (cutoff orbit to pi/2) where f(birth) = target; f falls along the branch."""
    return brentq(lambda b: f(b) - target, cutoff_birth, np.pi / 2 - 1e-9, xtol=1e-15)


def test_two_channel_interference_with_constant_amplitudes():
    """Two channels (I_p = 0.5 and 0.9) with constant dipoles A_0 = 1 and A_1 = 0.6 e^{0.4 i}, a flat wave packet and
    the excursion phase, at 1600 nm and 1e14 W/cm^2: D = A_0 + A_1 e^{i(beta - Delta I_p tau(E))}, tau from an
    independent scalar solution of the classical return (Brent's method; tolerance 1e-11); the minima of |D|^2 where
    beta - Delta I_p tau = -(2n + 1) pi, read from the sampled spectrum by minimum_positions, whose parabola vertex errs
    by at most (omega/2) |tau''/tau'| h^2 <= 1.2e-5 orders here (h = 0.021 orders; |tau''/tau'| <= 3/(4E), the small-E
    limit tau ~ E^(1/4), at the lowest return energy 0.4 a.u.): tolerance 1e-4 orders."""
    from scipy.optimize import minimize_scalar
    E0, w = 0.0534, 0.0285
    Up = E0**2 / (4 * w * w)
    Ip0, dIp, A0, A1, beta = 0.5, 0.4, 1.0, 0.6, 0.4
    dummy = qm.LCAOOrbital([qm.Primitive((0.0, 0.0, 0.0), 1.0, "s", "gaussian")])
    chans = [qm.Channel(dummy, Ip0), qm.Channel(dummy, Ip0 + dIp)]
    consts = [lambda k, th: A0 * np.ones((np.size(k), np.size(th))), lambda k, th: A1 * np.exp(1j * beta) * np.ones((np.size(k), np.size(th)))]
    q = np.linspace((Ip0 + dIp) / w, (Ip0 + 2.5 * Up) / w, 3001)
    r = qm.multichannel_response(chans, q, w, E0, [0.3], dipoles=consts)
    assert r["channel_phase"] and not r["beyond_cutoff"].any() and r["channels"][1]["above"][1:].all()
    bc = minimize_scalar(lambda b: -_return_energy(b), bounds=(0.05, 1.2), method="bounded", options={"xatol": 1e-10}).x
    for i in range(1, q.size, 250):
        b = _short_birth((q[i] * w - Ip0) / Up, _return_energy, bc)
        tau = (_first_return(b) - b) / w
        assert abs(r["D"][i, 0] - (A0 + A1 * np.exp(1j * (beta - dIp * tau)))) < 1e-11
    found = qm.minimum_positions(q, np.abs(r["D"][:, 0]) ** 2)
    expected = []
    for n in range(20):
        tn = (beta + (2 * n + 1) * np.pi) / dIp
        if r["tau"][1] < tn < r["tau"][-1]:
            b = _short_birth(w * tn, lambda b: _first_return(b) - b, bc)
            expected.append((Up * _return_energy(b) + Ip0) / w)
    assert len(expected) >= 3 and len(found) == len(expected)
    assert np.max(np.abs(np.array(found) - np.array(expected))) < 1e-4


def test_orientation_average_is_exact_for_polynomials():
    """The coherent average integrates polynomials in the axis direction exactly: rho ~ cos^2 gamma and f = cos^4 theta
    give 3/7 (probe along the pump); with the probe at alpha, <n_z^2> = (1 + 2 cos^2 alpha)/5 and the perpendicular
    <n_x n_z> = (2/5) sin alpha cos alpha; rho ~ cos^4 gamma and f = cos^4 theta' give (9 + 72 c^2 + 24 c^4)/189,
    c = cos alpha (Isserlis pairings of the eighth moment), exact from 5 nodes and wrong with 4: tolerance 1e-14."""
    r = qm.orientation_average(lambda t: np.cos(t) ** 4, lambda g: np.cos(g) ** 2, n_theta=8)
    assert abs(r["parallel"] - 3 / 7) < 1e-14
    for a in (0.3, 1.0, np.pi / 2):
        r = qm.orientation_average(lambda t: np.cos(t) ** 2, lambda g: np.cos(g) ** 2, n_theta=8, pump_probe_angle=a, n_phi=8,
                                   perpendicular=lambda t: np.sin(t) * np.cos(t))
        assert abs(r["parallel"] - (1 + 2 * math.cos(a) ** 2) / 5) < 1e-14
        assert abs(r["perpendicular"] - 0.4 * math.sin(a) * math.cos(a)) < 1e-14
        c = math.cos(a)
        exact = (9 + 72 * c * c + 24 * c**4) / 189
        r5 = qm.orientation_average(lambda t: np.cos(t) ** 4, lambda g: np.cos(g) ** 4, n_theta=5, pump_probe_angle=a, n_phi=9)
        r4 = qm.orientation_average(lambda t: np.cos(t) ** 4, lambda g: np.cos(g) ** 4, n_theta=4, pump_probe_angle=a, n_phi=9)
        assert abs(r5["parallel"] - exact) < 1e-14 and abs(r4["parallel"] - exact) > 1e-6
    th, _ = qm.orientation_nodes(6)
    arr = np.vstack([np.cos(th) ** 2, np.ones_like(th)])               # arrays on the nodes: the last axis is theta
    r = qm.orientation_average(arr, lambda g: np.ones_like(g))
    assert np.max(np.abs(r["parallel"] - np.array([1 / 3, 1.0]))) < 1e-14


def test_isotropic_sigma_g_response_is_the_spherical_bessel_form_factor():
    """End to end: one Gaussian sigma_g channel (a = 0.6, R = 2, I_p = 0.6), flat wave packet, velocity form, averaged
    over an isotropic axis distribution by aligned_response: <D_par> = i k (2 pi)^-3/2 2 N n_a (pi/a)^{3/2}
    e^{-k^2/4a} j0(kR/2) / (k^2/2 + I_p), since <cos(kR cos theta/2)> = j0(kR/2) (N = (2 + 2 e^{-aR^2/2})^{-1/2},
    n_a = (2a/pi)^{3/4}); 48 Gauss-Legendre nodes integrate it to round-off (tolerance 1e-12 of the largest).  The
    fixed-in-space zero at k R cos theta = pi averages to the zero of j0 at k R = 2 pi, which the minima must contain
    within one harmonic spacing (0.02 orders)."""
    a, R, Ip, w = 0.6, 2.0, 0.6, W800
    ch = qm.Channel(qm.two_centre_orbital(R, a, parity="g", radial="gaussian"), Ip)
    q = np.arange(15.0, 110.0, 0.02)
    r = qm.aligned_response([ch], q, w, E0_2E14, lambda g: np.ones_like(g), form="velocity")
    k = np.sqrt(2 * (q * w - Ip))
    N, na = 1 / math.sqrt(2 + 2 * math.exp(-a * R * R / 2)), (2 * a / np.pi) ** 0.75
    ref = 1j * k * (2 * np.pi) ** -1.5 * 2 * N * na * (np.pi / a) ** 1.5 * np.exp(-k * k / (4 * a)) * np.sinc(k * R / (2 * np.pi)) / (k * k / 2 + Ip)
    assert np.max(np.abs(r["parallel"] - ref)) < 1e-12 * np.max(np.abs(ref))
    q_zero = (Ip + 0.5 * (2 * np.pi / R) ** 2) / w
    assert np.min(np.abs(r["minima"] - q_zero)) < 0.02


def test_sfa_wave_packet_reproduces_the_sfa():
    """W_c from the SFA of the channel: one channel whose Dyson orbital is Lewenstein's Gaussian exp(-I_p r^2) gives back
    the periodic SFA amplitudes (short orbits) at every orientation, without an explicit channel phase: the plane-wave
    dipole is GaussianBound's closed form, so the identity holds to round-off (1e-12)."""
    E0, w, Ip = 0.0534, W800, 0.5792
    q = np.arange(13.0, 31.0, 2.0)
    g = qm.LCAOOrbital([qm.Primitive((0.0, 0.0, 0.0), Ip, "s", "gaussian")])
    r = qm.multichannel_response([qm.Channel(g, Ip)], q, w, E0, [0.0, 1.1], wave_packet="sfa")
    part = orbit_partition(w, Ip=Ip, E0=E0)
    A = periodic_sfa_amplitudes(E0, w, Ip, q, excursion_weight=part["short"], tau_max=part["tau_max_short"], matrix_element="gaussian")
    assert not r["channel_phase"]
    assert np.max(np.abs(r["D"] - A[:, None])) < 1e-12 * np.max(np.abs(A))


def test_pyscf_dyson_channel_matches_the_analytic_lcao():
    """The Koopmans channel of HeH+ (STO-3G) through PySCF (ft_ao and fourth-order differences, step 2e-3: error of order
    h^4 |d^5 phi~| ~ 1e-10) against the analytic Gaussian LCAO of the same basis and coefficients: values to 1e-14, the
    dipoles (parallel and perpendicular) to 1e-8 of the largest."""
    pytest.importorskip("pyscf")
    from pyscf import gto
    z = {"He": 0.73, "H": -0.73}
    mol = gto.M(atom="He 0 0 0.73; H 0 0 -0.73", unit="Bohr", charge=1, spin=0, basis="sto-3g", verbose=0)
    ch = qm.pyscf_channels(mol, method="koopmans", n_states=1)[0]
    prims = []
    for sym, cmu in zip(("He", "H"), ch.orbital.coeff):
        ps = [qm.Primitive((0.0, 0.0, z[sym]), e, "s", "gaussian", c) for e, c in gto.basis.load("sto-3g", sym)[0][1:]]
        s_mu = qm.LCAOOrbital(ps, normalize=False).overlap
        prims += [qm.Primitive(p.centre, p.exponent, "s", "gaussian", p.coefficient * cmu / math.sqrt(s_mu)) for p in ps]
    lc = qm.LCAOOrbital(prims, normalize=False)
    assert abs(lc.overlap - 1) < 1e-12
    pts = np.array([[0.1, 0.2, 0.3], [0.0, 0.0, 0.73], [0.5, -0.4, -1.0]])
    assert np.max(np.abs(lc.value(pts) - ch.orbital.value(pts))) < 1e-14
    k, th = np.linspace(0.2, 3.0, 6), np.array([0.0, 0.6, 1.4, 2.5])
    for a, b in zip(qm.channel_dipole(lc, k, th), qm.channel_dipole(ch.orbital, k, th)):
        assert np.max(np.abs(a - b)) < 1e-8 * np.max(np.abs(b))
