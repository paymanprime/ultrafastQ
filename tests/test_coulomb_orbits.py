"""Coulomb orbits for photoelectrons -- SCTS and Coulomb quantum orbits (strong_field.orbits).

Every check is a closed form, an exact identity or a convergence law; the tolerances follow from the integrator's
tolerance or from the order of the expansion and are stated in the tests."""
import math

import numpy as np

from ultrafastq.strong_field.orbits import (
    Sin2Pulse,
    coulomb_potential,
    coulomb_quantum_orbits,
    kepler_asymptotics,
    parabolic_exit,
    propagate,
    scts_ensemble,
    sfa_saddle_amplitudes,
    subbarrier_coulomb,
)

W = 0.057
E0 = math.sqrt(1e14 / 3.50944758e16)                 # 1e14 W/cm^2


def _kepler_starts():
    rng = np.random.default_rng(1)
    r0 = rng.normal(size=(400, 2)) * 5
    v0 = rng.normal(size=(400, 2)) * 0.6
    L = r0[:, 0] * v0[:, 1] - r0[:, 1] * v0[:, 0]
    E = 0.5 * np.sum(v0**2, 1) - 1 / np.linalg.norm(r0, axis=1)
    sel = (np.abs(L) > 0.5) & (E > 0.05)                    # unbound, no close collision
    return r0[sel][:12], v0[sel][:12]


def test_kepler_map_and_asymptotic_phase_against_long_integration():
    """The Kepler map is a function of the invariants: the same at t = 0 and after 1e4 a.u. of integration (tolerance
    1e-9, rtol 1e-12); v(T) approaches it as Z/(k^2 T) (the ratio of the deviations at 1e3 and 1e4 a.u. within 7-13 of
    the 1/T law's 10); the integrated SCTS phase plus the Kepler phase at T equals the Kepler phase at 0 (1e-7 rad)."""
    r0, v0 = _kepler_starts()
    k0 = kepler_asymptotics(r0, v0, 1.0, t=0.0)
    dev = []
    for T in (1e3, 1e4):
        o = propagate(None, 1.0, 0.0, r0, v0, T, rtol=1e-12, atol=1e-14)
        kT = kepler_asymptotics(o["r"], o["v"], 1.0, t=T)
        assert np.max(np.abs(kT["p"] - k0["p"])) < 1e-9
        assert np.max(np.abs(o["phase"] + kT["phase"] - k0["phase"])) < 1e-7
        dev.append(np.abs(o["v"] - k0["p"]).max(axis=1))
    ratio = np.median(dev[0] / dev[1])
    assert 7.0 < ratio < 13.0
    # the Jacobian by the complex step against central differences (1e-7 relative to its scale)
    J = kepler_asymptotics(r0, v0, 1.0, jacobian=True)["jacobian"]
    h, x = 1e-6, np.concatenate([r0, v0], 1)
    for j in range(4):
        xp, xm = x.copy(), x.copy()
        xp[:, j] += h
        xm[:, j] -= h
        fd = (kepler_asymptotics(xp[:, :2], xp[:, 2:], 1.0)["p"] - kepler_asymptotics(xm[:, :2], xm[:, 2:], 1.0)["p"]) / (2 * h)
        assert np.max(np.abs(fd - J[:, :, j])) < 1e-7 * max(1.0, np.abs(J).max())


def test_energy_conservation_and_time_reversal():
    """Field-free Coulomb orbits keep their energy (relative 1e-9 at rtol 1e-11); orbits driven through the pulse and
    integrated back return to their start (1e-7 a.u.) with the phase integral back at zero (1e-7 rad)."""
    r0, v0 = _kepler_starts()
    o = propagate(None, 1.0, 0.0, r0, v0, 300.0, rtol=1e-11, atol=1e-13)
    E = lambda r, v: 0.5 * np.sum(v**2, 1) - 1 / np.linalg.norm(r, axis=1)    # noqa: E731
    assert np.max(np.abs(E(o["r"], o["v"]) / E(r0, v0) - 1)) < 1e-9
    P = Sin2Pulse(E0, W, 2)
    fw = propagate(P, 1.0, 20.0, r0, v0, P.t_end, rtol=1e-11, atol=1e-13)
    bw = propagate(P, 1.0, P.t_end, fw["r"], fw["v"], 20.0, phase0=fw["phase"], rtol=1e-11, atol=1e-13)
    assert np.max(np.abs(bw["r"] - r0)) < 1e-7 and np.max(np.abs(bw["v"] - v0)) < 1e-7
    assert np.max(np.abs(bw["phase"])) < 1e-7


def test_sundman_time_reproduces_the_plain_integration():
    """The orbits integrated in the Sundman time (dt/ds = r^{3/2} / (1 + r^{3/2})) end with the final momenta of the
    plain integration within 1e-7 and the phases within 1e-4 rad (both at rtol 1e-10, phases of up to 1e3 rad),
    close collisions included."""
    from ultrafastq.strong_field.orbits import run_orbits, tunnel_saddles
    P = Sin2Pulse(E0, W, 2)
    rng = np.random.default_rng(5)
    t0, pp = rng.uniform(40, 180, 60), rng.normal(0, 0.25, 60)
    sd = tunnel_saddles(P, t0, pp, 0.5)
    ok = sd["valid"]
    r0 = np.stack([np.zeros(ok.sum()), sd["z0"][ok]], 1)
    a = run_orbits(P, 1.0, t0[ok], r0, sd["v0"][ok], regularize=True, rtol=1e-10, atol=1e-12)
    b = run_orbits(P, 1.0, t0[ok], r0, sd["v0"][ok], regularize=False, rtol=1e-10, atol=1e-12)
    g = ~a["bound"] & ~b["bound"]
    assert g.sum() > 15 and np.all(a["bound"] == b["bound"])
    assert np.max(np.abs(a["p"][g] - b["p"][g])) < 1e-7 and np.max(np.abs(a["phase"][g] - b["phase"][g])) < 1e-4


def test_compiled_kernel_reproduces_the_numpy_integration():
    """The numba kernel runs the same DOP853 step control orbit by orbit: final momenta within 1e-7, phases within 1e-4
    rad and the same axial Maslov indices as the vectorized numpy path (rtol 1e-10), for Coulomb and Tong-Lin argon."""
    import pytest
    pytest.importorskip("numba")
    from ultrafastq.strong_field.orbits import run_orbits, tong_lin_potential, tunnel_saddles
    P = Sin2Pulse(E0, W, 2)
    rng = np.random.default_rng(6)
    t0, pp = rng.uniform(40, 180, 40), rng.normal(0, 0.25, 40)
    sd = tunnel_saddles(P, t0, pp, 0.5)
    ok = sd["valid"]
    r0 = np.stack([np.zeros(ok.sum()), sd["z0"][ok]], 1)
    for pot in (coulomb_potential(1.0), tong_lin_potential("Ar")):
        a = run_orbits(P, pot, t0[ok], r0, sd["v0"][ok], rtol=1e-10, atol=1e-12, backend="numba")
        b = run_orbits(P, pot, t0[ok], r0, sd["v0"][ok], rtol=1e-10, atol=1e-12, backend="numpy")
        g = ~b["bound"] & b["ok"]
        assert a["backend"] == "numba" and np.all(a["bound"] == b["bound"]) and g.sum() > 10
        assert np.max(np.abs(a["p"][g] - b["p"][g])) < 1e-7 and np.max(np.abs(a["phase"][g] - b["phase"][g])) < 1e-4
        assert np.all(a["nu_axial"] == b["nu_axial"])


def test_scts_without_charge_is_the_simple_man_drift():
    """Z = 0: every orbit ends with p = v0 - A(t0) (1e-8, rtol 1e-11), the quasi-static orbits (v0 perpendicular to the
    field) with p_par = -A(t0); their phase is the SFA action S_p(t0) at the real birth time (1e-6 rad); the Jacobian
    of the map is one and no focal point occurs."""
    P = Sin2Pulse(E0, W, 2)
    for init in ("adk", "nonadiabatic"):
        ens = scts_ensemble(P, 0.5, 40, potential=coulomb_potential(0.0), initial=init, prefactor=True, rtol=1e-11, atol=1e-13,
                            rng=np.random.default_rng(3))
        g = ens["good"]
        assert g.sum() > 30
        drift = np.stack([ens["v0"][:, 0], ens["v0"][:, 1] - P.Az(ens["t0"])], 1)
        assert np.max(np.abs(ens["p"][g] - drift[g])) < 1e-8
        assert np.max(np.abs(ens["J3D"][g] - 1)) < 1e-8 and np.all(ens["nu"][g] == 0)
        if init == "adk":
            assert np.max(np.abs(ens["p"][g, 1] + P.Az(ens["t0"][g]))) < 1e-8
            p, t0 = ens["p"][g], ens["t0"][g]
            S = (0.5 * np.sum(p**2, 1) + 0.5) * t0 + p[:, 1] * P.alpha_z(t0) + 0.5 * P.intA2(t0)
            assert np.max(np.abs(ens["phase"][g] - S)) < 1e-6


def test_parabolic_exit_weak_field_expansion():
    """The outer root of F eta^3 - 2 I_p eta^2 + 4 beta_2 eta + 1 = 0 expands as r_e = eta/2 = I_p/F - beta_2/I_p - c F
    + O(F^2), c = (8 beta_2^2 / I_p + 1) / (8 I_p^2); at F = 1e-3 the remainder over F is c within 1 % (the O(F) term)."""
    for Ip, Z in ((0.5, 1.0), (0.5792, 1.0), (0.9036, 1.0)):
        b2 = Z - math.sqrt(2 * Ip) / 2
        c = (8 * b2**2 / Ip + 1) / (8 * Ip**2)
        F = 1e-3
        re = float(parabolic_exit(F, Ip, Z))
        assert abs((re - Ip / F + b2 / Ip) / F + c) < 0.01 * c


class _StaticField:
    """A constant field F along z: A_z = -F t, alpha_z = -F t^2 / 2 (complex t)."""

    def __init__(self, F):
        self.F = F

    def Az(self, t):
        return -self.F * np.asarray(t)

    def alpha_z(self, t):
        return -0.5 * self.F * np.asarray(t) ** 2


def test_subbarrier_coulomb_factor_is_the_adk_coulomb_factor():
    """In a constant field with p_perp = 0 the sub-barrier orbit is r_0 = F (tau_i^2 - s^2) / 2 and exp(i C) is
    (2 kappa^3 / F)^{Z/kappa} exactly (the Coulomb factor of the ADK rate); Gauss-Legendre with 48 nodes integrates the
    smooth remainder to round-off (1e-10 relative)."""
    for Ip, Z, F in ((0.5, 1.0, 0.05), (0.9036, 1.0, 0.08), (0.5792, 2.0, 0.04)):
        kappa = math.sqrt(2 * Ip)
        ts = np.array([10.0 + 1j * kappa / F])                # the saddle: Im A(t0 + i tau) = kappa  (s = -1 for F > 0)
        C = subbarrier_coulomb(_StaticField(F), ts, 0.0, F * 10.0, Ip, Z)
        assert abs(np.exp(1j * C[0]) / (2 * kappa**3 / F) ** (Z / kappa) - 1) < 1e-10


def test_saddle_point_sfa_against_the_numerical_sfa():
    """Direct electrons, hydrogen-like s state of the library's SFA, 3 cycles at 800 nm, 1e14 W/cm^2.  The measure is
    the relative L2 deviation of the complex amplitudes over energies 0.05-1.6 U_p and three angles.  The stationary-phase
    evaluation at the pole of the dipole errs at first order by about (2 / 3 pi) sqrt(2 pi) eps (eps =
    sqrt((1 + gamma^2) F / kappa^3) = 0.34): order 0 must lie below eps; with the first correction (order 1) the error
    is of second order, below eps^2 / 2, and at least five times below order 0."""
    from ultrafastq.semiclassical.sfa_photoelectrons import sfa_photoelectron_amplitudes
    P = Sin2Pulse(E0, W, 3)
    t = np.linspace(0, P.t_end, 12001)
    en = np.linspace(0.05, 1.6, 10) * P.Up
    an = np.array([0.0, 1.0, np.pi])
    num = sfa_photoelectron_amplitudes(P.Ez(t), t, 0.5, en, an, rescattering=False)["M0"]
    p = np.sqrt(2 * en)[:, None]
    err = {}
    for order in (0, 1):
        M = sfa_saddle_amplitudes(P, 0.5, p * np.cos(an), p * np.sin(an), order=order)["M"]
        err[order] = np.sqrt(np.sum(np.abs(M - num) ** 2) / np.sum(np.abs(num) ** 2))
    eps = math.sqrt((1 + (W / E0) ** 2) * E0)
    assert err[0] < eps and err[1] < 0.5 * eps**2 and err[1] < err[0] / 5


def test_quantum_orbits_reduce_to_the_saddle_point_sfa_without_charge():
    """Cell coulomb-orbits-sfa-identity, the identity: with Z = 0 the forward map is the identity, every orbit is the
    saddle-point SFA term of its half-cycle (relative 1e-6, set by the integrator's rtol 1e-10 on phases of up to 1e3
    rad), J = 1 (1e-9), nu = 0, and only types 1 and 2 occur (one orbit per family and final momentum)."""
    P = Sin2Pulse(E0, W, 2)
    pz, px = np.array([0.3, -0.5, 0.6]), np.array([0.2, 0.1, 0.05])
    spa = sfa_saddle_amplitudes(P, 0.5, pz, px)
    cq = coulomb_quantum_orbits(P, 0.5, pz, px, potential=coulomb_potential(0.0), n_t0=12, n_pperp=12)
    assert np.all(np.isin(cq["type"], (1, 2))) and np.all(cq["nu"] == 0) and np.max(np.abs(cq["J3D"] - 1)) < 1e-9
    scale = np.abs(spa["M"])
    for i in range(pz.size):
        for h in range(spa["terms"].shape[1]):
            b = spa["terms"][i, h]
            sel = (cq["target"] == i) & (cq["family"] == h)
            if abs(b) > 1e-8 * scale[i]:
                assert sel.sum() == 1 and abs(cq["amplitude"][sel][0] / b - 1) < 1e-6
    assert np.max(np.abs(cq["M"] / spa["M"] - 1)) < 1e-6


def test_quantum_orbits_approach_the_sfa_as_the_charge_vanishes():
    """Cell coulomb-orbits-sfa-identity, the limit Z -> 0: the leading Coulomb terms are the Kepler phase (Z/k) ln(k L /
    Z) and the sub-barrier factor (Z/kappa) ln(2 kappa^3 / F), so the relative deviation from the SFA falls as Z
    ln(1/Z): from Z = 1e-3 to 1e-4 by about 8 (accepted 5-12), and is below 1e-2 at Z = 1e-4."""
    P = Sin2Pulse(E0, W, 2)
    pz, px = np.array([0.3, -0.5]), np.array([0.2, 0.1])
    spa = sfa_saddle_amplitudes(P, 0.5, pz, px)["M"]
    dev = []
    for Z in (1e-3, 1e-4):
        cq = coulomb_quantum_orbits(P, 0.5, pz, px, potential=Z, n_t0=12, n_pperp=12, r_min_cut=1.0)
        dev.append(np.max(np.abs(cq["M"] / spa - 1)))
    assert 5.0 < dev[0] / dev[1] < 12.0 and dev[1] < 1e-2


def test_seed_check_flags_the_slow_electrons():
    """Seed_check repeats the orbit search on a grid refined by 1.5. Fast electrons (|p_par| = 1 a.u.) find the same
    orbits on 16 x 16 and 24 x 24 starts; at p_par = 0, where the slow electrons pass near the ion and the forward map
    folds, the coarse grid misses orbits and its amplitude is off by more than 100 %, with every Newton residual
    converged."""
    P = Sin2Pulse(E0, W, 4)
    pz, px = np.array([-1.0, 0.0, 1.0]), np.full(3, 0.15)
    cq = coulomb_quantum_orbits(P, 0.5, pz, px, potential=1.0, n_t0=16, n_pperp=16, r_min_cut=1.0, seed_check=True)
    assert cq["seed_converged"].tolist() == [True, False, True] and np.max(cq["residual"]) < 1e-8
    assert np.all(cq["seed_change"][[0, 2]] < 1e-6) and cq["seed_change"][1] > 1.0
    assert np.allclose(cq["M"][[0, 2]], cq["M_refined"][[0, 2]], rtol=1e-6)
