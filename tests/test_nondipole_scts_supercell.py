# SPDX-License-Identifier: MIT
"""The 3D nondipole term, SCTS-QI and the quantum-light orbit weights, the supercell SBE with per-site jitter, the SBE's
Hartree term, and the non-negative and sparse inversion of stochastic spectroscopy.

Tolerances are stated before the computation: identities of two representations of one dynamics at round-off (1e-12
of the signal), quadrature identities at the quadrature's error, the 1/c^2 law of the nondipole populations within
1 % (the next order is 1/c^4)."""
import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import nnls

# ------------------------------------------------------------------------------------------ nondipole 3D TDSE


def _nd_run(c, terms=("magnetic", "quadrupole"), l_max=6, cycles=2.0):
    from ultrafastq.tdse3d.nondipole3d import NondipoleAtom
    from ultrafastq.tdse3d.polarized import PolarizedPulse
    at = NondipoleAtom(l_max=l_max, m_max=1, c=c, bounds=np.arange(0, 60.0 + 1e-9, 2.0), r_abs=50.0, width=10.0)
    at.terms = terms
    return at, at.run(PolarizedPulse(0.05, 0.114, cycles), dt=0.1, pts_per_cycle=40)


def test_nondipole_populations_follow_one_over_c_squared():
    """The m = +-1 channels carry amplitudes of order 1/c: their population falls by 4 when c doubles (1 %), they stay
    empty in the dipole approximation (c = None: 1e-30), and P_ion and the final <p_x> vanish there by symmetry."""
    _, r1 = _nd_run(137.035999084)
    _, r2 = _nd_run(2 * 137.035999084)
    _, r0 = _nd_run(None)
    p1 = r1["pop_m"][-1][[0, 2]].sum()
    p2 = r2["pop_m"][-1][[0, 2]].sum()
    assert p1 > 1e-9 and abs(p1 / p2 / 4 - 1) < 0.01
    assert r0["pop_m"][-1][[0, 2]].sum() < 1e-30
    assert abs(r0["P_ion"]) < 1e-15 and abs(r0["P_e"]) < 1e-15


def test_nondipole_momentum_identity_and_its_partial_wave_convergence():
    """P_e + P_ion = W/c (the photon momentum of the absorbed energy) term by term, two cycles at 400 nm: the magnetic
    term's half within 1 % at l_max 6 (L_y commutes with the partial-wave truncation; 0.3 % observed, the momentum of
    the 3e-5 of the norm the absorber takes), the quadrupole term's half converging with the partial waves (r^2 couples
    the outer, high-l part of the wave: 11 % off at l_max 6, 1.4 % at 10).  W is accumulated step by step; the energy
    balance <H_0>(T) - E_0 misses the absorbed electrons' energy (0.6 % here)."""
    c = 137.035999084
    _, mag = _nd_run(c, ("magnetic",))
    assert abs((mag["P_e"] + mag["P_ion"]) / (0.5 * mag["W"] / c) - 1) < 0.01
    assert 0 < (mag["W"] - mag["W_energy"]) / mag["W"] < 0.01
    d = []
    for L in (6, 10):
        _, q = _nd_run(c, ("quadrupole",), l_max=L)
        d.append(abs((q["P_e"] + q["P_ion"]) / (0.5 * q["W"] / c) - 1))
    assert d[1] < 0.2 * d[0] and d[1] < 0.03


# ---------------------------------------------------------------------------------------------- SCTS-QI


def _outgoing_record(gauge="length", A0=0.0):
    R, k = 20.0, 1.2
    t = np.arange(0.0, 100.0 + 1e-9, 0.05)
    h = np.exp(-((t - 50.0) ** 2) / (2 * 10.0**2))
    cl = np.array([1.0, 0.5j, 0.3])
    ls = np.arange(3)
    phase = np.exp(1j * (k * R - 0.5 * k * k * t))
    phi = (h * phase)[:, None] * cl[None, :]
    rec = {"R": R, "t": t, "phi": phi, "dphi": 1j * k * phi, "A": np.full(t.size, A0), "l_values": ls, "m": 0, "gauge": gauge}
    flux = k * float(np.sum(np.abs(cl) ** 2)) * math.sqrt(math.pi) * 10.0
    return rec, flux, k


def test_scts_qi_starts_carry_the_outgoing_flux_and_free_orbits_keep_it():
    """A synthetic surface record of an outgoing wave e^(i (k R - k^2 t/2)) with a Gaussian envelope in s, p and d
    waves: the starts' weights sum to the flux k sum |c_l|^2 int |h|^2 dt (1e-9: Gauss-Legendre in cos theta is exact
    for these waves, the trapezoid in time spectrally accurate), their radial velocity is k; without field and potential
    every orbit is free and unbound, its final momentum its start velocity, and the incoherent spectrum holds the kept
    flux (1e-12)."""
    from ultrafastq.strong_field.orbits import Sin2Pulse
    from ultrafastq.strong_field.scts_qi import qi_energy_spectrum, qi_initial_conditions, scts_qi_ensemble
    rec, flux, k = _outgoing_record()
    ic = qi_initial_conditions(rec, n_theta=24, time_stride=4, weight_cut=0.0)
    assert abs(ic["outgoing_flux"] / flux - 1) < 1e-9
    rhat = ic["r0"] / np.linalg.norm(ic["r0"], axis=1)[:, None]
    assert np.max(np.abs(np.sum(ic["v0"] * rhat, axis=1) - k)) < 1e-9
    ens = scts_qi_ensemble(Sin2Pulse(0.0, 0.057, 2.0), rec, potential=0.0, n_theta=24, time_stride=4, weight_cut=1e-12)
    assert np.all(ens["good"]) and not np.any(ens["bound"])
    assert np.max(np.abs(ens["p"] - ens["v0"])) < 1e-6
    sp = qi_energy_spectrum(ens, np.linspace(0.0, 2.0, 81))
    assert abs(np.sum(sp["incoherent"] * 0.025) / ens["kept_flux"] - 1) < 1e-12


def test_velocity_gauge_record_gives_the_kinetic_momentum():
    """The same wave in the velocity gauge with a constant vector potential A: the starts' velocities are the kinetic
    momenta grad S_V + A z^ and the phases S_V + A z (psi_L = e^(i A z) psi_V), 1e-12."""
    from ultrafastq.strong_field.scts_qi import qi_initial_conditions
    rec, _, _ = _outgoing_record()
    A0 = 0.3
    recv, _, _ = _outgoing_record("velocity", A0)
    a = qi_initial_conditions(rec, n_theta=16, time_stride=20, weight_cut=0.0)
    b = qi_initial_conditions(recv, n_theta=16, time_stride=20, weight_cut=0.0)
    n = min(a["t0"].size, b["t0"].size)
    assert np.max(np.abs(b["v0"][:n] - a["v0"][:n] - np.array([0.0, A0]))) < 1e-12
    dS = np.angle(np.exp(1j * (b["S"][:n] - a["S"][:n] - A0 * a["r0"][:n, 1])))
    assert np.max(np.abs(dS)) < 1e-12


@pytest.mark.parametrize("kind,moments", [("coherent", (1.0, 1.0, 1.0)), ("thermal", (1.0, 2.0, 6.0)), ("bsv", (1.0, 3.0, 15.0))])
def test_quantum_light_amplitude_quadratures(kind, moments):
    """The driver's intensity moments <I^n> = <s^(2n)> from the amplitude quadratures: 1 (coherent), n! (thermal),
    (2n - 1)!! (bright squeezed vacuum), n = 1, 2, 3 (1e-12)."""
    from ultrafastq.strong_field.scts_qi import quantum_light_orbit_map
    out = quantum_light_orbit_map(lambda s: np.array([s**2, s**4, s**6]), kind, n=24)
    assert np.allclose(out["map"], moments, rtol=1e-12, atol=0)


def test_quantum_light_average_of_the_tunnelling_yield():
    """The quasi-static tunnelling yield averaged over bright squeezed vacuum (the amplitude normal: I = s^2 chi-square
    of one degree) by the quadrature against the direct integral over the distribution (1e-5: exp(-a/|s|) is smooth
    but not analytic at s = 0, which slows Gauss-Hermite)."""
    from ultrafastq.strong_field.scts_qi import quantum_light_orbit_map
    E0, Ip = 0.06, 0.5

    def rate(s):
        F = max(abs(s) * E0, 1e-12)
        return (4 * (2 * Ip) ** 1.5 / F) * math.exp(-2 * (2 * Ip) ** 1.5 / (3 * F))
    q = quantum_light_orbit_map(lambda s: np.array([rate(s)]), "bsv", n=48)["map"][0]
    direct = quad(lambda x: rate(x) * math.exp(-x * x / 2) / math.sqrt(2 * math.pi), -12, 12, limit=400, points=[0.0])[0]
    assert abs(q / direct - 1) < 1e-5


# ------------------------------------------------------------------------------------------ the SBE items


def _rice_mele_pulse(cycles=2):
    from ultrafastq.solids.tight_binding import rice_mele
    m = rice_mele(separation=2.0)
    w0 = 0.014
    t = np.arange(0, 2 * np.pi / w0 * cycles, 0.5)
    return m, (lambda tt: 0.003 * np.sin(np.pi * tt / t[-1]) ** 2 * np.cos(w0 * tt)), t


def test_supercell_without_disorder_is_the_k_space_sbe():
    """Rice-Mele with dephasing in the subspace form: the supercell of 5 cells (Gamma-centred) and of 6 cells (twist pi:
    the shifted grid) give the current of the k-space SBE on the same points (1e-10 of the current: the two
    integrations, each to a tolerance of 1e-8, take the same steps and differ by the round-off of the machine, 1.5e-12
    on one processor and less on another)."""
    from ultrafastq.solids.dephasing import sbe_velocity_gauge_dephasing
    from ultrafastq.solids.supercell import Supercell, sbe_supercell
    m, F, t = _rice_mele_pulse()
    for N in (5, 6):
        a = sbe_velocity_gauge_dephasing(m, F, t, dephasing="subspace", T2=300.0, tolerance=1e-8, n_k=N)
        b = sbe_supercell(Supercell(m, N), F, t, T2=300.0, tolerance=1e-8)
        assert np.max(np.abs(a["current"] - b["current"])) < 1e-10 * np.max(np.abs(a["current"])) + 1e-16


def test_global_jitter_of_the_supercell_is_the_rigid_shift():
    """One shift for every site (correlation "global") is the rigid on-site shift of the k-space model (1e-10), and an
    exponentially long correlation length approaches it (1e-3): the jitter's correlation model."""
    from ultrafastq.solids.dephasing import _onsite_shifted, sbe_velocity_gauge_dephasing
    from ultrafastq.solids.supercell import Supercell, _correlated_normal, sbe_supercell
    m, F, t = _rice_mele_pulse()
    N, s = 7, np.array([0.004, -0.004])
    cell = Supercell(m, N)
    u = _correlated_normal(cell, "global", np.random.default_rng(0))
    sc = sbe_supercell(Supercell(m, N, onsite=np.tile(s, cell.N) * u), F, t, T2=300.0, tolerance=1e-8)
    kk = sbe_velocity_gauge_dephasing(_onsite_shifted(m, s * u[0]), F, t, dephasing="subspace", T2=300.0, tolerance=1e-8, n_k=N)
    assert np.max(np.abs(sc["current"] - kk["current"])) < 1e-10 * np.max(np.abs(kk["current"])) + 1e-16
    v = _correlated_normal(cell, 1e6, np.random.default_rng(3))
    assert np.max(np.abs(v[0::2] - v[0])) < 1e-3 and np.max(np.abs(v[1::2] - v[1])) < 1e-3


def test_correlated_jitter_is_positive_semidefinite_and_has_the_target_correlation():
    """A correlation length uses the Gaussian folded onto the periodic supercell (a sum over the images, positive
    semi-definite) and its symmetric square root; the Gaussian of the minimum-image distances was not positive
    semi-definite, and n_cells = 15, correlation = 2.0 raised LinAlgError."""
    from ultrafastq.solids.supercell import (
        Supercell,
        _correlated_normal,
        periodic_gaussian_correlation,
        supercell_jitter_ensemble,
    )
    N, xi = 15, 2.0
    d = np.minimum(np.arange(N), N - np.arange(N))
    target = np.exp(-d**2 / (2 * xi**2))
    C = periodic_gaussian_correlation(N, xi)
    assert np.linalg.eigvalsh(C).min() > -1e-12 and np.allclose(np.diag(C), 1.0) and np.max(np.abs(C[0] - target)) < 1e-3
    lag = np.abs(np.arange(N)[:, None] - np.arange(N)[None, :])
    assert np.linalg.eigvalsh(np.exp(-np.minimum(lag, N - lag) ** 2 / (2 * xi**2))).min() < -1e-4     # the minimum-image Gaussian
    C2 = periodic_gaussian_correlation((4, 5), 1.5)                      # two dimensions: a product of rings
    assert C2.shape == (20, 20) and np.linalg.eigvalsh(C2).min() > -1e-12 and np.allclose(np.diag(C2), 1.0)
    for big in (7.0, 30.0):                                              # Poisson-summed branch: constant in the limit
        Cb = periodic_gaussian_correlation(N, big)
        assert np.linalg.eigvalsh(Cb).min() > -1e-12 and Cb[0, 1] > np.exp(-1 / (2 * big**2)) - 1e-12
    m, F, t = _rice_mele_pulse(cycles=1)
    cell = Supercell(m, N)
    rng = np.random.default_rng(1)
    U = np.array([_correlated_normal(cell, xi, rng) for _ in range(20000)])
    for a in range(2):                                                   # each orbital: the target correlation
        u = U[:, a::2]
        emp = np.array([np.mean(u * np.roll(u, -k, axis=1)) for k in range(N)])
        assert np.max(np.abs(emp - target)) < 0.03
    e = supercell_jitter_ensemble(m, F, t, n_cells=N, shifts=[0.004, -0.004], correlation=xi, n_shots=2, keep_shots=True, T2=300.0)
    assert e["onsite"].shape == (2, 2 * N) and np.all(np.isfinite(e["current"]))


def test_sbe_hartree_term():
    """The Hartree (local-field) term: zero for orbitals at one site (sum_b dn_b = 0, the trace conserved: 1e-14 of the
    current), a change of the current for the separated orbitals of Rice-Mele; H_ab symmetric."""
    from ultrafastq.solids.excitonic import LatticeKernel, hartree_matrix, sbe_excitonic, soft_coulomb_1d
    from ultrafastq.solids.tight_binding import rice_mele
    m, F, t = _rice_mele_pulse(1)
    inter = soft_coulomb_1d(strength=0.2, softening=2.0, screening_length=16.0)
    for sep, changes in ((0.0, False), (2.0, True)):
        mm = rice_mele(separation=sep)
        kern = LatticeKernel(mm, inter, 24)
        H = hartree_matrix(kern)
        assert np.allclose(H, H.T, atol=1e-14)
        a = sbe_excitonic(mm, F, t, kernel=kern, T2=300.0, exchange=False)
        b = sbe_excitonic(mm, F, t, kernel=kern, T2=300.0, exchange=False, hartree=True)
        diff = np.max(np.abs(a["current"] - b["current"])) / np.max(np.abs(a["current"]))
        assert (diff > 1e-3) if changes else (diff < 1e-12)
        assert np.max(np.abs(b["trace"] - b["trace"][0])) < 1e-12


def test_admm_nonnegative_and_sparse_inversion():
    """ADMM with lambda = 0 is non-negative least squares (scipy's NNLS, 1e-8); on a sparse non-negative spectrum with
    2 % noise the discrepancy-principle lambda recovers the support and beats Tikhonov's error."""
    from ultrafastq.expdata.stochastic_spectroscopy import admm_nonnegative, discrepancy_lambda, tikhonov
    rng = np.random.default_rng(4)
    A = np.abs(rng.standard_normal((300, 120)))
    x = np.zeros(120)
    x[[20, 21, 60, 95]] = [1.0, 0.5, 0.8, 0.3]
    b = A @ x
    s = admm_nonnegative(A, b)
    assert s["converged"] and np.max(np.abs(s["x"] - nnls(A, b)[0])) < 1e-8
    sig = 0.02 * np.max(b)
    bn = b + sig * rng.standard_normal(b.size)
    xs = discrepancy_lambda(A, bn, sig)["solution"]["x"]
    assert set(np.nonzero(xs > 0.05)[0]) == {20, 21, 60, 95}
    assert np.linalg.norm(xs - x) < np.linalg.norm(tikhonov(A, bn, 1.0) - x)
