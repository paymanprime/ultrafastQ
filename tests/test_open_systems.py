"""Open systems: generators with Markov evidence, superoperator and trajectory evolution, regression correlations."""

import numpy as np
import pytest
from scipy.signal import find_peaks

from ultrafastq.capability import RegimeViolation, UnsupportedCapability
from ultrafastq.correlations import cumulants_from_kernel
from ultrafastq.modes import Mode
from ultrafastq.open_systems import (
    LindbladGenerator,
    MarkovReport,
    collective_decay,
    cumulants_from_lindblad,
    decay,
    dephasing,
    emission_spectrum,
    evolve,
    g2_tau,
    thermal_pair,
    two_time,
)

SM = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex)        # |e> = 0, |g> = 1
SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
SZ = np.diag([1.0, -1.0]).astype(complex)
PE = np.diag([1.0, 0.0]).astype(complex)


def test_markov_report_and_refusal():
    ok = MarkovReport.from_bath(0.01, 1.0)
    bad = MarkovReport.from_bath(0.5, 1.0)
    assert ok.valid and not bad.valid and bad.ratio == 0.5
    gen = LindbladGenerator(np.zeros((2, 2), complex), (decay(1.0, SM),), markov=bad)
    with pytest.raises(RegimeViolation):
        evolve(gen, np.array([1.0, 0.0]), np.linspace(0, 1, 3))
    with pytest.raises(RegimeViolation):
        two_time(gen, PE, SM.conj().T, SM, 0.0, np.linspace(0, 1, 3))


def test_decaying_emitter_and_thermal_steady_state():
    G = 0.7
    gen = LindbladGenerator(np.zeros((2, 2), complex), (decay(G, SM),))
    t = np.linspace(0.0, 4.0, 81)
    res = evolve(gen, np.array([1.0, 1.0]) / np.sqrt(2), t, backend="superoperator",
                 observables={"pe": PE, "coh": np.array([[0, 1], [0, 0]], complex)})
    assert np.allclose(res.expect["pe"].real, 0.5 * np.exp(-G * t), atol=1e-12)
    assert np.allclose(np.abs(res.expect["coh"]), 0.5 * np.exp(-G * t / 2), atol=1e-12)
    d = 20
    a = np.diag(np.sqrt(np.arange(1, d)), 1).astype(complex)
    gen2 = LindbladGenerator(a.conj().T @ a, thermal_pair(1.0, a, 0.8), MarkovReport.from_bath(0.01, 1.0))
    ss = gen2.steady_state()
    assert np.isclose(np.trace(ss @ a.conj().T @ a).real, 0.8, atol=2e-4) and np.isclose(np.trace(ss).real, 1.0)
    # detailed balance: P(n+1)/P(n) = n_th/(n_th+1)
    p = np.real(np.diag(ss))
    assert np.allclose(p[1:6] / p[:5], 0.8 / 1.8, atol=1e-6)
    with pytest.raises(UnsupportedCapability):
        evolve(gen, np.eye(2, dtype=complex), t, backend="trajectories")


def test_trajectories_agree_with_the_superoperator_within_sampling_error():
    gen = LindbladGenerator(0.4 * SX, (decay(0.5, SM),))
    t = np.linspace(0.0, 6.0, 121)
    ref = evolve(gen, np.array([1.0, 0.0]), t, backend="superoperator", observables={"pe": PE}).expect["pe"].real
    mc = evolve(gen, np.array([1.0, 0.0]), t, backend="trajectories", n_trajectories=300, observables={"pe": PE})
    se = mc.sampling_error["standard_error"]["pe"]
    assert np.all(np.abs(mc.expect["pe"].real - ref) < 4 * se + 2e-3)
    assert mc.n_trajectories == 300 and mc.backend == "trajectories"
    again = evolve(gen, np.array([1.0, 0.0]), t, backend="trajectories", n_trajectories=300, observables={"pe": PE})
    assert np.array_equal(again.expect["pe"], mc.expect["pe"])                    # per-trajectory seeding: reproducible


def test_resonance_fluorescence_antibunching_and_mollow_triplet():
    gen = LindbladGenerator(0.5 * 0.6 * SX, (decay(1.0, SM),))
    ss = gen.steady_state()
    taus = np.linspace(0.0, 12.0, 121)
    g2 = g2_tau(gen, ss, SM, 0.0, taus)
    assert abs(g2[0]) < 1e-9 and abs(g2[-1] - 1.0) < 2e-3
    strong = LindbladGenerator(0.5 * 4.0 * SX, (decay(1.0, SM),))
    ss = strong.steady_state()
    taus = np.linspace(0.0, 30.0, 1201)
    om = np.linspace(-8.0, 8.0, 1601)
    S = emission_spectrum(strong, ss, SM, 0.0, taus, om)
    pk = find_peaks(S, height=0.2 * S.max())[0]
    assert len(pk) == 3 and abs(om[pk[1]]) < 0.02 and abs(abs(om[pk[0]]) - 4.0) < 0.2
    assert np.allclose(S[pk[[0, 2]]] / S[pk[1]], 1.0 / 3.0, atol=0.03)         # 1 : 3 : 1
    assert emission_spectrum(strong, ss, SM, 0.0, taus[:200], om[::40], connected=False).shape == om[::40].shape


def test_mollow_linewidths():
    """Strong driving (Omega = 10 Gamma): the central line of the incoherent spectrum has the full width Gamma, the
    sidebands 3 Gamma / 2, near +-sqrt(Omega^2 - Gamma^2/16) (their maxima lie Gamma^2 / 2 Omega inside, pulled by the
    dispersive part of the line)."""
    gen = LindbladGenerator(0.5 * 10.0 * SX, (decay(1.0, SM),))
    taus = np.linspace(0.0, 40.0, 4001)
    om = np.linspace(-14.0, 14.0, 2801)
    S = emission_spectrum(gen, gen.steady_state(), SM, 0.0, taus, om)
    pk = find_peaks(S, height=0.2 * S.max())[0]
    assert len(pk) == 3 and np.allclose(om[pk], [-np.sqrt(100 - 1 / 16), 0.0, np.sqrt(100 - 1 / 16)], atol=0.06)

    def fwhm(i):
        lo = hi = i
        while S[lo] > 0.5 * S[i]:
            lo -= 1
        while S[hi] > 0.5 * S[i]:
            hi += 1
        left = om[lo] + (0.5 * S[i] - S[lo]) / (S[lo + 1] - S[lo]) * (om[lo + 1] - om[lo])
        right = om[hi - 1] + (0.5 * S[i] - S[hi - 1]) / (S[hi] - S[hi - 1]) * (om[hi] - om[hi - 1])
        return right - left
    assert abs(fwhm(pk[1]) - 1.0) < 0.05 and abs(fwhm(pk[0]) - 1.5) < 0.08 and abs(fwhm(pk[2]) - 1.5) < 0.08


def test_connected_spectrum_of_a_state_that_still_evolves():
    """A driven two-level atom started in its ground state, at t = 0.3/Gamma: the connected correlation
    <s+(t + tau) s-(t)> - <s+(t + tau)><s-(t)> is QuTiP's, it decays, and its spectrum does not depend on the window
    once it has decayed."""
    qt = pytest.importorskip("qutip")
    from ultrafastq.numerics import quadrature
    H = 0.5 * 5.0 * SX
    gen = LindbladGenerator(H, (decay(1.0, SM),))
    rho_g = np.diag([0.0, 1.0]).astype(complex)
    t0, taus, om = 0.3, np.linspace(0.0, 40.0, 4001), np.linspace(-12.0, 12.0, 241)
    opts = {"atol": 1e-12, "rtol": 1e-10, "nsteps": 100000}
    sm, c_ops = qt.Qobj(SM), [qt.Qobj(SM)]
    corr = qt.correlation_2op_2t(qt.Qobj(H), qt.Qobj(rho_g), [0.0, t0], taus, c_ops, sm.dag(), sm, options=opts)[1]
    means = qt.mesolve(qt.Qobj(H), qt.Qobj(rho_g), np.concatenate([[0.0], t0 + taus]), c_ops, e_ops=[sm.dag(), sm], options=opts).expect
    connected = corr - means[0][1:] * means[1][1]
    assert abs(connected[-1]) < 1e-8 and abs(means[1][1]) > 0.2                 # it decays; the mean field at t is large
    ref = np.array([2.0 * np.real(np.sum(quadrature.weights(taus) * np.exp(-1j * w * taus) * connected)) for w in om])
    S = emission_spectrum(gen, rho_g, SM, t0, taus, om)
    assert np.max(np.abs(S - ref)) < 2e-5 * np.max(np.abs(ref))                    # the accuracy of the reference
    shorter = emission_spectrum(gen, rho_g, SM, t0, taus[:3001], om)             # delays to 30/Gamma: e^{-15} is left
    assert np.max(np.abs(S - shorter)) < 1e-5 * np.max(np.abs(S))
    ss = gen.steady_state()                                                       # in the steady state: |<s->|^2
    c_ss = two_time(gen, ss, SM.conj().T, SM, 0.0, taus[:401]) - abs(np.trace(SM @ ss)) ** 2
    w = quadrature.weights(taus[:401])
    assert np.allclose(emission_spectrum(gen, ss, SM, 0.0, taus[:401], om[::20]),
                       [2.0 * np.real(np.sum(w * np.exp(-1j * x * taus[:401]) * c_ss)) for x in om[::20]], atol=1e-10)


def test_delays_are_non_negative_and_ascending():
    """The correlations are propagated from each delay to the next: a descending or negative list is refused."""
    gen = LindbladGenerator(0.5 * 0.6 * SX, (decay(1.0, SM),))
    ss = gen.steady_state()
    up = np.array([0.5, 1.0, 2.0])
    assert np.allclose(two_time(gen, ss, SM.conj().T, SM, 0.0, up), [two_time(gen, ss, SM.conj().T, SM, 0.0, [x])[0] for x in up])
    for bad in (up[::-1], [-0.5, 0.0, 0.5]):
        for call in (lambda d: two_time(gen, ss, SM.conj().T, SM, 0.0, d), lambda d: g2_tau(gen, ss, SM, 0.0, d),
                     lambda d: emission_spectrum(gen, ss, SM, 0.0, d, np.array([0.0]))):
            with pytest.raises(ValueError, match="ascending"):
                call(bad)


def test_a_generator_with_several_steady_states_is_refused():
    """A level that neither decays nor is fed: every mixture of it with the ground state is steady, and
    ``steady_state`` has none to return. Without that level the decay has one steady state, the ground state, at any
    scale of its rates and beside a detuning a million times the rate."""
    down = np.zeros((3, 3), complex)
    down[0, 1] = 1.0                                                           # level 1 decays to level 0; level 2 idle
    with pytest.raises(ValueError, match="not unique"):
        LindbladGenerator(np.zeros((3, 3), complex), (decay(1.0, down),)).steady_state()
    with pytest.raises(ValueError, match="not unique"):
        LindbladGenerator(np.diag([0.0, 1.0]).astype(complex), ()).steady_state()   # no dissipation at all
    ground = np.diag([0.0, 1.0])
    for rate in (1e-12, 1.0, 1e9):
        ss = LindbladGenerator(np.zeros((2, 2), complex), (decay(rate, SM),)).steady_state()
        assert np.allclose(ss, ground, atol=1e-12)
    ss = LindbladGenerator(0.5e6 * SZ, (decay(1.0, SM),)).steady_state()
    assert np.allclose(ss, ground, atol=1e-10)


def test_emission_spectrum_frequency_sign():
    """The resonant Mollow triplet above is symmetric and cannot tell."""
    gen = LindbladGenerator(2.5 * SZ, (decay(1.0, SM),))                     # E_e - E_g = +5
    taus = np.linspace(0.0, 30.0, 1201)
    om = np.linspace(-10.0, 10.0, 801)
    S = emission_spectrum(gen, PE, SM, 0.0, taus, om, connected=False)
    assert abs(om[np.argmax(S)] - 5.0) < 0.05 and S[np.argmin(np.abs(om + 5.0))] < 0.01 * S.max()


def test_dephasing_collective_decay_and_effective_hamiltonian():
    gen = LindbladGenerator(np.zeros((2, 2), complex), (dephasing(1.0, SZ),))
    t = np.linspace(0.0, 2.0, 41)
    res = evolve(gen, np.array([1.0, 1.0]) / np.sqrt(2), t, backend="superoperator",
                 observables={"coh": np.array([[0, 1], [0, 0]], complex), "pe": PE})
    assert np.allclose(np.abs(res.expect["coh"]), 0.5 * np.exp(-t), atol=1e-12) and np.allclose(res.expect["pe"].real, 0.5)
    lowerings = [np.kron(SM, np.eye(2)), np.kron(np.eye(2), SM)]
    ops = collective_decay(np.array([[1.0, 0.9], [0.9, 1.0]]), lowerings)
    assert len(ops) == 2
    H_eff = LindbladGenerator(np.zeros((2, 2), complex), (decay(1.0, SM),)).effective_hamiltonian(0.0)
    assert np.allclose(H_eff, -0.5j * SM.conj().T @ SM)


def test_regression_cumulants_reduce_to_the_closed_kernel_route():
    pytest.importorskip("qutip")
    from ultrafastq.benchmarks import two_level_emission_fock_oracle
    o = two_level_emission_fock_oracle(g=0.0025, pts_per_cycle=120)
    delta, rabi, T = 1.2, 0.5, 6 * 2 * np.pi

    def h(t):
        return 0.5 * delta * SZ + rabi * np.sin(np.pi * t / T) ** 2 * np.cos(t) * SX

    modes = (Mode("frequency", 0, center=1.0),)
    rho0 = np.diag([0.0, 1.0]).astype(complex)
    open_m = cumulants_from_lindblad(LindbladGenerator(h, ()), rho0, SX, o["t"], modes, 0.0025).moments()
    closed_m = cumulants_from_kernel(o["d_mean"], o["kernel"], o["t"], modes, 0.0025).moments()
    assert abs(open_m.alpha[0] - closed_m.alpha[0]) < 1e-15 and abs(open_m.pair[0, 0] - closed_m.pair[0, 0]) < 1e-15
    damped = cumulants_from_lindblad(LindbladGenerator(h, (decay(0.05, SM),)), rho0, SX, o["t"], modes, 0.0025).moments()
    assert abs(damped.pair[0, 0]) < abs(closed_m.pair[0, 0])                  # emitter decay degrades the squeezing
    assert damped.modes == modes
