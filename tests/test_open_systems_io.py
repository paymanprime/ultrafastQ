"""Frames and stiffness, few-mode input-output, nuclear cavities, detector dynamics,
the macroscopic-QED validity layer and dissipative propagation."""

import numpy as np
import pytest

from ultrafastq.capability import RegimeViolation
from ultrafastq.channels import GaussianChannel
from ultrafastq.open_systems import (
    AfterpulseModel,
    DeadTimeModel,
    LayeredStructure,
    LindbladGenerator,
    MarkovReport,
    UnitScaling,
    channel_from_green_function,
    decay,
    detector_dynamics_channel,
    few_mode_fit,
    few_mode_generator,
    g2_bias,
    reflectivity,
    require_tractable,
    rotating_frame,
    simulate_counts,
    stiffness,
)
from ultrafastq.propagation import ionization_gated_channel, mixture_moments, nonclassicality_length, propagate_open
from ultrafastq.states import GaussianState
from ultrafastq.xray_qo import collective_lamb_shift

SM = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex)


def test_stiffness_frames_and_units():
    omega0, gamma0 = 5.3e2, 4.7e-9                                  # 14.4 keV in a.u. against 4.7 neV: 10^11 dynamic range
    N = np.diag([1.0, 0.0]).astype(complex)
    gen = LindbladGenerator(omega0 * N, (decay(gamma0, SM),))
    assert stiffness(gen) > 1e10
    with pytest.raises(RegimeViolation):
        require_tractable(gen)
    rot = rotating_frame(gen, N, omega0)
    assert stiffness(rot) < 1e-6 and require_tractable(rot, frame_declared=True) < 1.0
    u = UnitScaling(gamma0)
    assert np.isclose(u.to_atomic(u.to_scaled(3.0, "time"), "time"), 3.0)
    assert np.isclose(u.to_scaled(2 * gamma0, "detuning"), 2.0)


def test_layered_reflectivity_is_physical_and_the_few_mode_reduction_reports_its_residual():
    idx = np.array([32.0 + 3.2j, 2.0 + 0.01j, 2.0 + 0.01j, 2.0 + 0.01j, 32.0 + 3.2j])
    th = np.array([3.0, 8.0, 3.0, 8.0, 12.0])
    empty = LayeredStructure(th, idx, resonant_layers=(), angle_mrad=3.5)
    R_empty = reflectivity(empty, np.array([-10.0, 0.0, 10.0]))
    assert np.all(R_empty <= 1.0) and np.allclose(R_empty, R_empty[0])                     # flat without nuclei
    angles = [reflectivity(LayeredStructure(th, idx, angle_mrad=a), np.array([0.0]))[0] for a in (2.0, 5.0, 12.0)]
    assert angles[0] > angles[1] > angles[2] and angles[0] < 1.0                            # below the critical angle
    stack = LayeredStructure(th, idx, resonant_layers=(2,), resonance_strength=40.0, gamma0=1.0, angle_mrad=3.5)
    D = np.linspace(-60.0, 60.0, 601)
    R = reflectivity(stack, D)
    assert R.min() < 0.8 * R_empty[0] and np.all(R <= 1.0)                                  # a resonant dip
    rep = few_mode_fit(D, R, 3)
    res = [r for _, r in rep.history]
    assert res[0] > res[1] > res[2] and rep.residual < 1e-2 and rep.n_modes_for(2e-2) == 1     # monotone, reported
    gen = few_mode_generator(rep, n_nuclei=1e4, gamma0=1.0, coupling_scale=0.01)
    assert gen.dim == 2 + rep.n_modes and len(gen.c_ops) == 1 + rep.n_modes
    # the cavity modes are part of the system and no bath model enters: the Markov condition is not tested
    assert not gen.markov.checked and gen.markov == MarkovReport.unchecked()


def test_nuclear_cavity_adiabatic_limit_and_strong_coupling_flag():
    weak = collective_lamb_shift(1e4, 0.5, kappa=5000.0, delta_c=20.0, gamma=1.0)
    assert np.isclose(weak["total_width"], weak["adiabatic_width"], rtol=1e-3)
    assert np.isclose(weak["collective_lamb_shift"], weak["adiabatic_lamb_shift"], atol=2e-5) and not weak["strong_coupling"]
    assert weak["total_width"] > 1.0                                                          # superradiant: faster than Γ₀
    strong = collective_lamb_shift(1e4, 0.5, kappa=50.0, delta_c=20.0, gamma=1.0)
    assert strong["strong_coupling"] and abs(strong["total_width"] - strong["adiabatic_width"]) > 0.5 * strong["total_width"]
    free = collective_lamb_shift(1e4, 0.0, kappa=100.0, delta_c=0.0, gamma=1.0)
    assert np.isclose(free["total_width"], 1.0) and abs(free["collective_lamb_shift"]) < 1e-12   # κ-decoupled: free space


def test_dead_time_afterpulsing_and_the_g2_bias():
    tau = 45e-6
    dt = DeadTimeModel(tau)
    assert np.isclose(dt.measured_rate(1e4), 1e4 / (1 + 1e4 * tau)) and np.isclose(dt.correction(dt.measured_rate(3e3))["true_rate"], 3e3)
    par = DeadTimeModel(tau, paralyzable=True)
    rates = np.array([1e3, 1e4, 2e4, 5e4])
    m = np.array([par.measured_rate(r) for r in rates])
    assert np.argmax(m) == np.argmin(np.abs(rates - 1 / tau)) and np.isclose(par.correction(par.measured_rate(3e3))["true_rate"], 3e3)
    rng = np.random.default_rng(3)
    mc = np.mean([simulate_counts(1e5, tau, 4.0, rng) for _ in range(4)])
    assert abs(mc - dt.measured_rate(1e5)) / dt.measured_rate(1e5) < 5e-3
    ch = detector_dynamics_channel(dead_time=DeadTimeModel(0.1), afterpulse=AfterpulseModel(0.05, 0.5), gate=1.0)
    p = ch.on([0.2, 0.3, 0.05])
    assert p[0] < 0.2 and p[1] > 0.3 * 0.9 and np.allclose(detector_dynamics_channel().on([0.2, 0.3]), [0.2, 0.3])
    b = g2_bias(ch, 2.0, rate=2.0, resolution=0.2)
    assert b["dead_time_factor"] < 1.0 and b["measured_g2"] < 2.0
    assert np.isclose(g2_bias(detector_dynamics_channel(), 2.0, 2.0, 0.2)["measured_g2"], 2.0)


def test_macroscopic_qed_channel_and_its_conditions():
    w = np.linspace(0.0569, 0.0571, 51)          # the loss 1 - eta of a constant index grows with omega: a narrow band
    ch, rep = channel_from_green_function(np.full(w.shape, 1.0 + 2e-4j), w, length=1e4, omega0=0.057)
    pheno = GaussianChannel.loss([rep.transmissivity])
    assert np.allclose(ch.X, pheno.X) and np.allclose(ch.Y, pheno.Y) and rep.valid
    ch_t, rep_t = channel_from_green_function(np.full(w.shape, 1.0 + 2e-4j), w, length=1e4, omega0=0.057, temperature=0.05)
    assert not rep_t.conditions["zero_temperature"] and ch_t.Y[0, 0] > ch.Y[0, 0]
    n_disp = 1.0 + 1j * 2e-4 * (1 + 20 * (w - 0.057) / 0.001)
    _, rep_d = channel_from_green_function(n_disp, w, length=1e4, omega0=0.057)
    assert not rep_d.conditions["weak_dispersion"] and rep_d.deviation > rep.deviation and not rep_d.valid


def test_ionization_gated_propagation_and_the_nonclassicality_length():
    st = GaussianState.squeezed_vacuum(0.8)
    assert not nonclassicality_length(st, lambda k: ionization_gated_channel(0.0), 5)["lost"]
    mm = propagate_open(st, [ionization_gated_channel(0.1, loss_per_fraction=0.5)])
    eta = np.exp(-0.05)
    assert np.isclose(np.linalg.eigvalsh(mixture_moments(mm)[1]).min(), eta * np.exp(-1.6) / 2 + (1 - eta) / 2)
    # a stochastic channel through the moment carrier equals the explicit mixture of its members
    ch = ionization_gated_channel(0.1, loss_per_fraction=0.5, dephasing_per_fraction=1.0, n_phase_nodes=8)
    outs, ws = ch.on(st)
    explicit = sum(w * (np.asarray(o.cov) + np.outer(o.mean, o.mean)) for w, o in zip(ws, outs))
    assert np.allclose(mixture_moments(propagate_open(st, [ch]))[1], explicit, atol=1e-13)
    res = nonclassicality_length(st, lambda k: ionization_gated_channel(0.1, loss_per_fraction=0.5, dephasing_per_fraction=1.0), 30)
    assert res["lost"] and 1 < res["length_slabs"] < 10 and np.all(np.diff(res["min_variance_history"]) > 0)
    slow = nonclassicality_length(st, lambda k: ionization_gated_channel(0.1, loss_per_fraction=0.5, dephasing_per_fraction=0.2), 30)
    assert slow["length_slabs"] > res["length_slabs"]                                          # weaker dephasing lasts longer


def test_ionization_gated_dephasing_is_the_exact_gaussian_phase_average():
    # regression: at the default 16 phase nodes the mixture's moments are the average over a Gaussian phase; the
    # CDF-midpoint nodes before it gave each thin slab 7.6 % too little phase variance
    st = GaussianState.squeezed_vacuum(0.8).displaced(1.5 + 0.5j)

    def avg(a, var):                                   # <R a R^T> over the phase: the traceless part shrinks by e^{-2 var}
        return np.trace(a) / 2 * np.eye(2) + np.exp(-2 * var) * (a - np.trace(a) / 2 * np.eye(2))

    for f, b in ((0.1, 0.05), (0.1, 2.0), (0.5, 8.0)):           # phase variances 0.005, 0.2 and 4 rad^2
        var, eta = b * f, np.exp(-0.5 * f)
        ch = ionization_gated_channel(f, loss_per_fraction=0.5, dephasing_per_fraction=b)
        mean, cov = mixture_moments(propagate_open(st, [ch]))
        m, s = np.sqrt(eta) * np.asarray(st.mean), eta * np.asarray(st.cov) + (1 - eta) / 2 * np.eye(2)
        exact = avg(s, var) + avg(np.outer(m, m), var) - np.exp(-var) * np.outer(m, m)
        assert len(ch.members) == 16 and np.allclose(mean, np.exp(-var / 2) * m, rtol=0, atol=1e-12)
        assert np.allclose(cov, exact, rtol=0, atol=1e-11)
    # without loss, squeezing of parameter r is lost at the first n with exp(-2 n var) <= tanh r
    def slab(k):
        return ionization_gated_channel(0.01, loss_per_fraction=0.0, dephasing_per_fraction=0.5)

    for r, n_star in ((0.5, 78), (1.0, 28), (1.5, 10)):         # -ln(tanh r) / (2 * 0.005) = 77.19, 27.23, 9.97
        assert nonclassicality_length(GaussianState.squeezed_vacuum(r), slab, 300)["length_slabs"] == n_star
    with pytest.raises(ValueError, match="at least 3"):
        ionization_gated_channel(0.1, dephasing_per_fraction=1.0, n_phase_nodes=2)
