"""The generalized ensemble: nodes, averages, bias reports, focal volumes, fluctuating channels."""

import numpy as np
import pytest

from ultrafastq.capability import RegimeViolation
from ultrafastq.channels import GaussianChannel, propagate
from ultrafastq.drivers import BSVDriver
from ultrafastq.ensembles import (
    Ensemble,
    fluctuating_channel,
    focal_volume,
    gauss_gamma_nodes,
    gauss_nodes,
    stratified_nodes,
)
from ultrafastq.experiment import _stratified_nodes
from ultrafastq.gaussian_multimode import MultimodeGaussianState
from ultrafastq.states import GaussianState


def test_stratified_nodes_equal_the_intensity_node_sampler_and_gauss_nodes_are_exact():
    d = BSVDriver(n_modes=1)
    E, P = d.amplitude_distribution(0.05)
    nodes, w, _, _ = _stratified_nodes(d, 0.05, 24)
    ens = stratified_nodes(E, P, 24, key="E")
    assert np.allclose([m["E"] for m in ens.members], nodes, atol=1e-14) and np.allclose(ens.weights, w)
    g = gauss_gamma_nodes(0.5, 1.0, 12)
    assert np.isclose(g.average(lambda m: m["intensity"]), 1.0) and np.isclose(g.average(lambda m: m["intensity"] ** 2), 3.0)
    assert np.isclose(gauss_gamma_nodes(2.0, 1.0, 8).average(lambda m: m["intensity"] ** 2), 1.5)     # 1 + 1/k


def test_delta_ensemble_and_bias_report():
    st = MultimodeGaussianState(np.array([1.0, 0.0]), 0.5 * np.eye(2))
    single = Ensemble([1.0], [st], "state")
    assert np.allclose(single.mean_member().cov, st.cov) and single.bias_report(lambda s: s.cov[0, 0])["bias"] == 0.0
    sts = [MultimodeGaussianState(GaussianState.vacuum().displaced(a).mean, 0.5 * np.eye(2)) for a in (0.0, 2.0)]
    mix = Ensemble([0.5, 0.5], sts, "state")
    linear = mix.bias_report(lambda s: s.mean[0])
    quadratic = mix.bias_report(lambda s: s.cov[0, 0])
    assert abs(linear["bias"]) < 1e-14                                               # linear observables carry no bias
    assert np.isclose(quadratic["bias"], -0.25 * (2 * np.sqrt(2)) ** 2)             # variance of the means, w1 w2 (Δμ)²
    assert np.isclose(Ensemble([0.5, 0.6], sts, "state").weights.sum(), 1.0)       # weights are normalized
    with pytest.raises(ValueError):
        Ensemble([0.5, -0.1], sts, "state")
    with pytest.raises(RegimeViolation):
        Ensemble([1.0], [GaussianChannel.loss([0.5])], "channel").mean_member()
    assert mix.validity()["kind"] == "state" and len(mix.sample(np.random.default_rng(0), 3)) == 3


def test_focal_volume_thin_target_closed_form_and_gaussian_beam():
    fv = focal_volume(200, geometry="thin", i_min_fraction=1e-3)
    expected = (1 - 1e-3) / np.log(1e3)                                              # ∫ dI/I · I over [I_min, I0] / ∫ dI/I
    assert np.isclose(fv.average(lambda m: m["intensity"]), expected, rtol=1e-3)
    fv3 = focal_volume(40, geometry="gaussian_beam", i_min_fraction=1e-2, n_samples=100000)
    assert fv3.n_members == 40 and np.isclose(fv3.weights.sum(), 1.0)
    assert fv3.average(lambda m: m["intensity"]) < fv.average(lambda m: m["intensity"])   # the 3D volume weighs low I more
    with pytest.raises(ValueError):
        focal_volume(10, geometry="cube")


def test_fluctuating_channel_takes_gauss_nodes_and_reproduces_the_exact_average():
    # regression: 8 Gauss nodes of a transmission uniform on [0.3, 0.9] give <sqrt eta> and <eta> exactly, so the
    # mixture's mean and covariance, with the excess noise Var(sqrt eta)|mu|^2 of a fluctuating loss, are the exact
    # average; the CDF midpoints before it put the excess noise 2 % and the squeezed variance 0.3 % low
    a, b = 0.3, 0.9
    grid = np.linspace(a, b, 200)
    st = GaussianState.squeezed_vacuum(0.8).displaced(1.5 + 0.5j)
    m, s = np.asarray(st.mean), np.asarray(st.cov)
    e_sqrt, e_eta = (2 / 3) * (b**1.5 - a**1.5) / (b - a), (a + b) / 2
    exact = e_eta * (s + np.outer(m, m)) + (1 - e_eta) / 2 * np.eye(2) - e_sqrt**2 * np.outer(m, m)

    def moments(ch):
        w, eta = np.asarray(ch.weights), np.array([mm.X[0, 0] ** 2 for mm in ch.members])
        return w, eta, propagate(st, [ch]).state

    w, eta, out = moments(fluctuating_channel(lambda x: GaussianChannel.loss([x]), grid, np.ones(200), 8))
    assert np.all((eta > a) & (eta < b)) and np.all(w > 0) and abs(w.sum() - 1) < 1e-14
    assert abs(w @ np.sqrt(eta) / e_sqrt - 1) < 1e-11 and abs(w @ eta / e_eta - 1) < 1e-13
    assert abs((w @ eta - (w @ np.sqrt(eta)) ** 2) / (e_eta - e_sqrt**2) - 1) < 1e-8          # the excess noise
    assert np.allclose(out.mean, e_sqrt * m, rtol=1e-11, atol=0) and np.allclose(out.cov, exact, rtol=0, atol=1e-10)
    assert abs(np.linalg.eigvalsh(out.cov)[0] / np.linalg.eigvalsh(exact)[0] - 1) < 1e-9          # the squeezed variance
    w, eta, old = moments(fluctuating_channel(lambda x: GaussianChannel.loss([x]), grid, np.ones(200), 8, scheme="stratified"))
    assert 1.5e-4 < w @ np.sqrt(eta) / e_sqrt - 1 < 2.5e-4
    assert -0.02 < (w @ eta - (w @ np.sqrt(eta)) ** 2) / (e_eta - e_sqrt**2) - 1 < -0.015
    assert -4e-3 < np.linalg.eigvalsh(old.cov)[0] / np.linalg.eigvalsh(exact)[0] - 1 < -2.5e-3
    # the Gauss nodes of a beta(4, 2) density sampled on [0, 1] reproduce its moments; fewer than three nodes are refused
    x = np.linspace(0.0, 1.0, 2001)
    ens = gauss_nodes(x, 20 * x**3 * (1 - x), 8, key="x")
    xs = np.array([mm["x"] for mm in ens.members])
    assert ens.meta["scheme"] == "gauss" and np.all((xs > 0) & (xs < 1))
    for k, mk in ((1, 2 / 3), (2, 10 / 21), (3, 5 / 14)):
        assert abs(ens.weights @ xs**k / mk - 1) < 1e-6
    with pytest.raises(ValueError, match="at least 3"):
        fluctuating_channel(lambda x: GaussianChannel.loss([x]), grid, np.ones(200), 2)
    with pytest.raises(ValueError, match="non-negative"):
        gauss_nodes(np.linspace(0.0, 1.0, 3), np.array([0.0, 1.0, -0.1]), 5)

def test_fluctuating_channel_and_parameter_mean():
    sc = fluctuating_channel(lambda eta: GaussianChannel.loss([eta]), np.linspace(0.3, 0.9, 200), np.ones(200), 8)
    assert len(sc.members) == 8 and np.isclose(sum(sc.weights), 1.0)
    outs, w = sc.on(GaussianState.vacuum().displaced(2.0))
    mean_x = sum(wk * o.mean[0] for wk, o in zip(w, outs))
    assert 0.3 < (mean_x / (2 * np.sqrt(2))) ** 2 < 0.9
    par = Ensemble([0.25, 0.75], [{"x": 1.0}, {"x": 3.0}], "parameter")
    assert np.isclose(par.mean_member()["x"], 2.5) and par.validity()["x_finite"]
