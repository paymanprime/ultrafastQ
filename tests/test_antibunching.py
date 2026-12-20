"""Photon anti-bunching: closed forms, loss behaviour, emitter dilution and
the shot budget."""

import math

import numpy as np
import pytest

from ultrafastq.hhg_click_statistics import (
    antibunching_witness,
    diluted_g2,
    emitter_number_crossover,
    fock_reference,
    shots_to_certify_antibunching,
)
from ultrafastq.results import DesignEstimate
from ultrafastq.states import GaussianState


def _fock(n):
    p = np.zeros(n + 1)
    p[n] = 1.0
    return p


def test_fock_and_classical_closed_forms():
    for n in (1, 2, 5):
        w = antibunching_witness(_fock(n), shots=10**6)
        assert np.isclose(w["g2"], 1 - 1 / n, atol=1e-12) and np.isclose(w["mandel_q"], -1.0, atol=1e-12)
        assert w["antibunched"] and w["sub_poissonian"] and w["classical_bound_violated"]
        assert np.isclose(fock_reference(n)["g2"], w["g2"])
    k = np.arange(60)
    lam = 4.0
    coh = np.exp(-lam) * lam**k / np.array([math.factorial(i) for i in k])
    th = (lam / (1 + lam)) ** k / (1 + lam)
    wc = antibunching_witness(coh, shots=10**6)
    assert np.isclose(wc["g2"], 1.0, atol=1e-6) and not wc["antibunched"]
    wt = antibunching_witness(th, shots=10**6)
    assert np.isclose(wt["g2"], 2.0, atol=1e-3) and np.isclose(wt["mandel_q"], lam, rtol=1e-3)
    with pytest.raises(ValueError):
        antibunching_witness()
    with pytest.raises(ValueError):
        fock_reference(0)


def test_loss_leaves_g2_invariant_but_scales_the_mandel_factor():
    g2, q = [], []
    for eta in (1.0, 0.5, 0.2):
        w = antibunching_witness(_fock(5), shots=10**6, eta=eta)
        g2.append(w["g2"])
        q.append(w["mandel_q"])
        assert w["antibunched"]                                    # anti-bunching survives any loss
    assert np.ptp(g2) < 1e-12 and np.allclose(q, [-1.0, -0.5, -0.2], atol=1e-9)
    m = {1: 5.0, 2: 20.0, 3: 60.0, 4: 120.0}                      # moments route agrees with the distribution route
    from_moments = antibunching_witness(moments=m, shots=10**6)
    assert np.isclose(from_moments["g2"], (m[2] - m[1]) / m[1] ** 2)


def test_the_moment_route_thins_the_factorial_moments():
    """Behind a loss the moment route is the distribution route: a Fock state keeps g2 = 1 - 1/n, its Mandel factor
    is -eta, and the standard error is that of the thinned distribution; Poisson moments stay Poisson."""
    for n in (2, 5):
        raw = {k: float(n**k) for k in (1, 2, 3, 4)}
        for eta in (0.5, 0.2):
            a = antibunching_witness(pn=_fock(n), eta=eta, shots=10**4)
            b = antibunching_witness(moments=raw, eta=eta, shots=10**4)
            assert np.isclose(b["g2"], 1 - 1 / n, atol=1e-12) and np.isclose(b["mandel_q"], -eta, atol=1e-12)
            assert np.isclose(a["g2"], b["g2"], atol=1e-12) and np.isclose(a["mean"], b["mean"], atol=1e-12)
            assert np.isclose(a["g2_stderr"], b["g2_stderr"], rtol=1e-9, atol=1e-12)
            assert b["antibunched"] and b["sub_poissonian"]
    lam, eta = 3.0, 0.3
    poisson = {1: lam, 2: lam**2 + lam, 3: lam**3 + 3 * lam**2 + lam, 4: lam**4 + 6 * lam**3 + 7 * lam**2 + lam}
    w = antibunching_witness(moments=poisson, eta=eta, shots=10**4)
    assert np.isclose(w["g2"], 1.0, atol=1e-12) and np.isclose(w["mandel_q"], 0.0, atol=1e-12)
    assert np.isclose(w["mean"], eta * lam) and np.isclose(w["g2_stderr"], np.sqrt(2.0) / (eta * lam) / 100.0)
    with pytest.raises(ValueError):
        antibunching_witness(moments=poisson, eta=1.2)


def test_amplitude_squeezing_is_sub_poissonian_but_phase_squeezing_is_not():
    """Anti-bunching does not require a non-Gaussian state: an amplitude-
    squeezed beam is already sub-Poissonian.  What it does rule out is any
    ensemble of classical fields."""
    from ultrafastq.hhg_click_statistics import gaussian_photon_statistics
    assert np.isclose(gaussian_photon_statistics(GaussianState.coherent(2.0))["g2"], 1.0)
    amp = gaussian_photon_statistics(GaussianState.squeezed_vacuum(0.4).displaced(1.5))
    assert amp["g2"] < 1.0 and amp["mandel_q"] < 0.0
    w = antibunching_witness(moments={1: amp["mean_n"], 2: amp["var_n"] + amp["mean_n"] ** 2,
                                      3: 0.0, 4: 0.0}, shots=10**6)
    assert np.isclose(w["g2"], amp["g2"], rtol=1e-9) and w["antibunched"]
    sq = gaussian_photon_statistics(GaussianState.squeezed_vacuum(0.6))
    assert sq["g2"] > 1.0 and sq["mandel_q"] > 0.0                       # squeezed vacuum is super-Poissonian


def test_dilution_crossover_and_shot_budget():
    d = diluted_g2(0.5, (1, 2, 10, 100))
    assert np.allclose((1 - d["g2"]) * d["n_emitters"], 0.5)                       # coherence law
    assert np.allclose(d["shots_relative"], d["n_emitters"] ** 2)                  # cost grows as N^2
    c1 = emitter_number_crossover(0.5, shots=10**4)
    c2 = emitter_number_crossover(0.5, shots=10**6)
    assert np.isclose(c2["n_star"] / c1["n_star"], 10.0, rtol=1e-9)                # sqrt(shots)
    assert c1["certifiable"] and c1["shots_scaling_exponent"] == 2.0
    est = shots_to_certify_antibunching(0.5, mean_photons=1.0)
    assert isinstance(est, DesignEstimate) and est.value > 1 and est.band[1] == 4 * est.band[0]
    assert shots_to_certify_antibunching(0.9, mean_photons=1.0, typed=False)["shots"] > est.value
    with pytest.raises(ValueError):
        emitter_number_crossover(1.2)


def test_shot_budget_uses_the_variance_of_the_estimator():
    """The single-shot error of the g2 estimator scales as sqrt(2 g2)/mu at low flux (the two-photon events scale as
    mu^2), not as sqrt(2/mu): 5 843 shots at g2 = 0.5 and mu = 0.05 (615 before), checked by simulating the estimator at
    the budget."""
    mu, g2 = 0.05, 0.5
    r = shots_to_certify_antibunching(g2, mean_photons=0.1, eta=0.5, typed=False)
    assert np.isclose(r["sigma_single_shot"] ** 2, 2 * g2 / mu**2 - 4 * g2**2 / mu + 4 * g2**3 - g2**2)
    assert 5800 < r["shots"] < 5900 and not r["normal_approximation"] and r["two_photon_events"] < 10
    M = int(r["shots"])
    c = np.random.default_rng(1).multinomial(M, [1 - mu + g2 * mu**2 / 2, mu - g2 * mu**2, g2 * mu**2 / 2], size=4000)
    n1, n2 = c[:, 1] + 2 * c[:, 2], 2 * c[:, 2]
    est = n2 * M / n1.astype(float) ** 2
    assert abs(np.std(est) * np.sqrt(M) / r["sigma_single_shot"] - 1.0) < 0.05
    fock2 = np.zeros(3)
    fock2[2] = 1.0                                                  # |2> behind 5 % efficiency: the same model
    assert np.isclose(shots_to_certify_antibunching(None, eta=0.05, pn=fock2, typed=False)["shots"],
                      shots_to_certify_antibunching(0.5, mean_photons=0.1, typed=False)["shots"])
    with pytest.raises(ValueError):
        shots_to_certify_antibunching(0.5, mean_photons=3.0)          # no lowest-order model: give pn or moments
    c = emitter_number_crossover(0.5, shots=10**4, mean_photons=0.05)
    assert np.isclose(c["sigma_single_shot"], np.sqrt(2) / 0.05)    # Poisson light, delta method
