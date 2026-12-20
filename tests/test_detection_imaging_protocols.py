"""Detector and camera physics (multiplexed moments, event sensor), moment-matrix witnesses, rainbow KRAKEN, attosecond
HOM and covariance mapping, permutation references, self-guided tomography, quantum imaging / spectroscopy / OCT /
super-resolution protocols, sensing advantage and the finite-size QKD flags."""

import numpy as np
import pytest
from scipy.stats import poisson

from ultrafastq.applications import (
    finite_size_key_rate,
    ghost_imaging_with_sensor,
    quantum_oct_resolution,
    rayleigh_curse,
    sensing_advantage,
    undetected_photon_visibility,
)
from ultrafastq.atto_interferometry import attosecond_hom
from ultrafastq.expdata import (
    correlation_statistic,
    covariance_map,
    partial_covariance_map,
    permutation_reference,
    self_guided_tomography,
)
from ultrafastq.gaussian_multimode import MultimodeGaussianState
from ultrafastq.measure import (
    EMCCDModel,
    EventBased,
    EventSensorModel,
    PixelGrid,
    ReadoutNoise,
    fidelity,
    kraken_reconstruct,
    kraken_signal,
    multiplexed_click_moments,
    physical_projection,
    rainbow_kraken_reconstruct,
    rainbow_kraken_signal,
)
from ultrafastq.observables import moment_matrix, moment_matrix_witness
from ultrafastq.states import GaussianState


def test_multiplexed_click_moments_recover_gn_at_low_flux_and_saturate():
    t2 = 0.05 / 1.05
    th = (1 - t2) * t2 ** np.arange(60)
    m = multiplexed_click_moments(th, 8, 1.0, max_order=4)
    assert np.isclose(m["click_distribution"].sum(), 1.0) and np.isclose(m["g2"], 2.0) and np.isclose(m["g3"], 6.0) and np.isclose(m["g4"], 24.0)
    assert abs(m["g2_from_clicks_low_flux"] - 2.0) < 0.02 and abs(m["g3_from_clicks_low_flux"] - 6.0) < 0.15
    coh = multiplexed_click_moments(poisson.pmf(np.arange(60), 0.05), 8, 0.7)
    assert abs(coh["g2_from_clicks_low_flux"] - 1.0) < 1e-3                                       # efficiency does not change g2
    bright = multiplexed_click_moments(0.5 * 0.5 ** np.arange(60) / np.sum(0.5 * 0.5 ** np.arange(60)), 8, 1.0)
    assert bright["g2_from_clicks_low_flux"] < 1.95 and bright["mean_clicks"] < 8


def test_event_sensor_feeds_the_event_extractor():
    rng = np.random.default_rng(0)
    sensor = EventSensorModel(PixelGrid((2, 2)), efficiency=0.5, jitter=2e-9, dark_rate=50.0, dead_time=5e-8)
    pairs = np.sort(rng.uniform(0.0, 1.0, rng.poisson(3e4)))
    ev = sensor.sample_events(np.full(4, 4e4), 1.0, rng, pair_times=pairs, pair_pixels=(0, 3))
    assert np.all(np.diff(ev["times"]) >= 0) and set(np.unique(ev["pixels"])) == {0, 1, 2, 3}
    for k in range(4):
        t = sensor.pixel_times(ev, k)
        assert np.all(np.diff(t) >= 5e-8 - 1e-12)                                                # dead time enforced per pixel
    corr = EventBased(1e-9, 1e-8).correlations(sensor.pixel_times(ev, 0), sensor.pixel_times(ev, 3), 1.0)
    indep = EventBased(1e-9, 1e-8).correlations(sensor.pixel_times(ev, 1), sensor.pixel_times(ev, 2), 1.0)
    assert corr.g2 > 5.0 and abs(indep.g2 - 1.0) < 4 * indep.g2_error + 0.2


def test_moment_matrix_witness_matches_the_gaussian_criterion():
    assert moment_matrix(GaussianState.vacuum()).shape == (3, 3)
    assert moment_matrix_witness(GaussianState.squeezed_vacuum(0.5))["nonclassical"]
    assert not moment_matrix_witness(MultimodeGaussianState(np.zeros(2), 1.0 * np.eye(2)))["nonclassical"]
    assert abs(moment_matrix_witness(GaussianState.vacuum().displaced(1.3))["determinant"]) < 1e-12
    with pytest.raises(NotImplementedError):
        moment_matrix(GaussianState.vacuum(), order=3)


def test_rainbow_kraken_equals_multiscan_and_fidelity_grows_with_subdiagonals():
    E = np.linspace(0.0, 6.0, 25)
    psi1 = np.exp(-(E - 2.5) ** 2 / 1.5) * np.exp(1j * 0.3 * E)
    psi2 = np.exp(-(E - 3.5) ** 2 / 1.5)
    rho = 0.7 * np.outer(psi1, psi1.conj()) + 0.3 * np.outer(psi2, psi2.conj())
    rho /= np.trace(rho)
    dE = E[1] - E[0]
    delays = np.linspace(0.0, 40.0, 161)
    fids = []
    for n_sub in (4, 8, 16):
        dws = [k * dE for k in range(1, n_sub + 1)]
        rec = rainbow_kraken_reconstruct(E, dws, rainbow_kraken_signal(rho, E, dws, delays), delays, diagonal=np.real(np.diag(rho)))
        multi = kraken_reconstruct(E, dws, [kraken_signal(rho, E, d, delays) for d in dws], delays, diagonal=np.real(np.diag(rho)))
        assert np.abs(rec - multi).max() < 1e-12
        fids.append(fidelity(rec, rho))
    assert fids[0] < fids[1] < fids[2] and fids[2] > 0.98
    proj = physical_projection(np.array([[1.0, 0.0], [0.0, -0.5]]))
    assert np.allclose(proj, np.diag([1.0, 0.0])) and np.isclose(fidelity(rho, rho), 1.0)


def test_attosecond_hom_evaluates_the_fock_sums_once(monkeypatch):
    """"""
    import ultrafastq.measure as measure

    thermal = (1 / 1.3) * (0.3 / 1.3) ** np.arange(8)          # 0.3 photons, truncated at 7
    coherent = np.exp(-0.5) * 0.5 ** np.arange(8) / np.array([np.prod(np.arange(1, n + 1)) for n in range(8)])
    delays, tc = np.linspace(-2.0, 2.0, 21), 0.7
    for pa, pb, vmax in ((thermal, thermal, 1.0), (thermal, coherent, 0.8), (np.array([0.0, 1.0]), coherent, 0.5)):
        old = np.array([measure.hom_coincidence(pa, pb, indistinguishability=vmax * np.exp(-(t / tc) ** 2))["p_coincidence"]
                        for t in delays])
        base = measure.hom_coincidence(pa, pb, indistinguishability=0.0)["p_coincidence"]
        calls = []
        original = measure.hom_coincidence

        def counted(*args, **kwargs):
            calls.append(1)
            return original(*args, **kwargs)
        monkeypatch.setattr(measure, "hom_coincidence", counted)
        new = attosecond_hom(pa, pb, delays, tc, indistinguishability_max=vmax)
        monkeypatch.setattr(measure, "hom_coincidence", original)
        assert len(calls) == 1
        assert np.allclose(new["coincidence"], old, rtol=1e-13, atol=1e-16) and abs(new["baseline"] - base) < 1e-16
        assert abs(new["visibility"] - (1.0 - old.min() / base)) < 1e-13


def test_attosecond_hom_covariance_mapping_and_permutation_references():
    pn = np.array([0.0, 1.0])
    h = attosecond_hom(pn, pn, np.linspace(-3.0, 3.0, 121), coherence_time=1.0)
    assert np.isclose(h["visibility"], 1.0) and h["coincidence"].min() < 1e-9 and h["max_slope"] > 0
    partial = attosecond_hom(pn, pn, np.linspace(-3.0, 3.0, 121), coherence_time=1.0, indistinguishability_max=0.5)
    assert 0 < partial["visibility"] < 1
    rng = np.random.default_rng(1)
    shots = rng.poisson(5.0, size=(4000, 3)).astype(float)
    common = rng.poisson(3.0, size=4000)
    shots[:, 0] += common
    shots[:, 2] += common
    cm = covariance_map(shots)
    assert cm[0, 2] > 2.0 and abs(cm[1, 2]) < 0.5 and abs(partial_covariance_map(shots, common.astype(float))[0, 2]) < 0.3
    a, b, c = rng.poisson(3.0, 2000), rng.poisson(3.0, 2000), None
    c = a + rng.poisson(1.0, 2000)
    p_ind = permutation_reference(correlation_statistic, a, b, n_permutations=400, rng=rng)["p_value"]
    p_cor = permutation_reference(correlation_statistic, a, c, n_permutations=400, rng=rng)["p_value"]
    assert p_ind.assumptions == "size_calibrated" and p_ind.value > 0.01 and p_cor.value < 0.01


def test_self_guided_tomography_converges():
    rng = np.random.default_rng(2)
    d = 8
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi /= np.linalg.norm(psi)
    phi, rep = self_guided_tomography(lambda t: abs(np.vdot(psi, t)) ** 2, d, iterations=400, rng=rng)
    assert abs(np.vdot(psi, phi)) ** 2 > 0.97 and rep.n_measurements == 1200 and rep.fidelity_trace[-1] > rep.fidelity_trace[0]


def test_quantum_imaging_spectroscopy_oct_superresolution_and_sensing():
    rng = np.random.default_rng(3)
    cam = EMCCDModel(PixelGrid((4, 4)), gain=300.0, noise=ReadoutNoise(sigma=20.0))
    gi = ghost_imaging_with_sensor(np.array([0.2, 1.0, 0.5, 0.9]), 4000, cam, rng)
    assert np.isclose(gi["visibility_thermal_mimic"], 0.5 * gi["visibility_quantum"])
    v = [undetected_photon_visibility(t)["visibility"] for t in (0.2, 0.5, 0.9)]
    assert v[0] < v[1] < v[2] and np.isclose(undetected_photon_visibility(1.0)["visibility"], 1.0)
    q = quantum_oct_resolution(0.1, 200.0)
    assert q["advantage"] > 2 and np.isclose(quantum_oct_resolution(0.1, 0.0)["advantage"], 1.0)
    rc = [rayleigh_curse(1.0, d)["ratio"] for d in (0.05, 0.2, 1.0)]
    assert rc[0] < rc[1] < rc[2] and rc[0] < 0.01 and np.isclose(rayleigh_curse(1.0, 0.1)["spade"], 0.25)
    assert np.isclose(sensing_advantage(3.0)["snr_gain"], 10 ** 0.3) and sensing_advantage(3.0, efficiency=0.5)["snr_gain"] < 10 ** 0.3
    fs = finite_size_key_rate(10.0, 0.5, 0.01, 10**8)
    assert "rate" in " ".join(fs.keys()).lower()
