"""Detector response, arrays and cameras, coincidence extraction, tomography and calibration,
anytime-valid inference, and the measurement plan."""

import numpy as np
import pytest
from scipy.stats import poisson

from ultrafastq.capability import UnsupportedCapability
from ultrafastq.expdata import (
    MeasurementPlan,
    PValue,
    anytime_test,
    click_povm_model,
    cross_check_calibration,
    e_process,
    fixed_sample_test,
    klyshko_efficiency,
    nrf_efficiency,
    optional_stopping_report,
    reconstruct_povm,
    sequential_budget,
    squeezing_efficiency,
)
from ultrafastq.expdata.detector_tomography import probe_matrix
from ultrafastq.measure import (
    EMCCDModel,
    EventBased,
    FrameBased,
    PixelGrid,
    ReadoutNoise,
    TESResponse,
    accidentals,
    correlation_bias,
    efficiency_confusion,
    frames_from_events,
    simulate_pair_source,
)
from ultrafastq.povm import from_homodyne
from ultrafastq.povm.distributions import thin
from ultrafastq.states import GaussianState


def test_confusion_matrices_bias_and_unfolding():
    pn = poisson.pmf(np.arange(30), 2.0)
    assert np.allclose(efficiency_confusion(0.6, 29).apply(pn), thin(pn, 0.6), atol=1e-14)
    ideal = TESResponse(energy_resolution=1e-6).confusion(20)
    assert np.allclose(ideal.matrix, np.eye(21), atol=1e-6)
    tes = TESResponse(energy_resolution=0.1)
    geo = 0.25 * 0.75 ** np.arange(21)
    geo /= geo.sum()
    b = tes.confusion(20).bias(geo)
    assert b["g2_out"] > b["g2_in"] and abs(b["mean_out"] - b["mean_in"]) < 0.02        # a resolution blur adds variance
    sat = TESResponse(energy_resolution=0.1, saturation_n=8).confusion(20).bias(geo)
    assert sat["g2_out"] < b["g2_in"] and sat["mean_out"] < b["mean_in"]                # saturation compresses
    th = poisson.pmf(np.arange(21), 3.0)
    x, rep = tes.confusion(20).invert(tes.confusion(20).apply(th))
    assert np.abs(x - th).max() < 1e-6 and rep.condition_number < 5
    with pytest.raises(UnsupportedCapability):
        TESResponse(energy_resolution=0.1, saturation_n=8).confusion(20).invert(th)      # saturated: singular, refused
    assert len(tes.calibration_requirements()) == 3 and tes.calibration_requirements()[0].parameter == "efficiency"


def test_camera_bias_correction_removes_the_sensor_and_recovers_real_correlations():
    rng = np.random.default_rng(0)
    cam = EMCCDModel(PixelGrid((4, 4)), gain=300.0, noise=ReadoutNoise(sigma=20.0, cic=0.02))
    frames = cam.sample_frames(np.full(16, 1.5), 4000, rng)
    out = correlation_bias(cam, frames)
    off = out["corrected"][~np.eye(16, dtype=bool)]
    assert abs(np.mean(np.diag(out["corrected"])) - 1.5) < 0.1                            # Poisson variance recovered
    assert abs(off.mean()) < 3 * off.std() / np.sqrt(off.size) + 1e-3                     # no manufactured correlation
    assert 0.3 < out["correction_share"] < 0.7
    Cp = 0.3 * np.ones((16, 16))
    np.fill_diagonal(Cp, 0.5)
    frc = cam.sample_frames(np.full(16, 3.0), 4000, rng, photon_covariance=Cp)
    offc = correlation_bias(cam, frc)["corrected"][~np.eye(16, dtype=bool)]
    assert 0.2 < offc.mean() < 0.4                                                          # the real correlation survives
    binary = EMCCDModel(PixelGrid((2, 2)), gain=300.0, noise=ReadoutNoise(sigma=20.0), threshold=150.0)
    fr = binary.sample_frames(np.full(4, 0.2), 500, rng)
    assert set(np.unique(fr)) <= {0.0, 1.0} and 0.1 < fr.mean() < 0.3


def test_event_and_frame_coincidences_agree_with_matched_windows():
    rng = np.random.default_rng(1)
    window = 2e-7
    ta, tb = simulate_pair_source(2e4, 5e3, 2.0, 0.3, rng)
    ev = EventBased(1e-9, window).correlations(ta, tb, 2.0)
    fa, fb = frames_from_events(ta, 2.0, 2 * window), frames_from_events(tb, 2.0, 2 * window)
    fr = FrameBased(2 * window).correlations(fa, fb)
    assert ev.g2 > 5 and fr.g2 > 5
    assert abs(ev.g2 - fr.g2) < 3 * np.hypot(ev.g2_error, fr.g2_error) + 0.05 * ev.g2
    assert np.isclose(accidentals(1e3, 2e3, 1e-6), 2.0)
    ind_a, ind_b = np.sort(rng.uniform(0, 2.0, 20000)), np.sort(rng.uniform(0, 2.0, 20000))   # independent streams
    ind = EventBased(1e-9, window).correlations(ind_a, ind_b, 2.0)
    assert abs(ind.g2 - 1.0) < 4 * ind.g2_error


def test_detector_tomography_recovers_a_known_detector_and_refuses_bad_probes():
    rng = np.random.default_rng(2)
    model = click_povm_model(0.62, 12, dark=0.01)
    alphas = np.sqrt(np.linspace(0.05, 6.0, 40))
    P = probe_matrix(alphas, 12)
    freq = np.clip(P @ model.T + rng.normal(0, 2e-3, (40, 2)), 0, 1)
    freq /= freq.sum(axis=1, keepdims=True)
    T, rep = reconstruct_povm(alphas, freq, 12, model=model)
    assert rep.fidelity_to_model > 0.99 and rep.residual < 5e-3 and np.allclose(T.sum(axis=0), 1.0, atol=1e-9)
    assert abs((1 - T[0, 1] / T[0, 0]) - 0.62) < 0.05
    with pytest.raises(UnsupportedCapability):
        reconstruct_povm([0.1, 0.11, 0.12, 0.13, 0.14], np.full((5, 2), 0.5), 12)      # under-informative
    with pytest.raises(UnsupportedCapability):
        reconstruct_povm([4.0, 5.0], np.full((2, 2), 0.5), 6)                          # brighter than the cutoff


def test_detector_tomography_refuses_a_probe_set_that_cannot_identify_the_detector():
    """Fewer distinct probe intensities than n_max + 1 leave part of each element to the smoothness prior; three probes
    at |alpha|^2 = 0.10-0.12 fitted the data to 2.4e-5 with a fidelity of only 0.76."""
    truth = click_povm_model(0.5, 12, dark=0.02)
    few = np.sqrt([0.10, 0.11, 0.12])
    freq = probe_matrix(few, 12) @ truth.T
    with pytest.raises(UnsupportedCapability, match="determine only 3 of the 13"):
        reconstruct_povm(few, freq, 12, model=truth)
    T, rep = reconstruct_povm(few, freq, 12, model=truth, allow_underdetermined=True)
    assert not rep.identified and rep.rank == 3 and rep.residual < 1e-4 and rep.fidelity_to_model < 0.9
    assert "NOT identified" in rep.note
    enough = np.sqrt(np.linspace(0.05, 6.0, 13))
    T, rep = reconstruct_povm(enough, probe_matrix(enough, 12) @ truth.T, 12, model=truth)
    assert rep.identified and rep.rank == 13 and rep.fidelity_to_model > 0.999


def test_three_calibration_routes_agree_for_ideal_twin_beams_and_name_their_assumptions():
    eta = 0.43
    k = klyshko_efficiency(1e6, eta * 1e6)
    n = nrf_efficiency(1 - eta)
    s = squeezing_efficiency(eta * 0.1 + (1 - eta) * 0.5, 0.1)
    assert np.isclose(k.efficiency, eta, atol=1e-12) and np.isclose(n.efficiency, eta) and np.isclose(s.efficiency, eta)
    cc = cross_check_calibration(k, n, s)
    assert cc["agree"] and cc["spread"] < 1e-9 and cc["differing_assumptions"]["nrf"]
    biased = klyshko_efficiency(1e6, eta * 1e6 + 5e4)                                    # unsubtracted background
    assert biased.efficiency > eta and not cross_check_calibration(biased, n)["agree"]


def test_klyshko_uncertainty_is_binomial_in_the_singles():
    """The coincidences are a binomial subset of the signal singles: the scatter of C/S over repeated experiments is
    sqrt(eta (1 - eta)/S) (0.0030, 0.0050, 0.0030 at eta = 0.9, 0.5, 0.1 for 10^4 singles), which the reported
    uncertainty equals; it vanishes at eta = 1, and a subtracted background B adds B/S^2 to the variance."""
    rng = np.random.default_rng(0)
    S = 10_000
    for eta in (0.9, 0.5, 0.1):
        scatter = (rng.binomial(S, eta, 20_000) / S).std()
        reported = klyshko_efficiency(S, eta * S).uncertainty
        assert np.isclose(reported, np.sqrt(eta * (1 - eta) / S), rtol=1e-12)
        assert np.isclose(reported, scatter, rtol=0.03)
    assert klyshko_efficiency(S, S).uncertainty == 0.0
    B = 400.0
    raw = rng.binomial(S, 0.5, 20_000) + rng.poisson(B, 20_000)
    with_background = klyshko_efficiency(S, 0.5 * S + B, background_coincidences=B)
    assert np.isclose(with_background.efficiency, 0.5) and np.isclose(with_background.uncertainty, np.sqrt(0.25 / S + B / S**2), rtol=1e-12)
    assert np.isclose(with_background.uncertainty, ((raw - B) / S).std(), rtol=0.03)


def test_anytime_validity_survives_optional_stopping_and_the_fixed_test_does_not():
    rng = np.random.default_rng(3)
    finals = np.array([e_process(rng.normal(0, 1, 300), 0.0, 1.0)[-1] for _ in range(300)])
    assert np.median(finals) < 1.0 and np.mean(finals >= 20.0) <= 0.05 + 0.03           # Ville: P(sup E >= 1/alpha) <= alpha
    rep = optional_stopping_report(0.0, 1.0, n_max=200, alpha=0.05, n_runs=300, rng=rng, look_every=5)
    assert rep["naive_size_under_optional_stopping"] > 0.12                             # the fixed test breaks
    assert rep["anytime_size_under_optional_stopping"] <= 0.05 + 0.03                    # the e-process holds
    x = rng.normal(0.3, 1.0, 400)
    res = anytime_test(x, 0.0, 1.0)
    assert res.reject and res.p_value.assumptions == "anytime_valid" and res.p_value.value < 0.05
    assert fixed_sample_test(x, 0.0, 1.0)["p_value"].assumptions == "iid_asymptotic"
    b = sequential_budget(0.3, 0.05)
    assert b["fixed_n_for_power"] < b["expected_samples_anytime"] < 2 * b["fixed_n_for_power"]   # the price is quantified
    with pytest.raises(ValueError):
        PValue(0.5, "gut_feeling")


@pytest.mark.parametrize("betting", ["mixture", "fixed"])
def test_the_anytime_test_does_not_reject_inside_the_one_sided_null(betting):
    """H0 is mean <= mu0: at a mean below mu0 the e-process is a supermartingale that decays, so the rejection rate
    stays below alpha at every mean of the null (none of 400 runs of 200 samples at -0.5 sigma, at most 3 % at
    -0.1 sigma), and at the boundary it is at most alpha."""
    rng = np.random.default_rng(1)
    for mean, most in ((-0.5, 0), (-0.1, 12)):
        runs = [anytime_test(rng.normal(mean, 1.0, 200), 0.0, 1.0, alpha=0.05, betting=betting) for _ in range(400)]
        assert sum(r.reject for r in runs) <= most
        assert np.median([r.e_values[-1] for r in runs]) < 0.2
    boundary = np.mean([anytime_test(rng.normal(0.0, 1.0, 500), 0.0, 1.0, alpha=0.05, betting=betting).reject
                        for _ in range(1000)])
    assert boundary <= 0.05 + 0.02
    # the same data mirrored about mu0 carry the evidence of the opposite sign
    x = rng.normal(0.4, 1.0, 300)
    assert anytime_test(x, 0.0, 1.0, betting=betting).reject and not anytime_test(-x, 0.0, 1.0, betting=betting).reject


def test_the_mixture_e_process_is_the_integral_over_positive_shifts():
    """The closed form 2 (1 + n tau^2)^(-1/2) exp(u^2/2) Phi(u), u = tau S/sqrt(1 + n tau^2), equals the quadrature of
    exp(delta S - n delta^2/2) over the half-normal prior on delta > 0, starts from the prior's unit mass and stays
    finite deep inside the null."""
    from scipy import integrate
    from scipy.stats import norm

    rng = np.random.default_rng(0)
    for mean, tau in ((0.3, 1.0), (-0.4, 1.0), (0.1, 0.5), (0.0, 2.0)):
        x = rng.normal(mean, 1.0, 50)
        S = np.cumsum(x)
        E = e_process(x, 0.0, 1.0, mixture_scale=tau)
        for n in (1, 7, 50):
            quad = integrate.quad(lambda d: np.exp(d * S[n - 1] - n * d * d / 2) * 2 * norm.pdf(d, 0, tau), 0, np.inf,
                                  epsabs=0, epsrel=1e-11)[0]
            assert np.isclose(E[n - 1], quad, rtol=1e-9)
    deep = e_process(rng.normal(-3.0, 1.0, 3000), 0.0, 1.0)
    assert np.all(np.isfinite(deep)) and deep.max() < 1.0 and deep[-1] < 1e-3
    # one observation at the boundary value carries no evidence: E = 2 (1 + tau^2)^(-1/2) Phi(0)
    assert np.isclose(e_process(np.array([0.0]), 0.0, 1.0, mixture_scale=1.0)[0], 1 / np.sqrt(2.0))


def test_the_anytime_plan_certifies_an_effect_of_the_tested_sign_only():
    """MeasurementPlan(test="anytime") tests H0: parameter <= mu0, as its fixed branch does: a displacement of 1.0
    is certified against mu0 = 0.9 and not against mu0 = 1.1."""
    def plan(test):
        return MeasurementPlan(lambda a: GaussianState.vacuum().displaced(a), from_homodyne(0.0), shots=2000,
                               parameter=1.0, test=test)

    for test in ("anytime", "fixed"):
        above = plan(test).simulate(np.random.default_rng(4), mu0=0.9)
        below = plan(test).simulate(np.random.default_rng(4), mu0=1.1)
        assert above.p_value.value < 1e-6 and below.p_value.value > 0.2, test
    assert plan("anytime").simulate(np.random.default_rng(4), mu0=0.9).p_value.assumptions == "anytime_valid"


def test_measurement_plan_fisher_budget_and_certification():
    rng = np.random.default_rng(4)
    plan = MeasurementPlan(lambda a: GaussianState.vacuum().displaced(a), from_homodyne(0.0), shots=2000, parameter=1.0)
    assert np.isclose(plan.fisher(), 4.0, rtol=2e-2) and np.isclose(plan.cramer_rao(), 1 / np.sqrt(2000 * 4.0), rtol=2e-2)
    lossy = MeasurementPlan(lambda a: GaussianState.vacuum().displaced(a), from_homodyne(0.0, efficiency=0.5), shots=2000, parameter=1.0)
    assert np.isclose(lossy.fisher() / plan.fisher(), 0.5, rtol=3e-2)                     # loss reduces the CFI by eta
    cert = plan.simulate(rng, mu0=0.9)
    assert abs(cert.estimate - 1.0) < 4 * cert.standard_error and cert.p_value.value < 0.05
    assert cert.p_value.assumptions in ("iid_asymptotic", "anytime_valid")
    b = plan.budget(0.01)
    assert b["shots"] > 2000 and b["fisher_per_shot"] == plan.fisher()
    F = plan.fisher_matrix({"a": 1.0})
    assert F.shape == (1, 1) and np.isclose(F[0, 0], 4.0, rtol=2e-2)
