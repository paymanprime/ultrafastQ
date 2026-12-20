"""Detector POVMs attached to observables (CF closed form, IC independent implementation, RD reproduced data)."""
import json
import math
import os

import numpy as np
import pytest

from ultrafastq.povm import (
    count_moments,
    excess_kurtosis_of,
    from_electron_counter,
    from_spectrometer,
    multi_hit_matrix,
    thin,
)


@pytest.mark.parametrize("mean_quad,r", [((0.0, 0.0), 0.6), ((1.2, -0.4), 0.3)])
def test_efficiency_thinning_equals_the_gaussian_loss_channel(mean_quad, r):
    """CF/IC: binomial thinning of the photon-number distribution of a Gaussian state equals the photon-number
    distribution of the state after the Gaussian loss channel (The Walrus, hbar = 2)."""
    tq = pytest.importorskip("thewalrus.quantum")
    eta, cut = 0.7, 40
    cov = 0.5 * np.diag([math.exp(2 * r), math.exp(-2 * r)])                  # library convention: vacuum 1/2
    mu = np.array(mean_quad)
    p_in = np.real(tq.probabilities(math.sqrt(2) * mu, 2 * cov, cut, hbar=2))
    cov_l = eta * cov + (1 - eta) * 0.5 * np.eye(2)
    p_loss = np.real(tq.probabilities(math.sqrt(2 * eta) * mu, 2 * cov_l, cut, hbar=2))
    assert np.abs(thin(p_in, eta)[:25] - p_loss[:25]).max() < 1e-12


def test_multi_hit_counter_moments_are_the_binomial_moments():
    """CF: the pile-up kernel gives E[D] = sum P(N) N eta_N and Var[D] = sum P(N)[N eta (1 - eta) + (N eta)^2] - E[D]^2."""
    from scipy.stats import poisson
    n = np.arange(301)
    P = poisson.pmf(n, 40.0)
    eta = 1.0 / (1.0 + np.maximum(n - 1, 0) / 145.0)
    m1 = float(np.sum(P * n * eta))
    var = float(np.sum(P * (n * eta * (1 - eta) + (n * eta) ** 2))) - m1**2
    mom = count_moments(from_electron_counter(300, multi_hit=145.0).probability(P))
    assert abs(mom["mean"] - m1) < 1e-10 and abs(mom["variance"] - var) < 1e-9
    assert np.allclose(multi_hit_matrix(5, None), np.eye(6))


def test_dark_counts_have_the_poisson_kurtosis_and_feed_the_certification_budget():
    from ultrafastq.casestudies import certification_criterion
    det = from_electron_counter(200, dark_mean=4.0)
    vac = np.zeros(201)
    vac[0] = 1.0
    assert abs(excess_kurtosis_of(det, vac) - 0.25) < 1e-12
    a = certification_criterion(2.0, noise_kurtosis=0.25)
    b = certification_criterion(2.0, noise_povm=det, noise_input=vac)
    assert float(b["events"][0]) == pytest.approx(float(a["events"][0]), rel=1e-12)
    assert b["noise_kurtosis_source"] == "detector: electron counter"


@pytest.mark.crosscheck
def test_heimerl_multi_hit_fit_through_the_detector_path():
    """RD: the multi-hit fit of the BSV Fano factors of Heimerl et al. and its chi^2 are the same through the detector
    POVM as through the inline model (chi^2 = 5.83 for 4 degrees of freedom, p = 0.21, N_d = 144)."""
    from ultrafastq.expdata.electron_statistics import fano_factor_model, fit_fano_extension, fit_nonlinearity
    path = os.path.join(os.path.dirname(__file__), "..", "src", "ultrafastq", "benchmarks", "data", "heimerl2024_moments.json")
    bs = [r for r in json.load(open(path))["rows"] if r["kind"] == "bsv"]
    kb, _ = fit_nonlinearity([r["E_p_nJ"] for r in bs], [r["mean"] for r in bs], [r["mean_se"] for r in bs])
    meas = np.array([r["var_over_mean"] for r in bs])
    se = np.array([r["var_over_mean_se"] for r in bs])
    hit = fit_fano_extension([r["mean"] for r in bs], list(meas), list(se), kb, "multi_hit")
    assert abs(hit["chi2"] - 5.83) < 0.01 and abs(hit["p_value"] - 0.21) < 0.01 and abs(hit["parameter"] - 143.5) < 1.0
    det = from_electron_counter(1600, multi_hit=hit["parameter"])
    fd = np.array([fano_factor_model(r["mean"], hit["n_modes"], kb, detector=det) for r in bs])
    assert abs(float(np.sum(((fd - meas) / se) ** 2)) - hit["chi2"]) < 1e-4


def test_detector_path_refuses_a_too_small_range():
    from ultrafastq.expdata.electron_statistics import fano_factor_model
    with pytest.raises(ValueError):
        fano_factor_model(60.0, 9.0, 4.0, detector=from_electron_counter(120, multi_hit=145.0))


def test_spectrometer_detector_resolution_floor_and_end():
    from ultrafastq.povm import SpectrometerResponse, recorded_end
    h = np.linspace(0, 80, 8001)
    s = np.where((h > 10) & (h < 60), 1.0, 1e-9)
    raw = from_spectrometer(1.5498, resolution_orders=2.0, dynamic_range_db=300.0).record(h, s)
    assert abs(raw["recorded"].sum() / s.sum() - 1) < 1e-3                      # the resolution conserves the signal
    resp = SpectrometerResponse(filters=(("Al", 200.0),))
    r = from_spectrometer(1.5498, response=resp, dynamic_range_db=20.0).record(h, s)
    assert r["end_order"] == recorded_end(h, s, response=resp, dynamic_range_db=20.0, q_min=11.0)["order"] <= 48.0
    sat = from_spectrometer(1.5498, dynamic_range_db=20.0, saturation=0.5).record(h, s)
    assert sat["recorded"].max() <= 0.5 * 1.0 + 1e-12


def test_recorded_end_uncertain_matches_the_nominal_end_and_brackets_the_dynamic_range():
    from ultrafastq.povm import SpectrometerResponse, recorded_end, recorded_end_uncertain
    h = np.linspace(0, 80, 8001)
    s = 10 ** (np.where(h <= 40, 0.0, -1.2 * (h - 40)) / 10)
    resp = SpectrometerResponse(filters=(("Zr", 200.0),))
    uv = recorded_end_uncertain(h, s, response=resp)
    assert uv.value == recorded_end(h, s, response=resp, dynamic_range_db=30.0, q_min=11.0)["order"]
    lo, hi = uv.budget.ranges()["dynamic range 20-40 dB"]
    e20 = recorded_end(h, s, response=resp, dynamic_range_db=20.0, q_min=11.0)["order"]
    e40 = recorded_end(h, s, response=resp, dynamic_range_db=40.0, q_min=11.0)["order"]
    assert abs(uv.value - lo - min(e20, e40)) < 1e-9 and abs(uv.value + hi - max(e20, e40)) < 1e-9


def test_stored_detection_uncertainty_matches_the_supplement_values():
    """The uncertain recorded ends at the nominal 30 dB reproduce the 30 dB values of docs/data/clamp_detection.json."""
    base = os.path.join(os.path.dirname(__file__), "..", "docs", "data")
    unc = json.load(open(os.path.join(base, "clamp_detection_uncertainty.json")))
    det = json.load(open(os.path.join(base, "clamp_detection.json")))
    n = 0
    for case, isat_pos in (("800nm", "focus"), ("1600nm", "focus")):
        for x in (0.35, 0.5, 0.7):
            for kind in ("BSV", "coh"):
                for cfg in ("ideal", "Al 200 nm", "Zr 200 nm", "C 100 nm"):
                    a = unc[f"{case} {x} I_sat {kind}, {cfg}"]["value"]
                    b = det[case][f"{x}|{isat_pos}|{kind}"][f"{cfg}|30 dB"]
                    assert abs(a - b) < 1e-9
                    n += 1
    assert n == 48
