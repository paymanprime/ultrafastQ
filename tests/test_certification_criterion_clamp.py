"""The certification criterion and the clamp of the cutoff extension."""
import numpy as np

from ultrafastq.casestudies import certification_criterion, cutoff_clamp_scan


def test_criterion_limits():
    c = certification_criterion([1e-3, 1.0, 1e3], squeezing_fraction=0.5)
    assert abs(c["ratio"][-1] - 1) < 0.01
    # small signals follow (1 + 1/rho)^2 exactly; a finite reduction f raises the prefactor by at most 2/(1 + (1-f)^2)
    small = certification_criterion([1e-3], squeezing_fraction=1e-4)
    assert abs(small["ratio"][0] / small["asymptote"][0] - 1) < 1e-3
    assert 1.0 < c["ratio"][0] / c["asymptote"][0] < 2 / (1 + 0.5**2) + 1e-9
    assert c["events"][0] > 1e5 * c["noiseless_events"]


def test_clamp_small():
    out = cutoff_clamp_scan((1.0e14, 2.0e14), n_samples=8)
    r = out["rows"]
    # without depletion the plateau end follows the tail; with it, it sits near the single-atom cutoff of ~1.5 I_sat
    assert r[1]["bsv_undepleted"] > r[1]["bsv_depleted"] + 10
    assert abs(r[1]["bsv_depleted"] - out["single_atom_cutoff_at_1p5_saturation"]) < 8
    assert r[1]["bsv_depleted"] > r[1]["coherent_depleted"] + 20
    assert 2e14 < out["saturation_intensity_wcm2"] < 5e14
    assert np.isfinite(out["single_atom_cutoff_at_saturation"])


def test_certification_kurtosis():
    from ultrafastq.casestudies import certification_criterion, excess_kurtosis
    g = certification_criterion([1.0])
    e = certification_criterion([1.0], noise_kurtosis=excess_kurtosis("exponential"))
    assert abs(e["asymptote_general"][0] - (4 + 3) / 1) < 1e-12 and abs(g["asymptote_general"][0] - 4) < 1e-12
    assert e["events"][0] > 1.8 * g["events"][0]
    assert abs(excess_kurtosis("poisson", mean=4) - 0.25) < 1e-12 and abs(excess_kurtosis("chi2_1") - 12) < 1e-12
