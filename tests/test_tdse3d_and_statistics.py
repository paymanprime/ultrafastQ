"""3D TDSE reference data and the electron-number statistics model."""
import json
import os

import numpy as np

import ultrafastq
from ultrafastq.expdata.electron_statistics import fluctuation_excess, gamma_mixed_poisson


def test_tdse3d_reference():
    p = os.path.join(os.path.dirname(ultrafastq.__file__), "benchmarks", "data", "tdse3d_hydrogen.json")
    ref = json.load(open(p))
    assert 4.5e14 < ref["saturation"]["I_sat_ground_wcm2"] < 5.0e14
    assert 1.25 < ref["c"] < 1.4
    assert len(ref["comparison"]) == 4


def test_gamma_mixed_poisson_moments():
    p = gamma_mixed_poisson(2.0, 10.0, 4.0, n_max=600)
    n = np.arange(p.size)
    mu = float(np.sum(n * p))
    fano = float(np.sum((n - mu) ** 2 * p) / mu)
    assert abs(p.sum() - 1) < 1e-6 and abs(mu - 2.0) < 0.02
    assert abs(fano - (1 + 2.0 * fluctuation_excess(10.0, 4.0))) < 0.05 * fano
    assert abs(fluctuation_excess(1.0, 1.0) - 2.0) < 1e-12


def test_clamp_factor_threshold_and_depletion_time():
    from ultrafastq.casestudies import clamp_factor_at_threshold, depletion_time_clamp_estimate
    rows = [{"I": I, "depletion": 1 - np.exp(-(I / 3e14) ** 3.6 * np.log(10))} for I in np.geomspace(1e14, 1e15, 60)]
    t = clamp_factor_at_threshold(rows, 1.4, 3e14, 0.5)
    assert abs(t["I90_over_I50"] - (np.log(10) / np.log(2)) ** (1 / 3.6)) < 0.01
    assert abs(t["rate_slope"] - 7.2) < 0.05 and t["c_x"] > 1.4
    assert 1.1 < depletion_time_clamp_estimate(7.2) < 1.3 and depletion_time_clamp_estimate(5.0) > depletion_time_clamp_estimate(8.0)


def test_p_state_rate():
    from ultrafastq.strong_field.ionization_rates import instantaneous_rate, p_state_static_rate
    k = np.sqrt(2 * 0.5792)
    for F in (0.08, 0.12):
        ratio = float(p_state_static_rate(F, 0.5792, electrons_per_orbital=1.0) / (4 * k**5 / F * np.exp(-2 * k**3 / (3 * F))))
        assert 1.8 < ratio < 2.3
        assert np.isclose(p_state_static_rate(F, 0.5792), 2 * p_state_static_rate(F, 0.5792, electrons_per_orbital=1.0))
    E = 0.1 * np.cos(0.057 * np.linspace(0, 200, 400))
    assert np.all(instantaneous_rate(E, ionization_potential=0.5792, model="ppt_p") >= instantaneous_rate(E, ionization_potential=0.5792, model="adk_p") * 0.999)


def test_fano_extensions_on_heimerl_moments():
    import json
    import os

    from ultrafastq.expdata.electron_statistics import fano_factor_model, fit_fano_extension
    d = json.load(open(os.path.join(os.path.dirname(__file__), "..", "src", "ultrafastq", "benchmarks", "data", "heimerl2024_moments.json")))
    b = [r for r in d["rows"] if r["kind"] == "bsv"]
    args = ([r["mean"] for r in b], [r["var_over_mean"] for r in b], [r["var_over_mean_se"] for r in b], 4.041)
    base = fit_fano_extension(*args, "none")
    sat = fit_fano_extension(*args, "yield_saturation")
    assert base["p_value"] < 0.01 and sat["p_value"] > 0.05 and 100 < sat["parameter"] < 200
    # the extensions reduce to the one-parameter model in their limits
    assert np.isclose(fano_factor_model(1.0, 10.0, 4.0), fano_factor_model(1.0, 10.0, 4.0, yield_saturation=1e9), rtol=1e-6)
    assert np.isclose(fano_factor_model(1.0, 10.0, 4.0), fano_factor_model(1.0, 10.0, 4.0, background=0.0), rtol=1e-12)
