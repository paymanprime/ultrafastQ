"""Timing table, residual tolerances, and the unified ETPA route."""

import numpy as np

from ultrafastq.applications import etpa_rates_from_jsa
from ultrafastq.applications.spectroscopy import etpa_rates
from ultrafastq.benchmarks import residual_dashboard, run_validation_suite
from ultrafastq.benchmarks.dashboard import TOLERANCES
from ultrafastq.benchmarks.performance import parallel_timing_table
from ultrafastq.bsv_source import gaussian_jsa


def test_r16_single_etpa_implementation():
    om = np.linspace(-3, 3, 41)
    F = gaussian_jsa(om, 1.0, gvm=0.5)(0.0)
    flux = np.logspace(18, 24, 5)
    a = etpa_rates_from_jsa(F, om * 1e13, flux, 1e-48, 1e-8)
    b = etpa_rates(F, om * 1e13, om * 1e13, flux, sigma_classical=1e-48, entanglement_area=1e-8)
    assert np.isclose(a["entanglement_time_s"], b["entanglement_time"]) and np.isclose(a["sigma_etpa_cm2"], b["sigma_entangled"])
    assert np.allclose(a["rate_etpa"], b["sigma_entangled"] * flux) and np.allclose(a["rate_tpa"], b["rate_classical"])
    assert np.allclose(b["rate_entangled"], a["rate_etpa"] + a["rate_tpa"]) and "disputed" in a["caveat"]
    assert etpa_rates(F, om, om, flux)["sigma_entangled"] > 0                 # the area-free form


def test_r15_residual_tolerances_independent_of_uncertainties():
    res = run_validation_suite(keys=["spasibko2017", "lewenstein1994", "constant1999"])["results"]
    d = residual_dashboard(res)
    rows = {r["name"]: r for r in d["entry"]["rows"]}
    assert rows["spasibko2017:bsv_g4"]["criterion"].startswith("|pull|") and rows["spasibko2017:bsv_g4"]["within_tolerance"]
    assert rows["lewenstein1994:cutoff_law_3p17"]["criterion"].startswith("fractional") and rows["lewenstein1994:cutoff_law_3p17"]["within_tolerance"]
    assert rows["lewenstein1994:spa_total_spectrum_vs_periodic_sfa"]["within_tolerance"] in (True, None)
    assert set(TOLERANCES) >= {"analytic", "quantitative", "reference"}
    assert d["outside_tolerance"] == []


def test_r14_timing_table_shape():
    out = parallel_timing_table(n_samples=2, n_jobs=2)
    assert out["cpu_count"] >= 1 and len(out["rows"]) == 3
    assert all(r["serial_s"] > 0 and r["parallel_s"] > 0 for r in out["rows"])
