"""Statistical protocols (multiplicity control, coverage of the library's uncertainties, the amendment log) and the
bootstrap's refusal of designs whose shots are not independent."""
from pathlib import Path

import numpy as np
import pytest

from ultrafastq.benchmarks import statistical_protocols as S

DOCS = Path(__file__).resolve().parents[1] / "docs"


def test_benjamini_hochberg_and_holm_against_hand_computed_values():
    p = [0.01, 0.04, 0.03, 0.005, 0.20]
    bh = S.benjamini_hochberg(p, 0.05)
    # sorted 0.005, 0.01, 0.03, 0.04, 0.20 -> 0.025, 0.025, 0.05, 0.05, 0.20 (step-up minima)
    assert np.allclose(bh["adjusted"], [0.025, 0.05, 0.05, 0.025, 0.20]) and bh["rejected"].tolist() == [True, True, True, True, False]
    h = S.holm(p, 0.05)
    # sorted 0.005*5, 0.01*4, 0.03*3, 0.04*2, 0.20*1 -> 0.025, 0.04, 0.09, 0.09 (monotone), 0.20
    assert np.allclose(h["adjusted"], [0.04, 0.09, 0.09, 0.025, 0.20]) and h["rejected"].tolist() == [True, False, False, True, False]
    assert S.benjamini_hochberg([])["adjusted"].size == 0 and S.holm([])["rejected"].size == 0


def test_bh_controls_the_false_discovery_rate_and_holm_the_family_wise_rate():
    rng = np.random.default_rng(0)
    fdr, fwer = [], []
    for _ in range(400):
        null = rng.uniform(size=18)                               # 18 true null hypotheses, as many tests as the suite has
        fdr.append(S.benjamini_hochberg(null, 0.05)["rejected"].any())
        fwer.append(S.holm(null, 0.05)["rejected"].any())
    assert np.mean(fdr) < 0.05 + 3 * np.sqrt(0.05 * 0.95 / 400) and np.mean(fwer) < 0.05 + 3 * np.sqrt(0.05 * 0.95 / 400)


def test_the_suite_survives_the_multiplicity_control(validation_suite):
    rep = S.multiplicity_report(validation_suite)
    kinds = {t.kind for t in rep["tests"]}
    assert rep["n_tests"] >= 18 and {"pull", "chi2"} <= kinds
    assert all(t.p.assumptions == "iid_asymptotic" for t in rep["tests"])
    assert rep["suite"]["discoveries"] == [] and rep["headline"]["rejected"] == []
    from ultrafastq.benchmarks.predictions import _sides, project_registry
    budgets = {e["id"][:8]: e["registration"].get("budget") or {} for e in project_registry().entries()}
    preds = [t for t in rep["tests"] if t.kind == "prediction"]
    assert all(any(_sides(budgets[t.id.split(":")[1]])[:2]) for t in preds)       # ranges alone give no p-value
    assert not any(t.id in ("prediction:97206c75", "prediction:f5244571", "prediction:0ab3efdf", "prediction:37b400f9")
                   for t in preds)                                           # the scores of the photoelectron questions
    chi = {t.id: t for t in rep["tests"] if t.kind == "chi2"}
    assert chi["heimerl2024/bsv_fano_chi2"].dof == 4 and abs(chi["heimerl2024/bsv_fano_chi2"].p.value - 0.21) < 0.01
    assert set(rep["by_record"]) == {"heimerl2024", "spasibko2017"}


def test_the_amendment_log_lists_every_amendment_with_its_reason():
    log = S.amendment_log()
    assert len(log) >= 3 and all(a["reason"] and a["change"] for a in log)
    assert [a["date"] for a in log if a["protocol"] == "heimerl2024"] == ["2.4.35", "2.13.8", "3.0.0"]


def test_the_statistics_document_is_current(validation_suite):
    assert (DOCS / "statistical_protocols.md").read_text() == S.statistics_markdown(validation_suite), \
        "regenerate docs/statistical_protocols.md (statistical_protocols.statistics_markdown)"


def test_the_coverage_checks_pass(validation_suite):
    rs = {r.check: r for r in validation_suite["results"] if r.benchmark == "statistical_protocols"}
    assert set(rs) == {"prediction_scores_cover_at_the_nominal_rates", "bootstrap_intervals_cover_for_matched_importance_shots",
                       "node_certificate_bounds_the_error_where_the_policy_is_met", "trajectory_standard_errors_cover"}
    assert all(r.passed for r in rs.values())


def test_binomial_band_and_the_fast_coverage_families():
    assert abs(S.binomial_band(0.6827, 400) - 3 * np.sqrt(0.6827 * 0.3173 / 400)) < 1e-12
    sc = S.coverage_prediction_scores(n_trials=4000)
    assert sc["passed"] and len(sc["cases"]) == 4
    bs = S.coverage_bootstrap_spectrum(powers=(2.0, 10.0), designs=(("importance", "optimal"), ("plain", None)), n_trials=150)
    plain10 = next(c for c in bs["cases"] if c["method"] == "plain" and c["power"] == 10.0)
    assert bs["passed"] and plain10["levels"][0]["observed"] < 0.3          # the documented failure of plain shots in the tail


def test_the_bootstrap_refuses_designs_without_independent_shots():
    from ultrafastq.ensembles.estimators import GammaIntensityLaw, estimate_ensemble, estimate_spectrum
    S_, reps = estimate_spectrum(np.ones((6, 2)), np.full(6, 1 / 6), n_boot=4, design="importance")
    assert reps.shape == (4, 2)
    for design in ("stratified", "qmc", "energy-stratified"):
        with pytest.raises(ValueError, match="independent shots"):
            estimate_spectrum(np.ones((6, 2)), np.full(6, 1 / 6), n_boot=4, design=design)
    q = np.linspace(1, 40, 79)

    def response(I):
        return q, np.maximum(I, 1e-300) ** 2 * np.exp(-q / 10)
    est = estimate_ensemble(response, GammaIntensityLaw(1.0, 1.0), 32, method="stratified", rng=np.random.default_rng(0), plateau_band=(1.0, 20.0))
    assert np.all(np.isfinite(est.spectrum)) and est.replicas is None and np.isnan(est.end_interval[0])


def test_the_control_variate_needs_independent_shots():
    from ultrafastq.drivers import BSVDriver
    from ultrafastq.experiment import run_control_variate
    with pytest.raises(ValueError, match="independent shots"):
        run_control_variate(BSVDriver(1), None, None, 0.05, 0.057, base="stratified")
