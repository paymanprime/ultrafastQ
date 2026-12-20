"""Quantitative reproductions of published data sets with uncertainties: Spasibko et al., PRL 119, 223603 (2017),
through the digitized-data path of the benchmark registry, and the electron statistics of Heimerl et al. (2024)."""

import os

import numpy as np
import pytest

from ultrafastq.benchmarks import documented_counts, get_benchmark, run_validation_suite

NUMBERS = os.path.join(os.path.dirname(__file__), "..", "paper", "numbers.tex")


def test_quantitative_checks_pass_with_chi2_and_pulls(validation_suite):
    out = run_validation_suite(keys=["spasibko2017"])
    res = {r.check: r for r in out["results"]}
    assert all(r.passed for r in res.values())
    documented = documented_counts(NUMBERS) if os.path.isfile(NUMBERS) else None    # where the checkout has them
    quant = [r for r in res.values() if r.kind == "quantitative"]
    both = run_validation_suite(keys=["spasibko2017", "heimerl2024"])["results"]      # the two reproduced data sets
    assert documented is None or (documented["nQuantDatasets"] == 2
                                  and sum(r.kind == "quantitative" for r in both) == documented["nQuant"])
    # summary checks also reproduce data outside the two data sets (solids: the Rasputnyi Source Data): the documented
    # number counts the whole suite
    assert documented is None or sum(r.kind == "summary" for r in validation_suite["results"]) == documented["nSummary"]
    assert len(quant) == 5
    for name, expect in (("bsv_g2", 3.0), ("bsv_g3", 15.0), ("bsv_g4", 105.0)):
        assert np.isclose(res[name].computed, expect) and abs(res[name].pull) < 1.0
    assert res["bsv_gn_chi2"].computed < 1.0 and res["enhancement_chi2"].computed < 5.99      # 2 dof: the predicted points
    assert all(abs(res[f"enhancement_n{n}"].pull) < 2.0 for n in (2, 3, 4))
    # the fourth-harmonic enhancement divides the paper's reduced g4 by its measured pseudo-coherent value, so it
    # carries no library prediction and is not counted among the quantitative points
    assert res["enhancement_n4"].kind == "reference" and "no library model" in res["enhancement_n4"].detail
    assert {r.check for r in quant} == {"bsv_g2", "bsv_g3", "bsv_g4", "enhancement_n2", "enhancement_n3"}
    ds = get_benchmark("spasibko2017")
    assert ds.digitized is not None and set(ds.digitized) >= {"g_n", "enhancement"}
    assert "y_err" in ds.digitized["g_n"] and ds.provenance != "preprint" if hasattr(ds, "provenance") else True


def test_suite_reports_quantitative_kind(validation_suite):
    full = validation_suite
    if not os.path.isfile(NUMBERS):
        pytest.skip("the generated numbers of the documents are not in this checkout")
    documented = documented_counts(NUMBERS)
    assert full["by_kind"]["quantitative"] == (documented["nQuant"], documented["nQuant"])
    assert full["by_kind"]["summary"] == (documented["nSummary"], documented["nSummary"])
    assert full["by_kind"]["synthetic"] == (documented["nSynthetic"], documented["nSynthetic"])
    assert full["n_total"] == documented["nChecks"] and full["all_passed_except_known"]
