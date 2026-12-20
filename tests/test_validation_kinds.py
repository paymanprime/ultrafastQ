"""Classification and residual reporting of the validation suite.

"48/48 checks pass" must not be read as 48 quantitative reproductions.
Every check carries a kind; the suite reports counts per
kind, residuals where a published number is recorded, and the SU(1,1)
checks infer the unrecorded gain / internal transmission instead of
passing an inequality at an arbitrary gain.
"""

import os

import numpy as np
import pytest

from ultrafastq.benchmarks import (
    KINDS,
    documented_counts,
    get_benchmark,
    load_digitized_csv,
    repository_counts,
    residuals_against_digitized,
    su11_parameter_inference,
    suite_counts,
    validation_dashboard,
)
from ultrafastq.benchmarks.dashboard import COUNT_MACROS
from ultrafastq.benchmarks.validation import _CHECK_META

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NUMBERS = os.path.join(ROOT, "paper", "numbers.tex")    # generated from the code by paper/gen_numbers.py


@pytest.fixture(scope="module")
def suite(validation_suite):
    return validation_suite


class TestClassification:
    def test_every_check_is_classified(self, suite):
        for r in suite["results"]:
            assert r.kind in KINDS, (r.benchmark, r.check)
            assert r.parameter_source, (r.benchmark, r.check)

    def test_counts_by_kind_are_documented(self, suite):
        """Adding a check without classifying it fails (_apply_meta raises);
        adding, removing or reclassifying a check without regenerating the
        documents fails here: the counts the paper, the SM and the companion
        quote are the macros of paper/numbers.tex, written by gen_numbers.py
        through the same mapping (suite_counts) that is evaluated on the live
        suite."""
        live = suite_counts(suite)
        if os.path.isfile(NUMBERS):                         # the counts the documents quote, where the checkout has them
            documented = documented_counts(NUMBERS)
            stale = {k: (documented.get(k), v) for k, v in live.items() if documented.get(k) != v}
            assert not stale, f"paper/numbers.tex disagrees with the suite (regenerate it with gen_numbers.py): {stale}"
        assert sum(live[m] for m in COUNT_MACROS) == live["nChecks"] == suite["n_total"]
        # no registered failures, except registered predictions scored inconsistent (recorded scientific outcomes)
        from ultrafastq.benchmarks.validation import RECORD_KNOWN_FAILURES
        documented = {f"{b}/{c}" for b, c in RECORD_KNOWN_FAILURES}
        assert suite["all_passed_except_known"] and all(f.startswith("predictions/") or f in documented for f in suite["known_failures"])

    def test_signature_checks_are_reported_as_they_are(self, suite):
        """Model-illustrative (signature) checks are a large share of the suite, and the documents
        must say how large rather than present the suite as quantitative. The share is whatever the suite is, so the test
        asserts that the
        generated evidence-class counts the documents quote equal the counts computed from the suite."""
        import re
        from pathlib import Path

        from ultrafastq.benchmarks import evidence_class
        n_sig = suite["by_kind"]["signature"][1]
        assert n_sig > 0.25 * suite["n_total"]                       # still a large class, reported as such
        counts = {}
        for r in suite["results"]:
            counts[evidence_class(r)] = counts.get(evidence_class(r), 0) + 1
        numbers = Path(__file__).resolve().parents[1] / "paper" / "numbers.tex"
        if numbers.is_file():                               # the counts the documents quote, where the checkout has them
            quoted = {k: int(v) for k, v in re.findall(r"\\newcommand\{\\nEv(CF|MP|MI|IC|RD)\}\{(\d+)\}", numbers.read_text())}
            assert set(quoted) == {"CF", "MP", "MI", "IC", "RD"}, f"the numbers file quotes {sorted(quoted)}: a comparison of nothing passes vacuously"
            for cls, n in quoted.items():
                assert counts.get(cls, 0) == n, f"documents quote {n} {cls} checks, the suite has {counts.get(cls, 0)}"
        # four illustrative checks are not labelled quantitative
        kinds = {(r.benchmark, r.check): r.kind for r in suite["results"]}
        assert kinds[("theidel2024", "displaced_squeezed_state")] == "signature"
        assert kinds[("kern2026", "mean_duration")] == "calibrated"
        assert kinds[("rasputnyi2024", "bsv_driver_g2")] == "analytic"
        assert kinds[("manceau2017", "first_stage_gain_inferred")] == "inference"

    def test_meta_registry_matches_validators(self, suite):
        keys = {(r.benchmark, r.check) for r in suite["results"]}     # every record current, or computed for the session
        # every produced check has metadata (or sets its own kind)
        missing = [k for k in keys if k not in _CHECK_META]
        for k in missing:       # validators that classify their own checks
            assert k[0] in ("manceau2017", "frascella2021", "yi2025", "predictions"), k   # predictions: one check per score
        # ... and every entry is a check of the suite or a comparison that its record computes beside the checks
        from ultrafastq.benchmarks import limits as L
        beside = {(r.benchmark, r.check) for r in suite["limits"]} | set(L.REPEATED) | set(L.UNAVAILABLE)
        assert not [k for k in _CHECK_META if k not in keys | beside]

    def test_residuals_and_pulls(self, suite):
        with_res = [r for r in suite["results"] if r.residual is not None]
        assert len(with_res) == suite["n_with_residual"]
        assert not os.path.isfile(NUMBERS) or suite["n_with_residual"] == documented_counts(NUMBERS)["nWithResidual"]
        r = next(r for r in with_res if r.check == "refractivity_Ar")
        assert r.residual == 0.0 and r.pull == 0.0        # transcribed constant
        r = next(r for r in with_res if r.check == "bsv_driver_g2")
        assert abs(r.pull) < 1e-6
        for r in suite["results"]:
            if r.kind == "inference":
                assert r.measured is None and r.residual is None


class TestDocumentedNumbers:
    def test_repository_counts_are_documented(self):
        """Every other count the documents quote (source and test lines, test
        counts per tier, public symbols and namespaces, records, validators,
        arXiv identifiers, per-namespace LOC and API sizes) is read back from
        paper/numbers.tex and compared with the checkout."""
        if not os.path.isfile(NUMBERS):
            pytest.skip("the generated numbers of the documents are not in this checkout")
        documented = documented_counts(NUMBERS)
        live = repository_counts(ROOT)
        stale = {k: (documented.get(k), v) for k, v in live.items() if documented.get(k) != v}
        assert not stale, f"paper/numbers.tex disagrees with the checkout (regenerate it with gen_numbers.py): {stale}"
        assert live["nTests"] == live["nTestsFast"] + live["nTestsTier"]
        assert live["nTestsTier"] == live["nTestsProperty"] + live["nTestsConvergence"] + live["nTestsCrosscheck"]


class TestSu11Inference:
    def test_manceau_family_is_underdetermined(self):
        """With the paper's k = 2 and 80% detection loss the lossless chain
        reproduces 2.3 dB at r1* ≈ 0.68 (0.5 photons), and at r1 = 1 needs an
        internal transmission ≈ 0.87: a one-parameter family, not a pass."""
        inf = su11_parameter_inference(2.3, unbalance=2.0, eta_detection=0.2)
        assert 0.6 < inf["r1_star"] < 0.8
        assert 0.4 < inf["nbar_star"] < 0.7
        assert inf["db_at_r1_fixed"] > 2.3 + 2.0        # a "pass" at r1 = 1 would be spurious
        assert 0.8 < inf["eta_internal_star"] < 0.95
        assert np.all(np.diff(inf["db_grid"]) > 0)     # sensitivity grows with r1

    def test_unreachable_target_gives_nan(self):
        inf = su11_parameter_inference(60.0, unbalance=2.0, eta_detection=0.2)
        assert np.isnan(inf["r1_star"]) and np.isnan(inf["eta_internal_star"])


class TestDashboard:
    def test_dashboard_formats(self, suite):
        rows = validation_dashboard(suite["results"])
        assert len(rows) == suite["n_total"]
        assert rows[0]["kind"] == "analytic" and rows[-1]["kind"] == "signature"
        txt = validation_dashboard(suite["results"], fmt="text")
        assert "residual" in txt.splitlines()[0]
        md = validation_dashboard(suite["results"], fmt="markdown")
        assert md.count("\n") == suite["n_total"] + 1
        tex = validation_dashboard(suite["results"], fmt="latex")
        assert tex.count("\\\\") == suite["n_total"]

    def test_digitized_residual_machinery(self, tmp_path):
        """No digitized curves ship; the residual helper is exercised on a
        synthetic curve written by the test itself."""
        x = np.linspace(0.5, 3.0, 12)
        y = 2.0 / x + 0.1
        csv = tmp_path / "synthetic.csv"
        csv.write_text("# synthetic test curve\n" + "\n".join(
            f"{a},{b},{0.05}" for a, b in zip(x, y)))
        load_digitized_csv(str(csv), "constant1999", label="synthetic_curve")
        out = residuals_against_digitized("constant1999", lambda xx: 2.0 / xx + 0.1,
                                          quantity="synthetic_curve")
        assert out["rms"] < 1e-12 and out["chi2"] < 1e-20
        out2 = residuals_against_digitized("constant1999", lambda xx: 2.0 / xx,
                                           quantity="synthetic_curve")
        assert np.isclose(out2["rms"], 0.1) and np.isclose(out2["chi2_per_point"], 4.0)
        get_benchmark("constant1999").digitized.pop("synthetic_curve")


class TestWhatACheckCanClaim:
    """Checks that cannot test the experiment are not classified as if they could."""

    def test_schmidt_number_of_the_rank_one_state_is_a_construction_property(self, suite):
        kinds = {(r.benchmark, r.check): r for r in suite["results"]}
        k = kinds[("theidel2024", "low_schmidt_number")]
        assert k.kind == "analytic" and np.isclose(k.computed, 1.0, atol=1e-9)     # one squeezed supermode by construction
        assert "by construction" in k.detail
        cs = kinds[("theidel2024", "cauchy_schwarz_violation_multipath")]
        assert cs.kind == "signature" and "not a model of the gas-HHG source" in cs.detail

    def test_the_enhancement_without_a_prediction_is_not_quantitative(self, suite):
        by_check = {(r.benchmark, r.check): r for r in suite["results"]}
        assert by_check[("spasibko2017", "enhancement_n4")].kind == "reference"
        quant = {r.check for r in suite["results"] if r.kind == "quantitative" and r.benchmark == "spasibko2017"}
        assert quant == {"bsv_g2", "bsv_g3", "bsv_g4", "enhancement_n2", "enhancement_n3"}
        heim = {r.check for r in suite["results"] if r.kind == "quantitative" and r.benchmark == "heimerl2024"}
        assert {"coherent_nonlinearity_order", "bsv_nonlinearity_order", "bsv_tail_ge30_electrons"} <= heim
        assert all(r.measured is not None and r.uncertainty is not None
                   for r in suite["results"] if r.kind == "quantitative")          # every point has a measured value with its error


    def test_reproduced_data_are_counted_as_predictions_fits_and_summaries(self, suite):
        """The reproductions of measured data divide into points predicted without a free parameter (the five of
        Spasibko et al.), points of models fitted to the same data (the Fano factors, the tail and the refitted slopes
        of Heimerl et al., whose parameter source says so) and chi-squared summaries of these points."""
        from ultrafastq.benchmarks import evidence_class
        counts = suite_counts(suite)
        assert counts["nEvRDFree"] + counts["nEvRDFitted"] + counts["nEvRDSummary"] == counts["nEvRD"]
        rd = [r for r in suite["results"] if evidence_class(r) == "RD"]
        free = {(r.benchmark, r.check) for r in rd if r.kind != "summary" and "fitted" not in r.parameter_source}
        assert free == {("spasibko2017", c) for c in ("bsv_g2", "bsv_g3", "bsv_g4", "enhancement_n2", "enhancement_n3")}
        fitted = [r for r in rd if r.kind != "summary" and "fitted" in r.parameter_source]
        assert len(fitted) == counts["nEvRDFitted"] and {r.benchmark for r in fitted} == {"heimerl2024"}
        assert sum(r.check.startswith("bsv_fano_") for r in fitted) == 6
        assert counts["nEvRDSummary"] == counts["nSummary"] == sum(r.kind == "summary" for r in rd)


class TestEveryCheckCanFail:
    """A check's verdict is computed from its values; a comparison that documents a disagreement is a recorded failure."""

    def test_no_validator_passes_by_a_constant(self):
        """No call that builds a validation result has the constant True as its verdict, except the branch that reports
        a skipped check (its independent code is not installed), which the suite counts as skipped, not as passed."""
        import ast
        from pathlib import Path

        import ultrafastq.benchmarks as B
        literal = []
        for path in sorted(Path(B.__file__).parent.rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if not isinstance(node, ast.Call) or getattr(node.func, "id", getattr(node.func, "attr", "")) not in ("ValidationResult", "_vr"):
                    continue
                kw = {k.arg: k.value for k in node.keywords}
                passed = kw.get("passed", node.args[2] if len(node.args) > 2 else None)
                expected = kw.get("expected", node.args[4] if len(node.args) > 4 else None)
                skipped = isinstance(expected, ast.Constant) and str(expected.value).lower().startswith("skipped")
                if isinstance(passed, ast.Constant) and passed.value is True and not skipped:
                    literal.append(f"{path.name}:{node.lineno}")
        assert not literal, f"verdicts that cannot fail: {literal}"

    def test_documented_disagreements_are_limits_of_validity(self):
        """N2's single-centre Hartree-Fock energy 0.54 hartree above PySCF's, the one-mode-number model rejected by the
        Fano factors (p = 0.007), and SiH4's decoherence at 64 and 40 fs against the measured 15 fs fail, each with its
        reason, as limits of validity that the suite reports beside its checks."""
        from ultrafastq.benchmarks import records_engines_molecules_uq as M
        from ultrafastq.benchmarks import records_kernels_cascades as K
        from ultrafastq.benchmarks.limits import LIMITS, status
        from ultrafastq.benchmarks.validation import RECORD_KNOWN_FAILURES
        keys = [("molecular_channels", "n2_single_centre_hartree_fock_documented"), ("heimerl2024", "bsv_fano_chi2_one_mode_number"),
                ("nuclear_motion_sih4", "one_mode_model_against_the_measurement"), ("vibronic_sih4", "vibronic_model_against_the_measurement")]
        for key in keys:
            assert key not in RECORD_KNOWN_FAILURES and status(*key) == "limit" and LIMITS[key][0] in ("model", "measurement", "hypothesis"), key
        got = {(r.benchmark, r.check): r for r in M._molecular_channels_checks() + M._nm() + K._vibronic_validator()}
        n2, one, vib = (got[k] for k in (keys[0], keys[2], keys[3]))
        assert not n2.passed and n2.computed == pytest.approx(0.542, abs=1e-3)
        assert not one.passed and "shortest 64 fs" in one.detail
        assert not vib.passed and vib.computed == pytest.approx(40.0, abs=0.5)

    def test_the_assertions_on_stored_results_follow_the_results(self, monkeypatch):
        """Each check that states a fact about stored results passes on them and fails when the results say otherwise:
        the spectra of the orbits against the TDSE, the purity model, the momentum balance and the share of the
        nondipole runs, the two source readings, the thin-target average and the per-step mask."""
        import copy

        from ultrafastq.benchmarks import records_engines_molecules_uq as M
        from ultrafastq.benchmarks import records_orbits_sources as S

        def run(module, validator, part=None, change=None):
            original = module._json

            def altered(name):
                data = copy.deepcopy(original(name))
                if change is not None and name == part:
                    change(data)
                return data
            monkeypatch.setattr(module, "_json", altered)
            try:
                return {r.check: bool(r.passed) for r in validator()}
            finally:
                monkeypatch.setattr(module, "_json", original)

        def flip_defects(d):
            for row in d["share_3d"]["rows"]:
                row["series"][0]["momentum_defect"] = -0.05 * row["l_max"]         # growing with l_max

        cases = [
            (M, M._qi, "scts_qi", "spectra_against_tsurff_documented", lambda d: d.update(log10_rms_incoherent=0.5)),
            (M, M._qi, "scts_qi", "spectra_against_tsurff_documented", lambda d: d.update(log10_rms_coherent=0.1)),
            (M, M._kraken, "kraken_argon", "two_channel_purity_model_documented", lambda d: d["model"].update(incoherent_floor=0.62)),
            (M, M._nd, "nondipole_3d", "momentum_balance_at_800nm_against_the_partial_waves", flip_defects),
            (M, M._nd, "nondipole_3d", "photoelectron_share_3d_against_the_sfa",
             lambda d: d["share_3d"]["rows"][0].update(share=0.3)),
            (S, S._tables_validator, "engines/rzt_table.json", "exact_source_reading_documented",
             lambda d: d["interp_over_exact"].__setitem__(0, 1.2)),
            (S, S._tables_validator, "engines/rzt_table.json", "table_in_a_thin_target_documented",
             lambda d: next(iter(d["pb7_thin_target"]["rows"].values())).update(rms_db_after_mean=9.0)),
            (S, S._routes_validator, "engines/expansion_exact_partners.json", "per_step_mask_documented",
             lambda d: d["partners"]["a28_dt_half_per_step_mask"].update(rel_change_from_the_base=[0.0, 0.0, 0.0, 0.0])),
        ]
        for module, validator, part, check, change in cases:
            assert run(module, validator)[check], check
            assert not run(module, validator, part, change)[check], check

    def test_the_fitted_presets_test_what_their_fits_do_not_fix(self):
        """The efficiency fitted to McCormick's -3.5 dB at one gain gives the same squeezing at two other gains, and the
        coupling fitted to Röhlsberger's 60 natural widths in the full model is met by the adiabatic closed form within
        twice (g sqrt(N)/kappa)^2."""
        from ultrafastq.benchmarks.records_survey import _mccormick2007_validator, _rohlsberger2010_validator
        mc = next(r for r in _mccormick2007_validator() if r.check == "squeezing_db_from_fitted_efficiency")
        assert mc.passed and "two cascaded stages" in mc.detail and "four times the optical depth" in mc.detail
        ro = next(r for r in _rohlsberger2010_validator() if r.check == "superradiant_width_fitted")
        assert ro.passed and ro.computed == pytest.approx(60.0, abs=1e-6) and "59.26" in ro.detail


class TestAChecksRecord:
    """A check carries the name of the record that computes it: counts by record and by benchmark name agree."""

    def test_a_record_that_labels_a_check_with_another_name_is_refused(self, monkeypatch):
        from ultrafastq.benchmarks import runner
        from ultrafastq.benchmarks import validation as V

        def stray():
            return [V.ValidationResult("manceau2017", "first_stage_gain_inferred", True, 1.0, "x", "y", kind="inference")]
        monkeypatch.setitem(V._VALIDATORS, "frascella2021", stray)
        with pytest.raises(ValueError, match=r"'frascella2021' labels checks with the names \['manceau2017'\]"):
            V.run_validation_suite(["frascella2021"])
        task = runner._record_task(("frascella2021", runner._config()))
        assert task["results"] == [] and "'frascella2021' labels checks with the names ['manceau2017']" in task["error"]
        monkeypatch.setitem(V._VALIDATORS, "manceau2017", stray)
        assert [r.check for r in V.run_validation_suite(["manceau2017"])["results"]] == ["first_stage_gain_inferred"]
        assert runner._record_task(("manceau2017", runner._config()))["error"] is None

    def test_the_cavity_and_the_fisher_checks_are_computed_by_their_records(self):
        import inspect

        from ultrafastq.benchmarks import validation as V
        V._load_survey_records()
        cavity = ("cavity_reduces_to_free_space", "no_fluctuations_gives_a_coherent_state", "output_coupling_trade")
        source = inspect.getsource(V._VALIDATORS["topology_statistics2026_cavity"])
        for check in cavity:
            assert f'ValidationResult("topology_statistics2026_cavity", "{check}"' in source
            assert ("topology_statistics2026_cavity", check) in _CHECK_META and ("topology_statistics2026", check) not in _CHECK_META
            assert V.MOVED_CHECKS[("topology_statistics2026", check)] == ("topology_statistics2026_cavity", check)     # a stored suite loads
        # the cavity record rests on the same preprint as the record of the free-space statistics
        assert V._record_provenance("topology_statistics2026_cavity") == V._record_provenance("topology_statistics2026") == "preprint"
        from ultrafastq.benchmarks.evidence import build_graph
        from ultrafastq.benchmarks.runner import summarize_suite
        one = V._apply_meta(V.ValidationResult("topology_statistics2026_cavity", cavity[0], True, 0.0, 0.0, "d"))
        assert (f"check:topology_statistics2026_cavity/{cavity[0]}", "record:topology_statistics2026", "tests_against") in build_graph(summarize_suite([one])).edges
        # the Fisher-information check at the 80 % detection loss of Manceau et al. belongs to their record
        assert '"manceau2017", "protection_in_fisher_language"' in inspect.getsource(V._VALIDATORS["manceau2017"])
        assert "manceau2017" not in inspect.getsource(V._VALIDATORS["frascella2021"])
