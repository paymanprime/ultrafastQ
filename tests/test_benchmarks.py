"""Benchmarks module: registry integrity, full validation suite, CSV
digitization loader."""

import numpy as np
import pytest

from ultrafastq.benchmarks import (
    get_benchmark,
    list_benchmarks,
    load_digitized_csv,
    run_validation_suite,
)


class TestRegistry:
    def test_registry_integrity(self):
        """Every record carries provenance (doi + reference) and every
        quantity a confidence flag with a note."""
        keys = list_benchmarks()
        assert {"theidel2024", "rasputnyi2024", "heimerl2024",
                "constant1999", "borzsonyi2008",
                "henke1993"} <= set(keys)
        for k in keys:
            ds = get_benchmark(k)
            # a record about a paper carries its DOI; a library record validates the library itself and carries none
            assert (ds.doi or ds.library_record) and ds.reference and ds.platform
            assert not (ds.library_record and ds.doi), f"{k}: a library record has no source paper"
            for name, q in ds.quantities.items():
                assert q["confidence"] in ("headline", "approximate")
                assert "note" in q and q["note"]
            assert isinstance(ds.summary(), str)

    def test_unknown_key_raises(self):
        with pytest.raises(KeyError):
            get_benchmark("nope2099")


class TestValidationSuite:
    def test_full_suite_passes(self, validation_suite):
        out = validation_suite
        failed = [f"{r.benchmark}/{r.check}" for r in out["results"]
                  if not r.passed and f"{r.benchmark}/{r.check}" not in out["known_failures"]]
        assert out["all_passed_except_known"], f"failed: {failed}"
        from ultrafastq.benchmarks.validation import RECORD_KNOWN_FAILURES
        documented = {f"{b}/{c}" for b, c in RECORD_KNOWN_FAILURES}      # failed record checks kept as recorded outcomes
        assert all(f.startswith("predictions/") or f in documented for f in out["known_failures"])
        assert out["n_total"] >= 16

    def test_subset_run(self):
        out = run_validation_suite(keys=["borzsonyi2008"])
        assert out["n_total"] == 3 and out["all_passed"]
        with pytest.raises(KeyError):
            run_validation_suite(keys=["nope"])

    def test_quantitative_details(self):
        """Spot-check the physics content of key validators."""
        out = run_validation_suite(keys=["rasputnyi2024",
                                         "heimerl2024"])
        res = {f"{r.benchmark}/{r.check}": r for r in out["results"]}
        assert np.isclose(
            res["rasputnyi2024/bsv_driver_g2"].computed, 3.0, atol=0.15)
        r_h = res["heimerl2024/extreme_event_probability"]
        assert r_h.computed > 1e-8
        assert res["heimerl2024/poissonian_contrast"].computed < 1e-40


class TestDigitizedCSV:
    def test_loader_roundtrip(self, tmp_path):
        p = tmp_path / "dig.csv"
        p.write_text("# harmonic, yield, err\n11,1.0,0.1\n13,0.8,0.1\n"
                     "15,0.7,0.08\n")
        ds = load_digitized_csv(str(p), "constant1999", label="fig3")
        rec = ds.digitized["fig3"]
        assert np.allclose(rec["x"], [11, 13, 15])
        assert np.allclose(rec["y"], [1.0, 0.8, 0.7])
        assert np.allclose(rec["y_err"], [0.1, 0.1, 0.08])
        # two-column form
        p2 = tmp_path / "d2.csv"
        p2.write_text("1,2\n3,4\n")
        ds2 = load_digitized_csv(str(p2), "henke1993")
        assert "y_err" not in ds2.digitized["default"]
        # malformed
        p3 = tmp_path / "bad.csv"
        p3.write_text("1\n2\n")
        with pytest.raises(ValueError):
            load_digitized_csv(str(p3), "henke1993", label="bad")


def test_crosscheck_registry_keys_are_unique():
    """A repeated key in the registry literal silently keeps only its last entry."""
    import ast
    import inspect

    from ultrafastq.benchmarks import crosschecks
    for node in ast.walk(ast.parse(inspect.getsource(crosschecks))):
        if isinstance(node, ast.Dict):
            keys = [k.value for k in node.keys if isinstance(k, ast.Constant)]
            assert len(keys) == len(set(keys)), sorted({k for k in keys if keys.count(k) > 1})
