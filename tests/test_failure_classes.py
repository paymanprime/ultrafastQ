# SPDX-License-Identifier: MIT
"""Every failed and unconverged check has its class, and the capability page is current."""
from pathlib import Path

from ultrafastq.benchmarks.failure_classes import (
    CLASSES,
    FAILURE_CLASSES,
    UNCONVERGED_CLASSES,
    capability_status,
    classify,
)
from ultrafastq.benchmarks.validation import RECORD_KNOWN_FAILURES

ROOT = Path(__file__).resolve().parents[1]


def test_every_recorded_failure_has_a_class():
    missing = sorted(set(RECORD_KNOWN_FAILURES) - set(FAILURE_CLASSES))
    assert not missing, f"classify these in benchmarks/failure_classes.py: {missing}"


def test_no_stale_classes():
    stale = sorted(k for k in FAILURE_CLASSES if k not in RECORD_KNOWN_FAILURES and k[0] != "predictions")
    assert not stale, f"failure classes without a recorded failure: {stale}"


def test_classes_are_known_and_described():
    for table in (FAILURE_CLASSES, UNCONVERGED_CLASSES):
        for key, (c, what, action) in table.items():
            assert c in CLASSES, key
            assert what and action, key
    import pytest
    with pytest.raises(KeyError):                            # the two comparisons that failed in 3.2.0 were repeated
        classify("tdcasscf_ladder", "ladder_converged_1db_with_cas_2_9")


def test_no_check_fails_and_the_repeated_runs_are_in_the_tables():
    """The two checks that failed in 3.2.0 compared runs of which one was not sound.  The runs were repeated
    (docs/long_runs/2026-12-13_ladder_and_tddft_ground_states): the earlier comparisons name the ones that take their
    place, which are limits of validity."""
    from ultrafastq.benchmarks import limits as L
    assert not FAILURE_CLASSES and not RECORD_KNOWN_FAILURES and not UNCONVERGED_CLASSES
    ladder, levels = "cas_2_5_against_cas_2_9_within_1db", "octopus_and_salmon_p_levels_within_5_millihartree"
    assert L.REPEATED[("tdcasscf_ladder", "ladder_converged_1db_with_cas_2_9")] == f"tdcasscf_ladder/{ladder}"
    assert L.REPEATED[("tddft_lines", "octopus_and_salmon_within_10pct")] == f"tddft_lines/{levels}"
    assert L.LIMITS[("tdcasscf_ladder", ladder)][0] == "uncertified" and L.LIMITS[("tddft_lines", levels)][0] == "agreement"
    assert not any(tuple(v.split("/", 1)) in L.REPEATED for v in L.REPEATED.values() if "/" in v and " " not in v)


def test_every_failed_check_names_its_requested_run():
    import re
    spec = (ROOT / "docs" / "long_runs" / "requested" / "specification.md").read_text()
    for (r, c), (cls, _, action) in FAILURE_CLASSES.items():
        family = re.search(r"F\d-\d+", action)
        assert cls == "cluster" and family, (r, c)
        assert f"| {family.group(0)} | `{r}/{c}` |" in spec, (r, c)


def test_the_capability_page_is_current():
    import importlib.util
    spec = importlib.util.spec_from_file_location("gen_capabilities", ROOT / "tools" / "gen_capabilities.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert (ROOT / "docs" / "capabilities.md").read_text() == mod.render(capability_status()), \
        "docs/capabilities.md is out of date: run python tools/gen_capabilities.py"


def test_renamed_checks_load_and_compare_with_their_successors():
    """A stored suite that names a check by its earlier name (``RENAMED_CHECKS``) loads: each earlier name takes its
    successor's metadata (``suite status`` reads every stored check), and ``compare_suites`` compares it with the
    successor."""
    from types import SimpleNamespace as NS

    from ultrafastq import reproduce as RP
    from ultrafastq.benchmarks.validation import _CHECK_META, RENAMED_CHECKS, ValidationResult, _apply_meta
    assert RENAMED_CHECKS
    for (rec, old), new in RENAMED_CHECKS.items():
        assert (rec, old) not in _CHECK_META and (rec, new) in _CHECK_META, (rec, old, new)
        r = _apply_meta(ValidationResult(rec, old, True, 1.0, "x", "y"))
        assert r.kind == _CHECK_META[(rec, new)]["kind"]
    (rec, old), new = next(iter(RENAMED_CHECKS.items()))
    ref = {"results": [NS(benchmark=rec, check=old, computed=1.0, passed=True)]}
    cur = {"results": [NS(benchmark=rec, check=new, computed=1.0, passed=True)]}
    c = RP.compare_suites(ref, cur)
    assert c["checks"] == c["identical"] == 1 and not (c["missing"] or c["added"])
    assert c["renamed"] == [f"{rec}/{old} -> {rec}/{new}"]


def test_a_record_of_another_version_keeps_its_stored_texts():
    """A check that another version stored with another text (a script named differently in its parameter source)
    loads with that text; a check computed now must agree with the central table."""
    import pytest

    from ultrafastq.benchmarks.validation import _CHECK_META, ValidationResult, _apply_meta
    (rec, chk), meta = next((k, m) for k, m in _CHECK_META.items() if m.get("parameter_source"))
    with pytest.raises(ValueError, match="disagrees with the metadata"):
        _apply_meta(ValidationResult(rec, chk, True, 1.0, "x", "y", parameter_source="stated: another text"))
    r = _apply_meta(ValidationResult(rec, chk, True, 1.0, "x", "y", parameter_source="stated: another text"),
                    stored=True)
    assert r.parameter_source == "stated: another text" and r.kind == meta.get("kind", r.kind)


def test_moved_checks_load_and_compare_with_their_successors():
    """A stored suite that names a check by its earlier record (``MOVED_CHECKS``) loads: each earlier key takes its
    successor's metadata, and ``compare_suites`` compares it with the successor. The cavity EIT checks of heeg2021 test
    Röhlsberger et al., Nature 482, 199 (2012), the record they belong to."""
    from types import SimpleNamespace as NS

    from ultrafastq import reproduce as RP
    from ultrafastq.benchmarks import get_benchmark, list_benchmarks
    from ultrafastq.benchmarks.validation import (
        _CHECK_META,
        _VALIDATORS,
        MOVED_CHECKS,
        ValidationResult,
        _apply_meta,
        _load_survey_records,
    )
    _load_survey_records()
    assert MOVED_CHECKS
    for old, new in MOVED_CHECKS.items():
        assert old not in _CHECK_META and new in _CHECK_META, (old, new)
        r = _apply_meta(ValidationResult(old[0], old[1], True, 1.0, "x", "y"))
        assert r.kind == _CHECK_META[new]["kind"]
    old, new = next(iter(MOVED_CHECKS.items()))
    ref = {"results": [NS(benchmark=old[0], check=old[1], computed=1.0, passed=True)]}
    cur = {"results": [NS(benchmark=new[0], check=new[1], computed=1.0, passed=True)]}
    c = RP.compare_suites(ref, cur)
    assert c["checks"] == c["identical"] == 1 and not (c["missing"] or c["added"])
    assert c["renamed"] == [f"{old[0]}/{old[1]} -> {new[0]}/{new[1]}"]
    assert "heeg2021" not in list_benchmarks() and "heeg2021" not in _VALIDATORS
    assert get_benchmark("rohlsberger2012").provenance == "peer-reviewed"
    results = _VALIDATORS["rohlsberger2012"]()
    moved = {new[1] for old, new in MOVED_CHECKS.items() if old[0] == "heeg2021"}
    assert {r.check for r in results} == moved and all(r.passed for r in results)
