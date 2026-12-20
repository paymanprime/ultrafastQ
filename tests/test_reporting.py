"""Reporting (the validation report, the evidence change log, the evidence tables, the check dashboard), the stored
snapshot of every release, the watch-list's links to data and questions, and the engines named by the independent-code
comparisons."""
import copy
import json
import re
from pathlib import Path

import pytest

from ultrafastq import __version__
from ultrafastq.benchmarks import report as R
from ultrafastq.benchmarks.watchlist import WATCHLIST, promotion_state, watchlist_report

DOCS = Path(__file__).resolve().parents[1] / "docs"


@pytest.fixture(scope="module")
def graph(validation_suite):
    from ultrafastq.benchmarks.evidence import build_graph
    return build_graph(validation_suite)


def test_the_validation_report_is_current(validation_suite, graph):
    assert (DOCS / "validation_report.html").read_text(encoding="utf-8") == R.validation_report(validation_suite, graph=graph), \
        "regenerate docs/validation_report.html (benchmarks.report.validation_report)"


def test_the_report_is_self_contained_and_complete():
    page = (DOCS / "validation_report.html").read_text(encoding="utf-8")
    assert f"Validation report: ultrafastq {__version__}" in page
    assert not re.search(r"""(src|href)\s*=\s*["']?(https?:)?//""", page) and "<link" not in page   # no external assets
    sections = set(re.findall(r'<section id="([^"]+)">', page))
    assert sections == {"summary", "metrics", "evidence", "capabilities", "plugins", "claims", "datasets", "codes",
                        "certificates", "predictions", "statistics", "gaps", "watchlist", "acquisition", "changes", "dashboard"}


def test_the_evidence_changelog_is_current():
    assert (DOCS / "evidence_changelog.md").read_text(encoding="utf-8") == R.evidence_changelog(), \
        "regenerate docs/evidence_changelog.md (benchmarks.report.evidence_changelog)"


def test_the_snapshot_of_this_release_is_stored(graph):
    from ultrafastq.benchmarks.evidence import SNAPSHOT_DIR, snapshot
    p = SNAPSHOT_DIR / f"snapshot_{__version__}.json"
    assert p.exists(), "store the snapshot of this version (benchmarks.evidence.save_snapshot)"
    stored, cur = json.loads(p.read_text()), snapshot(graph, __version__)
    assert set(stored["nodes"]) == set(cur["nodes"])
    for k, v in cur["nodes"].items():                 # verdicts must agree; values may differ at the rounding level across machines
        for f in ("passed", "evidence_class", "status", "verdict", "converged", "state"):
            if f in v:
                assert stored["nodes"][k].get(f) == v[f], (k, f)


def test_the_changelog_names_the_evidence_that_moved_a_claim():
    a = {"version": "1.0.0", "nodes": {"claim:c3_ce": {"value": 4.6, "verdict": "supported"},
                                       "certificate:electron_clamp": {"value": 4.6, "converged": True},
                                       "check:x/y": {"passed": True, "evidence_class": "MI", "computed": 1.0, "status": "passed"}}}
    b = copy.deepcopy(a)
    b["version"] = "1.0.1"
    b["nodes"]["claim:c3_ce"]["value"] = 4.7
    b["nodes"]["certificate:electron_clamp"]["value"] = 4.7
    b["nodes"]["check:x/y"]["evidence_class"] = "IC"
    b["nodes"]["check:x/z"] = {"passed": True, "evidence_class": "CF", "computed": 0.0, "status": "passed"}
    text = "\n".join(R.changelog_step(a, b, skipped=["1.0.0a"]))
    assert "`claim:c3_ce`: value 4.6 → 4.7; with it changed: `certificate:electron_clamp`" in text
    assert "MI → IC (1): `x/y`" in text and "Added: 1 check (x 1)" in text and "1.0.0a" in text


def test_the_changelog_compares_renamed_checks_under_their_current_names():
    """A check that a later release names differently (``ultrafastq.data.renamed()``) is compared with its successor:
    the step adds and removes nothing, counts the check as renamed, and names it by its current name only."""
    from ultrafastq.data import renamed
    old, new = next((o, n) for o, n in renamed()["checks"].items() if o.split("/")[0] != n.split("/")[0])
    node = {"passed": True, "evidence_class": "MI", "computed": 1.0, "status": "passed"}
    a = {"version": "1.0.0", "nodes": {f"check:{old}": dict(node)}}
    b = {"version": "1.0.1", "nodes": {f"check:{new}": dict(node)}}
    text = R.evidence_changelog([a, b])
    assert "- Added: none." in text and "- Removed: none." in text and "- Renamed: 1 check, compared" in text
    assert old not in text


def test_the_check_dashboard_and_its_filters(validation_suite):
    rows = R.check_dashboard(validation_suite)
    assert len(rows) == len(validation_suite["results"])
    c1 = R.filter_checks(rows, direction="harmonic_state")
    assert any(r["record"] == "harmonic_state" for r in c1) and all("harmonic_state" in r["directions"] for r in c1)
    assert any(r["id"] == "independent_codes/photon_number_moments_agree_with_the_walrus" for r in c1)
    lev = R.filter_checks(rows, level="atoms/3d-sae")
    # the native solver, the topic records of the 3D runs on the cluster and the consistency matrix
    assert lev and {r["record"] for r in lev} == {"tdse3d_hydrogen", "tdse3d_native", "tdse3d_clamp_factor", "tdse3d_saturation",
                                                  "tdse3d_against_qprop", "tdse3d_against_scid",
                                                  "photoelectron_plateau_3d", "quantum_driver_bunching", "attoclock_3d",
                                                  "coulomb_orbits_against_3d", "two_centre_minimum_3d",
                                                  "two_colour_even_harmonics", "consistency_matrix"}
    rd = R.check_dashboard(validation_suite, evidence_class="RD")
    assert rd and all(r["protocol"] and r["protocol_verdict"] for r in rd)       # every RD check is judged by a protocol
    assert not R.filter_checks(rows, status="unconverged")      # the suite holds no unconverged check
    assert not R.filter_checks(rows, status="failed")           # and no check that fails
    assert all(r["code"] and r["tolerance"] for r in rows if r["evidence_class"] in ("IC", "XR"))


def test_the_claim_and_capability_tables(validation_suite, graph):
    from ultrafastq.benchmarks.claims import CLAIMS
    ct = {r["id"]: r for r in R.claim_table(validation_suite)}
    assert len(ct) == len(CLAIMS) and all(r["verdict"] == "supported" for r in ct.values())
    assert ct["claim:n_checks"]["budget"] == "exact (a count)"
    assert ct["claim:c3_ce"]["budget"].startswith("certificate change")
    assert ct["claim:c6_g2_prediction"]["budget"].startswith("registered budget")
    assert ct["claim:c6_dicke_piqs"]["budget"].startswith("criterion") and ct["claim:c6_dicke_piqs"]["classes"].get("IC")
    cap = {r["question"]: r for r in R.capability_table(validation_suite, graph)}
    assert cap["electron_clamp"]["certificate"]["converged"] and cap["electron_clamp"]["direction"] == "photoelectrons"


def test_the_metrics_of_the_evidence(validation_suite, graph):
    from ultrafastq.benchmarks.dashboard import evidence_class
    m = {x["key"]: x for x in R.library_metrics(validation_suite, graph)}
    assert list(m) == [k for k, _ in R.METRICS]
    n_ic = sum(evidence_class(r) == "IC" for r in validation_suite["results"])
    assert m["ic_checks"]["now"].startswith(f"{n_ic} (") and m["rd_datasets"]["now"].startswith("3 (")
    assert m["preregistered"]["now"].startswith("0 of 3") and "measured in 3 families" in m["coverage_68"]["now"]


def test_a_count_claim_needs_no_scan_of_the_repository(validation_suite, monkeypatch):
    from ultrafastq.benchmarks import claims as C
    from ultrafastq.benchmarks.dashboard import suite_counts

    def scan(suite):
        raise AssertionError("the repository was scanned")
    monkeypatch.setattr(C, "_counts", scan)
    c = next(c for c in C.CLAIMS if c.id == "claim:n_checks")
    assert C.claim_value(c, validation_suite) == suite_counts(validation_suite)["nChecks"]


def test_watch_items_name_their_data_and_none_is_due():
    rep = {w["key"]: w for w in watchlist_report()}
    assert not [k for k, w in rep.items() if w["state"] == "due"], "an awaited dataset has arrived: promote the item"
    assert rep["attosecond_entangled_xuv"]["state"] == "waiting for data"
    assert rep["quantum_illumination_receiver"]["state"] == "waiting for an implementation"
    assert rep["positive_p_squeezing"]["state"] == "not promotable"
    assert rep["quantum_hhg_in_solids_squeezed_driver"]["datasets"] == {"rasputnyi2024": True}
    assert rep["bsv_hhg_multimode_continuum"]["predictions"]                     # the predictions of harmonic_statistics
    item = next(w for w in WATCHLIST if w.key == "attosecond_entangled_xuv")
    assert promotion_state(item, {"conditioned_harmonic_covariance"})[0] == "due"
    assert all(w.datasets or w.status != "provisional" or "implementation" in promotion_state(w, set())[0] for w in WATCHLIST)


def test_watch_items_enter_the_graph(graph):
    assert "check:tdcasscf_ladder/ladder_converged_1db_with_cas_2_9" not in graph.nodes      # a repeated comparison is no check
    assert not any(n.get("known_failure") for n in graph.nodes.values())                   # no check of the suite fails
    assert "check:solids/cutoff_against_ghimire_2011" not in graph.nodes                  # a limit of validity is no check
    assert graph.nodes["watch:attosecond_entangled_xuv"]["state"] == "waiting for data"
    assert "question:harmonic_entanglement" in graph.out("watch:attosecond_entangled_xuv", "concerns")
    assert "dataset:rasputnyi2024" in graph.out("watch:quantum_hhg_in_solids_squeezed_driver", "data")


def test_every_ic_comparison_names_the_engines_it_tests(validation_suite):
    from ultrafastq.benchmarks.independent_codes import ic_audit
    aud = ic_audit(validation_suite)
    assert not aud["no_engine"] and not aud["unknown_engine"]
    cov = R._engine_coverage()
    assert {"semiclassical.sfa", "qed.harmonic_conditioning"} <= set(cov["covered"]) <= set(cov["registry"])


def test_the_companion_markdown_is_expanded_and_current():
    from ultrafastq.benchmarks.dashboard import documented_counts
    md = (DOCS / "COMPANION.md").read_text(encoding="utf-8")
    numbers = DOCS.parent / "paper" / "numbers.tex"                    # the documents' numbers, where the checkout has them
    version = documented_counts(str(numbers))["libVersion"] if numbers.is_file() else __version__
    assert version == __version__ and f"v{version} " in md and "(*@" not in md, \
        "regenerate docs/COMPANION.md (python tools/build_companion.py, after the manuscript build copies the macro files to docs/)"
    raw = [ln[:80] for ln in md.splitlines() if re.search(r"\s&\s.*\s&\s", ln)]
    assert not raw, f"rows of a LaTeX table left raw in docs/COMPANION.md (pandoc did not parse the table): {raw[:3]}"
