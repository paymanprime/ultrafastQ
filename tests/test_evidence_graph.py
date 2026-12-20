"""The evidence graph and the claims of the papers."""
import copy
import json

import pytest

from ultrafastq.benchmarks import claims as C
from ultrafastq.benchmarks.evidence import build_graph, diff, evidence_for, gaps, snapshot


@pytest.fixture(scope="module")
def graph(validation_suite):
    return build_graph(validation_suite)


def test_graph_has_every_kind_and_links_checks_to_records(graph):
    kinds = {v["kind"] for v in graph.nodes.values()}
    assert kinds >= {"record", "check", "capability", "prediction", "claim", "certificate", "code"}
    cid = "check:collective_emission/dicke_cascade_against_qutip_piqs"
    assert "record:collective_emission" in graph.out(cid, "tests_against") and any(t.startswith("code:") for t in graph.out(cid))
    ev = evidence_for(graph, "question:macroscopic_harmonic_g2")
    assert ev["checks_by_class"].get("CF", 0) >= 3 and ev["certificates"].get("certificate:macroscopic_harmonic_g2") is True


def test_every_claim_of_the_papers_is_supported(graph):
    assert gaps(graph, level="claim") == [], "an unsupported claim cannot enter the papers"


def _claim():
    return C.Claim(id="claim:test", text="t", location="test", source=("check", "collective_emission/dicke_cascade_against_qutip_piqs"),
                   macro="claimTest", checks=("collective_emission/dicke_cascade_against_qutip_piqs",), required_classes=("IC",))


def test_a_failing_check_makes_a_claim_unsupported(validation_suite):
    assert C.claim_verdict(_claim(), validation_suite)["verdict"] == "supported"
    suite = {**validation_suite, "results": [copy.copy(r) for r in validation_suite["results"]]}
    for r in suite["results"]:
        if (r.benchmark, r.check) == ("collective_emission", "dicke_cascade_against_qutip_piqs"):
            r.passed = False
    v = C.claim_verdict(_claim(), suite)
    assert v["verdict"] == "unsupported" and any("fails" in x for x in v["reasons"])
    wrong_class = C.Claim(**{**_claim().__dict__, "required_classes": ("RD",)})
    assert C.claim_verdict(wrong_class, validation_suite)["verdict"] == "unsupported"


def test_an_unconverged_certificate_makes_a_claim_not_converged(validation_suite, tmp_path, monkeypatch):
    rec = {"question": "q", "value": 1.0, "units": "", "library_version": "test", "scenario_fingerprint": "x",
           "certificates": [{"parameter": "n", "schedule": [1, 2], "observable": [1.0, 2.0], "tolerance": 0.1, "converged": False}]}
    (tmp_path / "q.json").write_text(json.dumps(rec))
    monkeypatch.setattr(C, "CERTIFICATES_DIR", tmp_path)
    cl = C.Claim(id="claim:t2", text="t", location="test", source=("certificate", "q"), macro="claimTt", certificates=("q",))
    assert C.claim_verdict(cl, validation_suite)["verdict"] == "not converged"
    rec["certificates"][0]["converged"] = True
    (tmp_path / "q.json").write_text(json.dumps(rec))
    assert C.claim_verdict(cl, validation_suite)["verdict"] == "supported"


def test_snapshots_and_their_diff(graph):
    a = snapshot(graph, "a")
    b = copy.deepcopy(a)
    b["version"] = "b"
    b["nodes"]["claim:c6_g2_jet"]["value"] *= 1.1
    b["nodes"]["check:collective_emission/dicke_cascade_against_qutip_piqs"]["passed"] = False
    d = diff(a, b)
    assert d["claims_changed"] == ["claim:c6_g2_jet"]
    assert set(d["changed"]) == {"claim:c6_g2_jet", "check:collective_emission/dicke_cascade_against_qutip_piqs"} and not d["added"]


def test_latex_values():
    cl = C.Claim(id="claim:x", text="", location="", source=("count", "nChecks"), macro="x", fmt="{:.0e}")
    assert C.latex_value(cl, 2.1e-9) == "$2\\times10^{-9}$"


def test_datasets_are_linked_to_their_records_and_rd_checks(graph):
    assert graph.nodes["dataset:heimerl2024"]["redistribution"] == "moments only"
    assert "dataset:heimerl2024" in graph.out("record:heimerl2024", "has_data")
    rd = [c for c, n in graph.of_kind("check").items() if c.startswith("check:heimerl2024/") and n["evidence_class"] == "RD"]
    assert rd and all("dataset:heimerl2024" in graph.out(c, "tests_against") for c in rd)
    assert "dataset:rasputnyi2024" in graph.out("check:solids/rasputnyi_bsv_from_the_coherent_single_shot_response", "tests_against")
    cf = [c for c, n in graph.of_kind("check").items() if c.startswith("check:heimerl2024/") and n["evidence_class"] != "RD"]
    assert all("dataset:heimerl2024" not in graph.out(c, "tests_against") for c in cf)


def test_rounding_level_residuals_are_not_changes():
    a = {"version": "a", "nodes": {"check:x/norm": {"passed": True, "computed": 7.3e-15}, "check:x/ic": {"passed": True, "computed": 2.0e-9}}}
    b = {"version": "b", "nodes": {"check:x/norm": {"passed": True, "computed": 3.8e-15}, "check:x/ic": {"passed": True, "computed": 3.0e-9}}}
    assert set(diff(a, b)["changed"]) == {"check:x/ic"}                         # a 1e-9 change of a 2e-9 deviation is real
    b["nodes"]["check:x/norm"]["passed"] = False
    assert set(diff(a, b)["changed"]) == {"check:x/ic", "check:x/norm"}         # a verdict always counts
