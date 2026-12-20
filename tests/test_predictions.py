"""The prediction registry (scoring rule, registration, integrity, the project's retroactive long-pulse predictions and
their validation record)."""
import json
import math

import pytest

from ultrafastq.benchmarks.predictions import (
    Measurement,
    PredictionRegistry,
    project_registry,
    register_prediction,
    score,
    score_prediction,
    stated_tolerance,
)
from ultrafastq.scenario import DriverSpec, Scenario, TargetSpec


def _budget(sl=0.0, sh=0.0, rl=0.0, rh=0.0):
    c = []
    if sl or sh:
        c.append({"name": "stat", "kind": "statistical", "low": sl, "high": sh, "correlated_with": [], "note": ""})
    if rl or rh:
        c.append({"name": "def", "kind": "definition", "low": rl, "high": rh, "correlated_with": [], "note": ""})
    return {"contributions": c}


def _sc():
    return Scenario(DriverSpec("bsv", 1.5e14, omega_au=0.057, n_cycles=4.0), TargetSpec("atom", "H"))


def test_scoring_rule_sides_ranges_and_outcomes():
    # the facing sides: a measurement above the prediction meets the prediction's upper and the measurement's lower error
    up = score(10.0, _budget(sl=0.1, sh=3.0), Measurement(14.0, low=4.0, high=0.1, source="x"))
    assert math.isclose(up["sigma"], 5.0) and math.isclose(up["pull"], 0.8) and up["outcome"] == "consistent"
    down = score(10.0, _budget(sl=0.6, sh=3.0), Measurement(9.0, low=4.0, high=0.8, source="x"))
    assert math.isclose(down["sigma"], 1.0) and math.isclose(down["pull"], -1.0)
    # beyond k sigma but within the ranges: consistent within the systematic ranges; beyond both: inconsistent
    sys_ok = score(10.0, _budget(sl=1, sh=1, rl=2, rh=2), Measurement(13.5, low=0.0, source="x"))    # pull 3.5, band 4.0
    assert sys_ok["outcome"] == "consistent within the systematic ranges" and math.isclose(sys_ok["allowed_with_ranges"], 4.0)
    assert score(10.0, _budget(sl=1, sh=1, rl=2, rh=2), Measurement(16.5, source="x"))["outcome"] == "inconsistent"
    # the measurement's own range enters on the facing side
    assert score(10.0, _budget(), Measurement(11.0, range_low=1.0, source="x"))["outcome"] == "consistent within the systematic ranges"
    assert score(10.0, _budget(), Measurement(11.0, range_high=1.0, source="x"))["outcome"] == "inconsistent"
    # no uncertainty anywhere: only an exact match is consistent
    assert score(10.0, _budget(), Measurement(10.0, source="x"))["outcome"] == "consistent"
    exact_miss = score(10.0, _budget(), Measurement(10.001, source="x"))
    assert exact_miss["outcome"] == "inconsistent" and math.isinf(exact_miss["pull"])
    assert score(10.0, _budget(sl=1, sh=1), Measurement(12.5, source="x"), k=3.0)["outcome"] == "consistent"


def test_measurement_and_tolerance_validation():
    with pytest.raises(ValueError):
        Measurement(1.0, low=-1.0, source="x")
    with pytest.raises(ValueError):
        Measurement(1.0, kind="guess", source="x")
    with pytest.raises(ValueError):
        Measurement(1.0, kind="experiment", independent_code=True, source="x")
    with pytest.raises(ValueError):
        Measurement(1.0)                                                         # no source
    assert Measurement(1.0, source="x").evidence_class == "RD"
    assert Measurement(1.0, kind="simulation", independent_code=True, source="x").evidence_class == "IC"
    assert Measurement(1.0, kind="simulation", source="x").evidence_class == "MI"
    t = stated_tolerance(200.0, relative=0.05)["contributions"][0]
    assert t["kind"] == "model" and t["low"] == t["high"] == 10.0
    with pytest.raises(ValueError):
        stated_tolerance(1.0, relative=0.1, absolute=0.1)


def test_register_an_answer_score_it_and_detect_changes(tmp_path):
    from ultrafastq.questions import ask
    from ultrafastq.questions import register_prediction as register_answer
    reg = PredictionRegistry(tmp_path)
    sc = _sc()
    a = ask("ensemble_cutoff", sc, n_samples=16, pts_per_cycle=200)
    with pytest.raises(ValueError, match="certifiable"):
        register_answer(a, sc, target_experiment="a BSV-driven hydrogen jet (test)", registry=reg)    # no certificate
    e = register_answer(a, sc, target_experiment="a BSV-driven hydrogen jet (test)", deadline="2027-12-31", registry=reg,
                        uncertified_reason="a test: certification of the ensemble end takes minutes")
    r = e["registration"]
    assert reg.verify(e) and r["via_ask"] and r["value"] == float(a.value) and r["route"] == a.route
    assert r["budget"] == a.uncertainty.to_dict() and r["scenario_fingerprint"] == sc.fingerprint()
    assert Scenario.from_dict(r["scenario"]).fingerprint() == sc.fingerprint()      # the scenario is restorable
    with pytest.raises(ValueError):
        register_prediction("ensemble_cutoff", sc.with_(n_cycles=5.0), answer=a, target_experiment="x", registry=reg)
    with pytest.raises(ValueError):
        register_prediction("ensemble_cutoff", sc, answer=a, target_experiment="", registry=reg)
    with pytest.raises(ValueError):
        register_prediction("other", sc, value=1.0, target_experiment="x", retroactive={"made_on": "2026"}, registry=reg)
    with pytest.raises(ValueError):
        register_prediction("other", sc, value=1.0, target_experiment="x", deadline="end of 2027", registry=reg)
    with pytest.raises(FileExistsError):
        reg.add(e["registration"])                                             # a registration is never overwritten
    s = score_prediction(e["id"], Measurement(float(a.value) + 1.0, low=2.0, high=2.0, source="test measurement"), registry=reg)
    assert s["evidence_class"] == "RD" and s["outcome"] == "consistent" and reg.verify(reg.get(e["id"]))
    assert len(reg.get(e["id"])["scores"]) == 1
    f = tmp_path / f"{e['id']}.json"                                            # change the registration: detected
    d = json.load(open(f))
    d["registration"]["value"] += 1.0
    f.write_text(json.dumps(d))
    assert not reg.verify(reg.get(e["id"]))
    with pytest.raises(ValueError):
        score_prediction(e["id"], Measurement(1.0, source="x"), registry=reg)


def test_registry_reads_close_their_files():
    """"""
    import gc
    import warnings
    reg = project_registry()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        entries = reg.entries()
        reg.get(entries[0]["id"])
        gc.collect()
    assert entries and not [w for w in caught if issubclass(w.category, ResourceWarning)]


def test_project_registry_and_its_validation_record():
    """The retroactive long-pulse predictions (the specification of the trajectory-level runs, section M6): twelve entries, all verified; scored
    against the library's own simulations (MI); the two ADK I_sat predictions outside the stated 1 % are recorded
    failures. The electron clamp factors of the photoelectron questions are scored by the SFA at the registered configurations, the share of the
    solid clamp is registered and open, and the noise-induced even harmonics of aligned H2+ (877f0f4a) are scored by the
    400-sample bunching runs: inconsistent under the registered rule, a recorded failure."""
    from ultrafastq.benchmarks import evidence_class, run_validation_suite
    from ultrafastq.questions import list_questions, prediction_counts
    reg = project_registry()
    allent = reg.entries()
    assert all(reg.verify(e) for e in allent)
    entries = [e for e in allent if e["registration"]["retroactive"]]
    assert len(entries) == 12 and all(e["scores"] for e in entries)
    c1 = [e for e in allent if e["registration"]["question"] == "harmonic_statistics"]
    assert len(c1) == 3 and all(e["registration"]["via_ask"] and not e["scores"] for e in c1)        # G2 of H5 against M
    assert {e["registration"]["scenario"]["driver"]["params"]["n_modes"] for e in c1} == {1, 2, 4}
    c3 = [e for e in allent if e["registration"]["question"] == "electron_clamp_factor"]        # C_e for H and Ar
    # each of the two has an entry in force that supersedes its first entry; all four are scored by the SFA
    assert len(c3) == 4 and all(not e["registration"]["via_ask"] and len(e["scores"]) == 1 for e in c3)
    assert sorted(e["registration"]["supersedes"]["id"] for e in c3 if e["registration"].get("supersedes")) == sorted(
        e["id"] for e in c3 if not e["registration"].get("supersedes"))
    for e in c3:
        kinds = {c["kind"] for c in e["registration"]["budget"]["contributions"]}
        assert kinds == {"definition", "model"} and e["registration"]["value"] > 1.7          # above the harmonic c
        s = e["scores"][0]
        assert s["measurement"]["kind"] == "simulation" and "zero-range SFA" in s["measurement"]["source"]
        assert s["outcome"] == "consistent within the systematic ranges"          # below the value, inside the definition range
        assert s["measurement"]["value"] < e["registration"]["value"]
    c4 = [e for e in allent if e["registration"]["question"] == "solid_clamp_share"]        # The photoelectron and bunching runs
    assert len(c4) == 2 and all(not e["scores"] and not e["registration"]["retroactive"] for e in c4)
    assert [e["registration"]["supersedes"]["id"] for e in c4 if e["registration"].get("supersedes")] == [
        e["id"] for e in c4 if not e["registration"].get("supersedes")]          # the periodic zone average supersedes
    res = run_validation_suite(keys=["predictions"])
    assert len(res["results"]) == 14 and all(evidence_class(r) == "MI" and r.passed for r in res["results"])
    failed = sorted(r.check for r in res["limits"])            # an inconsistent score is a limit of validity
    assert failed == ["noise_induced_even_harmonics__877f0f4a9c41bc0a", "saturation_intensity__04a7e7b229f7553f",
                      "saturation_intensity__d4c8ab45bf762955"]
    assert res["all_passed"] and not res["known_failures"] and res["n_limits"] == 3
    assert prediction_counts("noise_induced_even_harmonics") == {"registered": 1, "scored": 1, "consistent": 0}
    assert prediction_counts("clamp_factor") == {"registered": 6, "scored": 6, "consistent": 6}
    assert prediction_counts("saturation_intensity") == {"registered": 6, "scored": 6, "consistent": 4}
    assert prediction_counts("electron_clamp_factor") == {"registered": 4, "scored": 4, "consistent": 4}
    assert prediction_counts("solid_clamp_share") == {"registered": 2, "scored": 0, "consistent": 0}
    assert next(r for r in list_questions() if r["name"] == "ensemble_cutoff")["predictions"]["registered"] == 0
    assert prediction_counts("harmonic_statistics") == {"registered": 3, "scored": 0, "consistent": 0}
