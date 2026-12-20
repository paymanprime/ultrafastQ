"""The question layer (registry, ask, answers, catalogue) and the first question, ensemble_cutoff."""
import json

import numpy as np
import pytest

from ultrafastq.questions import (
    Answer,
    Question,
    QuestionNotApplicable,
    ask,
    catalogue_markdown,
    evidence_of,
    get_question,
    list_questions,
    register_question,
)
from ultrafastq.questions.core import _QUESTIONS, requirement
from ultrafastq.scenario import DetectorSpec, DriverSpec, MediumSpec, Param, Scenario, TargetSpec

FAST = {"n_samples": 32}


def _sc(**kw):
    return Scenario(DriverSpec("bsv", 1.5e14, omega_au=0.057, n_cycles=4.0, params=kw), TargetSpec("atom", "H"))


def test_catalogue_and_evidence():
    rows = {r["name"]: r for r in list_questions()}
    assert "ensemble_cutoff" in rows and rows["ensemble_cutoff"]["direction"] == "clamp" and rows["ensemble_cutoff"]["certifiable"]
    ev = evidence_of("ensemble_cutoff")
    assert ev["by_class"]["CF"] > 0 and ev["by_class"]["IC"] > 0 and set(ev["records"]) == set(get_question("ensemble_cutoff").evidence)
    assert "| `ensemble_cutoff` | clamp |" in catalogue_markdown()
    assert [r["name"] for r in list_questions(direction="clamp")] == ["ensemble_cutoff"]
    assert all(r["name"] != "ensemble_cutoff" for r in list_questions(direction="photoelectrons"))
    bad = Question("tmp_bad_evidence", "harmonic_state", "test", answer=lambda *a: {"value": 0.0}, routes=("x",), evidence=("no_such_record",))
    with pytest.raises(ValueError):
        evidence_of(bad)


def test_ask_rejects_what_it_cannot_answer():
    sc = _sc()
    with pytest.raises(ValueError):
        ask("no_such_question", sc)
    with pytest.raises(ValueError):
        ask("ensemble_cutoff", sc, colour="red")
    with pytest.raises(ValueError):
        ask("ensemble_cutoff", sc, route="positive-p")
    with pytest.raises(QuestionNotApplicable):
        ask("ensemble_cutoff", sc.with_(medium=MediumSpec("gas_jet", {"pressure_mbar": 10, "length_mm": 1, "waist_um": 50})))
    with pytest.raises(QuestionNotApplicable):
        ask("ensemble_cutoff", sc.with_(detector=DetectorSpec("homodyne")))
    with pytest.raises(TypeError):
        ask("ensemble_cutoff", {"not": "a scenario"})
    q = register_question(Question("tmp_needs_input", "harmonic_state", "test", answer=lambda sc, v, r, m: {"value": float(v["k"])},
                                   routes=("only",), models=("atom/tdse3d",), inputs={"k": Param(int)},
                                   requires=(requirement("always", lambda sc: True, ""),)), replace=True)
    try:
        with pytest.raises(QuestionNotApplicable):
            ask("tmp_needs_input", sc, k=1)                                     # the model is not allowed
        sc3 = Scenario(sc.driver, TargetSpec("atom", "H", "tdse3d"))
        with pytest.raises(ValueError):
            ask("tmp_needs_input", sc3)                                        # missing required input
        a = ask("tmp_needs_input", sc3, k=3)
        assert a.value == 3.0 and a.route == "only" and a.validity.verdict == "valid"
        with pytest.raises(ValueError):
            ask("tmp_needs_input", sc3, k=3, certify=True)                     # no certifier
    finally:
        _QUESTIONS.pop(q.name, None)


def test_ensemble_cutoff_answer_is_complete_and_reproducible():
    sc = _sc()
    a = ask("ensemble_cutoff", sc, **FAST)
    assert isinstance(a, Answer) and a.units == "harmonic order" and np.isfinite(a.value)
    kinds = {c.kind for c in a.uncertainty.contributions}
    assert kinds == {"statistical", "definition"}
    assert a.validity.verdict == "valid" and a.extra["end_status"] == "ok" and a.value == a.extra["ideal_end"]
    assert a.scenario_fingerprint == sc.fingerprint() and a.provenance["scenario"] == sc.fingerprint()
    assert a.provenance["route"] == "ensemble-intensity" and a.provenance["sampling_history"][-1][1] == "ok"
    assert a.extra["extension_over_coherent"] > 0 and a.extra["coherent_end"] < a.value
    lo, hi = a.interval
    assert lo <= a.value <= hi
    b = ask("ensemble_cutoff", sc, **FAST)                                     # same seed: the same answer
    assert b.value == a.value and b.extra["interval"] == a.extra["interval"]
    json.dumps(a.to_dict())                                                    # serializable


def test_detector_floor_and_readable_thresholds():
    sc = _sc()
    shallow = ask("ensemble_cutoff", sc.with_(detector=DetectorSpec("spectrometer", {"dynamic_range_db": 20.0})), **FAST)
    assert shallow.extra["end_status"] == "detector-limited" and shallow.validity.verdict == "marginal"
    assert not any(c.kind == "definition" for c in shallow.uncertainty.contributions)
    # 30 dB of range reads the -25 dB end since the end measure's moving average is shortened at the ends of the range
    mid = ask("ensemble_cutoff", sc.with_(detector=DetectorSpec("spectrometer", {"dynamic_range_db": 30.0})), **FAST)
    assert mid.extra["end_status"] == "ok" and mid.value == mid.extra["ideal_end"]
    deep = ask("ensemble_cutoff", sc.with_(detector=DetectorSpec("spectrometer", {"dynamic_range_db": 60.0, "resolution_orders": 0.5})), **FAST)
    assert deep.extra["end_status"] == "ok" and deep.validity.verdict == "valid"
    assert abs(deep.value - deep.extra["ideal_end"]) < 2.0
    notes = [c.note for c in deep.uncertainty.contributions if c.kind == "definition"]
    unread = [k for k, st in deep.extra["threshold_status"].items() if st != "ok"]
    assert all(("not readable" in n) == bool(unread) for n in notes)


def test_certification_and_route_choice():
    a = ask("ensemble_cutoff", _sc(), certify=True, **FAST)
    cert, shots = a.certificates                                               # time sampling, then the shots (seeds)
    p = a.provenance["pts_per_cycle"]
    assert cert.parameter == "pts_per_cycle" and cert.schedule[0] == p and len(cert.observable) >= 2
    assert shots.parameter == "n_samples" and shots.schedule == (32, 64) and "4 seeds" in shots.note
    assert any(c.kind == "numerical" for c in a.uncertainty.contributions) and "certified" in a.validity.diagnostics
    m = ask("ensemble_cutoff", _sc(n_modes=3), n_samples=16, pts_per_cycle=200)
    assert m.route == "ensemble-trajectory" and "temporal modes" in m.provenance["route_reason"]
    forced = ask("ensemble_cutoff", _sc(), route="ensemble-trajectory", n_samples=16, pts_per_cycle=200)
    assert forced.route == "ensemble-trajectory" and forced.provenance["route_reason"] == "requested"
