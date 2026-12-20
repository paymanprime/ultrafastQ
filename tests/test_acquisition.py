"""The acquisition registry, the collaboration offers (generated, not sent), the deposit template and the contributor
guide."""
from pathlib import Path

import pytest

from ultrafastq.benchmarks import acquisition as A

DOCS = Path(__file__).resolve().parents[1] / "docs"


def test_the_registry_is_consistent_with_the_library():
    from ultrafastq.benchmarks import list_benchmarks
    from ultrafastq.benchmarks.watchlist import WATCHLIST
    from ultrafastq.expdata.uqdata import list_datasets
    from ultrafastq.questions import list_questions
    from ultrafastq.scenario import list_presets
    keys = [t.key for t in A.TARGETS]
    assert len(keys) == len(set(keys))
    shipped = set(list_datasets())
    for t in A.TARGETS:
        assert t.status in A.STATUSES and t.priority in A.PRIORITIES and t.routes and set(t.routes) <= set(A.ROUTES), t.key
        assert (t.status == "in the library") == (t.key in shipped), t.key        # in the library exactly when the dataset ships
    records, presets = set(list_benchmarks()), {p["name"] for p in list_presets()}
    from ultrafastq.benchmarks.evidence_gates import PREDICTION_DIRECTIONS
    questions = {q["name"] for q in list_questions(with_evidence=False)} | set(PREDICTION_DIRECTIONS)
    watch = {w.key for w in WATCHLIST}
    for t in A.TARGETS:
        assert set(t.records) <= records and set(t.presets) <= presets and set(t.questions) <= questions and set(t.watch) <= watch, t.key
    awaited = {d for w in WATCHLIST for d in w.datasets}
    assert awaited <= set(keys), "every dataset the watch-list awaits is an acquisition target"
    for w in WATCHLIST:                                   # and the target names the item it would promote
        for d in w.datasets:
            assert w.key in next(t for t in A.TARGETS if t.key == d).watch


def test_every_offer_is_generated_and_none_is_sent():
    offers = [t for t in A.TARGETS if {"request", "announce"} & set(t.routes)]
    assert len(offers) >= 8
    for t in offers:
        o = A.offer_package(t.key)
        assert o["status"] == "generated, not sent" and o["terms"] and o["deposit"]["experiment.json"]["reference"]["key"] == t.key
        for s in o["scenario"]:                           # what the group would supply: the fields its paper does not state
            assert all(v.startswith(("unstated", "assumption")) for v in s["fields_to_supply"].values())
    with pytest.raises(ValueError):
        A.offer_package("molecular_minima_chiral")       # a model from published parameters: nothing to request
    own = A.offer_package("heimerl2025")                   # the deposit cites the experiment itself, never a related paper
    assert own["record_is_target"] and own["deposit"]["experiment.json"]["reference"]["doi"] == own["record"]["doi"]
    new = A.offer_package("conditioned_harmonic_covariance")   # an experiment not yet done: its related record is sloan2025
    assert not new["record_is_target"] and new["deposit"]["experiment.json"]["reference"]["doi"] == A.TO_FILL


def test_the_offers_carry_the_predictions_of_their_apparatus():
    o = A.offer_package("lemieux2025")                     # BSV-driven harmonics: the harmonic-state predictions apply
    assert o["predictions"] and all(p["question"] == "harmonic_statistics" and p["scenario"] for p in o["predictions"])
    assert o["pipeline"]["protocol_template"]["statistic"].startswith("chi2 of g(n)")
    t = A.offer_package("theidel2024")                     # a classically driven film: none registered for it yet
    assert not t["predictions"] and t["scenario"][0]["preset"] == "theidel2024" and "medium" in t["scenario"][0]["fields_to_supply"]


def test_the_deposit_template_marks_every_field_to_fill():
    t = A.deposit_template("example2026", "Example et al. 2026", "10.0000/example")
    assert t["experiment.json"]["reference"] == {"key": "example2026", "doi": "10.0000/example", "citation": "Example et al. 2026"}
    assert "group" in A._fill_paths(t["experiment.json"]) and "licence" in A._fill_paths(t["licence.json"])


def test_the_documents_are_current():
    assert (DOCS / "acquisition.md").read_text(encoding="utf-8") == A.acquisition_markdown(), \
        "regenerate docs/acquisition.md (benchmarks.acquisition.acquisition_markdown)"
    for t in A.TARGETS:
        if {"request", "announce"} & set(t.routes):
            assert (DOCS / "offers" / f"{t.key}.md").read_text(encoding="utf-8") == A.offer_markdown(t.key), \
                f"regenerate docs/offers/{t.key}.md (benchmarks.acquisition.write_offers)"
    assert "deposit_template" in (DOCS / "contributing_data.md").read_text(encoding="utf-8")


def test_the_targets_enter_the_evidence_graph(validation_suite):
    from ultrafastq.benchmarks.evidence import build_graph
    g = build_graph(validation_suite)
    assert g.nodes["target:rasputnyi2024"]["status"] == "in the library"
    assert "dataset:rasputnyi2024" in g.out("target:rasputnyi2024", "data")
    assert "watch:attosecond_entangled_xuv" in g.out("target:conditioned_harmonic_covariance", "promotes")
    assert "record:theidel2024" in g.out("target:theidel2024", "serves")
