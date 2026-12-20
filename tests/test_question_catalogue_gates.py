"""The questions of the directions, the question catalogue, the evidence gates, superseded predictions."""
import math

import numpy as np
import pytest

from ultrafastq.benchmarks.evidence_gates import (
    evidence_gate_markdown,
    evidence_gate_report,
    question_catalogue_markdown,
)
from ultrafastq.questions import ask, list_questions
from ultrafastq.scenario import DriverSpec, Scenario, TargetSpec


def test_every_direction_has_a_question():
    assert {q["direction"] for q in list_questions(with_evidence=False)} >= {"harmonic_state", "driver_back_action", "photoelectrons", "solids", "molecules", "collective", "metrology"}


def test_cheap_questions_reproduce_their_records():
    ar = Scenario(DriverSpec("bsv", 1.5e14, omega_au=0.057, n_cycles=8.0), TargetSpec("atom", "Ar"), conditions={"photons_per_pulse": 2e12})
    assert abs(ask("rabbitt_dressing_visibility", ar, mean_photons=1.0).value - 2 * math.sqrt(2) / 3) < 1e-12
    h2 = Scenario(DriverSpec("bsv", 2e14, omega_au=45.5634 / 780, n_cycles=8.0), TargetSpec("molecule", "H2+", "tdse3d", {"R_bohr": 2.0}),
                  conditions={"photons_per_pulse": 1e12})
    assert abs(ask("noise_induced_even_harmonics", h2).value / 2.494e-3 - 1) < 2e-3
    a = ask("attosecond_timing_jitter", ar, n_shots=24, certify=True)
    assert 80 < a.value < 150 and a.certificates and a.certificates[0].parameter == "n_shots"
    with pytest.raises(Exception):
        ask("noise_induced_even_harmonics", Scenario(DriverSpec("bsv", 2e14, omega_au=0.057), TargetSpec("molecule", "H2+", "tdse3d", {"R_bohr": 1.4}),
                                                     conditions={"photons_per_pulse": 1e12}))


def test_documents_are_current(validation_suite):
    from pathlib import Path
    docs = Path(__file__).resolve().parents[1] / "docs"
    assert (docs / "evidence_gates.md").read_text() == evidence_gate_markdown(validation_suite), "regenerate docs/evidence_gates.md"
    assert (docs / "question_catalogue.md").read_text() == question_catalogue_markdown(), "regenerate docs/question_catalogue.md"
    from ultrafastq.benchmarks.evidence_gates import CHECK_CLASSES_PATH, check_classes_json
    assert CHECK_CLASSES_PATH.read_text() == check_classes_json(validation_suite), "regenerate benchmarks/data/check_classes.json"
    rep = evidence_gate_report(validation_suite)
    assert set(rep) == {"harmonic_state", "driver_back_action", "photoelectrons", "solids", "molecules", "collective", "metrology"} and all(r["CF"] >= 3 for r in rep.values())


def test_superseded_predictions(tmp_path):
    from ultrafastq.benchmarks.predictions import PredictionRegistry, register_prediction
    reg = PredictionRegistry(tmp_path / "reg")
    sc = Scenario(DriverSpec("bsv", 1e14, omega_au=0.057), TargetSpec("atom", "Ar"), conditions={"photons_per_pulse": 1e12})
    a = register_prediction("macroscopic_harmonic_g2", sc, value=2.9, target_experiment="x", registry=reg, uncertified_reason="a test")
    with pytest.raises(ValueError):
        register_prediction("macroscopic_harmonic_g2", sc, value=3.7, target_experiment="x", registry=reg, supersedes={"id": a["id"]},
                            uncertified_reason="a test")
    b = register_prediction("macroscopic_harmonic_g2", sc, value=3.7, target_experiment="x", registry=reg,
                            supersedes={"id": a["id"][:8], "reason": "unconverged quadrature"}, uncertified_reason="a test")
    assert b["registration"]["supersedes"]["id"] == a["id"] and len(reg.entries()) == 2
    assert np.isclose(reg.get(a["id"])["registration"]["value"], 2.9)          # the superseded entry is unchanged


def test_collective_laws_share_one_cumulant_path():
    from ultrafastq.hhg_click_statistics.antibunching import diluted_g2
    from ultrafastq.sources.collective import pairwise_intensity_statistics
    from ultrafastq.theory.correlated_emitters import correlated_emitter_g2
    for g1 in (0.4, 1.0, 2.0, 3.7):
        Ns = np.array([1.0, 2.0, 7.0, 50.0])
        assert np.array_equal(diluted_g2(g1, Ns)["g2"], 1.0 + (g1 - 1.0) / Ns)            # the closed form, bit for bit
        for N in (1, 3, 20):
            for c in (0.0, 0.3, 1.0):
                old = 1.0 + (g1 - 1.0) * ((1.0 + (N - 1) * c) / N)
                assert correlated_emitter_g2(g1, N, c)["g2"] == old == pairwise_intensity_statistics(g1, N, c)["g2"]


def test_photoelectron_yield_of_a_3d_medium_is_a_solid_angle_integral():
    from ultrafastq.qo_core.adapters import PhotoelectronResponse

    class Isotropic3D:                      # a stand-in 3D medium: dP/dE dOmega = f(E) at every angle
        def response(self, E0, omega, **kw):
            return {}

        def photoelectrons(self, resp, en, th):
            return np.outer(np.exp(-en), np.ones(th.size))
    en = np.linspace(0.0, 30.0, 3001)
    th = np.linspace(0.0, np.pi, 721)
    pr = PhotoelectronResponse(0.057, en, th, medium=Isotropic3D(), n_cycles=2)
    y = pr.response([lambda t: 0.01 * np.sin(0.057 * np.asarray(t))], ("photoelectron_yield",)).data["photoelectron_yield"][0]
    assert abs(y / (4 * np.pi * (1 - np.exp(-30.0))) - 1) < 1e-4


def test_threshold_split_quadrature_is_exact_for_the_share_beyond_a_threshold():
    from scipy.special import gammaincc

    from ultrafastq.ensembles.estimators import GammaIntensityLaw, threshold_split_nodes
    for x, p, M in ((0.2, 4.0, 1.0), (0.05, 6.0, 1.0), (0.1, 5.0, 4.0), (2.0, 3.0, 1.0)):
        law = GammaIntensityLaw(x, M)
        u, w, b = threshold_split_nodes(law, 1.0, 16, 16)
        S = u**p
        exact = gammaincc(law.shape + p, 1.0 / law.scale)          # the share of a signal ~ I^p beyond I = 1
        assert abs(w.sum() - 1) < 1e-12 and abs((w[b] @ S[b]) / (w @ S) / exact - 1) < 1e-4
