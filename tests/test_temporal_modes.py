"""Temporal modes and the quantum pulse gate."""

import numpy as np
import pytest

from ultrafastq.modes import (
    QuantumPulseGate,
    hermite_gauss_modes,
    multi_output_qpg,
    overlap_matrix,
    selectivity_vs_gate_width,
    temporal_schmidt_modes,
)
from ultrafastq.numerics import quadrature
from ultrafastq.povm import from_homodyne
from ultrafastq.states import GaussianState


@pytest.fixture(scope="module")
def family():
    t = np.linspace(-8.0, 8.0, 1601)
    return t, quadrature.weights(t), hermite_gauss_modes(t, 0.0, 1.0, 7)


def test_hermite_gauss_modes_are_orthonormal_and_labelled(family):
    t, w, fam = family
    assert np.allclose(overlap_matrix(fam, fam, weights=w), np.eye(7), atol=1e-12)
    assert fam[3].carrier == "time" and fam[3].basis == "hermite_gauss" and fam[3].label == 3 and fam[3].width == 1.0
    assert hermite_gauss_modes(t, 0.0, 1.0, 2, carrier="frequency")[0].carrier == "frequency"


def test_matched_gate_is_selective_and_mismatch_is_not(family):
    t, w, fam = family
    gate = QuantumPulseGate(fam[0], 1.0, w)
    eta = gate.efficiencies(fam)
    assert np.isclose(eta[0], 1.0) and np.all(eta[1:] < 1e-12) and np.isclose(gate.selectivity(fam), 1.0)
    mo = multi_output_qpg(fam, fam, weights=w)
    assert np.allclose(mo["efficiency_matrix"], np.eye(7), atol=1e-12) and np.isclose(mo["mean_selectivity"], 1.0)
    sv = selectivity_vs_gate_width(fam[0], t, [0.5, 0.8, 1.0, 1.3, 2.0], 7)
    assert np.argmax(sv["selectivity"]) == 2 and sv["selectivity"][0] < 0.9 and np.isclose(sv["selectivity"][0], sv["selectivity"][-1], atol=1e-6)
    half = QuantumPulseGate(fam[0], 0.4, w)
    assert np.isclose(half.efficiencies(fam)[0], 0.4) and "single_conversion" in half.capability().flags


def test_qpg_povm_follows_the_mode_filter_law(family):
    t, w, fam = family
    st = GaussianState.squeezed_vacuum(0.6)
    povm = QuantumPulseGate(fam[0], 1.0, w).povm(fam, from_homodyne(0.0, modes=(fam[0],)))
    g = povm.outcomes.grid
    p = povm.probability(st)
    assert np.isclose(np.sum(p * g**2) / p.sum(), np.exp(-1.2) / 2, atol=1e-4) and povm.meta["selectivity"] == pytest.approx(1.0)
    mis = QuantumPulseGate(hermite_gauss_modes(t, 0.0, 2.0, 1)[0], 1.0, w)
    eta = mis.efficiencies(fam)[0]
    pm = mis.povm(fam, from_homodyne(0.0, modes=(fam[0],))).probability(st)
    assert np.isclose(np.sum(pm * g**2) / pm.sum(), eta * np.exp(-1.2) / 2 + (1 - eta) / 2, atol=1e-4)


def test_temporal_schmidt_modes_from_a_jsa():
    x = np.linspace(-6.0, 6.0, 401)
    X, Y = np.meshgrid(x, x, indexing="ij")
    jsa = np.exp(-(X + Y) ** 2 / 4) * np.exp(-(X - Y) ** 2 / (4 * 0.25**2))
    res = temporal_schmidt_modes(jsa, x, x, 4)
    w = quadrature.weights(x)
    assert np.isclose(res.K, 2.125, atol=1e-3) and len(res.modes) == 4 and res.modes[0].basis == "schmidt"
    assert np.isclose(np.sum(w * np.abs(res.modes[0].meta["function"]) ** 2), 1.0)
    assert abs(overlap_matrix(res.modes[:1], res.modes[1:2], weights=w)[0, 0]) < 1e-8      # Schmidt modes are orthogonal
