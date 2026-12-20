"""Mode algebra: overlaps, basis changes, carrier-polymorphic Schmidt, mode-selective measurement."""

import numpy as np
import pytest

from ultrafastq.bsv_source import schmidt_spectrum
from ultrafastq.capability import ConventionMismatch
from ultrafastq.conventions import omega
from ultrafastq.expdesign import schmidt_mode_decomposition
from ultrafastq.gaussian_multimode import MultimodeGaussianState, two_mode_squeezer_symplectic
from ultrafastq.modes import (
    Mode,
    basis_change,
    harmonic_spec,
    mode_filter,
    mode_selective_povm,
    overlap_matrix,
    schmidt,
    supermodes,
    unitary_to_symplectic,
)
from ultrafastq.povm import from_homodyne
from ultrafastq.states import GaussianState


def _double_gaussian(sp, spm, n=801):
    x = np.linspace(-8.0, 8.0, n)
    X, Y = np.meshgrid(x, x, indexing="ij")
    return np.exp(-(X + Y) ** 2 / (4 * sp**2)) * np.exp(-(X - Y) ** 2 / (4 * spm**2))


def test_one_schmidt_routine_two_conventions():
    res = schmidt(_double_gaussian(1.0, 0.25), "frequency", n_modes=8)
    ref = schmidt_spectrum(1.0, 1.0, 0.25)
    assert np.allclose(res.weights[:6], ref["lambdas"][:6], atol=1e-12) and np.isclose(res.K, ref["schmidt_K"], atol=1e-9)
    assert res.convention == "amplitude" and res.modes[0].carrier == "frequency" and res.modes[0].basis == "schmidt"
    rng = np.random.default_rng(1)
    A = rng.normal(size=(7, 3))
    C = A @ A.T + 0.05 * np.eye(7)
    sm = supermodes(C, "space")
    assert np.isclose(sm.K, schmidt_mode_decomposition(C)["schmidt_number"], atol=1e-12) and sm.convention == "intensity"
    assert sm.modes[0].carrier == "space"
    with pytest.raises(ValueError):
        schmidt(C, "frequency", convention="magic")


def test_schmidt_is_carrier_blind_and_truncation_renormalizes():
    k = _double_gaussian(1.0, 0.5, 401)
    a, b = schmidt(k, "oam", n_modes=5), schmidt(k, "atom", n_modes=5)
    assert np.allclose(a.weights, b.weights) and a.K == b.K
    t = a.truncated(2)
    assert np.isclose(t.weights.sum(), 1.0) and len(t.modes) == 2


def test_basis_change_is_symplectic_and_preserves_invariants():
    U = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2)
    S = unitary_to_symplectic(U)
    assert np.allclose(S @ omega(2) @ S.T, omega(2))
    st = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, 0.6))
    st.modes = harmonic_spec(0.057, [3, 5])
    out = basis_change(st, U, "sum_diff", labels=["+", "-"])
    assert np.isclose(out.purity, st.purity) and st.log_negativity([0]) > 1.7
    assert out.modes[0].basis == "sum_diff" and out.modes[0].label == "+"
    # the 50:50 transformation is not local: the sum/difference modes of a two-mode squeezed vacuum are two
    # independent single-mode squeezers, so the entanglement across the new cut vanishes
    assert out.log_negativity([0]) < 1e-12
    assert np.isclose(np.linalg.eigvalsh(out.reduced_single(0).cov).min(), np.exp(-1.2) / 2)
    with pytest.raises(ValueError):
        basis_change(st, np.array([[1.0, 1.0], [0.0, 1.0]]), "bad")


def test_overlap_matrix_from_functions_and_from_labels():
    x = np.linspace(-5, 5, 2001)
    w = np.gradient(x)
    u0 = np.exp(-x**2 / 2)
    u1 = x * np.exp(-x**2 / 2)
    a = (Mode("time", 0, meta={"function": u0}), Mode("time", 1, meta={"function": u1}))
    O = overlap_matrix(a, a, weights=w)
    assert np.allclose(O, np.eye(2), atol=1e-8)
    shifted = (Mode("time", 0, meta={"function": np.exp(-(x - 0.7) ** 2 / 2)}),)
    assert 0 < abs(overlap_matrix(shifted, a[:1], weights=w)[0, 0]) < 1
    assert np.allclose(overlap_matrix(harmonic_spec(0.1, [1, 3]), harmonic_spec(0.1, [1, 3])), np.eye(2))


def test_mode_filter_is_loss_and_selective_measurement_checks_specs():
    assert np.allclose(mode_filter(1.0).X, np.eye(2)) and np.allclose(mode_filter(1.0).Y, 0.0)
    st = GaussianState.squeezed_vacuum(0.6)
    mismatched = mode_filter(0.7).on(st)
    assert np.isclose(np.linalg.eigvalsh(mismatched.cov).min(), 0.7 * np.exp(-1.2) / 2 + 0.3 * 0.5)
    with pytest.raises(ValueError):
        mode_filter(1.3)
    target = Mode("time", 0, basis="temporal")
    base = from_homodyne(0.0, modes=(target,))
    qpg = mode_selective_povm(target, 0.8, base=base)
    assert qpg.meta["selectivity"] == 0.8 and qpg.pre[0].name == "mode_filter"
    p = qpg.probability(st)
    grid = qpg.outcomes.grid
    var = np.sum(p * grid**2) / np.sum(p)
    assert np.isclose(var, 0.8 * np.exp(-1.2) / 2 + 0.2 * 0.5, atol=1e-4)
    with pytest.raises(ConventionMismatch):
        mode_selective_povm(Mode("time", 1, basis="temporal"), 0.8, base=base)
