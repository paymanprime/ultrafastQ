"""Gonoskov, Hunecke & Grafe 2025: where the nonclassicality of harmonic light comes from."""
import numpy as np

from ultrafastq.qhhg import (
    action_coefficients,
    classify_response,
    emitter_scaling,
    independent_emitter_bunching,
    multi_emitter,
    phase_state,
    shear_symplectic,
    state_moments,
    wigner_from_wavefunction,
)
from ultrafastq.states import wigner_negativity


def test_vacuum_and_displacement():
    vac = state_moments(phase_state([0.0]))
    assert np.allclose(vac["covariance"], 0.5 * np.eye(2), atol=1e-3) and abs(vac["det_v"] - 0.25) < 1e-3
    coh = phase_state([0.0, 1.5])
    m, w = state_moments(coh), wigner_from_wavefunction(coh)
    assert abs(m["mean"][1] + 1.5) < 1e-3 and abs(m["mean"][0]) < 1e-9
    assert m["squeezing_db"] < 0.01 and w["negativity_volume"] < 1e-9 and abs(w["norm"] - 1) < 1e-3


def test_quadratic_phase_is_a_pure_shear():
    dbs = []
    for c2 in (0.5, 1.0, 2.0):
        st = phase_state([0, 0, c2])
        m = state_moments(st)
        V = shear_symplectic(c2) @ (0.5 * np.eye(2)) @ shear_symplectic(c2).T
        assert np.max(np.abs(m["covariance"] - V)) < 5e-3 and abs(m["det_v"] - 0.25) < 1e-3
        assert wigner_from_wavefunction(st)["negativity_volume"] < 1e-9      # still Gaussian
        dbs.append(m["squeezing_db"])
    assert all(b > a for a, b in zip(dbs, dbs[1:])) and dbs[-1] > 5


def test_cubic_phase_makes_negativity():
    negs = [wigner_from_wavefunction(phase_state([0, 0, 0, c3]))["negativity_volume"] for c3 in (0.5, 1.0, 2.0)]
    assert all(n > 0 for n in negs) and all(b > a for a, b in zip(negs, negs[1:]))
    w = wigner_from_wavefunction(phase_state([0, 0, 0, 1.5]))
    assert abs(w["integrated_absolute"] - (1 + 2 * w["negativity_volume"])) < 1e-3
    assert abs(wigner_negativity(w["W"].T, w["q"], w["p"]) - 2 * w["negativity_volume"]) < 2e-3


def test_classification_and_action():
    assert classify_response([0, 1.0])["kind"] == "coherent"
    assert classify_response([0, 0, 1.0])["kind"] == "squeezed" and classify_response([0, 0, 1.0])["gaussian"]
    assert classify_response([0, 0, 0, 1.0])["kind"] == "non_gaussian"
    assert classify_response([0.0])["kind"] == "coherent" and classify_response([0, 0, 0, 1.0])["highest_order"] == 3
    assert np.allclose(action_coefficients([1.0, 0.5]), [0.0, 1.0, 0.5])
    assert np.allclose(multi_emitter([0, 0, 1.0], 5), [0, 0, 5.0])


def test_emitter_scaling_both_ways():
    sc = emitter_scaling([0, 0, 0.3, 0.15], [1, 2, 4, 8])
    assert all(b > a for a, b in zip(sc["squeezing_db"], sc["squeezing_db"][1:]))
    assert sc["negativity_volume"][-1] > sc["negativity_volume"][0]
    assert all(b > a for a, b in zip(sc["mean_photons"], sc["mean_photons"][1:]))
    for n in (1, 2, 10, 100):
        b = independent_emitter_bunching(2.0, 1.0, n)
        assert abs(b["g2_minus_one"] * n - 2.0) < 1e-9 and b["mean_photons"] == n
