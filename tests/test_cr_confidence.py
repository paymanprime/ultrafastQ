"""Christandl & Renner, PRL 109, 120403 (2012): confidence regions by enlargement."""
import numpy as np

from ultrafastq.expdata import (
    as_density_matrix,
    confidence_level,
    enlarge_qubit_region,
    enlargement,
    evaluation_cost,
    purified_distance,
    qubit_fidelity,
    shots_for_enlargement,
)
from ultrafastq.expdata.cr_confidence import coverage_simulation, fidelity

POVMS = [0.5 * np.array([[1, 0], [0, 0]], complex), 0.5 * np.array([[0, 0], [0, 1]], complex),
         0.25 * np.array([[1, 1], [1, 1]], complex), 0.25 * np.array([[1, -1], [-1, 1]], complex),
         0.25 * np.array([[1, -1j], [1j, 1]], complex), 0.25 * np.array([[1, 1j], [-1j, 1]], complex)]


def test_enlargement_and_cost():
    for n in (100, 1000, 10000):
        for d in (2, 3, 4):
            delta = enlargement(n, d, 0.05)
            assert abs(confidence_level(delta, n, d) - 0.95) < 1e-12
            assert delta > 0
    assert enlargement(100, 2, 0.05) > enlargement(10000, 2, 0.05)
    assert enlargement(1000, 4, 0.05) > enlargement(1000, 2, 0.05)
    assert abs(shots_for_enlargement(enlargement(5000, 2, 0.05), 2, 0.05) - 5000) < 1.0
    cost = evaluation_cost(3, 500)
    assert cost["parameters"] == 8 and abs(cost["log_polynomial_factor"] - 8 * np.log(501)) < 1e-9


def test_distances():
    rho = as_density_matrix(np.array([0.2, 0.1, 0.4]))
    sigma = as_density_matrix(np.array([0.1, 0.0, 0.5]))
    assert abs(purified_distance(rho, rho)) < 1e-6
    assert abs(qubit_fidelity(rho, sigma) - fidelity(rho, sigma)) < 1e-12
    assert 0 < purified_distance(rho, sigma) < 1
    assert abs(qubit_fidelity(rho, rho) - 1) < 1e-12


def test_coverage_and_region_growth():
    cov = coverage_simulation(as_density_matrix(np.array([0.0, 0.0, 0.9])), POVMS, shots=300, n_trials=30,
                              epsilon=0.05, n_states=200, seed=2)
    assert cov["enlarged_coverage"] >= cov["claimed_confidence"]
    assert 0 < cov["region_volume_fraction"] < 1
    grown = enlarge_qubit_region(np.array([[0.0, 0.0, 0.0]]), 0.3, n_candidates=400, seed=1)
    assert 0 < grown["fraction"] < 1 and grown["radius_after"] >= 0
