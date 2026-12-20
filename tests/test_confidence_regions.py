"""Blume-Kohout 2012: likelihood-ratio confidence regions for tomography."""
import numpy as np

from ultrafastq.expdata import (
    ccdf_bound,
    ccdf_bound_asymptote,
    chi2_threshold,
    coverage_simulation,
    degrees_of_freedom,
    ellipsoid_leakage,
    likelihood_ratio_region,
    log_likelihood,
    loglikelihood_ratio,
    mle_state,
    multinomial_deviance,
    pauli_povm,
    povm_probabilities,
    probability_ratio_statistic,
    robust_threshold,
    sample_qubit_states,
)

COUNTS = np.array([7, 13, 9, 11, 3, 17], float)          # the paper's Fig. 1 dataset


def test_povm_and_likelihood():
    E = pauli_povm()
    p = povm_probabilities(np.eye(2) / 2, E)
    assert abs(p.sum() - 1) < 1e-12 and np.allclose(p, 1 / 6)
    assert log_likelihood(COUNTS, np.eye(2) / 2, E) < 0
    assert degrees_of_freedom(2) == 3 and degrees_of_freedom(4) == 15
    assert degrees_of_freedom(2, n_observables=2) == 2


def test_mle_and_ratio():
    E = pauli_povm()
    m = mle_state(COUNTS, E)
    assert np.all(m["eigenvalues"] > -1e-12) and abs(m["eigenvalues"].sum() - 1) < 1e-12
    assert abs(loglikelihood_ratio(m["rho"], COUNTS, E)) < 1e-9
    rho = np.eye(2, dtype=complex) / 2
    assert loglikelihood_ratio(rho, COUNTS, E) > 0
    assert abs(loglikelihood_ratio(rho, COUNTS, E) - multinomial_deviance(COUNTS, rho, E)) < 1e-9
    pr = probability_ratio_statistic(COUNTS, rho, E)
    assert abs(pr["log_ratio"] + 0.5 * loglikelihood_ratio(rho, COUNTS, E)) < 1e-9


def test_thresholds():
    for k in (3, 8, 15):
        assert robust_threshold(k, 0.9) > chi2_threshold(k, 0.9) > 0
        assert robust_threshold(k, 0.99) > robust_threshold(k, 0.9)
        assert abs(ccdf_bound(robust_threshold(k, 0.9), k) - 0.1) < 1e-8
    assert abs(chi2_threshold(3, 0.9) - 6.2514) < 1e-3
    r = [ccdf_bound(x, 3) / ccdf_bound_asymptote(x, 3) for x in (50.0, 200.0, 800.0)]
    assert all(b < a for a, b in zip(r, r[1:])) and abs(r[-1] - 3 * np.e / np.pi**2) < 0.05


def test_region_properties():
    E = pauli_povm()
    rob = likelihood_ratio_region(COUNTS, E, alpha=0.9, threshold="robust", n_samples=1500)
    chi = likelihood_ratio_region(COUNTS, E, alpha=0.9, threshold="chi2", n_samples=1500)
    assert rob["contains"](rob["mle"]) and chi["contains"](chi["mle"])
    assert rob["volume_fraction"] > chi["volume_fraction"] > 0
    assert np.all(np.linalg.norm(rob["bloch"][rob["inside"]], axis=1) <= 1 + 1e-12)   # only physical states
    more = likelihood_ratio_region(COUNTS * 8, E, alpha=0.9, threshold="robust", n_samples=1500)
    assert more["volume_fraction"] < rob["volume_fraction"] / 4
    v = sample_qubit_states(500, seed=3)
    assert np.all(np.linalg.norm(v, axis=1) <= 1)


def test_coverage():
    E = pauli_povm()
    c_chi = coverage_simulation(np.eye(2) / 2, E, shots=60, n_trials=400, alpha=0.9, threshold="chi2", seed=1)
    c_rob = coverage_simulation(np.eye(2) / 2, E, shots=60, n_trials=400, alpha=0.9, threshold="robust", seed=1)
    assert abs(c_chi["coverage"] - 0.9) < 0.05
    assert c_rob["coverage"] >= 0.9 and c_rob["coverage"] >= c_chi["coverage"]
    assert np.all(c_chi["lambda_samples"] >= -1e-9)


def test_ellipsoid_leaks_but_regions_do_not():
    boundary = 0.5 * (np.eye(2) + 0.9 * np.array([[1, 0], [0, -1]], complex))
    assert ellipsoid_leakage(boundary, 0.15, alpha=0.9)["unphysical_fraction"] > 0.3
    assert ellipsoid_leakage(np.eye(2) / 2, 0.15, alpha=0.9)["unphysical_fraction"] < 1e-6
