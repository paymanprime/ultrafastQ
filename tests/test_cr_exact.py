"""Exact region weight for qubits and a distribution-free coverage bound in any dimension."""
import warnings

import numpy as np

from ultrafastq.expdata.cr_confidence import (
    coverage_exact_qubit,
    coverage_mle_bound,
    exact_qubit_region,
    pauli_product_povm,
    polynomial_factor,
)


def test_exact_region_weight():
    r = exact_qubit_region([300, 100, 200, 200, 150, 250], epsilon=0.05, n_grid=81)
    assert 0.5 * r["eta"] <= 1 - r["weight"] <= r["eta"]
    assert r["laplace_tail_over_eta"] > 1.0


def test_published_factor_is_the_larger():
    from scipy.special import gammaln
    n, k = 55677, 15
    binom = gammaln(2 * n + k + 1) - gammaln(k + 1) - gammaln(2 * n + 1)
    assert polynomial_factor(n, 4) >= binom and polynomial_factor(n, 4) >= k * np.log(n + 1)


def test_coverage_small():
    warnings.filterwarnings("ignore")
    c = coverage_exact_qubit(np.array([[0.75, 0.25], [0.25, 0.25]]), shots=400, n_trials=5, n_grid=61)
    assert c["enlarged_coverage"] == 1.0
    bell = np.zeros((4, 4))
    bell[0, 0] = bell[0, 3] = bell[3, 0] = bell[3, 3] = 0.5
    b = coverage_mle_bound(bell, pauli_product_povm(2), shots=9000, n_trials=5)
    assert b["coverage_lower_bound"] == 1.0 and b["max_distance"] < b["delta"]
