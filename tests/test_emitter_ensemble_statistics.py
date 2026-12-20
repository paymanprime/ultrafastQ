"""Bojer et al., Phys. Rev. A 112, L061701 (2025): photon statistics of independent driven two-level emitters."""
import numpy as np

from ultrafastq.qhhg import (
    g2_forward_from_moments,
    g2_independent_emitters,
    g2_many_body,
    g2_product_state,
    generalized_structure_factor,
)
from ultrafastq.qhhg.emitter_ensemble_statistics import (
    chain_phases,
    chain_superbunching,
    distinct_index_sum,
    structure_factor,
    two_level_steady_state,
)


def test_steady_state():
    ss = two_level_steady_state(0.4)
    assert abs(np.trace(ss["rho"]) - 1) < 1e-15 and np.all(np.linalg.eigvalsh(ss["rho"]) > -1e-15)
    assert abs(ss["n"] - 0.4 / 2.8) < 1e-15 and abs(abs(ss["beta"]) ** 2 - 0.4 / (2 * 1.96)) < 1e-15


def test_three_routes_agree():
    rng = np.random.default_rng(0)
    for n in (2, 3, 4):
        ph = rng.uniform(0, 2 * np.pi, n)
        s = float(rng.uniform(0.05, 2.0))
        ss = two_level_steady_state(s)
        a, b, c = g2_independent_emitters(s, ph), g2_product_state(ss["beta"], ss["n"], ph), g2_many_body(s, ph)
        assert abs(a - b) < 1e-10 and abs(a - c) < 1e-10
    assert abs(g2_independent_emitters(0.3, np.zeros(5)) - g2_forward_from_moments(0.3, 5)) < 1e-10


def test_limits():
    assert abs(g2_independent_emitters(0.7, np.zeros(1))) < 1e-12
    N, s = 40, 1e-3
    assert abs(g2_independent_emitters(s, chain_phases(N, 2 * np.pi / N)) - chain_superbunching(s, N)) < 1e-9
    ab = g2_independent_emitters(1e-6, chain_phases(N, 2 * np.pi / (N - 1)))
    assert abs(ab / (4e-6 * (2 * N - 2)) - 1) < 1e-4          # 4sN + 4s(N - 2) at |S| = 1; 8sN for large N
    assert abs(g2_independent_emitters(1e9, np.random.default_rng(1).uniform(0, 7, 30)) - (2 - 2 / 30)) < 1e-6
    assert abs(structure_factor(np.zeros(7)) - 7) < 1e-12


def test_generalized_structure_factor():
    ph = np.random.default_rng(2).uniform(0, 2 * np.pi, 5)
    for m in (1, 2, 3, 4):
        assert abs(generalized_structure_factor(ph, m) - distinct_index_sum(ph, m)) < 1e-10
    S1, S2 = structure_factor(ph, 1), structure_factor(ph, 2)
    assert abs(generalized_structure_factor(ph, 2) - (S1**2 - S2)) < 1e-12
