"""Witnesses of electron-light entanglement and their event budgets."""
import numpy as np
import pytest

from ultrafastq.strong_field.entanglement_witness import (
    coupled_covariance,
    driver_averaged_budget,
    epr_witness,
    event_budget,
    momentum_resolved_statistics,
    ppt_eigenvalue,
)


def test_coupled_state_is_pure_and_entangled_for_any_coupling():
    for kappa in (1e-4, 0.05, 0.3):
        C = coupled_covariance(kappa, 0.5, 1.0)
        Om = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]], float)
        sym = np.sort(np.abs(np.linalg.eigvals(1j * Om @ C)))
        assert np.allclose(sym, 0.5, atol=1e-12)                         # a pure Gaussian state
        assert ppt_eigenvalue(C) < 0.5
    assert abs(ppt_eigenvalue(coupled_covariance(0.0, 0.5, 1.0)) - 0.5) < 1e-12


@pytest.mark.parametrize("kappa,ne", [(1e-4, 1.0), (1e-4, 1e6), (0.2, 1.0)])
def test_epr_product_matches_its_closed_form(kappa, ne):
    r = epr_witness(kappa, 1.0, n_electrons=ne)
    assert abs(r["product"] / r["closed_form"] - 1) < 1e-12 and r["steering"]
    assert abs(r["relative_margin"] - (1 - 1 / (1 + 4 * kappa**2 * ne))) < 1e-12


def test_event_budget_against_monte_carlo():
    """The shot count of event_budget certifies at about k standard errors: Monte Carlo of the Gaussian estimates at that
    count finds the product below 1/4 in the fraction Phi(k) of the runs (k = 2: 97.7 %)."""
    rng = np.random.default_rng(5)
    kappa = 0.08
    r = epr_witness(kappa, 1.0)
    N = int(np.ceil(event_budget(r["product"], 2.0)))
    C = coupled_covariance(kappa, 0.5, 1.0)
    L = np.linalg.cholesky(C)
    hits = 0
    runs = 400
    for _ in range(runs):
        z = rng.normal(size=(N, 4)) @ L.T
        S = np.cov(z.T)
        W = (S[1, 1] - S[1, 3] ** 2 / S[3, 3]) * (S[0, 0] - S[0, 2] ** 2 / S[2, 2])
        hits += W < 0.25
    assert 0.93 < hits / runs < 1.0


def test_momentum_resolved_coincidences_witness_nothing():
    p = np.linspace(-2, 2, 9)
    c = np.exp(-p**2 / 2) * np.exp(0.4j * p)
    x = np.linspace(-8, 8, 801)
    r = momentum_resolved_statistics(p, c, 0.3, x)
    assert r["max_difference_momentum"] < 1e-14 and abs(r["normalization"] - 1) < 1e-9
    assert r["max_difference_superposition"] > 1e-3                      # the coherence shows only with a non-commuting observable


def test_bsv_needs_fewer_shots_than_a_coherent_driver():
    def eta(I):
        return 1.0 - np.exp(-(np.asarray(I, float) / 3e14) ** 6)
    b = driver_averaged_budget(eta, kappa=1e-4, sigma_p=1.0, n_atoms=1e9, mean_intensity_wcm2=1.5e14)
    assert b["bsv_mean_electrons"] > b["coherent_electrons"] and b["bsv_shots"] < b["coherent_shots"]
    one = event_budget(epr_witness(1e-4, 1.0)["product"])
    assert one > 1e15                                                    # one electron: unattainable
