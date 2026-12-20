"""Exact Fock-space route: conditional displacement, classical limit,
joint driver-harmonic distribution and the ensemble validity edge."""

import copy

import numpy as np
import pytest

from ultrafastq.media import GasJet
from ultrafastq.qhhg import (
    driver_fock_vector,
    ensemble_joint_distribution,
    fluctuation_hhg,
    fock_sfa_state,
    husimi_validity_report,
    joint_photon_electron_distribution,
    response_derivatives,
)
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

W = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1.0e14)


@pytest.fixture(scope="module")
def deriv():
    return response_derivatives(GasJet(0.5), E0, W, (3, 5), n_cycles=4, pts_per_cycle=80)


def test_driver_states_are_normalized_and_have_the_right_moments():
    for kind, nbar in (("coherent", 25.0), ("fock", 7.0), ("squeezed_coherent", 25.0)):
        d = driver_fock_vector(kind, nbar, n_max=120, squeezing=0.4)
        assert np.isclose(np.linalg.norm(d["psi"]), 1.0)
        n = np.arange(len(d["psi"]))
        if kind == "coherent":
            assert np.isclose(np.sum(np.abs(d["psi"]) ** 2 * n), nbar, rtol=1e-6)
            assert np.isclose(np.sum(np.abs(d["psi"]) ** 2 * n**2) - nbar**2, nbar, rtol=1e-5)   # Poissonian
        if kind == "fock":
            assert np.isclose(np.sum(np.abs(d["psi"]) ** 2 * n), 7.0)
    th = driver_fock_vector("thermal", 5.0, n_max=200)
    assert not th["pure"] and np.isclose(th["probabilities"].sum(), 1.0, rtol=1e-6)
    with pytest.raises(ValueError):
        driver_fock_vector("nope")


def test_classical_limit_and_product_state_identity(deriv):
    g = 1.0 / abs(deriv["alpha0"][0])
    dev, q = [], []
    for nbar in (25.0, 100.0, 400.0):
        s = fock_sfa_state(deriv, driver_fock_vector("coherent", nbar, n_max=int(2.5 * nbar)), 0, coupling=g)
        dev.append(abs(s["photons"] - 1.0))
        q.append(s["mandel_q"])
        assert s["truncation_residual"] < 1e-8
    assert np.all(np.diff(dev) < 0) and dev[-1] < 0.02                      # -> classical amplitude
    assert np.all(np.diff(q) < 0) and q[-1] < 0.05                          # -> coherent statistics
    d0 = copy.deepcopy(deriv)
    d0["d1"] = np.zeros_like(deriv["d1"])
    d0["d2"] = np.zeros_like(deriv["d2"])
    s0 = fock_sfa_state(d0, driver_fock_vector("coherent", 25.0, n_max=80), 0, coupling=g)
    assert abs(s0["mutual_information_bits"]) < 1e-9 and abs(s0["mandel_q"]) < 1e-6
    assert np.isclose(s0["photons"], 1.0, atol=1e-9)                        # exact product state
    with pytest.raises(ValueError):
        fock_sfa_state(deriv, driver_fock_vector("thermal", 5.0, n_max=60), 0)


def test_joint_distribution_and_validity_edge(deriv):
    g = 1.0 / abs(deriv["alpha0"][0])
    drv = driver_fock_vector("coherent", 25.0, n_max=140)
    j = joint_photon_electron_distribution(deriv, drv, 0, coupling=g)
    P = j["joint_distribution"]
    assert np.isclose(P.sum(), 1.0) and P.shape[0] == 141
    assert np.isclose(P.sum(axis=1).sum(), 1.0) and j["correlation"] != 0.0
    assert j["mutual_information_bits"] > 0
    en = ensemble_joint_distribution(deriv, drv, 0, coupling=g, rng=np.random.default_rng(0))
    assert np.isclose(en["joint_distribution"].sum(), 1.0) and en["sampling"] == "wigner"


def test_the_ensemble_picture_depends_on_the_ordering_of_its_samples(deriv):
    """For a response in the amplitude quadrature, Wigner samples give the traced harmonic numbers of the exact
    route (the Wigner marginal of a quadrature is its distribution) and, with the symmetrically ordered photon number
    of each sample, a driver of the coherent state's variance, the mutual information and the joint distribution;
    Husimi samples carry one vacuum term too many (photon number + c/nbar, twice the driver's variance and twice the
    mutual information); the P function of a coherent driver is a point (- c/nbar, no correlation)."""
    g = 1.0 / abs(deriv["alpha0"][0])
    reps = {nb: husimi_validity_report(deriv, driver_fock_vector("coherent", nb, n_max=int(nb + 12 * np.sqrt(nb) + 40)), 0,
                                       coupling=g, n_samples=20000) for nb in (25.0, 100.0)}
    for nb, rep in reps.items():
        e = rep["ensembles"]
        assert abs(e["wigner"]["traced_deviation"]) < 1e-3 and abs(e["wigner"]["mandel_deviation"]) < 5e-3
        assert abs(e["wigner"]["driver_variance"] / rep["driver_variance_exact"] - 1) < 0.02
        assert abs(e["husimi"]["driver_variance"] / nb - 2.0) < 0.05 and abs(e["p"]["driver_variance"] / nb - 1.0) < 1e-6
        assert abs(e["wigner"]["mutual_information_bits"] / rep["mutual_information_exact"] - 1) < 0.04
        assert 1.6 < e["husimi"]["mutual_information_bits"] / rep["mutual_information_exact"] < 2.1
        assert abs(e["p"]["mutual_information_bits"]) < 1e-9 and abs(e["p"]["photons"] - 1.0) < 1e-9
        assert e["wigner"]["joint_disagreement"] < 0.03 < 0.15 < e["husimi"]["joint_disagreement"]
        assert rep["sampling"] == "wigner" and rep["traced_agree"] and rep["joint_disagreement"] == e["wigner"]["joint_disagreement"]
    c = [reps[nb]["ensembles"]["husimi"]["traced_deviation"] * nb for nb in reps]
    assert 3.5 < c[0] < 4.6 and abs(c[1] / c[0] - 1) < 0.15                  # one vacuum term too many: + c/nbar
    c = [reps[nb]["ensembles"]["p"]["traced_deviation"] * nb for nb in reps]
    assert -4.6 < c[0] < -3.5 and abs(c[1] / c[0] - 1) < 0.15                # none: - c/nbar
    assert reps[100.0]["ensembles"]["wigner"]["joint_disagreement"] < 0.5 * reps[25.0]["ensembles"]["wigner"]["joint_disagreement"]
    drv = driver_fock_vector("coherent", 25.0, n_max=140)
    mc = ensemble_joint_distribution(deriv, drv, 0, coupling=g, n_samples=4000, rng=np.random.default_rng(0), sampling="husimi")
    assert abs(mc["photons"] / reps[25.0]["ensembles"]["husimi"]["photons"] - 1) < 0.05      # random draws, the same law
    with pytest.raises(ValueError):
        ensemble_joint_distribution(deriv, drv, 0, coupling=g, sampling="glauber")
    with pytest.raises(ValueError):
        ensemble_joint_distribution(deriv, driver_fock_vector("squeezed_coherent", 25.0, n_max=140, squeezing=0.3), 0, coupling=g)


def test_route_is_exposed_and_yield_follows_the_quadrature_variance(deriv):
    g = 1.0 / abs(deriv["alpha0"][0])
    out = fluctuation_hhg(GasJet(0.5), None, W, (3, 5), route="fock_exact", E0=E0, coupling=g,
                          nbar=25.0, n_max=140, n_cycles=4, pts_per_cycle=80)
    assert out["route"] == "fock_exact" and len(out["spectrum"]) == 2 and out["truncation_residual"] < 1e-8
    assert np.all(out["mandel_q"] >= 0) and np.all(out["mutual_information_bits"] >= 0)
    var, ph = [], []
    for r in (0.6, 0.0, -0.6):
        st = driver_fock_vector("squeezed_coherent", 25.0, n_max=140, squeezing=r) if r else driver_fock_vector("coherent", 25.0, n_max=140)
        s = fock_sfa_state(deriv, st, 0, coupling=g)
        var.append(s["quadrature_variance"])
        ph.append(s["photons"])
    assert np.all(np.diff(var) > 0) and np.all(np.diff(ph) > 0)
    with pytest.raises(ValueError):
        fluctuation_hhg(GasJet(0.5), None, W, (3,), route="nope", E0=E0)
