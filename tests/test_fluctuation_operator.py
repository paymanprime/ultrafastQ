"""Fluctuation-operator HHG engine: response derivatives, operator expansion,
correlations, ordering closed forms and the validity flag."""

import numpy as np
import pytest

from ultrafastq.media import GasJet
from ultrafastq.qhhg import (
    driver_covariance,
    fluctuation_hhg,
    harmonic_correlations,
    hhg_spectrum_fluctuation,
    ordering_comparison,
    response_derivatives,
)
from ultrafastq.states import GaussianState
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

W = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1.0e14)


@pytest.fixture(scope="module")
def deriv():
    return response_derivatives(GasJet(0.5), E0, W, (3, 5, 9), n_cycles=4, pts_per_cycle=80)


def test_derivatives_and_phase_gain(deriv):
    assert deriv["d2"].shape == (2, 2, 3) and np.allclose(deriv["d2"][0, 1], deriv["d2"][1, 0])
    # a driver phase δp advances the harmonic phase by q δp: ∂α_q/∂p = i q α_q
    ratio = deriv["d1"][1] / (1j * np.array([3, 5, 9]) * deriv["alpha0"])
    assert np.allclose(ratio[:2], 1.0, atol=0.05) and abs(ratio[2] - 1.0) < 0.5      # envelope effects grow with the order


def test_coherent_limit_and_vacuum_term(deriv):
    C = driver_covariance(GaussianState.coherent(100.0))
    assert np.isclose(C["nbar"], 1e4) and np.allclose(C["C"], 0.5 / 2e4 * np.eye(2))
    s = hhg_spectrum_fluctuation(deriv, C["C"])
    assert np.max(np.abs(s["spectrum"] / s["coherent_only"] - 1)) < 0.1 and s["valid"]      # vacuum term is a small correction
    s0 = hhg_spectrum_fluctuation(deriv, np.zeros((2, 2)))
    assert np.allclose(s0["spectrum"], s0["coherent_only"]) and np.allclose(s0["fluctuation_linear"], 0.0)


def test_inheritance_closed_form_and_ordering(deriv):
    C = np.diag([2e-4, 0.0])
    corr = harmonic_correlations(deriv, C, n_samples=100000, rng=np.random.default_rng(1))
    from ultrafastq.qhhg import inheritance_closed_form
    pred = inheritance_closed_form(deriv, 2e-4)
    assert np.allclose(corr["g2_intra"] - 1, pred - 1, rtol=0.15)                            # Isserlis closed form
    assert corr["g2_matrix"].shape == (3, 3) and np.all(corr["g2_harmonic_driver"] > 1)
    oc = ordering_comparison(10.0)
    assert np.isclose(oc["g2_exact"], 3.1) and np.isclose(oc["g2_husimi"], 32 / 11) and ordering_comparison(5.0, "thermal")["difference"] == 0.0
    with pytest.raises(ValueError):
        ordering_comparison(1.0, "nope")


def test_the_spectrum_and_its_estimate_add_up_to_the_exact_average_of_a_quadratic_amplitude():
    """For α = α₀ + α_i x_i + ½ α_ij x_i x_j with x ~ N(0, C), |α|² is a polynomial of degree four, which Gauss-Hermite
    quadrature with three nodes per variable integrates exactly: the first-order spectrum plus the mean of the squared
    second-order amplitude (the estimate of the neglected order) add up to it, and each part has its own order in C."""
    rng = np.random.default_rng(3)
    nq = 3
    a0 = rng.normal(size=nq) + 1j * rng.normal(size=nq)
    d1 = rng.normal(size=(2, nq)) + 1j * rng.normal(size=(2, nq))
    d2 = rng.normal(size=(2, 2, nq)) + 1j * rng.normal(size=(2, 2, nq))
    d2 = 0.5 * (d2 + d2.transpose(1, 0, 2))
    A = rng.normal(size=(2, 2))
    C = 0.3 * A @ A.T + 0.1 * np.eye(2)
    out = hhg_spectrum_fluctuation({"alpha0": a0, "d1": d1, "d2": d2, "orders": [1, 2, 3]}, C)
    z, w = np.polynomial.hermite_e.hermegauss(3)
    w = w / w.sum()
    L = np.linalg.cholesky(C)
    exact = np.zeros(nq)
    for zi, wi in zip(z, w):
        for zj, wj in zip(z, w):
            x = L @ np.array([zi, zj])
            al = a0 + x @ d1 + 0.5 * np.einsum("i,ijq,j->q", x, d2, x)
            exact += wi * wj * np.abs(al) ** 2
    assert np.allclose(out["spectrum"] + out["fluctuation_quadratic"], exact, rtol=1e-12, atol=0)
    assert np.allclose(out["spectrum"], out["mean_field_part"] + out["fluctuation_linear"]) and out["order"] == 1
    half = hhg_spectrum_fluctuation({"alpha0": a0, "d1": d1, "d2": d2, "orders": [1, 2, 3]}, 0.5 * C)
    assert np.allclose(half["spectrum"] - np.abs(a0) ** 2, 0.5 * (out["spectrum"] - np.abs(a0) ** 2), rtol=1e-12)   # linear in C
    assert np.allclose(half["fluctuation_quadratic"], 0.25 * out["fluctuation_quadratic"], rtol=1e-12)            # quadratic in C


class _Cubic:
    """A medium with an instantaneous cubic response: its third harmonic is A (1 + dq)^3 e^{3 i dp} for a flat field."""

    def response(self, E, omega, field_fn=None, n_cycles=6.0, pts_per_cycle=100, **kw):
        t = np.linspace(0, n_cycles * 2 * np.pi / omega, int(n_cycles * pts_per_cycle) + 1)
        return {"t": t, "dipole": field_fn(t) ** 3}


def test_the_spectrum_is_complete_to_first_order_in_the_covariance():
    """A cubic response has α_3 = A (1 + δq)^3 e^{3iδp}, whose Gaussian average is known: a phase fluctuation leaves
    the yield unchanged at any variance, and an amplitude fluctuation of variance v gives 1 + 15 v + 45 v^2 + 15 v^3.
    The expansion reproduces both to first order (its error is of second order, 45 v^2), and its estimate of the
    neglected order, 27 v^2 and (3/4) 81 u^2, has that size without being the missing term."""
    d = response_derivatives(_Cubic(), 0.05, 0.057, [3], n_cycles=40.0, pts_per_cycle=60)
    A2 = abs(d["alpha0"][0]) ** 2
    assert np.allclose(d["d1"][:, 0] / d["alpha0"][0], [3, 3j], atol=2e-2)
    for u in (0.005, 0.02, 0.066):                                           # phase noise: the yield does not change
        s = hhg_spectrum_fluctuation(d, np.diag([0.0, u]))
        assert abs(s["spectrum"][0] / A2 - 1.0) < 5e-3
        assert np.isclose(s["fluctuation_quadratic"][0] / A2, 0.75 * 81 * u * u, rtol=5e-2)
    errs = []
    for v in (0.0025, 0.005, 0.01):
        s = hhg_spectrum_fluctuation(d, np.diag([v, 0.0]))
        exact = 1 + 15 * v + 45 * v**2 + 15 * v**3
        assert np.isclose(s["spectrum"][0] / A2, 1 + 15 * v, rtol=2e-3)
        errs.append((exact - s["spectrum"][0] / A2) / v**2)
        assert np.isclose(s["fluctuation_quadratic"][0] / A2, 27 * v * v, rtol=5e-2)
        assert 0.3 < (s["fluctuation_quadratic"][0] / A2) / (exact - s["spectrum"][0] / A2) < 3.0
    assert abs(errs[0] - 45.0) < 6.0 and abs(errs[0] - errs[1]) < 3.0       # the error is the second order: 45 v^2
    big = hhg_spectrum_fluctuation(d, np.diag([0.0, 0.2]))                   # a phase spread of 0.45 rad
    assert not big["valid"] and big["expansion_ratio"] > 0.3 and hhg_spectrum_fluctuation(d, np.diag([0.0, 0.01]))["valid"]


def test_driver_covariance_refers_to_the_mean_field():
    """The relative fluctuations are those of the mean field: C = R Sigma R^T / (2 |alpha|^2) with the symmetric
    covariance (a coherent state has the vacuum term 1/(4 |alpha|^2)), not divided by the total photon number, in the
    frame of the mean amplitude; a state whose mean does not exceed its noise is refused."""
    r, a = 1.5, 3.0
    c = driver_covariance(GaussianState.squeezed_vacuum(r).displaced(a))
    assert np.isclose(c["nbar"], a * a) and np.isclose(c["nbar_total"], a * a + np.sinh(r) ** 2)
    assert np.isclose(c["C"][0, 0], 0.5 * np.exp(-2 * r) / (2 * a * a)) and np.isclose(c["C"][1, 1], 0.5 * np.exp(2 * r) / (2 * a * a))
    turned = driver_covariance(GaussianState.squeezed_vacuum(r).displaced(a * 1j))
    assert np.allclose(turned["C"], np.diag([0.5 * np.exp(2 * r), 0.5 * np.exp(-2 * r)]) / (2 * a * a))
    assert np.allclose(driver_covariance(GaussianState.coherent(100.0))["C"], np.eye(2) / 4e4)
    for state in (GaussianState.squeezed_vacuum(1.0), GaussianState.squeezed_vacuum(2.0).displaced(1.0)):
        with pytest.raises(ValueError, match="mean field"):
            driver_covariance(state)


def test_routes_and_validity_flag():
    st = GaussianState.squeezed_vacuum(1.0).displaced(10.0)                   # nbar = 100: large relative phase fluctuations
    ge = fluctuation_hhg(GasJet(0.5), st, W, (3, 5, 9), route="gaussian_expansion", E0=E0, n_cycles=4, pts_per_cycle=80)
    assert not ge["valid"] and ge["expansion_ratio"] > 0.3 and ge["route"] == "gaussian_expansion"
    assert np.isclose(ge["nbar"], 100.0) and "first order" in ge["scope"] and "symmetric" in ge["scope"]
    low = fluctuation_hhg(GasJet(0.5), st, W, (3,), route="gaussian_expansion", E0=E0, n_cycles=4, pts_per_cycle=80)
    assert low["valid"] and low["expansion_ratio"] < 0.3                    # the phase sensitivity grows with the order
    with pytest.raises(ValueError):
        fluctuation_hhg(GasJet(0.5), st, W, (3,), route="nope", E0=E0)
    with pytest.raises(ValueError):
        driver_covariance(GaussianState.squeezed_vacuum(0.3), nbar=0.0)
