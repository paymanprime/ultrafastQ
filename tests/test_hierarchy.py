"""Route hierarchy: the decision table, the Markov closed form and the
agreement of the routes that apply to one problem."""

import numpy as np
import pytest

from ultrafastq.media import GasJet
from ultrafastq.qhhg import (
    ROUTES,
    decision_table,
    hierarchy_report,
    markov_scan,
    markov_state_photonic,
    route_recommendation,
)
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

W = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1.0e14)


def test_decision_table_is_complete_and_the_joint_observable_is_exclusive():
    dt = decision_table(nbar=25.0, relative_fluctuation=0.05, n_max=200)
    assert dt["complete"] and len(dt["rows"]) == 5
    j = route_recommendation("joint_driver_harmonic", nbar=25.0)
    assert j["recommended"] == "fock_exact" and j["applicable"] == ["fock_exact"]
    assert len(ROUTES) == 6
    with pytest.raises(ValueError):
        route_recommendation("not_an_observable")


def test_parameter_tests_exclude_the_right_routes():
    big = route_recommendation("traced_spectrum", nbar=1e4, relative_fluctuation=0.8)
    assert "gaussian_expansion" in big["excluded"] and "0.3" in big["excluded"]["gaussian_expansion"]
    assert big["recommended"] == "ensemble"
    bsv = route_recommendation("traced_spectrum", nbar=1e6, mean_field=False)
    assert bsv["recommended"] == "ensemble" and "mean field" in bsv["excluded"]["gaussian_expansion"]
    huge = route_recommendation("joint_driver_harmonic", nbar=1e6, n_max=200)
    assert huge["recommended"] is None and "truncation" in huge["excluded"]["fock_exact"]
    corr = route_recommendation("harmonic_covariance", correlated_medium=True)
    assert corr["recommended"] == "current_correlation"
    many = route_recommendation("traced_spectrum", nbar=1e4, relative_fluctuation=0.01, n_emitters=1000)
    assert many["scale_with_emitters"] and "coherence law" in many["note"]


def test_markov_closed_form_and_validity_edge():
    for tau in (0.01, 0.1, 1.0, 5.0):
        m = markov_state_photonic(correlation_time=tau, omega=1.0)
        assert np.isclose(m["ratio"], 1.0 / (1.0 + tau**2), atol=1e-12)
        assert np.isclose(m["photons_full"] / m["photons_markov"], m["ratio"], rtol=1e-12)
    assert markov_state_photonic(correlation_time=1e-6)["markov_valid"]
    assert not markov_state_photonic(correlation_time=1.0)["markov_valid"]
    sc = markov_scan((0.01, 0.1, 1.0, 5.0))
    assert sc["monotonic"] and sc["ratio"][0] > 0.999 and sc["ratio"][-1] < 0.05


def test_hierarchy_report_runs_every_applicable_route():
    h = hierarchy_report(GasJet(0.5), W, (3, 5), E0, nbar=100.0, n_max=260, n_samples=16)
    assert set(h["photons"]) == {"fock_exact", "gaussian_expansion", "ensemble"}
    assert h["deviation_from_exact"]["fock_exact"] == 0.0
    assert max(h["deviation_from_exact"].values()) < 0.3 and h["consistent"]
    assert h["recommendation"]["recommended"] in h["photons"]


def test_every_second_order_route_builds_its_covariance_in_one_place():
    """``qed.gaussian_state_from_moments`` is the single-mode face of
    ``MultimodeGaussianState.from_moments`` and calls it, so the chain, Hubbard,
    cavity and connected-kernel routes cannot drift apart in their covariance
    convention or in the minimal-noise restoration."""
    import numpy as np

    from ultrafastq.gaussian_multimode import MultimodeGaussianState
    from ultrafastq.qed import gaussian_state_from_moments

    rng = np.random.default_rng(11)
    restored = 0
    for _ in range(200):
        n = float(rng.uniform(0, 0.4))
        m = rng.uniform(0, 0.9) * np.exp(1j * rng.uniform(0, 2 * np.pi))
        alpha = rng.normal() + 1j * rng.normal()
        out = gaussian_state_from_moments(alpha, n, m)
        ref = MultimodeGaussianState.from_moments([alpha], [[n]], [[m]])
        assert np.array_equal(out["cov"], ref.cov) and out["added_noise"] == ref.added_noise
        lam = np.linalg.eigvalsh(out["cov"])
        assert lam[0] * lam[1] >= 0.25 - 1e-12                      # the uncertainty principle always holds afterwards
        restored += out["added_noise"] > 0
        # the restoration threshold is |m|^2 > n(n+1), which precedes |m| > n + 1/2
        assert (out["added_noise"] > 0) == (abs(m) ** 2 > n * (n + 1) + 1e-15)
    assert 0 < restored < 200                                        # both branches exercised
