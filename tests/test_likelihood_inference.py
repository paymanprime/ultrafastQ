"""Likelihood inference with Fisher and profile
intervals, Bayesian and sequential tools, blinding, homodyne MLE with
compressed sensing and cross-validation, systematic budgets."""

import numpy as np
import pytest
import qutip as qt

from ultrafastq.expdata import (
    SystematicBudget,
    bayes_factor_squeezed,
    blind_trace,
    coverage_check,
    cross_validated_rank,
    fock_homodyne_mle,
    gaussian_homodyne_mle,
    homodyne_settings,
    mle_fit,
    posterior_sample,
    profile_likelihood_interval,
    sample_homodyne,
    sample_streaking_counts,
    sequential_test,
    simulate_homodyne_histograms,
    streaking_certification_budget,
    unblind,
)
from ultrafastq.gaussian_multimode import MultimodeGaussianState, two_mode_squeezer_symplectic
from ultrafastq.quantum_streaking import streaking_trace
from ultrafastq.states import GaussianState

W = 0.057
TAU = np.linspace(0, 4 * 2 * np.pi / W, 96)
EX = streaking_trace(GaussianState.squeezed_vacuum(0.3).displaced(2.0), TAU, omega=W)
NULL = streaking_trace(GaussianState.coherent(2.0), TAU, omega=W)
TRUE_V = 0.5 * np.exp(-0.6)


class TestLikelihood:
    def test_mle_profile_and_coverage(self):
        rng = np.random.default_rng(1)
        tr = sample_streaking_counts(EX, 300, rng)
        f = mle_fit(tr)
        assert abs(f["v_min"] - TRUE_V) < 3 * f["se_v_min"] + 0.005
        pl = profile_likelihood_interval(tr, n_grid=31)
        assert pl["interval"][0] < f["v_min"] < pl["interval"][1] and pl["excludes_vacuum"]
        assert np.isclose(pl["interval"][0], f["v_min_ci_fisher"][0], atol=0.01)
        cv = coverage_check(EX, 300, TRUE_V, n_datasets=30, rng=rng)
        assert cv["coverage_profile"] >= 0.85 and cv["coverage_fisher"] >= 0.85

    def test_posterior_and_bayes_factor(self):
        rng = np.random.default_rng(2)
        tr = sample_streaking_counts(EX, 300, rng)
        post = posterior_sample(tr, n_samples=1500, burn=400, rng=rng)
        assert post["v_min_ci_95"][0] < TRUE_V < post["v_min_ci_95"][1] + 0.01
        assert bayes_factor_squeezed(tr, post=post)["bayes_factor_10"] > 100
        bfs = [bayes_factor_squeezed(sample_streaking_counts(NULL, 300, rng))["bayes_factor_10"] for _ in range(20)]
        assert np.median(bfs) < 1.0 and np.mean(np.array(bfs) > 10) <= 0.15

    def test_sequential_and_blinding(self):
        rng = np.random.default_rng(3)
        sq = sequential_test(lambda k: sample_streaking_counts(EX, 50, rng), EX, NULL, electrons_per_batch=50)
        sn = sequential_test(lambda k: sample_streaking_counts(NULL, 50, rng), EX, NULL, electrons_per_batch=50)
        assert sq["decision"] == "squeezed" and sn["decision"] == "classical"
        tr = sample_streaking_counts(EX, 300, rng)
        b = blind_trace(tr, 42)
        assert b["blinded"] and not np.allclose(b["var_p"], tr["var_p"])
        u = unblind(b, 42)
        assert np.allclose(u["var_p"], tr["var_p"])
        with pytest.raises(ValueError):
            unblind(b, 43)


class TestTomographyAndBudgets:
    def test_gaussian_homodyne_mle(self):
        rng = np.random.default_rng(4)
        tm = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, 0.5)).loss([0.9, 0.9])
        sett = homodyne_settings(2, 4)
        est = gaussian_homodyne_mle(sample_homodyne(tm, sett, 40000, rng), sett, 2)
        assert np.max(np.abs(est["covariance"] - tm.cov)) < 0.05 and est["physical"]
        assert abs(est["log_negativity_0_vs_rest"] - tm.log_negativity([0])) < 0.15

    def test_fock_mle_rank_and_cv(self):
        rng = np.random.default_rng(5)
        dim = 12
        rho = qt.ket2dm((qt.squeeze(dim, 0.3) * qt.basis(dim, 1)).unit()).full()
        edges = np.linspace(-5, 5, 41)
        thetas = np.linspace(0, np.pi, 8, endpoint=False)
        hists = simulate_homodyne_histograms(rho, edges, thetas, 4000, rng)
        full = fock_homodyne_mle(hists, edges, thetas, dim=dim, n_iter=80)
        r1 = fock_homodyne_mle(hists, edges, thetas, dim=dim, n_iter=80, rank=1)
        def F(fit):
            return np.real(np.trace(fit["rho"] @ rho))
        assert F(r1) > F(full) > 0.98
        assert cross_validated_rank(hists, edges, thetas, ranks=(1, 3), dim=dim, n_iter=40)["best_rank"] == 1

    def test_systematic_budget(self):
        b = streaking_certification_budget(0.08, 0.0016, 2e-4, 2e-5, 0.9, 0.03, 0.0025, kappa_efficiency_corr=0.5)
        assert np.isclose(b["nominal"], (0.0025 - 2e-4) / (0.08**2 * 0.9))
        assert abs(b["mc_sigma"] - b["linear_sigma"]) < 0.3 * b["linear_sigma"]
        assert b["dominant_source"] == "kappa" and b["correlated_cross_term_variance"] > 0
        sb = SystematicBudget().add("a", 1.0, 0.1).add("b", 2.0, 0.2)
        out = sb.propagate(lambda a, b: a * b, n_samples=2000)
        assert np.isclose(out["linear_sigma"], np.hypot(2.0 * 0.1, 1.0 * 0.2), rtol=1e-6)


def test_prior_probability_of_squeezing_is_that_of_the_posterior_prior():
    """Flat in (c0, c2, s2), as posterior_sample's prior is, the amplitude has a density proportional to itself and
    P(V_min < 1/2) = 0.8802/(8/3) = 0.330 for v_max = 4 (a uniform amplitude would give 0.232)."""
    from ultrafastq.expdata import prior_probability_squeezed
    assert prior_probability_squeezed({"coupling": 0.08}, n_prior=2_000_000) == pytest.approx(0.3301, abs=0.004)
