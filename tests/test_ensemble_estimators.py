"""Ensemble estimators (CF: unbiasedness on a power-law response, variance reduction, bootstrap coverage)."""
import numpy as np
import pytest

from ultrafastq.ensembles.estimators import (
    GammaIntensityLaw,
    control_variate,
    estimate_ensemble,
    estimate_spectrum,
    multilevel,
    optimal_kappa,
    sample_intensities,
)


def test_gamma_law_moments():
    from scipy import integrate, stats
    law = GammaIntensityLaw(2.0, 3.0)
    for p in (0.5, 2.0, 5.0):
        num = integrate.quad(lambda I: I**p * stats.gamma.pdf(I, law.shape, scale=law.scale), 0, np.inf)[0]
        assert law.moment(p) == pytest.approx(num, rel=1e-8)


@pytest.mark.parametrize("method", ["plain", "importance", "stratified", "qmc"])
def test_estimators_are_unbiased_on_a_power_law_response(method):
    law = GammaIntensityLaw(1.0, 1.0)
    p = np.array([1.0, 3.0, 6.0])
    vals = []
    for s in range(60):
        sh = sample_intensities(law, 400, method, rng=np.random.default_rng(s), kappa=optimal_kappa(law, 3.0))
        vals.append(sh.weights @ (sh.intensities[:, None] ** p))
    v = np.array(vals)
    assert np.all(np.abs(v.mean(axis=0) / law.moment(p) - 1) < 4 * v.std(axis=0) / np.sqrt(len(v)) / law.moment(p) + 1e-12)


def test_importance_sampling_reduces_the_variance_of_the_tail():
    law = GammaIntensityLaw(1.0, 1.0)
    p = 6.0
    est = {}
    for method in ("plain", "importance"):
        est[method] = np.std([sample_intensities(law, 400, method, rng=np.random.default_rng(s), kappa=optimal_kappa(law, p)).weights
                              @ sample_intensities(law, 400, method, rng=np.random.default_rng(s), kappa=optimal_kappa(law, p)).intensities ** p
                              for s in range(80)])
    assert est["importance"] < 0.3 * est["plain"]


def test_optimal_kappa_minimizes_the_second_moment():
    from scipy.optimize import minimize_scalar
    from scipy.special import gammaln
    law = GammaIntensityLaw(1.0, 2.0)
    a, p = law.shape, 4.0
    m2 = lambda k: (2 * a + 2 * p) * np.log(k) - (a + 2 * p) * np.log(2 * k - 1)   # noqa: E731  (log of the k-dependent part)
    k_num = minimize_scalar(m2, bounds=(1.0001, 50), method="bounded").x
    assert k_num == pytest.approx(optimal_kappa(law, p), rel=1e-4)
    _ = gammaln


def test_control_variate_and_multilevel():
    rng = np.random.default_rng(3)
    g = rng.normal(size=(4000, 2))
    f = 2.0 + 0.9 * g + 0.3 * rng.normal(size=(4000, 2))
    cv = control_variate(f, g, np.zeros(2))
    rho = np.array([np.corrcoef(f[:, k], g[:, k])[0, 1] for k in range(2)])
    assert np.allclose(cv["rho"], rho, atol=1e-12) and np.allclose(cv["variance_reduction"], 1 - rho**2, atol=1e-12)
    assert np.all(np.abs(cv["estimate"] - 2.0) < 4 * 0.3 / np.sqrt(4000))
    y0 = rng.normal(1.0, 1.0, size=(2000, 1))
    d1 = rng.normal(0.5, 0.1, size=(200, 1))
    ml = multilevel([y0, d1])
    assert ml["estimate"][0] == pytest.approx(y0.mean() + d1.mean())
    assert ml["standard_error"][0] == pytest.approx(np.sqrt(y0.var(ddof=1) / 2000 + d1.var(ddof=1) / 200))


def test_bootstrap_interval_of_the_end_covers_the_truth_with_importance_sampling():
    """CF (synthetic, known truth): shots S(q; I) = I^p(q) 10^(-(q - 40)/4) above H40, with p rising from 1 to 5 across
    H40-H48, so that the true ensemble spectrum E[I^p] 10^(...) has a finite end (H61.9, status ok).  The end is a
    non-smooth functional set by rare strong shots: with plain Monte Carlo its estimate is biased low by about one
    order and the 68 % bootstrap interval covers the truth in about a third of the repetitions; importance sampling with
    kappa = 1 + p/a removes the bias and restores the nominal coverage."""
    from ultrafastq.semiclassical.sfa import measured_end
    law = GammaIntensityLaw(1.0, 1.0)
    q = np.linspace(1, 100, 1981)
    p = np.where(q < 40, 1.0, np.minimum(1.0 + 0.5 * (q - 40), 5.0))
    fall = 10 ** (-0.25 * np.clip(q - 40, 0, None))
    band = (11.0, 35.0)
    truth = measured_end(q, law.moment(p) * fall, plateau_band=band)
    assert truth.status == "ok"

    def response(I):
        return q, np.maximum(I, 1e-300) ** p * fall
    res = {}
    for method in ("plain", "importance"):
        ends, hits = [], 0
        for s in range(40):
            est = estimate_ensemble(response, law, 100, method=method, rng=np.random.default_rng(100 + s),
                                    kappa=optimal_kappa(law, 5.0), plateau_band=band, n_boot=150)
            ends.append(est.end)
            hits += est.end_interval[0] <= truth.value <= est.end_interval[1]
        res[method] = (np.mean(ends) - truth.value, hits / 40)
    assert abs(res["importance"][0]) < 0.2 and 0.5 <= res["importance"][1] <= 0.9
    assert res["plain"][0] < -0.5 and res["plain"][1] < 0.5          # the documented failure the estimators address
    S, reps_ = estimate_spectrum(np.ones((10, 3)), np.full(10, 0.1), n_boot=5)
    assert np.allclose(S, 1.0) and reps_.shape == (5, 3)
