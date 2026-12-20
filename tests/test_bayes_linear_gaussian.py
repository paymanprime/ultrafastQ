# SPDX-License-Identifier: MIT
"""``analysis.bayesian_inference`` against the analytic posterior of a linear-Gaussian model (the generic anchor of the
mechanism view ``inference_chain``): with a flat prior and known noise the posterior of y = a + b x + ε is
the Gaussian centred on the least-squares estimate with covariance σ²(XᵀX)⁻¹, so the grid posterior must equal that
density on the grid, normalized there; and ``uq.converge`` certifies its mean as the grid is refined."""

import numpy as np

from ultrafastq.analysis import bayesian_inference
from ultrafastq.uq import converge

X = np.linspace(0.0, 1.0, 30)
SIGMA = 0.1


def _data():
    rng = np.random.default_rng(3)
    return 0.4 + 1.2 * X + SIGMA * rng.standard_normal(X.size)


def _analytic(y):
    A = np.column_stack([np.ones_like(X), X])
    mean = np.linalg.solve(A.T @ A, A.T @ y)
    cov = SIGMA**2 * np.linalg.inv(A.T @ A)
    return mean, cov


def _posterior(y, n):
    mean, cov = _analytic(y)
    sd = np.sqrt(np.diag(cov))
    ga = np.linspace(mean[0] - 6 * sd[0], mean[0] + 6 * sd[0], n)
    gb = np.linspace(mean[1] - 6 * sd[1], mean[1] + 6 * sd[1], n)
    out = bayesian_inference(y, lambda a, b: a + b * X, {"a": ga, "b": gb}, noise_sigma=SIGMA)
    return out, ga, gb, mean, cov


def test_grid_posterior_is_the_analytic_gaussian():
    y = _data()
    out, ga, gb, mean, cov = _posterior(y, 81)
    A, B = np.meshgrid(ga, gb, indexing="ij")
    d = np.stack([A - mean[0], B - mean[1]], axis=-1)
    dens = np.exp(-0.5 * np.einsum("...i,ij,...j->...", d, np.linalg.inv(cov), d))
    dens /= dens.sum()
    assert np.max(np.abs(out["posterior"] - dens)) <= 1e-15             # 1.7e-16 measured: round-off only
    assert abs(out["mean"]["b"] - mean[1]) < 1e-9 * abs(mean[1])
    var_b = float(np.sum((gb - out["mean"]["b"]) ** 2 * out["marginals"]["b"]))
    assert abs(var_b / cov[1, 1] - 1) < 1e-6


def test_converge_certifies_the_posterior_mean():
    y = _data()
    value, cert = converge(lambda n: _posterior(y, int(n))[0]["mean"]["b"], "grid points", (11, 21, 41, 81), 1e-6,
                           relative=True)
    assert cert.converged
    assert abs(value - _analytic(y)[0][1]) < 1e-6 * abs(value)


def test_the_default_prior_is_flat_in_the_parameter_on_any_grid():
    """A Gaussian mean with known sigma has the posterior N(mean of the data, sigma^2/n) under a flat prior. A uniform
    and a geometric grid both give it (mean, 95 % interval), and so does a two-parameter grid with one geometric axis;
    a plain sum over the points of the geometric grid would give the posterior of a 1/mu prior, 0.11 sigma lower."""
    from scipy.stats import norm

    rng = np.random.default_rng(3)
    rng.poisson(3.2, 40)
    x = rng.normal(0.7, 0.5, 25)
    exact_mean, exact_ci = x.mean(), norm.ppf([0.025, 0.975], x.mean(), 0.5 / 5)

    def constant(mu):
        return np.full(x.size, mu)

    geometric = np.geomspace(0.05, 5.0, 1401)
    for grid in (np.linspace(0.0, 1.4, 1401), geometric):
        post = bayesian_inference(x, constant, {"mu": grid}, noise_sigma=0.5)
        assert abs(post["mean"]["mu"] - exact_mean) < 5e-6
        assert np.allclose(post["ci95"]["mu"], exact_ci, atol=5e-5)
        assert np.isclose(post["posterior"].sum(), 1.0) and abs(post["map"]["mu"] - exact_mean) < 2e-3
    like = np.exp(-0.5 * x.size * (geometric - exact_mean) ** 2 / 0.25)
    plain = np.sum(geometric * like) / np.sum(like)                      # the density of grid points as a prior
    assert exact_mean - plain > 0.1 * (0.5 / 5)
    X = np.linspace(-1.0, 1.0, 21)
    y = 0.3 + 1.2 * X + rng.normal(0.0, 0.2, 21)
    uniform2 = bayesian_inference(y, lambda a, b: a + b * X, {"a": np.linspace(0.0, 0.6, 121), "b": np.linspace(0.8, 1.6, 161)},
                                  noise_sigma=0.2)
    mixed = bayesian_inference(y, lambda a, b: a + b * X, {"a": np.linspace(0.0, 0.6, 121), "b": np.geomspace(0.6, 2.4, 301)},
                               noise_sigma=0.2)
    assert abs(mixed["mean"]["b"] - uniform2["mean"]["b"]) < 1e-5 and abs(mixed["mean"]["a"] - uniform2["mean"]["a"]) < 1e-9
    assert np.allclose(mixed["ci95"]["b"], uniform2["ci95"]["b"], atol=1e-4)

