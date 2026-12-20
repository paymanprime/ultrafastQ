# SPDX-License-Identifier: MIT
"""The emulators (uq.emulators) and the retrieval (analysis.retrieval)."""
import math

import numpy as np
import pytest

from ultrafastq.analysis.retrieval import (
    AmortizedGaussian,
    InverseProblem,
    ata_model,
    linear_gaussian_posterior,
    rabbitt_sidebands_model,
    recovery,
    streaking_spectrogram_model,
)
from ultrafastq.uq.emulators import (
    ISHIGAMI_SOBOL,
    CoKriging,
    GaussianProcess,
    Input,
    PolynomialChaos,
    emulated_average,
    ishigami,
    latin_hypercube,
    saltelli_sobol,
)


def test_polynomial_chaos_gives_the_ishigami_sobol_indices():
    rng = np.random.default_rng(3)
    ins = [Input("uniform", -math.pi, math.pi) for _ in range(3)]
    X = latin_hypercube(ins, 1200, rng)
    pc = PolynomialChaos(ins, 14).fit(X, ishigami(X))
    s = pc.sobol()
    assert pc.mean == pytest.approx(ISHIGAMI_SOBOL["mean"], abs=1e-4)
    assert pc.variance == pytest.approx(ISHIGAMI_SOBOL["variance"], rel=1e-4)
    assert np.max(np.abs(s["first"] - ISHIGAMI_SOBOL["first"])) < 1e-4
    assert np.max(np.abs(s["total"] - ISHIGAMI_SOBOL["total"])) < 1e-4
    mc = saltelli_sobol(ishigami, ins, 20000, rng)
    assert np.max(np.abs(mc["total"] - ISHIGAMI_SOBOL["total"])) < 0.05


def test_bases_are_orthonormal_under_their_measures():
    for inp in (Input("uniform", 1.0, 3.0), Input("normal", 0.5, 2.0), Input("periodic", 0.0, 2 * math.pi)):
        x, w = inp.quadrature(40)
        G = np.array([[np.sum(w * inp.basis(i, x) * inp.basis(j, x)) for j in range(6)] for i in range(6)])
        assert np.max(np.abs(G - np.eye(6))) < 1e-10


def test_emulated_averages_are_within_their_stated_errors():
    ins = [Input("uniform", 0.0, 1.0, "log I"), Input("periodic", 0.0, 2 * math.pi, "CEP")]

    def f(X):
        return np.exp(1.5 * X[:, 0]) * (1 + 0.3 * np.cos(X[:, 1]) + 0.1 * np.sin(2 * X[:, 1] + 0.4))
    exact = (math.exp(1.5) - 1) / 1.5
    for method in ("gp", "pce"):
        uv, det = emulated_average(f, ins, [12, 24, 48], method=method, degree=6, seed=1)
        assert abs(uv.value - exact) <= uv.error                     # the stated error is two standard deviations
        assert det["designs"][-1]["std"] < det["designs"][0]["std"]


def test_cokriging_uses_the_cheap_level():
    rng = np.random.default_rng(7)
    ins = [Input("uniform", 0.0, 1.0)]

    def lo(X):
        return np.sin(6 * X[:, 0])

    def hi(X):
        return 1.3 * np.sin(6 * X[:, 0]) + 0.3 * (X[:, 0] - 0.5) ** 2
    Xl, Xh = latin_hypercube(ins, 30, rng), latin_hypercube(ins, 6, rng)
    ck = CoKriging(ins).fit(Xl, lo(Xl), Xh, hi(Xh))
    x, w = np.polynomial.legendre.leggauss(40)
    nodes, w = 0.5 * (x + 1), 0.5 * w
    v, e = ck.integral(nodes[:, None], w)
    exact = float(w @ hi(nodes[:, None]))
    assert ck.rho == pytest.approx(1.3, abs=0.02)
    assert abs(v - exact) < 3 * e
    v2, e2 = GaussianProcess(ins).fit(Xh, hi(Xh)).integral(nodes[:, None], w)
    assert e < e2


def test_cokriging_finds_a_narrow_likelihood_well():
    """The bracket around the best of the grid of trial rho returned rho = 0.95 and a largest error of 6.8; the
    coordinate descent with the generalized-least-squares rho finds the narrow well."""
    ins = [Input("uniform", 0.0, 1.0)]

    def hi(X):
        return (6 * X[:, 0] - 2) ** 2 * np.sin(12 * X[:, 0] - 4)

    def lo(X):
        return 0.5 * hi(X) + 10 * (X[:, 0] - 0.5) - 5
    Xl, Xh = np.linspace(0.0, 1.0, 21)[:, None], np.array([0.0, 0.4, 0.6, 1.0])[:, None]
    ck = CoKriging(ins, seed=0).fit(Xl, lo(Xl), Xh, hi(Xh))
    x = np.linspace(0.0, 1.0, 201)[:, None]
    assert ck.rho == pytest.approx(2.0, abs=0.05)
    assert np.max(np.abs(ck.predict(x) - hi(x))) < 0.5


def _brute_force_profile(Z, y_hi, m_lo, rhos):
    """CoKriging's profile negative log-likelihood of rho (delta's minimized over its hyperparameters, plus n log of
    the data's standard deviation) by brute force: for every length scale and nugget of a dense grid of the process's
    box (Matern 5/2, one input) the dependence on rho is closed form, with the GLS mean and the variance at its maximum
    within its bounds (1e-2 to 1e2 of the data's variance)."""
    from ultrafastq.uq.emulators import _kernel
    n = len(y_hi)
    R = np.stack([_kernel(Z, Z, np.array([ell]), 1.0, np.array([False]), "matern52") for ell in np.geomspace(0.02, 20.0, 300)])
    A = R[:, None] + (np.geomspace(1e-10, 0.1, 120)[None, :, None, None] + 1e-12) * np.eye(n)
    Ai = np.linalg.inv(A)
    a1 = Ai.sum(axis=-1)
    logdet = np.linalg.slogdet(A)[1]

    def quad(p, q):                                   # p^T P q with P the GLS projector A^-1 - A^-1 1 1^T A^-1 / 1^T A^-1 1
        return np.einsum("i,...ij,j->...", p, Ai, q) - (a1 @ p) * (a1 @ q) / a1.sum(axis=-1)
    a, b, c = quad(y_hi, y_hi), quad(y_hi, m_lo), quad(m_lo, m_lo)
    out = []
    for rho in rhos:
        s2 = float(np.var(y_hi - rho * m_lo))
        q = a - 2 * rho * b + rho * rho * c
        V = np.clip(q / n, 1e-2 * s2, 1e2 * s2)
        out.append(float(np.min(0.5 * q / V + 0.5 * n * np.log(V) + 0.5 * logdet)))
    return np.array(out)


def test_cokriging_rho_is_the_profile_maximum():
    """The co-kriging of record emulators (docs/engine_numbers_molecules_uq.py: 24 ADK yields and 6 TDSE ionization
    fractions of the 1D atom over 0.5-1.5e14 W/cm^2). The searches that fitted delta from one start per trial rho
    stopped away from the maximum of the profile likelihood, at rho = 41.8 and at 20.6 (with the coordinate descent
    first added for 2.29.0), 0.38 and 0.32 above its minimum in the negative log-likelihood; the maximum, checked here
    against a brute-force profile, lies at 32.04."""
    ins = [Input("uniform", 0.5, 1.5, "I/1e14")]
    Xl = latin_hypercube(ins, 24, np.random.default_rng(5))
    Xh = latin_hypercube(ins, 6, np.random.default_rng(6))
    y_lo = np.array([1.9873220877364428e-4, 2.960670844196489e-4, 4.928877111831653e-5, 3.8023249808148973e-3,
                     7.033917728746175e-3, 5.609988953324541e-4, 5.101478268812354e-3, 2.6840863488031275e-5,
                     8.657909370646255e-5, 2.0095269480577826e-3, 1.1495627273550024e-4, 7.932773945071858e-4,
                     2.6214886302330376e-3, 1.8485566847248336e-5, 3.967946910440445e-3, 5.130210133074131e-4,
                     2.95106455182359e-3, 7.2878727143121935e-6, 9.682716839654049e-6, 1.5942252835089432e-3,
                     6.021968765443031e-3, 1.334780059149665e-3, 1.060208406653218e-3, 3.3239706508148004e-4])
    y_hi = np.array([0.041868902304112325, 0.05659278165828133, 0.11725269138843389, 0.008219801274683549,
                     0.18882182869184852, 0.18418376299495534])
    ck = CoKriging(ins).fit(Xl, y_lo, Xh, y_hi)
    m_lo = ck.cheap.predict(Xh)
    Z = ck.delta._z(Xh)
    assert ck.rho == pytest.approx(32.04, abs=0.01) and not ck.rho_at_bound
    # no rho of a fine grid has a lower brute-force profile, and the one-start answers lie 0.3 above the minimum
    fine = _brute_force_profile(Z, y_hi, m_lo, np.arange(0.0, 80.01, 0.25))
    assert ck.rho_profile_nll <= fine.min() + 1e-9
    old = _brute_force_profile(Z, y_hi, m_lo, [41.844, 20.614]) - ck.rho_profile_nll
    assert np.all(old > 0.3)
    # the search's profile on its own grid is the brute-force one (no start missed a branch), and delta is its fit
    assert np.all(ck.rho_profile <= _brute_force_profile(Z, y_hi, m_lo, ck.rho_grid) + 1e-9)
    assert ck.delta.nll + 6 * math.log(ck.delta.scale) == pytest.approx(ck.rho_profile_nll, abs=1e-7)
    with pytest.raises(ValueError, match="transform"):
        CoKriging(ins, transform="log")


def test_rabbitt_streaking_and_ata_are_recovered_within_their_widths():
    rng = np.random.default_rng(11)
    w0, tau, orders = 0.057, np.linspace(-60, 60, 41), [12, 14, 16, 18, 20, 22, 24]
    truth = np.array([3.0, 1.2, 1.0, 0.6])
    data = rabbitt_sidebands_model(truth, tau, orders, w0) + 0.03 * rng.standard_normal((len(orders), tau.size))
    est = InverseProblem(lambda th: rabbitt_sidebands_model(th, tau, orders, w0), data, 0.03, [0, 0, 1, 0.5],
                         [50, 10, 1, 1]).map([0.0, 0.0, 0.9, 0.5])
    assert recovery(truth, est)["z_max"] < 4.0
    om, tauA = np.linspace(0.75, 0.81, 41), np.linspace(20, 400, 8)
    truthA = np.array([0.7797, 0.004, 0.6, 0.2, 1.0])
    clean = ata_model(truthA, om, tauA, n_t=4096)
    sig = 0.02 * np.max(np.abs(clean))
    estA = InverseProblem(lambda th: ata_model(th, om, tauA, n_t=4096), clean + sig * rng.standard_normal(clean.shape), sig,
                          [0.78, 0.004, 0.5, 0.2, 1.0], [0.01, 0.003, 1.0, 0.3, 1.0]).map([0.7795, 0.005, 0.4, 0.15, 0.9])
    assert recovery(truthA, estA)["z_max"] < 4.0
    pytest.importorskip("jax")
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    p, tauS = np.linspace(0.8, 2.4, 32), np.linspace(-80, 80, 17)
    truthS = np.array([0.25, 6.0, 0.5, 2.0, 3.0])
    cleanS = np.asarray(streaking_spectrogram_model(jnp.asarray(truthS), p, tauS, n_t=384))
    jac = jax.jit(jax.jacfwd(lambda th: streaking_spectrogram_model(th, p, tauS, n_t=384).ravel()))
    pb = InverseProblem(lambda th: np.asarray(streaking_spectrogram_model(jnp.asarray(th), p, tauS, n_t=384)),
                        cleanS + 0.01 * rng.standard_normal(cleanS.shape), 0.01, [0.25, 6.0, 0.0, 2.0, 0.0],
                        [0.1, 3.0, 1.0, 0.3, 20.0], jacobian=lambda th: np.asarray(jac(jnp.asarray(th))))
    estS = pb.map([0.22, 5.0, 0.2, 1.95, 0.0])
    assert recovery(truthS, estS)["z_max"] < 4.0
    # JAX's Jacobian is the finite-difference one
    th = estS["theta"]
    J1 = np.asarray(jac(jnp.asarray(th))).reshape(-1, 5)
    h = 1e-6
    col = (np.asarray(streaking_spectrogram_model(jnp.asarray(th + np.array([h, 0, 0, 0, 0])), p, tauS, n_t=384)).ravel()
           - np.asarray(streaking_spectrogram_model(jnp.asarray(th - np.array([h, 0, 0, 0, 0])), p, tauS, n_t=384)).ravel()) / (2 * h)
    assert np.max(np.abs(J1[:, 0] - col)) < 1e-5 * np.max(np.abs(col))


def test_tikhonov_is_the_linear_gaussian_posterior():
    from ultrafastq.expdata.stochastic_spectroscopy import difference_operator, tikhonov
    rng = np.random.default_rng(5)
    A = rng.standard_normal((60, 30))
    x0 = np.sin(np.linspace(0, 3, 30))
    b = A @ x0 + 0.05 * rng.standard_normal(60)
    L = difference_operator(30, 1)
    post = linear_gaussian_posterior(A, b, 0.05, 2.0, L=L)
    xt = tikhonov(A, b, 2.0, L=L)
    assert np.max(np.abs(post["mean"] - xt)) < 1e-9


def test_amortized_posterior_covers_the_truth():
    rng = np.random.default_rng(2)
    tau, orders, w0 = np.linspace(-60, 60, 21), [14, 16, 18], 0.057

    def sim(th):
        return rabbitt_sidebands_model(th, tau, orders, w0) + 0.05 * rng.standard_normal((3, tau.size))

    def summ(d):
        F = d @ np.exp(-2j * w0 * tau)                                   # the 2 omega component per sideband
        return np.concatenate([np.real(F), np.imag(F), d.mean(axis=1)])
    thetas = np.column_stack([rng.uniform(-5, 5, 600), rng.uniform(-1, 1, 600), rng.uniform(0.8, 1.2, 600), rng.uniform(0.4, 0.8, 600)])
    amort = AmortizedGaussian(summ, quadratic=True).fit(thetas, [sim(t) for t in thetas])
    inside = 0
    tests = np.column_stack([rng.uniform(-4, 4, 100), rng.uniform(-0.8, 0.8, 100), rng.uniform(0.85, 1.15, 100), rng.uniform(0.45, 0.75, 100)])
    for th in tests:
        post = amort.posterior(sim(th))
        inside += int(abs(post["mean"][1] - th[1]) <= 2 * post["std"][1])
    assert inside >= 85
