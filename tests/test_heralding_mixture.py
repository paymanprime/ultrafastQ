"""The harmonic mixture conditioned on a measurement of another harmonic or of the
driver (nongaussian.heralding)."""
import math

import numpy as np
import pytest

from ultrafastq.nongaussian.heralding import (
    coherent_likelihood,
    condition_mixture,
    condition_on_driver,
    heralded_tmsv_reference,
    marginalize,
)
from ultrafastq.nongaussian.polynomial import (
    PolyComponent,
    PolyGaussianState,
    _expect,
    _gaussian_smooth,
    _smooth,
    _subst,
    gaussian_expectation,
    poly_substitute,
)
from ultrafastq.phasespace import squeezed_vacuum, squeezing_for_nbar, thermal
from ultrafastq.theory.expansion import DerivativeSpec
from ultrafastq.theory.harmonic_state import HarmonicMixture, harmonic_mixture


def _tmsv(r):
    c, s = math.cosh(2 * r), math.sinh(2 * r)
    S = 0.5 * np.array([[c, 0, s, 0], [0, c, 0, -s], [s, 0, c, 0], [0, -s, 0, c]])
    return HarmonicMixture((0, 1), np.array([1.0]), np.zeros((1, 4)), S[None])


def test_fast_polynomial_primitives_match_the_reference_ones():
    rng = np.random.default_rng(1)
    q = rng.normal(size=(6, 5)) + 1j * rng.normal(size=(6, 5))
    mu = np.array([0.3 + 0.2j, -0.7])
    S = np.array([[1.2, 0.3], [0.3, 0.8]])
    assert abs(gaussian_expectation(q, mu, S) - _expect(q, mu, S)) < 1e-12
    A = rng.normal(size=(2, 2))
    b = rng.normal(size=2) + 0.1j
    d1, d2 = poly_substitute(q, A, b), _subst(q, A, b)
    n0, n1 = min(d1.shape[0], d2.shape[0]), min(d1.shape[1], d2.shape[1])
    assert np.abs(d1[:n0, :n1] - d2[:n0, :n1]).max() < 1e-12
    g1, g2 = _gaussian_smooth(q, A, b, S), _subst(_smooth(q, S), A, b)
    n0, n1 = min(g1.shape[0], g2.shape[0]), min(g1.shape[1], g2.shape[1])
    assert np.abs(g1[:n0, :n1] - g2[:n0, :n1]).max() < 1e-11


def test_photon_distribution_of_gaussian_states():
    th = PolyGaussianState([PolyComponent(1.0, np.zeros(2, complex), 1.5 * np.eye(2))])
    assert np.abs(th.photon_distribution(5) - 0.5 ** np.arange(1, 7)).max() < 1e-14
    r = 0.5
    sq = PolyGaussianState([PolyComponent(1.0, np.zeros(2, complex), 0.5 * np.diag([math.exp(2 * r), math.exp(-2 * r)]))])
    t = math.tanh(r)
    exact = [0 if k % 2 else math.factorial(k) / (2 ** k * math.factorial(k // 2) ** 2) * t ** k / math.cosh(r) for k in range(6)]
    assert np.abs(sq.photon_distribution(5) - exact).max() < 1e-14


@pytest.mark.parametrize("n", [0, 1, 2, 4])
def test_counts_on_a_two_mode_squeezed_vacuum_give_fock_states(n):
    r = 0.6
    res = condition_mixture(_tmsv(r), 1, "pnr", n)
    t2 = math.tanh(r) ** 2
    assert abs(res["probability"] - (1 - t2) * t2 ** n) < 1e-12
    P = res["state"].photon_distribution(8)
    assert abs(P[n] - 1.0) < 1e-9 and np.abs(np.delete(P, n)).max() < 1e-9


def test_click_and_homodyne_on_a_two_mode_squeezed_vacuum():
    r = 0.6
    res = condition_mixture(_tmsv(r), 1, "click")
    want = heralded_tmsv_reference(r)
    P = res["state"].photon_distribution(10)
    assert abs(P[0]) < 1e-12 and np.abs(P[1:] - want["populations"][:10]).max() < 1e-11
    hom = condition_mixture(_tmsv(r), 1, "homodyne", 0.7)
    assert np.allclose(hom["state"].covs[0], np.diag([0.5 / math.cosh(2 * r), 0.5 * math.cosh(2 * r)]), atol=1e-14)
    assert abs(hom["state"].means[0][0] - math.tanh(2 * r) * 0.7) < 1e-14


def test_a_lossy_count_on_a_split_squeezed_vacuum_against_qutip():
    pytest.importorskip("qutip")
    from ultrafastq.benchmarks.records_detection import split_squeezed_vacuum_reference
    rs, T, eta = squeezing_for_nbar(1.0), 0.8, 0.7
    sv = squeezed_vacuum(rs)
    G = lambda a: np.stack([math.sqrt(T) * a[:, 0], math.sqrt(1 - T) * a[:, 0]], axis=1)  # noqa: E731
    mix = harmonic_mixture(G, sv, decomposition="W", method="quadrature", spec=DerivativeSpec(rel_step=0.1, levels=2))
    exact = HarmonicMixture((0, 1), np.array([1.0]), mix.mean()[None], mix.total_covariance()[None])
    ref = split_squeezed_vacuum_reference(rs, T, eta, (0, 2), n_fock=30, n_max=8)
    for n, (pn, Pq) in ref.items():
        res = condition_mixture(exact, 1, "pnr", n, efficiency=eta)
        assert abs(res["probability"] - pn) < 1e-5
        assert np.abs(res["state"].photon_distribution(8) - Pq).max() < 1e-5


def test_a_thermal_driver_counted_leaves_a_negative_binomial():
    from scipy.stats import nbinom, poisson
    nb, c, m = 2.0, 0.6, 3
    res = condition_on_driver(lambda a: (c * a[:, 0])[:, None], thermal(nb), "pnr", m, decomposition="P",
                              method="quadrature", n_per_dim=48)
    mix = res["state"]
    lam = 0.5 * (mix.means[:, 0] ** 2 + mix.means[:, 1] ** 2)
    k = np.arange(12)
    P = np.array([np.sum(mix.weights * poisson.pmf(kk, lam)) for kk in k])
    theta = 1.0 / (1.0 / nb + 1.0)
    q = c ** 2 * theta / (1 + c ** 2 * theta)
    assert np.abs(P - nbinom.pmf(k, m + 1, 1 - q)).max() < 1e-7
    assert abs(res["probability"] - nb ** m / (1 + nb) ** (m + 1)) < 1e-9
    assert res["likelihood_relative_error"] == 0.0


def test_response_matrix_and_marginals():
    r = 0.6
    R = np.eye(4)
    R[:, 1] = [0.1, 0.9, 0.0, 0.0]      # a detector that misses one photon in ten
    res = condition_mixture(_tmsv(r), 1, "pnr", 0, response=R)
    t2 = math.tanh(r) ** 2
    assert abs(res["probability"] - ((1 - t2) + 0.1 * (1 - t2) * t2)) < 1e-12
    m = marginalize(_tmsv(r), [0])
    assert m.n_modes == 1 and abs(m.photon_numbers()[0] - math.sinh(r) ** 2) < 1e-12


def test_counts_at_high_photon_numbers():
    """A count on a product mode reweights the components by their probabilities of the count at any count (a
    mixture of coherent states against its Poisson laws at 60 photons, a weak one with relative accuracy); a count
    on a correlated mode keeps the photon number of the heralded Fock state up to 16 photons and is refused above."""
    from scipy.stats import poisson

    mix = HarmonicMixture((0, 1), np.array([0.5, 0.5]), np.array([[1.0, 0.0, 6.0, 0.0], [2.0, 0.0, 9.0, 0.0]]),
                          np.stack([0.5 * np.eye(4)] * 2))
    for n in (5, 30, 60):
        out = condition_mixture(mix, 1, "pnr", n)
        like = 0.5 * np.array([poisson.pmf(n, 18.0), poisson.pmf(n, 40.5)])
        assert np.isclose(out["probability"], like.sum(), rtol=1e-10)
        assert np.allclose(np.real(out["weights"]), like / like.sum(), rtol=1e-9, atol=1e-14)
    weak = HarmonicMixture((0, 1), np.array([0.5, 0.5]), np.array([[1.0, 0.0, 1e-2, 0.0], [2.0, 0.0, 3e-2, 0.0]]),
                           np.stack([0.5 * np.eye(4)] * 2))
    like = 0.5 * np.array([poisson.pmf(3, 0.5e-4), poisson.pmf(3, 4.5e-4)])
    out = condition_mixture(weak, 1, "pnr", 3)
    assert np.isclose(out["probability"], like.sum(), rtol=1e-10) and out["probability"] < 1e-11
    r = 1.2
    c, s = np.cosh(2 * r) / 2, np.sinh(2 * r) / 2
    S = np.array([[c, 0, s, 0], [0, c, 0, -s], [s, 0, c, 0], [0, -s, 0, c]])
    tm = HarmonicMixture((0, 1), np.ones(1), np.zeros((1, 4)), S[None])
    lam = np.tanh(r) ** 2
    for n in (12, 16):
        out = condition_mixture(tm, 1, "pnr", n)
        ps = out["state"].photon_statistics()
        assert np.isclose(out["probability"], (1 - lam) * lam**n, rtol=1e-8)
        assert abs(ps["mean_n"] - n) < 1e-5 and abs(ps["var_n"]) < 1e-4
    with pytest.raises(ValueError, match="count of 20"):
        condition_mixture(tm, 1, "pnr", 20)


def test_refusals():
    rs = squeezing_for_nbar(1.0)
    G = lambda a: np.stack([a[:, 0], a[:, 0]], axis=1) / math.sqrt(2)  # noqa: E731
    mixQ = harmonic_mixture(G, squeezed_vacuum(rs), decomposition="Q", method="quadrature",
                            spec=DerivativeSpec(rel_step=0.1, levels=2))
    with pytest.raises(ValueError, match="not positive"):
        condition_mixture(mixQ, 1, "pnr", 1)
    with pytest.raises(ValueError, match="no positive P"):
        condition_on_driver(G, squeezed_vacuum(rs), "pnr", 1, decomposition="P")
    with pytest.raises(ValueError):
        coherent_likelihood(np.array([1.0]), "spectrometer", 1)


def test_the_pnr_response_matrix_of_the_counter_chain():
    from ultrafastq.measure.detectors import PNRDetector
    from ultrafastq.povm import pnr_response_matrix
    ideal = pnr_response_matrix(PNRDetector(efficiency=1.0, resolution_sigma=0.0), 6)
    assert np.allclose(ideal, np.eye(7))
    R = pnr_response_matrix(PNRDetector(efficiency=1.0, resolution_sigma=0.3), 10, crosstalk=0.1, saturation=8)
    assert np.allclose(R.sum(axis=0), 1.0, atol=1e-12)
    assert R[8, 10] > 0.9 and np.allclose(R[:, 9], R[:, 10])      # both saturate at 8, then the same blur
