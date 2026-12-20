"""Anchors for the model of chiral discrimination sensitivity.

The dissymmetry factor is g = 2(I+ - I-)/(I+ + I-), as in the rest of the
library. Its noise law, Var g = 4 e^{-2r}/N, is the operator variance of
the helicity difference S3 of a linearly polarized coherent probe whose
orthogonal mode is squeezed (stokes_covariance of that state) for a bright
probe, and at r = 0 the noise of counting the photons of the two
helicities. The advantage e^{-r} is independent of N and saturates at a
dark-noise floor; the detection significance scales as sqrt(N).
"""

import numpy as np

from ultrafastq.applications import (
    cd_significance,
    minimum_dissymmetry,
    required_photons_for_g,
)


class TestNoiseModel:
    def test_the_law_is_the_operator_variance_of_the_helicity_difference(self):
        """N coherent photons along x and the y mode squeezed in the
        quadrature that S3 reads: Var S3 = N e^{-2r} + sinh^2 r, and
        g = 2 S3/S0 has the variance of the calculator up to the photons
        of the squeezed mode, of relative size e^{2r} sinh^2 r / N."""
        from ultrafastq.gaussian_multimode import (
            MultimodeGaussianState,
            squeezer_symplectic,
        )
        from ultrafastq.structured_light import stokes_covariance

        for N in (1e4, 1e6):
            for r in (0.0, 0.3, 0.8, 1.5):
                probe = MultimodeGaussianState.vacuum(2).apply_symplectic(
                    squeezer_symplectic([0.0, r], [0.0, np.pi / 2])
                ).displace([np.sqrt(N), 0.0])
                sk = stokes_covariance(probe)
                assert abs(sk["S3_mean"]) < 1e-6 * N
                assert np.isclose(sk["S3_var"],
                                  N * np.exp(-2 * r) + np.sinh(r) ** 2,
                                  rtol=1e-7)
                var_g = 4.0 * sk["S3_var"] / sk["S0_mean"] ** 2
                out = minimum_dissymmetry(N, r=r)
                excess = np.exp(2 * r) * np.sinh(r) ** 2 / N
                assert abs(var_g / out["g_min_squeezed"] ** 2 - 1.0) < 1.1 * excess + 2.1 * np.sinh(r) ** 2 / N + 1e-9
                if excess < 1e-3:
                    assert np.isclose(np.sqrt(var_g) / out["g_min_vacuum"],
                                      np.exp(-r), rtol=1e-3)
                    assert np.isclose(out["advantage"],
                                      out["ideal_advantage"], rtol=1e-12)

    def test_shot_noise_floor_is_that_of_counting_the_two_helicities(self):
        """Independent Poisson counts of mean N (1 +- g/2)/2 in the two
        helicities: the estimate 2 (N+ - N-)/(N+ + N-) scatters by
        2/sqrt(N) around g."""
        rng = np.random.default_rng(3)
        N, g = 4.0e4, 0.03
        n_plus = rng.poisson(0.5 * N * (1 + g / 2), 200_000)
        n_minus = rng.poisson(0.5 * N * (1 - g / 2), 200_000)
        est = 2.0 * (n_plus - n_minus) / (n_plus + n_minus)
        out = minimum_dissymmetry(N)
        assert np.isclose(out["g_min_vacuum"], 2.0 / np.sqrt(N), rtol=1e-12)
        assert np.isclose(est.std(), out["g_min_vacuum"], rtol=0.01)
        assert abs(est.mean() - g) < 5 * out["g_min_vacuum"] / np.sqrt(est.size)

    def test_g_is_the_dissymmetry_factor_of_the_library(self):
        from ultrafastq.structured_light import dissymmetry

        a, c = 1.5, 0.5                       # I+ = |a + c|^2 = 4, I- = |a - c|^2 = 1
        out = cd_significance(np.array([4.0]), np.array([1.0]), 1e6)
        assert np.isclose(out["g"][0], dissymmetry(a, c)["g"])
        assert np.isclose(out["g"][0], 2 * (4 - 1) / (4 + 1))


class TestMinimumDissymmetry:

    def test_advantage_independent_of_N(self):
        a = minimum_dissymmetry(1e6, r=1.0)["advantage"]
        b = minimum_dissymmetry(1e10, r=1.0)["advantage"]
        assert np.isclose(a, b, rtol=1e-12)

    def test_g_min_scales_as_sqrt_N(self):
        a = minimum_dissymmetry(1e6)["g_min_vacuum"]
        b = minimum_dissymmetry(1e8)["g_min_vacuum"]
        assert np.isclose(a / b, 10.0, rtol=1e-9)

    def test_dark_floor_caps_advantage(self):
        # heavy dark noise: squeezing barely helps
        out = minimum_dissymmetry(1e8, r=1.5, dark_var=1e-6)
        assert out["dark_limited"]
        assert out["advantage"] > np.exp(-1.5) * 2   # far from ideal
        # clean: recovers the ideal
        clean = minimum_dissymmetry(1e8, r=1.5, dark_var=0.0)
        assert np.isclose(clean["advantage"], np.exp(-1.5),
                          rtol=1e-12)


class TestRequiredPhotons:
    def test_budget_ratio_is_e_minus_2r(self):
        for r in (0.5, 1.2):
            out = required_photons_for_g(1e-4, r=r)
            assert np.isclose(out["budget_ratio"], np.exp(-2 * r),
                              rtol=1e-12)

    def test_scales_as_inverse_g_squared(self):
        a = required_photons_for_g(1e-4)["photons_vacuum"]
        b = required_photons_for_g(2e-4)["photons_vacuum"]
        assert np.isclose(a / b, 4.0, rtol=1e-9)

    def test_below_dark_floor_raises(self):
        import pytest

        with pytest.raises(ValueError):
            required_photons_for_g(1e-6, dark_var=1e-6)

    def test_roundtrip_with_minimum(self):
        req = required_photons_for_g(1e-4, r=0.0, confidence=0.95,
                                     power=0.9)
        from scipy.stats import norm
        z = norm.ppf(0.95) + norm.ppf(0.9)
        md = minimum_dissymmetry(req["photons_vacuum"], snr=z)
        assert np.isclose(md["g_min_vacuum"], 1e-4, rtol=1e-6)


class TestCDSignificance:
    def test_significance_and_detection(self):
        omega = np.linspace(0, 1, 50)
        base = np.exp(-((omega - 0.5) / 0.1) ** 2)
        g_true = 0.01
        ip = base * (1 + g_true / 2)
        im = base * (1 - g_true / 2)
        out = cd_significance(ip, im, 1e8)
        assert np.isclose(out["g"][np.argmax(base)], g_true, rtol=1e-6)
        assert out["peak_significance"] > 5.0
        assert out["detected_5sigma"]

    def test_significance_scales_sqrt_N(self):
        omega = np.linspace(0, 1, 20)
        base = np.exp(-((omega - 0.5) / 0.1) ** 2) + 1e-9
        ip, im = base * 1.01, base * 0.99
        s1 = cd_significance(ip, im, 1e6)["peak_significance"]
        s2 = cd_significance(ip, im, 1e8)["peak_significance"]
        assert np.isclose(s2 / s1, 10.0, rtol=1e-6)

    def test_squeezing_boosts_significance(self):
        omega = np.linspace(0, 1, 20)
        base = np.exp(-((omega - 0.5) / 0.1) ** 2) + 1e-9
        ip, im = base * 1.001, base * 0.999
        plain = cd_significance(ip, im, 1e7, r=0.0)["peak_significance"]
        sq = cd_significance(ip, im, 1e7, r=1.0)["peak_significance"]
        assert np.isclose(sq / plain, np.exp(1.0), rtol=1e-6)
