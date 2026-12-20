"""Anchors for the field-sensing layer (streaking sensor + EOS).

Calibration anchors: the analytic SE equals the Monte-Carlo scatter
of the full finite-statistics retrieval; SE scales as 1/sqrt(n) and
1/sqrt(delays); kappa cancels in the field-noise-dominated regime and
matters only against the sigma_0 wavepacket floor. Squeezed-reference
physics found during the build: the aligned advantage is real but
LESS than e^{-r} (the sampled quadrature rotates with delay), it
grows monotonically with r, anti-aligned squeezing is a penalty, and
the advantage dies at the sigma_0 floor. Detection designs achieve
their stated power in Monte Carlo, and the EOS budget scales with the
squeezed-to-vacuum variance ratio.
"""

import numpy as np

from ultrafastq.applications import (
    eos_sensing_budget,
    minimum_detectable_field,
    required_electrons_for_field,
    streaking_field_sensitivity,
)
from ultrafastq.expdata import (
    fit_moments_with_uncertainty,
    sample_streaking_counts,
)
from ultrafastq.quantum_streaking import streaking_trace
from ultrafastq.states import GaussianState

TAU = np.linspace(0.0, 6 * 2 * np.pi / 0.057, 300)


class TestSensitivityCalibration:
    def test_analytic_se_matches_monte_carlo(self):
        truth = GaussianState.vacuum().displaced(0.5)
        tr = streaking_trace(truth, TAU, sigma0_sq=2e-4)
        alphas = []
        for k in range(50):
            s = sample_streaking_counts(
                tr, 200, rng=np.random.default_rng(300 + k))
            alphas.append(fit_moments_with_uncertainty(s)["alpha_abs"])
        sens = streaking_field_sensitivity(delays=TAU,
                                           electrons_per_delay=200)
        ratio = np.std(alphas) / sens["se_alpha"]
        assert 0.75 < ratio < 1.25

    def test_scaling_in_electrons_and_delays(self):
        s1 = streaking_field_sensitivity(delays=TAU,
                                         electrons_per_delay=200)
        s2 = streaking_field_sensitivity(delays=TAU,
                                         electrons_per_delay=800)
        assert np.isclose(s1["se_alpha"] / s2["se_alpha"], 2.0,
                          rtol=0.02)
        half = TAU[::2]
        s3 = streaking_field_sensitivity(delays=half,
                                         electrons_per_delay=200)
        assert np.isclose(s3["se_alpha"] / s1["se_alpha"],
                          np.sqrt(2.0), rtol=0.05)

    def test_kappa_regimes(self):
        """kappa cancels when field noise dominates; SE ~ sigma0/kappa
        at the wavepacket floor."""
        a = streaking_field_sensitivity(delays=TAU, coupling=0.04,
                                        sigma0_sq=1e-6)
        b = streaking_field_sensitivity(delays=TAU, coupling=0.08,
                                        sigma0_sq=1e-6)
        assert np.isclose(a["se_alpha"] / b["se_alpha"], 1.0,
                          rtol=0.02)
        c = streaking_field_sensitivity(delays=TAU, coupling=0.04,
                                        sigma0_sq=8e-2)
        d = streaking_field_sensitivity(delays=TAU, coupling=0.08,
                                        sigma0_sq=8e-2)
        assert np.isclose(c["se_alpha"] / d["se_alpha"], 2.0,
                          rtol=0.05)


class TestSqueezedReference:
    def test_aligned_advantage_monotone_but_below_e_r(self):
        ratios = []
        for r in (0.4, 0.8, 1.2):
            s = streaking_field_sensitivity(
                GaussianState.squeezed_vacuum(r, phi=0.0),
                delays=TAU, sigma0_sq=1e-6)
            ratios.append(s["advantage_vs_vacuum"])
            assert np.exp(-r) < ratios[-1] < 1.0
        assert ratios[0] > ratios[1] > ratios[2]

    def test_anti_aligned_penalty(self):
        s = streaking_field_sensitivity(
            GaussianState.squeezed_vacuum(0.8, phi=np.pi / 2),
            delays=TAU, sigma0_sq=1e-6)
        assert s["advantage_vs_vacuum"] > 1.3

    def test_sigma0_floor_kills_advantage(self):
        s = streaking_field_sensitivity(
            GaussianState.squeezed_vacuum(0.8, phi=0.0),
            delays=TAU, sigma0_sq=5e-3)
        assert abs(s["advantage_vs_vacuum"] - 1.0) < 0.05


class TestDetectionDesign:
    def test_minimum_detectable_power_in_monte_carlo(self):
        """Inject exactly alpha_min; the one-sided detection
        alpha_hat/SE > z_conf must fire at >= power - margin."""
        from scipy.stats import norm

        md = minimum_detectable_field(delays=TAU,
                                      electrons_per_delay=200,
                                      confidence=0.95, power=0.9)
        a_min = md["alpha_min"]
        tr = streaking_trace(
            GaussianState.vacuum().displaced(a_min), TAU)
        z_c = norm.ppf(0.95)
        hits = 0
        n_rep = 50
        for k in range(n_rep):
            s = sample_streaking_counts(
                tr, 200, rng=np.random.default_rng(700 + k))
            f = fit_moments_with_uncertainty(s)
            if f["alpha_abs"] / f["se_alpha"] > z_c:
                hits += 1
        assert hits / n_rep >= 0.75      # design target 0.90

    def test_required_electrons_roundtrip(self):
        req = required_electrons_for_field(0.01, delays=TAU)
        sens = streaking_field_sensitivity(
            delays=TAU, electrons_per_delay=req["electrons_per_delay"])
        assert sens["se_alpha"] <= req["se_at_requirement"] * 1.02
        again = required_electrons_for_field(0.01, delays=TAU)
        assert again["electrons_per_delay"] == \
            req["electrons_per_delay"]


class TestEOSBudget:
    def test_squeezed_gate_reduces_shots(self):
        vac = eos_sensing_budget(0.1, squeeze_M=0.0)
        sq = eos_sensing_budget(0.1, squeeze_M=5.0)
        assert sq["variance_ratio"] < 1.0
        assert sq["shots_required"] < vac["shots_required"]
        assert np.isclose(
            sq["shots_required"] / vac["shots_required"],
            sq["variance_ratio"], rtol=0.02)
        assert vac["variance_ratio"] == 1.0

    def test_budget_scales_with_signal(self):
        a = eos_sensing_budget(0.1)["shots_required"]
        b = eos_sensing_budget(0.2)["shots_required"]
        assert np.isclose(a / b, 4.0, rtol=0.02)
