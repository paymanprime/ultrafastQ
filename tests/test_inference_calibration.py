"""Size calibration of the streaking certification.

The delta-method z test is anticonservative at small n; the tests below
pin the size of the bootstrap-referred test to its nominal level within
Monte-Carlo error, document the failure of the asymptotic LR reference,
and check that power is retained.
"""

import numpy as np
import pytest

from ultrafastq.expdata import (
    METHODS,
    certify_squeezing_calibrated,
    certify_squeezing_with_confidence,
    lr_statistic,
    power_curve,
    sample_streaking_counts,
    size_calibration_curve,
)
from ultrafastq.quantum_streaking import streaking_trace
from ultrafastq.states import GaussianState

W = 0.057
TAU = np.linspace(0.0, 6 * 2 * np.pi / W, 200)
NULL = streaking_trace(GaussianState.coherent(2.0), TAU, omega=W)


class TestStatistics:
    def test_lr_zero_when_no_evidence(self):
        rng = np.random.default_rng(1)
        tr = sample_streaking_counts(NULL, 200, rng)
        lr = lr_statistic(tr, tr["coupling"] ** 2 * 0.5)
        if lr["v_min_momentum"] >= tr["coupling"] ** 2 * 0.5:
            assert lr["lambda"] == 0.0
        else:
            assert lr["lambda"] >= 0.0 and lr["loglik_free"] >= lr["loglik_null"] - 1e-9

    def test_bootstrap_critical_value_exceeds_normal(self):
        """Under the least-favourable null the z statistic has a heavier
        upper tail than N(0,1): its 95 % quantile exceeds 1.645."""
        rng = np.random.default_rng(2)
        tr = sample_streaking_counts(NULL, 300, rng)
        out = certify_squeezing_calibrated(tr, method="z_bootstrap", n_boot=400, rng=rng)
        assert out["critical_value"] > 1.645
        assert out["null"] == "least_favorable"

    def test_methods_and_errors(self):
        rng = np.random.default_rng(3)
        tr = sample_streaking_counts(NULL, 200, rng)
        for m in METHODS:
            out = certify_squeezing_calibrated(tr, method=m, n_boot=30, rng=rng)
            assert 0.0 <= out["p_value"] <= 1.0 and "certified" in out
        assert certify_squeezing_calibrated(tr, method="lr_bartlett", n_boot=30, rng=rng)["bartlett_factor"] > 1.0
        with pytest.raises(ValueError):
            certify_squeezing_calibrated(tr, method="nope")
        assert "anticonservative" in certify_squeezing_with_confidence(tr)["calibration_note"]

    def test_strong_squeezing_certified_by_all_methods(self):
        rng = np.random.default_rng(4)
        alt = streaking_trace(GaussianState.squeezed_vacuum(0.6).displaced(2.0), TAU, omega=W)
        tr = sample_streaking_counts(alt, 300, rng)
        for m in ("z", "z_bootstrap", "lr_bootstrap", "lr_bartlett"):
            assert certify_squeezing_calibrated(tr, method=m, n_boot=60, rng=rng)["certified"], m


class TestSizeAndPower:
    def test_bootstrap_test_is_size_controlled(self):
        rng = np.random.default_rng(10)
        sc = size_calibration_curve(NULL, 300, methods=("z", "z_bootstrap"), n_datasets=160,
                                    n_boot=100, nominal_levels=(0.05, 0.1), rng=rng)
        se = np.sqrt(0.05 * 0.95 / 160)
        assert sc["size"]["z_bootstrap"][0] <= 0.05 + 2.5 * se
        assert sc["size"]["z_bootstrap"][1] <= 0.1 + 2.5 * np.sqrt(0.1 * 0.9 / 160)
        # the delta-method test is the anticonservative one
        assert sc["size"]["z"][0] >= sc["size"]["z_bootstrap"][0] - 2 * se

    def test_asymptotic_lr_reference_fails(self):
        """Documented failure: the ½χ²₀+½χ²₁ reference is far too small
        because the modulation phase is unidentified under H0."""
        rng = np.random.default_rng(11)
        sc = size_calibration_curve(NULL, 200, methods=("lr_asymptotic",), n_datasets=80,
                                    n_boot=1, nominal_levels=(0.05,), rng=rng)
        assert sc["size"]["lr_asymptotic"][0] > 0.09

    def test_power_retained(self):
        rng = np.random.default_rng(12)
        alt = streaking_trace(GaussianState.squeezed_vacuum(0.25).displaced(2.0), TAU, omega=W)
        pw = power_curve(alt, 300, methods=("z", "z_bootstrap"), n_datasets=60, n_boot=80, rng=rng)
        assert pw["z_bootstrap"] >= 0.9 and pw["z_bootstrap"] >= pw["z"] - 0.1
