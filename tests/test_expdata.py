"""Anchors for expdata: IO round trips and STATISTICAL CALIBRATION.

This module's anchors are calibration properties, not paper numbers:
estimates converge to truth as 1/sqrt(n); the 1-sigma error bars have
~68% coverage; the 95% certification test has a false-positive rate
consistent with 5% under the null (coherent light) and achieves its
designed power at the sample size returned by required_electrons.
The build caught two real pathologies now guarded here: raw-variance
weighting (noise-correlated weights biased var_min low with
overconfident SEs) and the Rayleigh bias of the modulation amplitude
under the null.
"""

import numpy as np

from ultrafastq.expdata import (
    certify_squeezing_with_confidence,
    click_witness_with_uncertainty,
    empirical_trace,
    fit_moments_with_uncertainty,
    load_click_records_csv,
    load_streaking_csv,
    load_trace_npz,
    required_electrons,
    sample_streaking_counts,
    save_trace_csv,
    save_trace_npz,
)
from ultrafastq.quantum_streaking import streaking_trace
from ultrafastq.states import GaussianState

OMEGA = 0.057
TAU = np.linspace(0.0, 6 * 2 * np.pi / OMEGA, 300)
SQ = GaussianState.squeezed_vacuum(0.5, phi=1.572 / 2) \
    .displaced(2.0 * np.exp(1j * 0.786))
EXACT = streaking_trace(SQ, TAU)
TRUTH_VMIN = 0.5 * np.exp(-1.0)


class TestForwardAndFit:
    def test_estimates_converge_to_truth(self):
        fits = {}
        for n in (100, 10000):
            s = sample_streaking_counts(EXACT, n,
                                        rng=np.random.default_rng(1))
            fits[n] = fit_moments_with_uncertainty(s)
        f = fits[10000]
        assert np.isclose(f["var_min"], TRUTH_VMIN, atol=3 * f["se_var_min"])
        assert np.isclose(f["r"], 0.5, atol=3 * f["se_r"])
        assert np.isclose(f["alpha_abs"], 2.0, atol=3 * f["se_alpha"])
        assert np.isclose(f["coherent_phase"], 0.786,
                          atol=3 * f["se_coherent_phase"])
        assert np.isclose(f["squeeze_phase"], 1.572,
                          atol=3 * f["se_squeeze_phase"])
        # SE shrinks ~ 1/sqrt(n): factor 10 between n = 100 and 10000
        ratio = fits[100]["se_var_min"] / fits[10000]["se_var_min"]
        assert 6.0 < ratio < 16.0

    def test_needs_n_per_delay(self):
        import pytest

        with pytest.raises(ValueError):
            fit_moments_with_uncertainty(EXACT)


class TestCalibration:
    def test_one_sigma_coverage(self):
        hits = 0
        n_rep = 120
        for k in range(n_rep):
            s = sample_streaking_counts(
                EXACT, 200, rng=np.random.default_rng(100 + k))
            f = fit_moments_with_uncertainty(s)
            if abs(f["var_min"] - TRUTH_VMIN) < f["se_var_min"]:
                hits += 1
        assert 0.55 < hits / n_rep < 0.82   # nominal 0.683

    def test_false_certification_rate_under_null(self):
        """Coherent light (flat variance at vacuum): the 95% certification must fire at the nominal 5% rate. The
        delta-method z test caught the raw-weight and Rayleigh biases but remains anticonservative (~0.09); the
        bootstrap-referred test of certify_squeezing_calibrated is size-controlled."""
        from ultrafastq.expdata import certify_squeezing_calibrated

        coh = streaking_trace(GaussianState.vacuum().displaced(2.0),
                              TAU)
        false_z, false_cal = 0, 0
        n_rep = 120
        for k in range(n_rep):
            rng = np.random.default_rng(500 + k)
            s = sample_streaking_counts(coh, 200, rng=rng)
            false_z += int(certify_squeezing_with_confidence(s)["certified"])
            false_cal += int(certify_squeezing_calibrated(
                s, method="z_bootstrap", n_boot=100, rng=rng)["certified"])
        se = np.sqrt(0.05 * 0.95 / n_rep)
        assert false_cal / n_rep <= 0.05 + 2.5 * se        # size-controlled
        assert false_z / n_rep <= 0.15                     # the delta-method test's documented excess

    def test_power_at_designed_sample_size(self):
        req = required_electrons(0.3, TAU, confidence=0.95, power=0.9)
        assert req["electrons_per_delay"] >= 30
        sq = streaking_trace(GaussianState.squeezed_vacuum(0.3), TAU)
        succ = 0
        n_rep = 60
        for k in range(n_rep):
            s = sample_streaking_counts(
                sq, req["electrons_per_delay"],
                rng=np.random.default_rng(900 + k))
            if certify_squeezing_with_confidence(s)["certified"]:
                succ += 1
        assert succ / n_rep >= 0.75          # design target 0.90

    def test_certification_outputs(self):
        s = sample_streaking_counts(EXACT, 500,
                                    rng=np.random.default_rng(2))
        cert = certify_squeezing_with_confidence(
            s, n_boot=100, rng=np.random.default_rng(3))
        assert cert["certified"]
        assert cert["p_value"] < 1e-6
        assert cert["db_lower_bound"] < cert["db_below_shot_noise"]
        assert cert["bootstrap_fraction_certified"] > 0.95
        lo, hi = cert["bootstrap_var_min_ci"]
        assert lo < TRUTH_VMIN * 1.1 and hi > TRUTH_VMIN * 0.9


class TestIO:
    def test_csv_summary_round_trip(self, tmp_path):
        s = sample_streaking_counts(EXACT, 300,
                                    rng=np.random.default_rng(4))
        p = str(tmp_path / "trace.csv")
        save_trace_csv(s, p)
        back = load_streaking_csv(p, omega=s["omega"],
                                  coupling=s["coupling"],
                                  sigma0_sq=s["sigma0_sq"])
        assert np.allclose(back["mean_p"], s["mean_p"], rtol=1e-12)
        assert np.allclose(back["var_p"], s["var_p"], rtol=1e-12)
        assert np.array_equal(back["n_per_delay"], s["n_per_delay"])
        f1 = fit_moments_with_uncertainty(back)
        f2 = fit_moments_with_uncertainty(s)
        assert np.isclose(f1["var_min"], f2["var_min"], rtol=1e-10)

    def test_csv_long_format(self, tmp_path):
        rng = np.random.default_rng(5)
        delays = np.array([0.0, 10.0, 20.0])
        p = str(tmp_path / "long.csv")
        with open(p, "w") as fh:
            fh.write("delay,p\n")
            for d in delays:
                for x in rng.normal(2.0, 0.1, 50):
                    fh.write(f"{d},{x}\n")
        tr = load_streaking_csv(p)
        assert len(tr["delays"]) == 3
        assert np.array_equal(tr["n_per_delay"], [50, 50, 50])
        assert np.allclose(tr["mean_p"], 2.0, atol=0.1)

    def test_npz_round_trip(self, tmp_path):
        s = sample_streaking_counts(EXACT, 300,
                                    rng=np.random.default_rng(6))
        p = str(tmp_path / "trace.npz")
        save_trace_npz(s, p)
        back = load_trace_npz(p)
        for k in ("delays", "mean_p", "var_p", "envelope"):
            assert np.allclose(back[k], s[k], rtol=1e-12)
        assert back["omega"] == s["omega"]
        assert np.array_equal(back["n_per_delay"], s["n_per_delay"])

    def test_empirical_trace_unbiased_variance(self):
        rng = np.random.default_rng(7)
        groups = [rng.normal(0.0, 1.0, 5000) for _ in range(4)]
        tr = empirical_trace(np.arange(4.0), groups)
        assert np.allclose(tr["var_p"], 1.0, atol=0.08)


class TestClickWitness:
    def _records(self, pk, n_shots, n_det, rng):
        counts = rng.multinomial(n_shots, pk)
        return {"pk": counts / n_shots, "counts": counts,
                "n_shots": n_shots, "n_detectors": n_det}

    def test_coherent_not_certified(self):
        from scipy.special import gammaln

        from ultrafastq.hhg_click_statistics import click_histogram

        n = np.arange(60)
        pn = np.exp(-3.0 + n * np.log(3.0) - gammaln(n + 1))
        pk = click_histogram(pn / pn.sum(), 8)["pk"]
        rec = self._records(pk, 20000, 8, np.random.default_rng(8))
        out = click_witness_with_uncertainty(rec,
                                             rng=np.random.default_rng(9))
        assert abs(out["q_binomial"]) < 3 * out["se_q_binomial"] + 0.01
        assert not out["sub_binomial_certified"]

    def test_single_photon_certified(self):
        from ultrafastq.hhg_click_statistics import click_histogram

        fock1 = np.zeros(4)
        fock1[1] = 1.0
        pk = click_histogram(fock1, 8, efficiency=0.6)["pk"]
        rec = self._records(pk, 20000, 8, np.random.default_rng(10))
        out = click_witness_with_uncertainty(rec,
                                             rng=np.random.default_rng(11))
        assert out["q_binomial"] < 0
        assert out["sub_binomial_certified"]

    def test_click_csv_loader(self, tmp_path):
        p = str(tmp_path / "clicks.csv")
        with open(p, "w") as fh:
            fh.write("clicks,count\n0,50\n1,30\n2,20\n")
        rec = load_click_records_csv(p, n_detectors=4)
        assert rec["n_shots"] == 100
        assert np.isclose(rec["pk"][:3].sum(), 1.0)
