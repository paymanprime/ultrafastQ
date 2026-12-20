"""LIGO squeezing, memory-robust Bell p-values, noiseless amplification."""
import numpy as np

from ultrafastq.applications import (
    chain_efficiency,
    detection_rate_gain,
    radiation_pressure_factor,
    shot_noise_amplitude_factor,
    source_purity,
)
from ultrafastq.channels import effective_parameters, fock_amplified_negativity, lossy_tmsv_covariance, recovery
from ultrafastq.expdata import binomial_pvalue, empirical_tail, gaussian_pvalue, memory_local_model, rounds_for_pvalue


def test_gravitational_wave_squeezing():
    assert abs(detection_rate_gain(0.14) - 0.481544) < 1e-6
    eta = chain_efficiency(7.2, 2.7)
    assert 0.5 < eta < 0.65
    assert abs(shot_noise_amplitude_factor(20.0) - 0.1) < 1e-12
    assert radiation_pressure_factor(7.6, eta) > 1 and abs(radiation_pressure_factor(7.6, 0.0) - 1) < 1e-12
    assert abs(source_purity(6.0, 6.0) - 1) < 1e-12 and source_purity(6.0, 9.0) < 1


def test_bell_pvalues():
    assert abs(binomial_pvalue(0, 50) - 1) < 1e-12
    assert binomial_pvalue(80, 100) < binomial_pvalue(78, 100)
    assert gaussian_pvalue(854, 1000) < binomial_pvalue(854, 1000)
    n = rounds_for_pvalue(1e-3)
    assert n > 0 and binomial_pvalue(int(np.ceil(n * 0.8536)), n) <= 1e-3
    wins = memory_local_model(100, n_trials=5000, seed=3)
    assert empirical_tail(wins, 85) <= binomial_pvalue(85, 100) + 0.01


def test_noiseless_amplification():
    assert effective_parameters(0.3, 0.5, 1.0)["transmission"] == 0.5
    rec = recovery(0.4, 0.3, 1.6)
    assert rec["after"] > rec["before"] > 0
    fk = fock_amplified_negativity(0.4, 0.3, 1.6, cutoff=22)
    assert abs(fk["log_negativity"] - rec["after"]) < 1e-5
    cov = lossy_tmsv_covariance(0.4, 1.0)
    assert np.allclose(cov, cov.T) and abs(cov[0, 0] - 0.5 * np.cosh(2 * np.arctanh(0.4))) < 1e-12
