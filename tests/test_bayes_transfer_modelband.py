"""Bayes factors with explicit priors, the derived linear transfer with minimal
added noise, and the model band of a design number."""

import numpy as np
import pytest

from ultrafastq.casestudies import bsv_extension_model_band
from ultrafastq.drivers import AmplitudeSqueezedDriver, CoherentDriver
from ultrafastq.expdata import (
    bayes_factor_laplace,
    bayes_factor_report,
    sample_streaking_counts,
)
from ultrafastq.experiment import harmonic_quantum_state
from ultrafastq.media import GasJet
from ultrafastq.quantum_streaking import streaking_trace
from ultrafastq.states import GaussianState
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

W = 0.057
TAU = np.linspace(0, 4 * 2 * np.pi / W, 96)


def test_r10_bayes_factors_agree_and_prior_is_explicit():
    rng = np.random.default_rng(3)
    for st, lo, hi in ((GaussianState.squeezed_vacuum(0.05).displaced(2.0), 5.0, 30.0), (GaussianState.coherent(2.0), -3.0, 1.0)):
        tr = sample_streaking_counts(streaking_trace(st, TAU, omega=W), 300, rng)
        rep = bayes_factor_report(tr, n_grid=41)
        assert lo < rep["log10_bf_bic"] < hi
        assert abs(rep["log10_bf_laplace"] - rep["log10_bf_quadrature"]) < 0.2      # Laplace vs exact quadrature
        assert abs(rep["log10_bf_bic"] - rep["log10_bf_laplace"]) < 1.0            # BIC within one decade
        assert "uniform" in rep["prior"]
    lap = bayes_factor_laplace(tr)
    assert set(lap) >= {"lnZ1", "lnZ0", "prior", "method"}


def test_r11_transfer_is_derived_orientation_preserving_and_minimal_noise_physical():
    w = wavelength_nm_to_omega_au(800.0)
    E0 = intensity_wcm2_to_E0_au(1.5e14)
    out = harmonic_quantum_state(AmplitudeSqueezedDriver(r=1.0, nbar=1e4), GasJet(0.5), E0, w, orders=(3, 5, 7),
                                 mode="linear_response", coupling=300.0, n_cycles=6, pts_per_cycle=100)
    L = out["transfer_map"]
    assert all(np.linalg.det(L[2 * k:2 * k + 2, :]) > 0 for k in range(3))        # orientation preserving
    assert out["noise_model"] == "minimal" and all(out["modes_physical"])
    assert 0.44 < out["squeezing"][3]["min_variance"] < 0.47 and out["photon_statistics"][3]["mandel_q"] < 0
    coh = harmonic_quantum_state(CoherentDriver(), GasJet(0.5), E0, w, orders=(3, 5, 7), mode="linear_response",
                                 coupling=300.0, n_cycles=6, pts_per_cycle=100)
    for q in (3, 5, 7):                                                            # coherent stays coherent (minimal noise)
        assert abs(coh["squeezing"][q]["min_variance"] - 0.5) < 0.01 and abs(coh["squeezing"][q]["max_variance"] - 0.5) < 0.01
    with pytest.raises(ValueError):
        harmonic_quantum_state(CoherentDriver(), GasJet(0.5), E0, w, orders=(3,), mode="linear_response", coupling=300.0,
                               n_cycles=6, pts_per_cycle=100, noise_model="nope")


def test_r13_model_band_and_quantile_definition():
    b = bsv_extension_model_band(1.0e14, 1, n_samples=4, pts_per_cycle=240)
    assert not b["sfa"]["grid_limited"] and not b["tdse"]["grid_limited"]
    assert not b["sfa"]["grid_limited_quantile99"] and not b["tdse"]["grid_limited_quantile99"]
    lo, hi = b["extension_band"]
    assert lo > 5 and hi / lo < 1.5                                                # engines agree within 50 % at 4 nodes
    assert b["sfa"]["extension_quantile99"] > b["sfa"]["extension"]                # tail quantile beyond the brightest node
    assert 0.8 < b["tdse"]["extension_quantile99"] / b["sfa"]["extension_quantile99"] < 1.25
    assert np.isclose(b["quantile99_over_mean"], 6.63, atol=0.05)
