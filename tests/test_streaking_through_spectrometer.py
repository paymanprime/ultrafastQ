"""Streaking certification through an electron spectrometer."""
import numpy as np
import pytest

from ultrafastq.expdata import calibration_reference, certify_against_calibration, sample_streaking_counts
from ultrafastq.expdata.calibration import certification_budget
from ultrafastq.povm.electron_spectrometer import ElectronSpectrometer
from ultrafastq.quantum_streaking import streaking_trace
from ultrafastq.states import GaussianState

W = 0.057
TAU = np.linspace(0.0, 3 * 2 * np.pi / W, 240)[:96]
SQ = streaking_trace(GaussianState.squeezed_vacuum(0.5, phi=0.2).displaced(10.0), TAU, omega=W)
CO = streaking_trace(GaussianState.vacuum().displaced(10.0), TAU, omega=W)
REAL = ElectronSpectrometer(efficiency=0.5, resolution=0.03, relative_resolution=0.01, background_per_delay=0.5, window=(0.5, 3.5))


def test_the_noiseless_limit_is_bit_identical():
    a = sample_streaking_counts(SQ, 500, np.random.default_rng(3))
    b = sample_streaking_counts(SQ, 500, np.random.default_rng(3), spectrometer=ElectronSpectrometer())
    assert np.array_equal(a["mean_p"], b["mean_p"]) and np.array_equal(a["var_p"], b["var_p"]) and "variance_se" not in b
    with pytest.raises(ValueError):
        ElectronSpectrometer(background_per_delay=1.0)                      # a background needs a window
    with pytest.raises(ValueError):
        ElectronSpectrometer(efficiency=0.0)


def test_detected_moments_and_response():
    d = ElectronSpectrometer(efficiency=0.5, resolution=0.03)
    rng = np.random.default_rng(5)
    p = d.detect(rng.normal(2.0, 0.05, 200000), rng)
    mom = d.moments(2.0, 0.05**2, 200000)
    assert abs(p.size / mom["n"] - 1) < 0.01 and abs(p.var() / mom["var"] - 1) < 0.01
    grid = np.linspace(1.5, 2.5, 201)
    R = ElectronSpectrometer(efficiency=0.8, resolution=0.02).response_matrix(grid)
    assert abs(R[:, 100].sum() - 0.8) < 1e-3                                 # columns carry the efficiency


def test_budget_against_monte_carlo():
    bud = certification_budget(SQ, CO, 2000, REAL)
    rng = np.random.default_rng(11)
    dm, se = [], []
    for _ in range(80):
        c = certify_against_calibration(sample_streaking_counts(SQ, 2000, rng, spectrometer=REAL),
                                        calibration_reference(sample_streaking_counts(CO, 2000, rng, spectrometer=REAL)))
        dm.append(c["excess_min_momentum"])
        se.append(c["se_excess_min"])
    sd = float(np.std(dm, ddof=1))
    assert 0.8 < sd / bud["se"] < 1.2 and 0.8 < np.mean(se) / sd < 1.2      # 80 runs: the SD is known to about 8 %
    assert abs(np.mean(dm) - bud["excess_min"].value) < 3 * sd / np.sqrt(len(dm))
    assert bud["electrons_needed"] > bud["electrons_needed_ideal_detector"] and not bud["background_limited"]


def test_background_limited_runs_are_flagged():
    heavy = ElectronSpectrometer(efficiency=0.5, resolution=0.03, background_per_delay=3.0, window=(0.5, 3.5))
    assert certification_budget(SQ, CO, 2000, heavy)["background_limited"]
    rng = np.random.default_rng(2)
    c = certify_against_calibration(sample_streaking_counts(SQ, 2000, rng, spectrometer=heavy),
                                    calibration_reference(sample_streaking_counts(CO, 2000, rng, spectrometer=heavy)))
    assert c["background_limited"] and not c["certified"]
