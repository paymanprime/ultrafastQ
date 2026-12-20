"""Ultrafast squeezed light and its uncertainty dynamics."""
import numpy as np

from ultrafastq.applications import (
    band_properties,
    encoding_error,
    kerr_shear_covariance,
    optimal_squeezing,
    rotated_amplitude_variance,
    uncertainty_dynamics,
)


def test_ultrafast_squeezing():
    b = band_properties(0.4, 0.8)
    assert abs(b["octaves"] - 1) < 1e-12 and abs(b["tl_fwhm_fs"] - 0.4413 / 0.4) < 1e-12
    cov = kerr_shear_covariance(0.7)
    assert abs(np.linalg.det(cov) - 1) < 1e-12
    o = optimal_squeezing(0.7)
    assert abs(o["v_min"] - o["v_min_numeric"]) < 1e-12 and o["v_min"] * o["v_max"] > 0.999
    assert abs(rotated_amplitude_variance(0.7, 0.0) - 1) < 1e-12
    assert rotated_amplitude_variance(0.7, -o["angle"]) < 1
    t = np.linspace(-3, 3, 301)
    d = uncertainty_dynamics(t, np.exp(-t**2), peak_phase=0.8)
    assert abs(d["t_min_fs"]) < 0.05 and d["min_variance"] < 1
    assert encoding_error(0.8) < encoding_error(0.0) < encoding_error(0.8, basis_match=False)
