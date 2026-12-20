"""Guitter et al., Opt. Lett. 50, 7532 (2025): accidental coincidences in camera-based EPR-Reid certification."""
import numpy as np

from ultrafastq.measure import (
    accidental_fraction,
    background_variance,
    certification_fraction,
    epr_factor,
    fitted_width,
    formal_certification_fraction,
    formal_width,
    histogram_variance,
    spad_array_sensor,
    tpx3cam_sensor,
)


def test_presets():
    t, s = tpx3cam_sensor(), spad_array_sensor()
    assert t.grid.n_pixels == 65536 and s.grid.n_pixels == 2048
    assert abs(t.grid.pitch - 55e-6) < 1e-15


def test_widths_and_thresholds():
    assert abs(background_variance(6.0) - 6.0) < 1e-15
    assert abs(formal_width(1.0, 0.0, 40.0) - 1.0) < 1e-15
    assert abs(formal_width(0.7, 0.05, 25.0) ** 2 - histogram_variance(0.7, 0.05, 25.0)) < 1e-6
    assert abs(fitted_width(1.0, 0.0, 40.0, offset=False) - 1.0) < 1e-6
    assert fitted_width(1.0, 0.5, 40.0, offset=False) > fitted_width(1.0, 0.1, 40.0, offset=False)
    for p in (0.1, 0.3):
        assert abs(certification_fraction(p, extent_ratio=20.0) - formal_certification_fraction(p, extent_ratio=20.0)) < 1e-9
    assert certification_fraction(0.132, method="gaussian") > 10 * certification_fraction(0.132)


def test_accidental_fraction_and_methods():
    f = accidental_fraction(np.array([0.0, 1.0, 3.0]), 1.0)
    assert np.allclose(f, [0.0, 0.5, 0.75])
    s0 = np.sqrt(0.2)
    kw = dict(extent_x=30 * s0, extent_k=30 * s0)
    assert epr_factor(s0, s0, 0.05, method="formal", **kw) > 0.5 > epr_factor(s0, s0, 0.05, method="gaussian_offset", **kw)
