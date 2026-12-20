"""Lyu et al. 2026: attosecond quantum-optical spectroscopy with entangled photon pairs."""
from math import comb

import numpy as np
import pytest

from ultrafastq.qhhg import (
    DRIVER_MODES,
    cross_correlation_map,
    driver_shape,
    effective_nonlinearity_from_g2,
    g2_spectrum,
    harmonic_g2,
    mechanism_label,
    perturbative_bsv_g2,
    sbe_nonlinearity_scan,
)
from ultrafastq.strong_field import intensity_moment_ratio

ORDERS = list(range(2, 11))


def test_driver_shapes_and_closed_forms():
    assert driver_shape("bsv") == 0.5 and driver_shape("thermal") == 1.0
    assert not np.isfinite(driver_shape("coherent")) and set(DRIVER_MODES) >= {"bsv", "thermal", "coherent"}
    with pytest.raises(ValueError):
        driver_shape("laser")
    for n in (1, 2, 3, 4):
        assert abs(harmonic_g2(n, "thermal") - comb(2 * n, n)) < 1e-6 * comb(2 * n, n)
        assert abs(harmonic_g2(n, "bsv") / perturbative_bsv_g2(n) - 1) < 1e-9
    assert abs(harmonic_g2(1, "bsv") - 3.0) < 1e-9 and abs(harmonic_g2(1, "thermal") - 2.0) < 1e-9
    assert abs(harmonic_g2(7, "coherent") - 1.0) < 1e-12
    assert abs(harmonic_g2(3.0, 0.5) - intensity_moment_ratio(6.0, 0.5) / intensity_moment_ratio(3.0, 0.5) ** 2) < 1e-9


def test_monotonicity_and_inversion():
    vals = [harmonic_g2(n, "bsv") for n in (0.5, 1.0, 2.0, 4.0, 8.0)]
    assert all(b > a for a, b in zip(vals, vals[1:]))
    for n in (0.8, 3.7, 9.0):
        assert abs(effective_nonlinearity_from_g2(harmonic_g2(n, "bsv"), "bsv")["nonlinearity"] - n) < 1e-6
    assert np.isnan(effective_nonlinearity_from_g2(0.5, "bsv")["nonlinearity"])      # below one: not these statistics
    assert effective_nonlinearity_from_g2(1.0001, "bsv")["nonlinearity"] < 0.01       # just above one: a tiny nonlinearity


def test_cross_correlation_map():
    m = cross_correlation_map([1.0, 2.0, 5.0], "bsv")
    assert m["symmetric"] and m["min"] > 1.0
    assert abs(m["diagonal"][1] - harmonic_g2(2.0, "bsv")) < 1e-9
    mi = cross_correlation_map([1.0, 2.0, 5.0], "bsv", correlated=False)
    assert np.allclose(mi["map"], 1.0)
    coh = cross_correlation_map([1.0, 3.0], "coherent")
    assert np.allclose(coh["map"], 1.0)


def test_mechanism_labels():
    assert mechanism_label(8, 8.0) == "perturbative"
    assert mechanism_label(8, 3.0) == "saturated"
    assert mechanism_label(8, 13.0) == "superperturbative"


def test_bloch_scan_and_turnover():
    sc = sbe_nonlinearity_scan(ORDERS, e0=0.0015)
    assert sc["nonlinearity"].shape == (len(ORDERS),) and np.all(sc["standard_error"] >= 0)
    assert sc["plateau_ratio"] < 1.0                                     # below the order in the plateau
    strong = sbe_nonlinearity_scan(ORDERS, e0=0.003)                     # and below the low orders at a stronger drive
    assert strong["plateau_ratio"] < strong["low_order_ratio"] and strong["plateau_ratio"] < 1.0
    g = g2_spectrum(ORDERS, modes="bsv", e0=0.0015)
    assert g["reference_monotonic"] and not g["monotonic"]
    assert np.all(g["g2"] > 1) and len(g["labels"]) == len(ORDERS)
    supplied = g2_spectrum([2, 3, 4], modes="thermal", nonlinearities=[2.0, 3.0, 4.0])
    assert supplied["scan"] is None and supplied["monotonic"]
