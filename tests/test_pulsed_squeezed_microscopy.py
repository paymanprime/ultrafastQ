"""Terrasson, Madsen, Grim & Bowen, arXiv:2601.15565: bright pulsed squeezed light for microscopy."""
import numpy as np

from ultrafastq.applications import (
    efficiency_band,
    efficiency_for_band,
    generated_from_measured,
    inferred_efficiency,
    microscopy_gain,
    required_efficiency,
)


def test_loss_model():
    eta = inferred_efficiency(3.6, 15.4)
    assert abs(generated_from_measured(3.6, eta) - 15.4) < 1e-9
    assert generated_from_measured(3.6, 0.5) == np.inf
    b = efficiency_band(3.6, 15.4, 0.015)
    assert b["least_db"] < 15.4 < b["most_db"]
    assert abs(efficiency_for_band(3.6, 15.4, 0.0)) < 1e-15


def test_gains():
    g = microscopy_gain(3.0)
    assert abs(g["snr_power_gain"] * g["dose_fraction"] - 1) < 1e-12
    assert abs(g["snr_amplitude_gain"] ** 2 - g["snr_power_gain"]) < 1e-12
    assert required_efficiency(3.6, 15.4) == inferred_efficiency(3.6, 15.4)
