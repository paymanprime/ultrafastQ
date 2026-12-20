"""Horsley & Baker, Phys. Rev. A 111, 053511 (2025): time-varying Drude media in macroscopic QED."""
import numpy as np

from ultrafastq.propagation import (
    adiabatic_permittivity,
    coupling_noise_correlation,
    reservoir_noise_correlation,
    reservoir_noise_decomposition,
    stationary_noise_correlation,
    step_permittivities,
    stepanov_permittivity,
    stepanov_polarization_response,
)

W = 0.9


def test_step_permittivities():
    s = step_permittivities(np.array([-1e-9, 1e-9, 5.0]), W)
    assert abs(s["stepanov"][1] - s["stepanov"][0]) < 1e-7
    assert abs(s["reservoir"][1] - s["reservoir"][0]) < 1e-7
    assert abs(s["adiabatic"][1] - s["adiabatic"][0]) > 0.4
    before = s["adiabatic"][0]
    assert abs(before - adiabatic_permittivity(-1.0, W, lambda x: np.ones_like(x))) < 1e-15
    flat = step_permittivities(np.linspace(0.1, 10, 50), W, wp1=1.0)
    for k in ("stepanov", "coupling", "reservoir"):
        assert np.allclose(flat[k], flat["adiabatic"], atol=1e-12)


def test_stepanov_routes():
    def ramp(x):
        return 1.0 + 0.3 * (1 + np.tanh(np.asarray(x) / 0.7))
    for t in (1.0, 4.0):
        a = complex(stepanov_permittivity(t, W, ramp)[0] - 1.0)
        b = stepanov_polarization_response(t, W, ramp)
        assert abs(a - b) < 1e-4 * abs(a)


def test_noise_correlations():
    for a, b in ((3.0, -1.0), (2.0, 4.0), (-2.0, -1.0), (1.0, -1.0)):
        d = reservoir_noise_decomposition(a, b)
        assert abs(reservoir_noise_correlation(a, b) - d["total"]) < 1e-9 * abs(d["total"])
    assert abs(reservoir_noise_correlation(2.0, 3.5, n1_over_n0=1.0) - float(stationary_noise_correlation(1.5, cutoff=20.0))) < 1e-12
    assert abs(coupling_noise_correlation(-2.0, -3.0) - float(stationary_noise_correlation(1.0, cutoff=20.0))) < 1e-12
    k = float(stationary_noise_correlation(4.0))
    assert abs(k - float(stationary_noise_correlation(4.0, cutoff=40.0))) < 0.02 * abs(k)
