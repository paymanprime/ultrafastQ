"""Mao, He & He (arXiv:2608.15859): anomalous radiation pressure under bright squeezed vacuum."""
import numpy as np

from ultrafastq.strong_field import (
    field_amplitude_saddle,
    ionization_weight,
    mean_tunneling_rate_over_amplitudes,
    parity_comb_energies,
    parity_interference,
    radiation_pressure_bsv,
    radiation_pressure_coherent,
    scaling_exponent,
)
from ultrafastq.strong_field.radiation_pressure import (
    C_LIGHT,
    bsv_amplitude_weight,
    intensity_au,
    rms_amplitude,
    tunneling_exponent,
)

W, IP = 0.0288, 0.5


def test_conventions_and_weights():
    I = intensity_au(1e14)
    a = rms_amplitude(I, W)
    assert abs(2 * W**2 * a**2 - I) < 1e-15
    A = np.linspace(-12 * a, 12 * a, 20001)
    g = bsv_amplitude_weight(A, a)
    assert abs(np.sum(g) * (A[1] - A[0]) - 1) < 1e-9 and abs(np.sum(g * A**2) * (A[1] - A[0]) - a**2) < 1e-9 * a**2
    assert np.allclose(tunneling_exponent(np.array([1.0, -1.0]), IP, W), 2 / (3 * W))


def test_coherent_law_is_linear():
    I = intensity_au(1e14)
    assert abs(radiation_pressure_coherent(I, IP, W) - (I / (4 * W**2 * C_LIGHT) + IP / (3 * C_LIGHT))) < 1e-15
    assert abs(scaling_exponent([intensity_au(x) for x in (1e13, 1e14)], IP, W, driver="coherent") - 1) < 1e-12


def test_two_branch_saddle_and_two_thirds_law():
    I = intensity_au(1e14)
    iw = ionization_weight(I, IP, W)
    s = field_amplitude_saddle(I, IP, W)
    assert abs(iw["maxima"][1] - s["a_s"]) / s["a_s"] < 1e-3 and abs(sum(iw["maxima"])) < 1e-9
    assert abs(s["ratio_reference"] - 2 ** (1 / 3)) < 1e-12
    e = scaling_exponent([intensity_au(1e11), intensity_au(5e11)], IP, W)
    assert abs(e - 2 / 3) < 0.01
    r = radiation_pressure_bsv(I, IP, W)
    assert r["exact"] > r["saddle"] > r["offset"] and r["exact"] > r["coherent"]


def test_yield_routes_and_parity_combs():
    from ultrafastq.strong_field.bsv_ionization import effective_intensity
    I = intensity_au(5e13)
    a = mean_tunneling_rate_over_amplitudes(I, IP, W)
    b = effective_intensity(lambda x: float(np.exp(-2 * (2 * IP) ** 1.5 / (3 * np.sqrt(max(x, 1e-300))))), I / 2.0,
                            modes=0.5, n_nodes=400)["ensemble_rate"]
    assert abs(a - b) / a < 1e-8
    ee = parity_comb_energies(2, ip=0.19, omega=0.1, a_n=0.2, n_orders=4)
    eo = parity_comb_energies(3, ip=0.19, omega=0.1, a_n=0.2, n_orders=4)
    assert np.allclose(np.diff(ee), 0.2) and np.allclose(np.diff(eo), 0.2)
    assert np.allclose(parity_interference(2, ee, ip=0.19, omega=0.1, a_n=0.2), 1.0)
    assert np.allclose(parity_interference(3, ee, ip=0.19, omega=0.1, a_n=0.2), -1.0)
