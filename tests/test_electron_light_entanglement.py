"""Electron-light entanglement under a quantum driver."""
import numpy as np

from ultrafastq.strong_field.ati_light_entanglement import physical_entanglement
from ultrafastq.strong_field.quantum_driver_entanglement import (
    driver_averaged_entropy,
    electron_entanglement,
    many_electron_entropy,
)

IP, W = 0.5792, 0.057


def test_one_electron():
    e = electron_entanglement(1e6, kappa=1e-3, intensity_wcm2=1.5e14, Ip=IP, omega=W, n_p=101)
    assert abs(e["small_shift"] / e["entropy"] - 1) < 1e-5 and e["lambda_current"] > 1e3 * e["lambda_absorption"]
    a, b = (electron_entanglement(x, kappa=0.0, intensity_wcm2=1.5e14, Ip=IP, omega=W, n_p=101)["lambda_absorption"] for x in (1e3, 1e4))
    assert abs(a / b - 100) < 1e-6


def test_many_electrons_and_the_driver():
    pe = physical_entanglement(1e-6, electrons=1e5)
    assert abs(float(many_electron_entropy(1e5, pe["delta"] ** 2 / 4)) - pe["entropy_many_electrons"]) < 1e-12
    assert float(many_electron_entropy(0, 1e-8)) == 0.0

    def ion(I):
        return 0.01 * np.minimum((np.asarray(I, float) / 1.5e14) ** 8, 100.0)
    r = driver_averaged_entropy(ion, 1e-8, n_atoms=1e9, mean_intensity_wcm2=1.5e14, n_modes=1)
    assert r["bsv_entropy"] <= r["jensen_bound"] and r["bsv_mean_electrons"] > r["coherent_electrons"]
