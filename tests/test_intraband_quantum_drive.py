"""Gothelf, Lange & Madsen, Phys. Rev. A 111, 063105 (2025): intraband HHG in ZnO driven by quantum light."""
import math

import numpy as np

from ultrafastq.theory import (
    floquet_spectrum,
    fourier_harmonic_strength,
    generated_field_statistics,
    harmonic_strength,
    husimi_fock_moments,
    perturbative_limit,
    predicted_cutoff,
    radial_distribution,
    radial_moments,
    zno_coefficients,
)

N = 7.35e11


def test_coefficients_and_bessel_expansion():
    C = zno_coefficients()
    assert abs(C[1]) < 1e-15 and abs(C[3]) < 1e-15          # the chosen filling cancels l = 2, 4
    for n in (1, 7, 19):
        assert abs(fourier_harmonic_strength(n, np.sqrt(N)) - float(harmonic_strength(n, np.sqrt(N)))) < 1e-9 * float(harmonic_strength(n, np.sqrt(N)))
    assert fourier_harmonic_strength(6, np.sqrt(N)) < 1e-30


def test_radial_distributions():
    for d in ("thermal", "bsv"):
        x, w = radial_distribution(d, 1e6)
        assert abs(w.sum() - 1) < 1e-12
        m = radial_moments(d, 1e6)
        assert abs(np.sum(w * x) - m["mu"]) < 1e-3 * m["mu"]
    f = radial_moments("fock", 50.0)
    assert abs(f["sigma"] ** 2 + f["mu"] ** 2 - 51.0) < 1e-9
    assert abs(radial_moments("fock", 7.35e11)["sigma"] - 0.5) < 1e-9


def test_cutoffs_and_scaling():
    assert abs(predicted_cutoff("coherent") - 25.80) < 0.01
    assert predicted_cutoff("bsv") > predicted_cutoff("thermal") > 2 * predicted_cutoff("coherent")
    s = {d: floquet_spectrum(d, orders=[3], g0=4e-11)["strength"][0] for d in ("coherent", "thermal")}
    assert abs(s["thermal"] / s["coherent"] / math.factorial(3) - 1) < 3e-3
    assert perturbative_limit("coherent", 5) > perturbative_limit("bsv", 5)
    h = husimi_fock_moments(4)
    assert h["first"] == 5 and h["mandel_q"] == 1.0


def test_generated_field():
    t = np.linspace(0, 2 * np.pi / 0.005, 9)
    g = generated_field_statistics("bsv", t, n_radial=16)
    assert g["variance"][0] < 1e-6 * g["variance"].max() and np.max(np.abs(g["mean"])) < 1e-10 * np.sqrt(g["variance"].max())
