"""Jiang et al. 2026 and the BSV strong-field ionization block."""
from math import factorial

import numpy as np

from ultrafastq.ensembles.core import gauss_gamma_nodes
from ultrafastq.states import squeezed_vacuum_pn
from ultrafastq.strong_field import (
    adk_rate,
    asymmetry_under_bsv,
    ati_photon_erasure,
    autler_townes_bsv,
    effective_intensity,
    heavy_tail_boost_validity,
    infer_mode_number,
    intensity_ensemble_rate,
    intensity_moment_ratio,
    local_nonlinearity,
    quantum_boost,
)


def test_moment_ratio_limits():
    for n in (2, 3, 5, 7):
        assert abs(intensity_moment_ratio(n, 1.0) - factorial(n)) < 1e-6 * factorial(n)
    assert abs(quantum_boost(7, 1e7)["effective_intensity_ratio"] - 1) < 1e-5
    assert quantum_boost(5, 0.5)["yield_boost"] > quantum_boost(5, 1.0)["yield_boost"]   # super-thermal is wider


def test_gamma_quadrature_is_exact_at_every_shape():
    for modes in (0.3, 1.0, 12.0, 200.0, 2000.0):
        ens = gauss_gamma_nodes(modes, 2.0, 140)
        assert abs(ens.weights.sum() - 1) < 1e-12
        got = intensity_ensemble_rate(lambda i: i**5, ens)["boost"]
        assert abs(got / intensity_moment_ratio(5, modes) - 1) < 1e-9


def test_effective_intensity_and_local_nonlinearity():
    e = effective_intensity(lambda i: i**5, 2.0, modes=1.0, n_nodes=160)
    assert abs(e["effective_intensity_ratio"] / quantum_boost(5)["effective_intensity_ratio"] - 1) < 1e-9
    adk = adk_rate(0.189)
    n_eff = local_nonlinearity(adk, 1e-4)
    assert 5 < n_eff < 10
    b = effective_intensity(adk, 1e-4, modes=2000.0, n_nodes=160)["yield_boost"]
    assert abs(b / intensity_moment_ratio(n_eff, 2000.0) - 1) < 0.01


def test_mode_number_inference():
    inf = infer_mode_number(23.67, 7.0)
    assert inf["super_thermal"] and 0 < inf["modes"] < 1
    rt = infer_mode_number(quantum_boost(6, 0.4)["effective_intensity_ratio"], 6.0)
    assert abs(rt["modes"] - 0.4) < 1e-6
    assert np.isnan(infer_mode_number(1e6, 2.0, bracket=(1.0, 10.0))["modes"])


def test_heavy_tail_boost_validity():
    assert heavy_tail_boost_validity(1.31, 5)["boost_is_cutoff_set"]
    assert not heavy_tail_boost_validity(4.0, 2)["boost_is_cutoff_set"]


def test_phase_symmetry_and_asymmetry_enhancement():
    assert abs(asymmetry_under_bsv(np.tanh, 2.0)["asymmetry"]) < 1e-12
    assert abs(asymmetry_under_bsv(np.tanh, 2.0, reference_amplitude=1.0)["asymmetry"]) > 0.1
    assert abs(asymmetry_under_bsv(lambda e: e**2, 2.0)["asymmetry"] - 4.0) < 1e-9      # even law survives
    enh = [asymmetry_under_bsv(lambda e, k=k: e**k, 1.0, reference_amplitude=1.0)["enhancement"] for k in (3, 9, 15)]
    assert abs(enh[0] - 1) < 1e-9                                                        # cubic: the rms-matched classical field is equivalent
    assert enh[1] > 10 and enh[2] > enh[1]                                               # steeper law, bigger gain
    a = asymmetry_under_bsv(lambda e: e**3, 1.0, reference_amplitude=1.0)
    assert abs(a["classical_asymmetry"] - 0.5 * ((1 + 1) ** 3 + (1 - 1) ** 3)) < 1e-12


def test_autler_townes_order_dependence():
    at = autler_townes_bsv(3.0)
    assert abs(at["rms_splitting"] - 3.0) < 1e-9 and abs(at["mean_over_rabi"] - np.sqrt(2 / np.pi)) < 1e-9
    assert at["peaks_at_zero"] and at["mean_splitting"] < at["rms_splitting"]
    means = [autler_townes_bsv(3.0, order=n)["mean_splitting"] for n in range(6)]
    assert all(b > a for a, b in zip(means, means[1:]))                                   # grows with the ATI order
    for n in (1, 3, 7):
        a = autler_townes_bsv(3.0, order=n)
        assert abs(a["rms_splitting"] - 3.0 * np.sqrt(2 * n + 1)) < 1e-9
        assert not a["peaks_at_zero"] and abs(a["grid"][int(np.argmax(a["density"]))] - a["mode_splitting"]) < 0.05
        assert abs(np.trapezoid(a["density"], a["grid"]) - 1) < 1e-6


def test_ati_photon_erasure():
    for r, floor in ((0.2, 0.99), (0.5, 0.98)):
        e = ati_photon_erasure(r)
        assert e["parity"] == "odd" and e["cat_fidelity"] > floor
        assert abs(e["norm_squared"] - np.sinh(r) ** 2) < 1e-9
        pn = squeezed_vacuum_pn(r, 400)
        assert abs(e["norm_squared"] - np.sum(np.arange(pn.size) * pn)) < 1e-9
    assert ati_photon_erasure(0.5, subtracted=2)["parity"] == "even"
    alphas = [ati_photon_erasure(0.8, subtracted=k)["cat_alpha"] for k in (1, 3, 5)]
    assert all(b > a for a, b in zip(alphas, alphas[1:]))        # more photons erased, larger cat
    assert ati_photon_erasure(0.5)["mean_photon_number"] > np.sinh(0.5) ** 2   # subtraction raises the mean
