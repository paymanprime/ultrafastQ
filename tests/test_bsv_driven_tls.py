"""de-la-Pena et al. 2026: BSV-driven two-level emitter in the squeezed picture."""
import numpy as np

from ultrafastq.qhhg import (
    BSVDrivenTLS,
    bsv_rabi_frequency,
    field_variance_rabi,
    perturbative_bsv_g2,
    squeezing_frame_map,
    wigner_from_fock_density,
    wigner_in_lab_frame,
)


def test_rabi_frequency_definitions():
    assert abs(bsv_rabi_frequency(0.5, alpha=2.0)["rabi"] - 2.0) < 1e-12
    assert abs(bsv_rabi_frequency(0.5, n=4)["rabi"] - 2.0) < 1e-12
    r = bsv_rabi_frequency(1e-4, xi=10.0)
    assert abs(r["rabi"] / r["rabi_infinite_photon_limit"] - 1) < 1e-8
    t = np.linspace(0, 2 * np.pi, 5)
    assert np.allclose(field_variance_rabi(2.0, 1.0, t), [0, 2, 0, 2, 0], atol=1e-12)


def test_population_routes_agree_and_coherent_differs():
    m = BSVDrivenTLS(gap=1.0, rabi=1.0, cycles=1.0, steps_per_cycle=200)
    pe = m.excited_population(48)
    fp = m.fock_propagation(n_max=80)
    assert np.max(np.abs(fp["pe"] - pe)) < 1e-3 and fp["leakage"] < 1e-8
    assert np.max(np.abs(m.coherent_excited_population() - pe)) > 0.05   # the BSV ensemble is not the coherent drive
    assert np.all(pe >= 0) and np.all(pe <= 1)


def test_driver_wigner_negativity_and_routes():
    m = BSVDrivenTLS(gap=1.0, rabi=1.0, cycles=1.0, steps_per_cycle=200)
    w0 = m.driver_wigner(0.0)
    assert abs(w0["norm"] - 1) < 1e-6 and w0["negativity_volume"] < 1e-6
    w1 = m.driver_wigner(m.t[-1])
    assert abs(w1["norm"] - 1) < 1e-3 and w1["negativity_volume"] > 0.1 and w1["edge_mass"] < 1e-6
    fp = m.fock_propagation(n_max=80, times=np.array([m.t[-1]]))
    Wf = wigner_from_fock_density(fp["rho_driver"][float(m.t[-1])], w1["q"], w1["p"])
    assert np.max(np.abs(Wf - w1["W"])) < 0.01
    lab = wigner_in_lab_frame(w1["W"], w1["q"], w1["p"], xi=0.8)
    assert abs(lab["negativity_volume"] / w1["negativity_volume"] - 1) < 0.05
    S = squeezing_frame_map(0.7 * np.exp(0.3j))
    assert abs(np.linalg.det(S) - 1) < 1e-12


def test_negativity_accumulates_with_time():
    m = BSVDrivenTLS(gap=1.0, rabi=1.0, cycles=1.0, steps_per_cycle=200)
    v = m.negativity_volume_trace(np.array([0.25, 0.5, 1.0]) * m.t[-1])
    assert v[0] < v[2] and v[1] < v[2] and v[2] > 0.1


def test_spectra_and_correlations():
    m = BSVDrivenTLS(gap=1.0, rabi=2.0, cycles=2.0, steps_per_cycle=200)
    eta = np.arange(0.5, 6.51, 0.1)
    sp = m.emission_spectrum(eta)
    assert sp["S_bsv"].shape == eta.shape and np.all(sp["S_bsv"] >= 0) and np.all(sp["S_coherent"] >= 0)
    c2 = m.correlation_spectrum(eta, 2)
    assert c2["C"].shape == (eta.size, eta.size) and np.allclose(c2["C"], c2["C"].T)
    assert np.all(np.diag(c2["g"])[sp["n_bsv"] > 1e-6 * sp["n_bsv"].max()] > 1.0)    # super-Poissonian harmonics
    c3 = m.correlation_spectrum(np.array([1.0, 3.0]), 3)
    assert c3["g"].shape == (2, 2, 2) and c3["g"][0, 0, 0] > 1.0
    mp = BSVDrivenTLS(gap=5.0, rabi=0.05, cycles=6.0, steps_per_cycle=200)
    assert abs(mp.correlation_spectrum(np.array([1.0]), 2)["g"][0, 0] - perturbative_bsv_g2(1)) < 0.02
    assert abs(perturbative_bsv_g2(2) - 35 / 3) < 1e-9
