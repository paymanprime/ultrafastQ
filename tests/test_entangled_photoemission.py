"""Berkane et al., Phys. Rev. A 111, L041101 (2025): retrieval of entangled photoemission dynamics."""
import numpy as np

from ultrafastq.atto_interferometry import (
    compare_retrieval,
    entanglement_speed,
    franck_condon_amplitudes,
    ion_purity,
    morse_vibrational_states,
    photoelectron_rdm,
    schmidt_modes,
    time_resolved_rdm,
    vibronic_amplitudes,
    xuv_double_pulse_spectrum,
)
from ultrafastq.atto_interferometry.entangled_photoemission import EV, FS, H2_ION, purity

EPS = np.linspace(28, 50, 260) * EV


def test_morse_and_franck_condon():
    st = morse_vibrational_states(*H2_ION, n_states=4)
    assert np.allclose(st["states"].T @ st["states"] * st["dr"], np.eye(4), atol=1e-8)
    fc = franck_condon_amplitudes(17)
    assert abs(np.sum(fc["amplitudes"] ** 2) - 1) < 5e-3 and int(np.argmax(fc["amplitudes"] ** 2)) == 2
    assert abs(fc["gap01_ev"] * 1000 - 271.4) < 1.0 and abs(fc["period01_fs"] - 15.24) < 0.05


def test_double_pulse_spectrum():
    w = np.linspace(40, 70, 300) * EV
    one = np.abs(xuv_double_pulse_spectrum(w)) ** 2
    two = np.abs(xuv_double_pulse_spectrum(w, delay_fs=6.0)) ** 2
    assert np.argmax(one) == np.argmin(np.abs(w - 54.29 * EV)) or abs(w[np.argmax(one)] / EV - 54.29) < 0.2
    assert np.max(two) <= 4 * np.max(one) + 1e-9 and np.min(two / np.maximum(one, 1e-300)) < 0.1   # interference nodes


def test_rdm_purity_and_schmidt_modes():
    A = vibronic_amplitudes(EPS, delay_fs=7.62, n_levels=12)["amplitudes"]
    rho = photoelectron_rdm(A, EPS)
    assert np.allclose(rho, rho.conj().T, atol=1e-12)
    p = purity(rho)
    assert abs(p - ion_purity(A, EPS)) < 1e-10 and 0.3 < p < 0.7
    sm = schmidt_modes(rho, EPS)
    assert abs(sm["weights"].sum() - 1) < 1e-12 and np.all(np.diff(sm["weights"]) <= 1e-12)
    rebuilt = photoelectron_rdm(sm["amplitudes"], EPS)
    assert np.max(np.abs(rebuilt - rho)) < 1e-10 * np.max(np.abs(rho))
    single = photoelectron_rdm(vibronic_amplitudes(EPS, delay_fs=0.0, n_levels=12)["amplitudes"], EPS)
    assert purity(single) > 0.9


def test_retrieval_is_exact_and_rate_follows_pulses():
    A = vibronic_amplitudes(EPS, delay_fs=7.62, n_levels=10)["amplitudes"]
    t = np.linspace(-3, 12, 300) * FS
    cr = compare_retrieval(A, EPS, t, snapshot_times=[7.4 * FS])
    assert cr["purity_difference"] < 1e-10 and cr["rate_difference"] < 1e-10 and cr["snapshot_difference"] < 1e-10
    tr = cr["retrieved"]
    assert abs(tr["purity"][-1] - purity(photoelectron_rdm(A, EPS))) < 1e-3
    es = entanglement_speed(t, tr["purity"], yields=tr["yield"])
    assert 6.5 < es["time"] / FS < 8.5 and es["max_rate"] > 0
    lone = time_resolved_rdm(A[:1], EPS, t)
    assert np.nanmax(np.abs(lone["purity"][lone["yield"] > 1e-3 * lone["yield"].max()] - 1)) < 1e-9   # one channel stays pure
