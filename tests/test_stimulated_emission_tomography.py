"""Stimulated-emission tomography of a pair source (Liscidini & Sipe, PRL 111, 193602)."""
import numpy as np

from ultrafastq.expdata import (
    analytic_schmidt_number,
    double_gaussian_jsa,
    recover_modulus,
    schmidt_number,
    schmidt_number_reduced,
    set_schmidt_number,
    stimulated_spectrum,
)

W = np.linspace(-4, 4, 81)


def test_joint_amplitude_and_schmidt_number():
    for sp, spm in ((1.0, 0.25), (0.6, 0.6), (1.5, 0.2)):
        F = double_gaussian_jsa(W, sp, spm)
        assert abs(np.linalg.norm(F) - 1) < 1e-12
        assert abs(schmidt_number(F) - analytic_schmidt_number(sp, spm)) < 1e-5
        assert abs(schmidt_number_reduced(F) - schmidt_number(F)) < 1e-9
    assert abs(analytic_schmidt_number(0.5, 0.5) - 1.0) < 1e-15


def test_scan_recovers_modulus():
    F = double_gaussian_jsa(W, 1.0, 0.3)
    assert np.max(np.abs(recover_modulus(F) - np.abs(F))) < 1e-12
    assert np.max(np.abs(recover_modulus(F, arm="signal") - np.abs(F))) < 1e-12
    s = stimulated_spectrum(F, 40, seed_photons=1e5, efficiency=0.2)
    assert abs(s.sum() / (1e5 * 0.2) - np.sum(np.abs(F[:, 40]) ** 2)) < 1e-9


def test_phase_blindness_and_noise():
    F = double_gaussian_jsa(W, 1.0, 0.25)
    Fc = double_gaussian_jsa(W, 1.0, 0.25, chirp=2.0)
    assert schmidt_number(Fc) > schmidt_number(F) + 0.1
    assert abs(set_schmidt_number(Fc) - set_schmidt_number(F)) < 1e-9
    rng = np.random.default_rng(11)
    noisy = set_schmidt_number(F, seed_photons=1e5, rng=rng)
    assert abs(noisy - schmidt_number(F)) < 0.3
