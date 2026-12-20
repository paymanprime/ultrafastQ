"""Observability of the BSV cutoff extension: focal averaging and phase matching."""
import numpy as np

from ultrafastq.propagation.macroscopic_bsv import macroscopic_spectrum, phase_matching_factor, single_atom_grid


def test_phase_matching_factor_limits():
    f = phase_matching_factor([21.0, 61.0], [0.0, 0.3], gas="Ar", pressure_bar=0.01, length_m=1e-3)
    assert f.shape == (2, 2) and np.all(f > 0)
    assert f[1, 1] < f[0, 1]                              # plasma dispersion suppresses the build-up


def test_macroscopic_spectrum_small():
    grid = single_atom_grid(np.geomspace(3e13, 1.5e15, 10), Ip=0.5792, pts_per_cycle=300, n_cycles=6)
    a = macroscopic_spectrum(grid, 2e14, n_modes=1, n_nodes=8, focal=False, phase_matching=False)
    b = macroscopic_spectrum(grid, 2e14, n_modes=1, n_nodes=8, focal_nodes=8, pressure_bar=0.01, length_m=1e-3)
    assert a["spectrum"].shape == b["spectrum"].shape and np.all(np.isfinite(b["spectrum"]))
    assert b["local_eta_mean"] > 0


def test_photon_intensity_mapping():
    from ultrafastq.bsv_source import peak_intensity_from_photons, photons_for_peak_intensity
    i = peak_intensity_from_photons(2e13, wavelength_nm=1600, fwhm_fs=25.3, waist_um=4.0)
    assert 3.5e14 < i < 4.1e14
    n = photons_for_peak_intensity(i, wavelength_nm=1600, fwhm_fs=25.3, waist_um=4.0)
    assert abs(n / 2e13 - 1) < 1e-12
    g = peak_intensity_from_photons(2e13, wavelength_nm=1600, fwhm_fs=25.3, waist_um=4.0, envelope="gaussian")
    assert 0.5 < g / i < 1.0
