"""Focused-geometry recorded spectrum: the thin-target limit and the Gouy mismatch."""
from pathlib import Path

import numpy as np
import pytest

from ultrafastq.propagation.macroscopic_bsv import focused_spectrum, macroscopic_spectrum, plateau_ends

GRID = Path(__file__).resolve().parents[1] / "docs" / "data" / "argon_grid_800nm.npz"


@pytest.mark.skipif(not GRID.exists(), reason="stored argon grid not present")
def test_short_medium_at_focus_tends_to_the_thin_target():
    z = np.load(GRID)
    grid = {k: z[k] for k in z.files}
    mean = 0.5 * 3.185e14
    thin = macroscopic_spectrum(grid, mean, n_modes=1, pressure_bar=1e-6, length_m=1e-6, phase_matching=False)
    foc = focused_spectrum(grid, mean, n_modes=1, pressure_bar=1e-6, length_m=1e-6, waist_um=30.0, dipole_phase=False,
                           n_z=2, n_r=24, r_max_w0=2.2)
    et = plateau_ends(thin["harmonics"], thin["spectrum"], mean, Ip=0.5792, omega=0.057)[25.0]
    ef = plateau_ends(foc["harmonics"], foc["spectrum"], mean, Ip=0.5792, omega=0.057)[25.0]
    assert abs(ef - et) < 3.0
    assert foc["length_over_zR"] < 1e-3


@pytest.mark.skipif(not GRID.exists(), reason="stored argon grid not present")
def test_gouy_mismatch_lowers_the_recorded_end_of_a_long_medium():
    z = np.load(GRID)
    grid = {k: z[k] for k in z.files}
    mean = 0.5 * 3.185e14
    short = focused_spectrum(grid, mean, n_modes=0, pressure_bar=1e-6, length_m=1e-6, waist_um=30.0, dipole_phase=False)
    long_ = focused_spectrum(grid, mean, n_modes=0, pressure_bar=1e-6, length_m=4e-3, waist_um=30.0, dipole_phase=False)
    e_s = plateau_ends(short["harmonics"], short["spectrum"], mean, Ip=0.5792, omega=0.057)[25.0]
    e_l = plateau_ends(long_["harmonics"], long_["spectrum"], mean, Ip=0.5792, omega=0.057)[25.0]
    assert e_l < e_s


def test_the_slices_integrate_the_phase_exactly():
    """A slice may span many radians of a harmonic's mismatch: the in-slice integration is exact for a constant mismatch
    at any number of slices, where the midpoint sum aliases (at the 4 um focus)."""
    from ultrafastq.propagation.macroscopic_bsv import slice_sum
    L, dk = 1.0, 40.0
    exact = (np.exp(1j * dk * L) - 1.0) / (1j * dk)
    for n_z in (4, 16, 64):
        dz = L / n_z
        z = (np.arange(n_z) + 0.5) * dz
        s = slice_sum(np.ones((n_z, 1)), (dk * z)[:, None], np.full((n_z, 1), dk), dz)[0]
        assert abs(s - exact) < 1e-12
    dz = L / 4
    z = (np.arange(4) + 0.5) * dz
    midpoint = np.exp(1j * dk * z).sum() * dz
    assert abs(midpoint - exact) > 0.5 * abs(exact)


@pytest.mark.skipif(not GRID.exists(), reason="stored argon grid not present")
def test_the_focused_model_reports_its_phase_step():
    z = np.load(GRID)
    grid = {k: z[k] for k in z.files}
    r = focused_spectrum(grid, 0.5 * 3.185e14, n_modes=0, pressure_bar=0.01, length_m=1e-3, waist_um=30.0, n_r=4, n_z=8)
    assert 0.5 < r["max_phase_step"] < 20.0
