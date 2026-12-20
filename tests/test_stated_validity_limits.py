# SPDX-License-Identifier: MIT
"""Stated validity limits: the saturated last bin of the nanotip electron distribution and its bunching, the
unconverged grid of the photon-momentum share reported by the function itself, time spectra refused, and the
uniform-grid limit stated."""

import warnings

import numpy as np
import pytest

from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au


def test_the_saturated_last_bin_and_its_bunching_are_stated():
    from ultrafastq.expdata import nanotip_bsv_emission as nb
    doc = nb.electron_distribution.__doc__
    assert "P(N ≥ n_max)" in doc and "125.5" in doc and "183.9" in doc
    assert nb.imprinted_g2(4) == pytest.approx(183.857142857, rel=1e-9)


def test_the_momentum_share_reports_an_unconverged_grid():
    from ultrafastq.strong_field.nondipole import sfa_photon_momentum_share
    E0, w = intensity_wcm2_to_E0_au(2e14), wavelength_nm_to_omega_au(800.0)
    with pytest.warns(RuntimeWarning, match="does not resolve the above-threshold rings"):
        r = sfa_photon_momentum_share(E0, w, 4, 0.5, n=21)
    assert not r["converged"] and r["n_coarse"] == 16 and abs(r["change"]) > 0.1


def test_a_resolved_grid_passes_its_own_check():
    from ultrafastq.strong_field.nondipole import sfa_photon_momentum_share
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        r = sfa_photon_momentum_share(intensity_wcm2_to_E0_au(5e13), wavelength_nm_to_omega_au(800.0), 4, 0.5, n=31)
    assert r["converged"] and r["share"] == pytest.approx(0.22, abs=0.01)


def test_time_spectra_are_refused():
    from ultrafastq.xray_qo import nuclear_eit_spectrum
    d = np.linspace(-5, 5, 11)
    out = nuclear_eit_spectrum(1e4, 0.3, kappa=500.0, gamma=1.0, control_coupling=1.0, detunings=d)
    assert out["transparency"] == pytest.approx(4 / (1 + 4), rel=1e-9)
    with pytest.raises(ValueError, match="not time spectra"):
        nuclear_eit_spectrum(1e4, 0.3, 500.0, 1.0, 1.0, d, np.linspace(0, 100, 5))


def test_the_uniform_grid_limit_is_stated():
    from ultrafastq.tdse3d.fedvr import FEDVRGrid, fedvr_bound_states, graded_elements
    from ultrafastq.tdse3d.grid import RadialGrid
    from ultrafastq.tdse3d.potentials import TongLin
    from ultrafastq.tdse3d.states import bound_states
    ar = TongLin("Ar")
    e_uniform = bound_states(RadialGrid(dr=0.1, r_max=40.0, z_origin=18.0), ar, 1, k=1)[0][0]
    e_fedvr = fedvr_bound_states(FEDVRGrid(graded_elements(40.0)), ar, 1, k=1)[0][0]
    assert e_uniform == pytest.approx(-0.6965, abs=1e-3) and e_fedvr == pytest.approx(-0.5797, abs=1e-3)
    assert "FE-DVR" in bound_states.__doc__ and "−0.6965" in bound_states.__doc__
