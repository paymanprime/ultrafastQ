# SPDX-License-Identifier: MIT
"""``propagation.phase_matching_report`` takes the absorption cross-section and the critical ionization at the driver's
wavelength (photon energy hc/lambda per order) unless ``photon_ev_per_order`` is given."""
import numpy as np

from ultrafastq.propagation import phase_matching_report
from ultrafastq.propagation.phasematching import (
    RHO_ATM,
    absorption_length,
    critical_ionization,
    delta_k_budget,
    xuv_cross_section,
)


def test_report_follows_the_driver_wavelength():
    q, gas, p_bar = 21, "Ar", 0.05
    rep = phase_matching_report(q, gas, p_bar, 0.01, 3e-3, wavelength_nm=1030.0)
    ev = q * 1239.84198 / 1030.0                                  # 25.28 eV, not 32.55
    assert np.isclose(rep["photon_ev"], ev, rtol=1e-12)
    assert np.isclose(rep["L_abs"], absorption_length(p_bar * RHO_ATM, xuv_cross_section(gas, ev)), rtol=1e-12)
    assert not np.isclose(rep["L_abs"], absorption_length(p_bar * RHO_ATM, xuv_cross_section(gas, q * 1.55)), rtol=0.05)
    assert np.isclose(rep["eta_critical"], critical_ionization(gas, 1030.0), rtol=1e-12)
    assert rep["budget"] == delta_k_budget(q, gas=gas, pressure_bar=p_bar, ionization_fraction=0.01, wavelength_nm=1030.0)


def test_default_and_explicit_photon_energy():
    rep = phase_matching_report(21, "Ar", 0.03, 0.02, 5e-3)
    assert np.isclose(rep["photon_ev"], 21 * 1239.84198 / 800.0) and np.isclose(rep["eta_critical"], critical_ionization("Ar"))
    old = phase_matching_report(21, "Ar", 0.03, 0.02, 5e-3, photon_ev_per_order=1.55, wavelength_nm=1030.0)
    assert np.isclose(old["photon_ev"], 32.55) and np.isclose(old["eta_critical"], critical_ionization("Ar", 1030.0))
    henke = phase_matching_report(25, "Ar", 0.03, 0.0, 5e-3, xuv_index="henke")
    assert np.isclose(henke["eta_critical"], critical_ionization("Ar", 800.0, q=25, xuv_index="henke"))


def test_macroscopic_response_takes_the_same_photon_energy():
    """apply_macroscopic_response takes the cross-section at hc/λ per order too, so that its yield factor of a harmonic
    equals phase_matching_report's at any driver wavelength."""
    import numpy as np

    from ultrafastq.propagation import apply_macroscopic_response, phase_matching_report
    orders = np.arange(11, 31, 2).astype(float)
    for lam in (800.0, 1030.0):
        macro = apply_macroscopic_response(orders, np.ones_like(orders), gas="Ar", pressure_bar=0.03,
                                           medium_length=3e-3, ionization_fraction=0.01,
                                           normalize_to_single_atom=False, wavelength_nm=lam)
        i21 = int(np.argmin(np.abs(orders - 21)))
        rep = phase_matching_report(21, "Ar", 0.03, 0.01, 3e-3, wavelength_nm=lam)
        assert abs(macro["yield_factors"][i21] / rep["yield_factor"] - 1) < 1e-12, lam
        assert abs(macro["absorption_lengths"][i21] / rep["L_abs"] - 1) < 1e-12, lam
