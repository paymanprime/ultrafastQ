"""Entanglement at physical couplings: ATI light–electron and dressed He+ at seeded-FEL intensities."""
import numpy as np

from ultrafastq.atto_interferometry.dressed_ion_entanglement import (
    fermi_entanglement,
    hydrogenic_dipole_1s2p,
    rabi_physical,
)
from ultrafastq.strong_field.ati_light_entanglement import driver_amplitude, mode_coupling, physical_entanglement


def test_ati_physical():
    k = mode_coupling(0.057, 1e6)
    assert abs(k - np.sqrt(2 * np.pi / (0.057**3 * 1e6))) < 1e-15
    assert abs(driver_amplitude(1e-5, 800.0) ** 2 - 1e-5 / (1.98644586e-16 / 800.0)) < 1.0
    free, tight = physical_entanglement(10e-6), physical_entanglement(1.7e-9)
    assert free["entropy_one_electron"] < 1e-9 < tight["entropy_one_electron"] <= np.log(2) + 1e-12
    assert physical_entanglement(10e-6, electrons=1e9)["entropy_many_electrons"] > free["entropy_one_electron"]


def test_dressed_ion_physical():
    assert abs(hydrogenic_dipole_1s2p(1.0) - 0.7449) < 1e-4 and abs(hydrogenic_dipole_1s2p(2.0) * 2 - hydrogenic_dipole_1s2p(1.0)) < 1e-15
    r = rabi_physical(1.25e13)
    assert abs(r["splitting_ev"] - 0.191) < 0.002 and abs(r["period_fs"] - 21.6) < 0.2
    assert fermi_entanglement(1.25e13, 50.0, n_energies=601, n_t=1001)["entropy_over_bound"] > 0.99
