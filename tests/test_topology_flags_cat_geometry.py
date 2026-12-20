"""Topology validity flags; geometry of HHG cat states."""
import numpy as np

from ultrafastq.benchmarks.topology_flags import (
    TOPOLOGY_SIGNATURES,
    is_topology_specific,
    ssh_winding,
    swap_test,
    unreliable_signatures,
)
from ultrafastq.qhhg import (
    coherent_amplitudes,
    fubini_study_metric,
    hhg_cat,
    loop_phase_closed_form,
    mean_photons_cat,
    number_variance_cat,
    pancharatnam_phase,
    rotation_loop,
)


def test_topology_flags():
    assert len(unreliable_signatures("neufeld2023topology")) == 4
    assert not is_topology_specific("near_gap_harmonic_squeezing")
    assert is_topology_specific("edge_weighted_squeezing_contrast")
    assert set(TOPOLOGY_SIGNATURES) >= {"hhg_helicity", "hhg_emission_delays"}
    sw = swap_test(0.03, 0.08)
    assert sw["band_difference"] < 1e-12 and sw["winding"] == (1, 0)
    assert ssh_winding(0.1, 0.1) == 0


def test_cat_geometry():
    c = hhg_cat(0.7, 60)
    assert abs(np.linalg.norm(c) - 1) < 1e-12 and abs(c[0]) < 1e-15
    assert abs(mean_photons_cat(1e-9) - 1) < 1e-9 and mean_photons_cat(2.0) > 4.0
    n = np.arange(60)
    assert abs(np.sum(n * np.abs(c) ** 2) - mean_photons_cat(0.7)) < 1e-10
    assert abs(np.sum(n**2 * np.abs(c) ** 2) - np.sum(n * np.abs(c) ** 2) ** 2 - number_variance_cat(0.7)) < 1e-10
    ph = pancharatnam_phase(rotation_loop(lambda x: coherent_amplitudes(x, 60), 0.6, 600))
    assert abs(np.angle(np.exp(1j * (ph - loop_phase_closed_form(0.36))))) < 1e-3
    assert abs(fubini_study_metric(lambda x: hhg_cat(x, 60), 0.9) / number_variance_cat(0.9) - 1) < 1e-4
