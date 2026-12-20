"""Light-electron entanglement after ATI; double ionization with quantum light."""
import numpy as np

from ultrafastq.strong_field import (
    absorbed_photons,
    ati_weights,
    coherent_overlap,
    ensemble_ratio,
    entanglement_entropy,
    knee_curve,
    knee_onset,
    light_displacements,
    recollision_factor,
    two_direction_entropy,
    yields,
)


def test_light_electron_entanglement():
    assert abs(abs(coherent_overlap(0.3, 0.3)) - 1) < 1e-12
    assert abs(entanglement_entropy([1.0], [0.2j])["entropy"]) < 1e-12
    p = np.linspace(-1.5, 1.5, 21)
    w = ati_weights(p, asymmetry=0.2)
    assert abs(w.sum() - 1) < 1e-12
    s1 = entanglement_entropy(w, light_displacements(p, 50.0, current_coupling=0.1))["entropy"]
    s2 = entanglement_entropy(w, light_displacements(p, 50.0, current_coupling=0.5))["entropy"]
    assert 0 < s1 < s2
    assert abs(two_direction_entropy(0.5, 5j, -5j) - np.log(2)) < 1e-9
    assert two_direction_entropy(0.5, 0.0, 0.0) < 1e-12
    assert np.allclose(np.diff(absorbed_photons(np.sqrt(2 * 0.057 * np.arange(3)))), 1.0)


def test_double_ionization_knee():
    assert recollision_factor(0.0001) < recollision_factor(0.05)
    y = yields(np.array([0.01]))
    assert y["ratio"][0] > 0 and y["nonsequential"][0] > y["sequential"][0]
    grid = np.geomspace(0.001, 0.03, 8)
    c = knee_curve(grid, "coherent", n=20000, width=0.1)
    assert np.all(np.diff(c["ratio"]) >= -1e-12)
    assert knee_onset(grid, "bsv", threshold=1e-3, n=50000, width=0.1) <= knee_onset(grid, "coherent", threshold=1e-3, n=20000, width=0.1)
    assert ensemble_ratio(0.002, "thermal", n=50000, width=0.1)["ratio"] > ensemble_ratio(0.002, "coherent", width=0.1)["ratio"]
