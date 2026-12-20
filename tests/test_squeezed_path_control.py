"""Wang et al., Phys. Rev. A 112, 043119 (2025): quantum-path selection in HHG by squeezed light."""
import numpy as np

from ultrafastq.semiclassical import (
    amplitude_spread_coherence,
    intensity_phase_coefficients,
    p_marginal,
    p_marginal_numerical,
    p_marginal_widths,
    path_amplitudes,
    phase_and_amplitude_spread_coherence,
    phase_jitter_is_path_blind,
)


def test_positive_p_marginal():
    for r in (0.0, 0.5, -1.2):
        w = p_marginal_widths(r)
        a = np.linspace(-14, 14, 1121)
        ar, ai = np.meshgrid(a, a + 11.5, indexing="ij")
        total = np.sum(p_marginal(r, ar, ai)) * (a[1] - a[0]) ** 2
        assert abs(total - 1) < 1e-6
        assert abs(w["sigma_r"] ** 2 - (3 + np.exp(-2 * r)) / 4) < 1e-12
        assert abs(p_marginal(r, 0.3, 11.0) / p_marginal_numerical(r, 0.3, 11.0) - 1) < 1e-8


def test_path_amplitudes_and_phase_coefficients():
    w = 45.56335 / 1600
    E0 = np.sqrt(1e14 / 3.50944758e16)
    pa = path_amplitudes(71 * w, E0, w, 0.5)
    assert abs(pa["short"]) > 0 and abs(pa["long"]) > 0 and not pa["above_cutoff"]
    assert path_amplitudes(200 * w, E0, w, 0.5)["above_cutoff"]
    shifted = path_amplitudes(71 * w, E0, w, 0.5, 0.1)
    assert abs(np.angle(shifted["short"] / pa["short"]) - np.angle(np.exp(1j * 71 * 0.1))) < 1e-9
    k = intensity_phase_coefficients(71)
    assert k["long"] / k["short"] > 3


def test_path_selection():
    c = amplitude_spread_coherence(71, 0.01)["coherence"]
    assert c["short"] > 0.95 and c["long"] < 0.3
    pj = phase_jitter_is_path_blind(71, 0.02)
    assert abs(pj["ratio"] - 1) < 1e-12 and abs(pj["coherence"]["short"] - pj["expected"]) < 1e-9
    pa = phase_and_amplitude_spread_coherence(71, 0.02)
    assert abs(pa["long_over_short"] - 1) < 0.05
