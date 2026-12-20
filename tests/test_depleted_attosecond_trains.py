"""Attosecond trains shot by shot with depletion, from the short branch of the quantum orbits
over the whole pulse (``atto_interferometry.depleted_trains``)."""
import numpy as np

from ultrafastq.atto_interferometry.depleted_trains import band_filter, depleted_shot_train, depleted_train_statistics

W, IP_AR = 0.057, 0.5792
_AU_I = 3.50944758e16


def test_band_filter_is_flat_inside_and_smooth_at_the_edges():
    h = np.linspace(10, 30, 2001)
    f = band_filter(h, 13, 25)
    assert np.all(f[(h >= 12.5) & (h <= 25.5)] == 1.0) and np.all(f[(h < 12.0) | (h > 26.0)] == 0.0)
    assert np.max(np.abs(np.diff(f))) < 0.05                      # no step: cos^2 edges half an order wide (slope pi per order)


def test_weak_shot_is_the_same_with_and_without_depletion():
    E0 = np.sqrt(1.0e14 / _AU_I)
    a = depleted_shot_train(E0, W, IP_AR, depletion=True)
    b = depleted_shot_train(E0, W, IP_AR, depletion=False)
    assert a["ionization_fraction"] < 1e-3
    assert abs(a["energy"] / b["energy"] - 1) < 2e-3 and abs(a["centroid"] - b["centroid"]) < 0.01 * 2 * np.pi / W


def test_depletion_moves_a_strong_shot_to_the_leading_edge_and_clamps_its_xuv():
    T = 2 * np.pi / W
    E0 = np.sqrt(6e14 / _AU_I)
    a = depleted_shot_train(E0, W, IP_AR, depletion=True)
    b = depleted_shot_train(E0, W, IP_AR, depletion=False)
    assert a["ionization_fraction"] > 0.9
    assert b["centroid"] - a["centroid"] > 0.5 * T                # the train leaves the second half of the pulse
    assert a["energy"] < 0.2 * b["energy"] and a["n_bursts"] < b["n_bursts"]


def test_bursts_follow_the_classical_short_branch_emission_phase():
    """At the shot's own intensity the dominant burst sits within 0.1 cycle of the classical emission phase of the band
    centre (the quantum orbits' recombination times are those of the classical short branch up to the I_p shift)."""
    for I in (1.5e14, 3e14):
        r = depleted_shot_train(np.sqrt(I / _AU_I), W, IP_AR, depletion=False)
        assert abs(r["dominant_delay"]) < 0.1 * 2 * np.pi / W


def test_train_statistics_over_the_bsv_law():
    r = depleted_train_statistics(1.5e14, W, IP_AR, n_shots=8, keep_shots=True)
    assert len(r["shots"]) == 8 and abs(sum(s["weight"] for s in r["shots"]) - 1) < 1e-12
    for k in ("train_delay_std", "dominant_delay_std", "centroid_std", "energy_share_above_saturation", "probability_empty"):
        assert np.isfinite(r[k]) and r[k] >= 0
    assert 0 <= r["energy_share_above_saturation"] <= 1
