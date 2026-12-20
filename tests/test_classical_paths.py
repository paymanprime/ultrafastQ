# SPDX-License-Identifier: MIT
"""Semiclassical.classical_paths, the paths of the electrons classical_trajectories propagates."""

import numpy as np
import pytest

from ultrafastq.semiclassical import classical_paths, classical_trajectories

E0, W = 0.0755, 0.057


def test_return_energies_are_those_of_classical_trajectories_bit_for_bit():
    ct = classical_trajectories(E0, W, n_phases=200, n_t=2000)
    T = 2 * np.pi / W
    grids = np.array([np.linspace(p / W, p / W + 1.5 * T, 2000) for p in ct["phase"]])
    cp = classical_paths(E0, W, ct["phase"], grids)
    assert np.array_equal(cp["return_energy"], ct["return_energy"], equal_nan=True)
    assert np.array_equal(cp["return_time"], ct["return_time"], equal_nan=True)


def test_paths_follow_the_closed_forms_and_start_at_rest_at_the_origin():
    phases = np.array([0.1, 0.3, 1.0])
    t = np.linspace(0.0, 2 * 2 * np.pi / W, 801)
    cp = classical_paths(E0, W, phases, t)
    for i, ph in enumerate(phases):
        t0 = ph / W
        born = t >= t0
        assert np.all(np.isnan(cp["x"][i, ~born])) and not np.any(np.isnan(cp["x"][i, born]))
        x = (E0 / W**2) * (np.cos(W * t[born]) - np.cos(W * t0)) + (E0 / W) * np.sin(W * t0) * (t[born] - t0)
        assert np.allclose(cp["x"][i, born], x, rtol=0, atol=1e-12 * E0 / W**2)
        v = np.gradient(cp["x"][i, born], t[born])
        assert np.allclose(v[2:-2], cp["v"][i, born][2:-2], atol=2e-3 * E0 / W)


def test_the_most_energetic_return_is_the_cutoff_trajectory():
    phases = np.linspace(0.0, np.pi / 2, 400, endpoint=False)
    T = 2 * np.pi / W
    grids = np.array([np.linspace(p / W, p / W + 1.5 * T, 4000) for p in phases])
    cp = classical_paths(E0, W, phases, grids)
    Up = E0**2 / (4 * W**2)
    assert np.nanmax(cp["return_energy"]) / Up == pytest.approx(3.173, abs=0.01)


def test_refuses_a_grid_of_the_wrong_shape():
    with pytest.raises(ValueError, match="one grid per phase"):
        classical_paths(E0, W, [0.1, 0.2], np.zeros((3, 10)))
