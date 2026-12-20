# SPDX-License-Identifier: MIT
"""Structured_light.stokes_map, the local Stokes parameters across a vector beam."""

import numpy as np
import pytest

from ultrafastq.structured_light import coherent_vortex_state, stokes_map, vector_beam_stokes


def test_the_map_integrates_to_the_modes_stokes_parameters():
    st = coherent_vortex_state([1.2, 0.8j])
    v = vector_beam_stokes(st)
    m = stokes_map(st, (1, -1), extent=4.5, n=181)
    assert m["integral"]["S0"] == pytest.approx(v["S0"], rel=1e-6)
    assert m["integral"]["S1"] == pytest.approx(v["S1"], rel=1e-6)
    assert abs(m["integral"]["S2"]) < 1e-10 and abs(m["integral"]["S3"]) < 1e-10       # ∫u+* u- = 0 for l+ != l-
    same = stokes_map(st, (1, 1), extent=4.5, n=181)                                    # one mode profile: all four
    for k in ("S0", "S1", "S2", "S3"):
        assert same["integral"][k] == pytest.approx(v[k], abs=1e-6 * v["S0"])


def test_a_radial_beam_points_radially_and_an_azimuthal_one_around():
    for kind, offset in (("radial", 0.0), ("azimuthal", np.pi / 2)):
        m = stokes_map(kind=kind, n=31)
        X, Y = np.meshgrid(m["x"], m["y"])
        r = np.hypot(X, Y)
        ok = (r > 0.2) & (r < 1.8)
        d = np.angle(np.exp(2j * (m["psi"][ok] - (np.arctan2(Y, X)[ok] + offset))))
        assert np.max(np.abs(d)) < 1e-10
        assert np.max(np.abs(m["chi"][ok])) < 1e-10 and np.nanmin(m["dop"][ok]) > 1 - 1e-12


def test_needs_exactly_one_input():
    with pytest.raises(ValueError, match="give one of state= and kind="):
        stokes_map()
