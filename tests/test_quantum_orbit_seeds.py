# SPDX-License-Identifier: MIT
"""The quantum orbits converge on the whole plateau, on their own branch, and the saddle-point spectrum marks and
reports the orders it cannot evaluate; a precomputed return map."""

import warnings

import numpy as np
import pytest

from ultrafastq.semiclassical import (
    GaussianBound,
    classical_return_map,
    complex_cutoff,
    pair_orbits,
    quantum_orbits,
    saddle_point_spectrum,
)
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

E0, W, IP = 0.0534, 0.057, 0.5              # Keldysh parameter 1.07, where a poorly seeded search misses most short orbits


def _orbits(q, E0=E0, w=W, Ip=IP):
    return {o["label"]: o for o in quantum_orbits(E0, w, Ip, q)}


@pytest.mark.parametrize("q", np.arange(9.0, 21.0, 0.5))
def test_every_plateau_order_has_both_orbits_on_their_branches(q):
    o = _orbits(q)
    assert set(o) == {"short", "long"}
    assert o["short"]["converged"] and o["long"]["converged"]
    for orb in o.values():
        assert orb["residual"] < 1e-8 and orb["t_ion"].imag > 0 and orb["travel_time"] > 0
    assert o["short"]["travel_time"] < o["long"]["travel_time"]


def test_the_cutoff_orbit_converges_where_it_did_not():
    o = _orbits(21.0)
    assert list(o) == ["cutoff"] and o["cutoff"]["converged"]


def test_a_root_behind_its_birth_is_not_reported():
    """"""
    o = _orbits(14.5, E0=0.08, w=0.0428, Ip=0.58)["short"]
    assert o["converged"] and o["travel_time"] > 0
    assert 0.6 < o["t_ion"].real * 0.0428 < 0.9 and 2.0 < o["t_rec"].real * 0.0428 < 2.4


def test_the_short_orbit_stays_off_the_long_branch_near_the_cutoff():
    E0b, wb = 0.05, 0.0285
    o = _orbits(103.0, E0=E0b, w=wb)
    assert o["short"]["converged"] and o["long"]["converged"]
    assert o["short"]["travel_time"] < o["long"]["travel_time"]
    assert abs(o["short"]["t_rec"] - o["long"]["t_rec"]) * wb > 0.3


def test_orbits_from_the_fixed_seed_repeat_bit_for_bit():
    """Record lewenstein1994's orders (1600 nm, 1e14 W/cm^2): the fixed seed of 0.2 rad is tried first."""
    E0b, wb = intensity_wcm2_to_E0_au(1e14), wavelength_nm_to_omega_au(1600.0)
    ref = {(81.0, "short"): ("0x1.451c65e6c4f6ep+4", "0x1.5f8a4ad11e1dep+4", "0x1.ec7a1dfed5050p+6", "-0x1.e4d94c2a76a2dp-1"),
           (81.0, "long"): ("0x1.01b0f477d9fb8p+2", "0x1.2131b75582857p+4", "0x1.6d197804f2ddfp+7", "0x1.c537dda6c45e7p-5"),
           (113.0, "short"): ("0x1.cebd19b8a4234p+3", "0x1.3f0f42bcd0bc0p+4", "0x1.1b23e4e1e0d95p+7", "-0x1.b635bc0026085p-1")}
    for (q, lab), hexes in ref.items():
        o = _orbits(q, E0=E0b, w=wb)[lab]
        got = tuple(float(v).hex() for v in (o["t_ion"].real, o["t_ion"].imag, o["t_rec"].real, o["t_rec"].imag))
        assert got == tuple(float.fromhex(h).hex() for h in hexes)


def test_the_spectrum_marks_and_warns_where_an_orbit_fails():
    with pytest.warns(RuntimeWarning, match="no converged saddle for the cutoff orbit at orders"):
        sp = saddle_point_spectrum(0.0534, 0.114, GaussianBound(0.5), [5.5, 7.0, 9.0, 11.5])
    assert sp["converged"].tolist()[:2] == [True, True] and not sp["converged"][-1]


def test_the_plateau_spectrum_is_complete_without_a_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        sp = saddle_point_spectrum(E0, W, GaussianBound(IP), list(range(9, 21)))
    assert sp["converged"].all() and np.all(np.abs(sp["short"]) > 0) and np.all(np.abs(sp["long"]) > 0)


def test_orders_below_the_threshold_are_marked_without_a_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        sp = saddle_point_spectrum(E0, W, GaussianBound(IP), [5, 7, 9])
    assert sp["converged"].tolist() == [False, False, True]


def test_a_precomputed_return_map_gives_the_same_orbits_and_cutoff():
    rmap = classical_return_map()
    q = np.arange(9, 27)
    a, b = pair_orbits(E0, W, IP, q), pair_orbits(E0, W, IP, q, rmap=rmap)
    for lab in ("short", "long"):
        assert np.array_equal(a[lab]["t_ion"], b[lab]["t_ion"], equal_nan=True)
    c = complex_cutoff(E0, W, IP, rmap=rmap)
    assert c == complex_cutoff(E0, W, IP)
    assert c["order_c"].real == pytest.approx(23.301, abs=1e-3) and c["residual"] < 1e-12
