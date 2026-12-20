"""Chiral channels derived from the field's dynamical-symmetry group, and the enantiomeric-excess sensitivity per
detected photon against circular dichroism."""
import numpy as np

from ultrafastq.structured_light.chiral_hhg_symmetry import (
    background_for_signal,
    dichroism_fisher_per_photon,
    excess_fisher_per_photon,
    photons_for_excess_precision,
)
from ultrafastq.symmetry import chiral_channels, dynamical_symmetry_group


def test_channels_from_symmetry():
    ep, em = np.array([1, 1j, 0]) / np.sqrt(2), np.array([1, -1j, 0]) / np.sqrt(2)
    bic = chiral_channels([(1, ep), (2, em)], 7)
    assert bic["chiral_sensitive"] == [3, 6] and bic["dimensions"][3] == (0, 1) and bic["dimensions"][4] == (1, 1)
    grp = dynamical_symmetry_group([(1, np.array([1, 0, 0])), (2, np.array([0, 1, 0]))])
    assert sum(not g["proper"] for g in grp) == 2 and len(grp) == 4


def test_group_search_is_the_brute_force_search():
    """"""
    from itertools import product

    from ultrafastq.symmetry.improper import _candidates, _rot
    for max_order in (1, 4, 6):
        mats = [_rot(a, 2 * np.pi * k / n) for a, n in product(range(3), range(1, max_order + 1)) for k in range(n)]
        mats += [p @ r for p in (-np.eye(3), np.diag([-1.0, 1, 1]), np.diag([1.0, -1, 1]), np.diag([1.0, 1, -1])) for r in list(mats)]
        uniq = []
        for m in mats:
            if not any(np.allclose(m, u, atol=1e-9) for u in uniq):
                uniq.append(m)
        got = _candidates(max_order)
        assert len(got) == len(uniq) and all(np.array_equal(a, b) for a, b in zip(got, uniq))
    x, y, z = np.eye(3).astype(complex)
    rng = np.random.default_rng(2)
    fields = [[(1, x + 1j * y), (2, x - 1j * y)], [(1, x)], [(1, x + 0.5j * y), (2, np.exp(-1j) * z)], [(2, 3.0 * x), (4, 1e-3 * y)],
              [(1, rng.standard_normal(3) + 1j * rng.standard_normal(3))], [(1, x + 1j * y), (3, 0 * z)]]
    for comps in fields:
        brute = [(r, k / 12) for r in _candidates(6) for k in range(12)
                 if all(np.allclose(r @ np.asarray(e, complex), np.exp(2j * np.pi * m * k / 12) * np.asarray(e, complex), atol=1e-9)
                        for m, e in comps)]
        fast = dynamical_symmetry_group(comps, max_order=6, time_steps=12)
        assert len(fast) == len(brute) and all(np.array_equal(g["R"], r) and g["tau"] == tau for g, (r, tau) in zip(fast, brute))
        assert all(g["proper"] == (np.linalg.det(g["R"]) > 0) for g in fast)


def test_metric():
    assert abs(background_for_signal(0.99) - np.sqrt(0.01 / 1.99)) < 1e-15
    assert abs(dichroism_fisher_per_photon(2e-3) - 1e-6) < 1e-18
    big = excess_fisher_per_photon(1.0, chiral_ratio=1e-3, background_ratio=0.0)
    assert abs(big - 4e-3) < 1e-15
    assert excess_fisher_per_photon(0.01, chiral_ratio=1e-3, background_ratio=1e-5) < 0.25 * big
    assert abs(photons_for_excess_precision(1e-4, 0.01) - 1e8) < 1e-3
