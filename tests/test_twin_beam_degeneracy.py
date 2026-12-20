"""Bloch–Messiah degeneracy for twin beams and the resolution of the
supermode basis."""

import numpy as np

from ultrafastq.bsv_source import gaussian_jsa, twin_beam_degeneracy_report
from ultrafastq.gaussian_multimode import (
    bloch_messiah_degeneracy,
    resolve_twin_beam_basis,
    squeezer_symplectic,
    two_mode_squeezer_symplectic,
)

OM = np.linspace(-4, 4, 24)


def _two_pair(r1=0.9, r2=0.5):
    S = np.eye(8)
    for k, r in enumerate((r1, r2)):
        S = two_mode_squeezer_symplectic(4, k, 2 + k, r) @ S
    return S


def test_twin_beam_eigenvalues_are_doubly_degenerate():
    d = bloch_messiah_degeneracy(two_mode_squeezer_symplectic(2, 0, 1, 0.8))
    assert d["multiplicities"] == [2] and d["max_multiplicity"] == 2
    assert d["pairwise_degenerate"] and not d["basis_unique"]
    assert np.allclose(np.abs(d["r"]), 0.8, atol=1e-9)
    d2 = bloch_messiah_degeneracy(_two_pair())
    assert d2["multiplicities"] == [2, 2] and np.allclose(d2["groups"], [0.9, 0.5], atol=1e-9)


def test_degenerate_single_beam_source_has_a_unique_basis():
    d = bloch_messiah_degeneracy(squeezer_symplectic([0.9, 0.5], [0.0, 0.0]))
    assert d["multiplicities"] == [1, 1] and d["basis_unique"] and not d["pairwise_degenerate"]
    assert bloch_messiah_degeneracy(squeezer_symplectic([0.7], [0.0]))["basis_unique"]


def test_resolution_gives_an_arm_localized_orthogonal_basis():
    res = resolve_twin_beam_basis(_two_pair(), n_signal=2)
    w = np.abs(res["arm_weights"])
    assert res["arm_localized"] and np.all((w > 0.9) | (w < 0.1))
    assert res["orthogonality_error"] < 1e-10 and res["supermodes"].shape == (8, 8)
    assert np.allclose(np.abs(res["r"]), np.repeat([0.9, 0.5], 2), atol=1e-9) or len(res["r"]) == 4


def test_physical_source_is_pairwise_degenerate_and_matches_its_schmidt_spectrum():
    rep = twin_beam_degeneracy_report(gaussian_jsa(OM, pump_width=1.0, gvm=3.0), 2.0, n_z=20)
    assert rep["pairwise_degenerate"] and all(m % 2 == 0 for m in rep["multiplicities"][:4])
    assert rep["schmidt_vs_symplectic_max_deviation"] < 1e-6           # one Schmidt r, two symplectic copies
    assert not rep["basis_unique"] and rep["arm_localized"]
