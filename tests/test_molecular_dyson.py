# SPDX-License-Identifier: MIT
"""Dyson orbitals, bound-free dipoles, orientation averaging, photoelectron and electronic
circular dichroism (tdse3d.molecular_dyson; PySCF optional)."""
import numpy as np
import pytest

from ultrafastq.tdse3d.molecular_dyson import (
    PYSCF_AVAILABLE,
    axis_distribution_average,
    build_molecule,
    dyson_orbitals,
    orbital_dipole,
    orientation_average,
    orientations,
    photoelectron_dichroism,
    rotatory_strengths,
)

needs_pyscf = pytest.mark.skipif(not PYSCF_AVAILABLE, reason="PySCF is optional")


def h2o2(phi_deg: float, mirror: bool = False) -> list:
    """Hydrogen peroxide (angstrom): O-O 1.452 along x, O-H 0.965, O-O-H 100 degrees, dihedral phi."""
    roo, roh, ang = 1.452, 0.965, np.deg2rad(100.0)
    O1, O2 = np.array([-roo / 2, 0, 0]), np.array([roo / 2, 0, 0])
    ph = np.deg2rad(phi_deg) / 2
    d1 = np.array([np.cos(ang), np.sin(ang) * np.cos(-ph), np.sin(ang) * np.sin(-ph)])
    d2 = np.array([-np.cos(ang), np.sin(ang) * np.cos(ph), np.sin(ang) * np.sin(ph)])
    xyz = np.array([O1, O2, O1 + roh * d1, O2 + roh * d2])
    if mirror:
        xyz[:, 2] *= -1
    return [(s, tuple(v)) for s, v in zip("OOHH", xyz)]


def test_orientation_rules_are_exact():
    n, w = orientations(17)
    e = np.array([0.3, 0.5, np.sqrt(1 - 0.34)])
    assert abs(np.sum(w * (n @ e) ** 2) - 1 / 3) < 1e-14 and abs(np.sum(w * (n @ e) ** 4) - 1 / 5) < 1e-14
    R, W = orientations(11, 6)
    assert np.max(np.abs(np.einsum("nij,nkj->nik", R, R) - np.eye(3))) < 1e-14
    assert np.max(np.abs(orientation_average(R, W))) < 1e-14
    RR = orientation_average(np.einsum("nij,nkl->nijkl", R, R), W)          # int R_ij R_kl = delta_ik delta_jl / 3
    assert np.max(np.abs(RR - np.einsum("ik,jl->ijkl", np.eye(3), np.eye(3)) / 3)) < 1e-14
    assert abs(axis_distribution_average(lambda t: np.cos(t) ** 2, lambda t: np.cos(t) ** 2) - 3 / 5) < 1e-14


@needs_pyscf
def test_dyson_orbitals_of_h2_obey_the_sum_rule_and_the_two_electron_closed_form():
    from pyscf import ao2mo, fci, scf
    mol = build_molecule([("H", (0, 0, -0.7)), ("H", (0, 0, 0.7))], basis="cc-pvdz")
    d = dyson_orbitals(mol, method="fci", n_states=10)                       # all cation states of the basis
    assert abs(d["pole_strengths"].sum() - 1.0) < 1e-12                       # N/2 = 1
    assert 0.9 < d["pole_strengths"][0] < 1.0 and abs(d["ionization_energies"][0] - 0.5979) < 2e-3
    k = dyson_orbitals(mol, method="koopmans", n_states=1)
    assert k["pole_strengths"][0] == 1.0 and abs(k["ionization_energies"][0] + scf.RHF(mol).run().mo_energy[0]) < 1e-10
    # two electrons: <f| a_{p alpha} |0> = sum_q C0[p, q] c_f[q] (alpha string p, beta string q), without the annihilator
    mf = scf.RHF(mol).run()
    C = mf.mo_coeff
    h1, eri = C.T @ mf.get_hcore() @ C, ao2mo.kernel(mol, C)
    s = fci.direct_spin1.FCI()
    _, c0 = s.kernel(h1, eri, C.shape[1], (1, 1))
    _, cf = s.kernel(h1, eri, C.shape[1], (0, 1), nroots=3)
    for f in range(3):
        closed = np.asarray(c0) @ np.asarray(cf[f]).ravel()
        assert np.max(np.abs(np.abs(closed) - np.abs(d["mo_coefficients"][f]))) < 1e-8


@needs_pyscf
def test_bound_free_dipole_against_grid_quadrature():
    from pyscf.dft import gen_grid
    mol = build_molecule([("H", (0, 0, -0.7)), ("H", (0, 0, 0.7))], basis="cc-pvdz")
    c = dyson_orbitals(mol, method="fci", n_states=1)["ao_coefficients"][0]
    g = gen_grid.Grids(mol)
    g.level = 7
    g.build()
    phi = mol.eval_gto("GTOval", g.coords) @ c
    for kv in ([0.3, -0.2, 0.5], [1.2, 0.4, -0.9]):
        kv = np.asarray(kv)
        quad = np.sum(g.weights[:, None] * g.coords * (phi * np.exp(-1j * g.coords @ kv))[:, None], axis=0) / (2 * np.pi) ** 1.5
        assert np.max(np.abs(orbital_dipole(mol, c, kv)[0] - quad)) < 1e-6 * np.max(np.abs(quad))


@needs_pyscf
def test_plane_wave_pecd_vanishes_after_orientation_averaging():
    mol = build_molecule(h2o2(111.0), basis="6-31g", unit="Angstrom")
    c = dyson_orbitals(mol, method="koopmans", n_states=1)["ao_coefficients"][0]
    coarse = photoelectron_dichroism(mol, c, 1.0, degree=17, n_gamma=8, n_theta=7)
    fine = photoelectron_dichroism(mol, c, 1.0, degree=31, n_gamma=16, n_theta=7)
    assert fine["dichroism_fixed"] > 0.1                                      # one orientation: strong CDAD
    assert fine["dichroism_averaged"] < 1e-8 < coarse["dichroism_averaged"]   # the average vanishes with the rule's degree


@needs_pyscf
def test_rotatory_strengths_mirror_origin_and_achiral_limits():
    mol = build_molecule(h2o2(111.0), basis="6-31g", unit="Angstrom")
    O = np.array([3.0, -2.0, 1.0])
    a, b = rotatory_strengths(mol, nstates=6), rotatory_strengths(mol, nstates=6, origin=O)
    assert np.max(np.abs(a["R_velocity"] - b["R_velocity"])) < 1e-10           # velocity form: origin independent
    change = -0.5 * np.einsum("d,nd->n", O, np.cross(a["grad_0n"], a["r_0n"]))
    assert np.max(np.abs((b["R_length"] - a["R_length"]) - change)) < 1e-10   # length form: the closed-form change
    assert np.max(np.abs(b["R_length"] - a["R_length"])) > 1e-3               # ... which is not zero in a finite basis
    m = rotatory_strengths(build_molecule(h2o2(111.0, mirror=True), basis="6-31g", unit="Angstrom"), nstates=6)
    assert np.max(np.abs(m["R_length"] + a["R_length"])) < 1e-10 and np.max(np.abs(m["R_velocity"] + a["R_velocity"])) < 1e-10
    for phi in (0.0, 180.0):                                                  # cis (C2v) and trans (C2h): mirror planes
        r = rotatory_strengths(build_molecule(h2o2(phi), basis="6-31g", unit="Angstrom"), nstates=6)
        assert np.max(np.abs(r["R_length"])) < 1e-12 and np.max(np.abs(r["R_velocity"])) < 1e-12
