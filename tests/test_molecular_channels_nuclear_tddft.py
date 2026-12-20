# SPDX-License-Identifier: MIT
"""Molecular channels, the nuclear-motion layer, the TDDFT adapters."""
import math

import numpy as np
import pytest

from ultrafastq.manybody import TDCIS, hartree_fock
from ultrafastq.manybody.molecular_channels import (
    MolecularChannels,
    SingleCentreBasis,
    SingleCentreHF,
    axial_nuclear_multipoles,
    molecular_grid,
    space_without_nucleus,
)
from ultrafastq.manybody.nuclear_motion import (
    HarmonicSurfaces,
    decoherence_times,
    displaced_overlap,
    excitation_character,
    harmonic_surfaces_from_scan,
    mode_overlap,
    orbital_shells,
)


def test_single_centre_channels_of_an_atom_are_tdcis():
    he = hartree_fock("He", r_max=20.0)
    L = 2
    B = SingleCentreBasis(space_without_nucleus(he.grid, L), [0], full_radial=True)
    hf = SingleCentreHF(B, [(0.0, 2.0)], {0: 1}).scf(tol=1e-12, comm_tol=1e-10)
    assert hf.energy == pytest.approx(he.total_energy, abs=1e-9)
    assert hf.eps[0][0] == pytest.approx(he.energies[(1, 0)], abs=1e-8)
    mc = MolecularChannels(hf, [(0, 0)], e_cut=3.0)
    cis = TDCIS(he, [(1, 0)], l_max=L, e_cut=3.0)
    w = [0.0, 0.3, 0.6]
    assert np.max(np.abs(np.real(mc.polarizability(w)) - np.real(cis.polarizability(w)))) < 1e-7
    # with an absorber the response comes from the eigenvectors of a complex symmetric H0 and equals a direct solve
    mcc = MolecularChannels(hf, [(0, 0)], e_cut=3.0, cap=(12.0, 1e-2, 2))
    A, d = mcc.H0[1:, 1:], mcc.Z[1:, 0].astype(complex)
    direct = [d @ np.linalg.solve(A - x * np.eye(len(d)), d) + np.conj(d @ np.linalg.solve(A + x * np.eye(len(d)), d)) for x in w]
    assert np.max(np.abs(mcc.polarizability(w) - np.array(direct))) < 1e-9 * np.max(np.abs(direct))


def test_nuclear_multipoles_are_exact():
    r = np.linspace(0.05, 6.0, 200)
    nuclei = [(-0.7, 1.0), (1.1, 3.0)]
    V = axial_nuclear_multipoles(r, nuclei, 40)
    from scipy.special import sph_harm_y
    for th in (0.3, 1.2, 2.5):
        Y = np.array([np.real(sph_harm_y(k, 0, th, 0.0)) for k in range(41)])
        x, z = r * math.sin(th), r * math.cos(th)
        exact = -sum(Z / np.hypot(x, z - zA) for zA, Z in nuclei)
        far = np.abs(r - 0.7) > 0.4                                     # the sum converges slowly at the charges
        far &= np.abs(r - 1.1) > 0.4
        assert np.max(np.abs((Y @ V - exact)[far] / exact[far])) < 1e-3


def test_molecular_grid_has_boundaries_at_the_nuclei():
    g = molecular_grid([(-1.0372, 7.0), (1.0372, 7.0)], 20.0)
    assert np.min(np.abs(g.bounds - 1.0372)) < 1e-12
    h = np.diff(g.bounds)
    i = int(np.argmin(np.abs(g.bounds - 1.0372)))
    assert h[i] < 0.01 and h[i - 1] < 0.01


def test_displaced_oscillators_and_revivals():
    w = 0.01
    t = np.linspace(0.0, 2000.0, 401)
    for dI, dJ in ((0.0, 10.0), (5.0, -8.0)):
        assert np.max(np.abs(mode_overlap(t, w, w, dI, w, dJ, n_basis=80) - displaced_overlap(t, w, dI, dJ))) < 1e-12
    S = HarmonicSurfaces(np.array([0.0, 0.11]), np.array([w]), np.array([[w], [0.9 * w]]), np.array([[0.0], [12.0]]))
    D = S.overlap(0, 1, t)
    times = decoherence_times(t, D)
    assert times["revival"] == pytest.approx(2 * math.pi / (0.9 * w), rel=0.01)
    assert times["revival_height"] > 0.99
    rho = S.evolve(np.array([[0.5, 0.5], [0.5, 0.5]]), t)
    assert np.allclose(rho[:, 0, 1], 0.5 * D) and np.allclose(rho[:, 1, 0], np.conj(rho[:, 0, 1]))
    # thermal states decohere faster
    th = mode_overlap(t, w, w, 0.0, w, 10.0, n_basis=80, temperature=2 * w)
    assert np.all(np.abs(th[1:40]) <= np.abs(displaced_overlap(t, w, 0.0, 10.0))[1:40] + 1e-12)


def test_harmonic_fit_of_a_scan():
    Q = np.linspace(-10, 10, 7)
    w0, w1, d1, e1 = 0.01, 0.008, 4.0, 0.3
    E = np.column_stack([0.5 * w0**2 * Q**2, e1 + 0.5 * w1**2 * ((Q - d1) ** 2 - d1**2)])
    f = harmonic_surfaces_from_scan(Q, E)
    assert f["omega0"] == pytest.approx(w0, rel=1e-10)
    assert f["omega"][1] == pytest.approx(w1, rel=1e-10)
    assert f["displacement"][1] == pytest.approx(d1, rel=1e-10)
    assert f["vertical"][1] == pytest.approx(e1, abs=1e-12)


def test_the_character_of_a_degenerate_state_does_not_depend_on_its_rotation():
    """The character of an excitation is summed over degenerate orbital shells: rotating three degenerate holes (a t2
    shell) or the components of a degenerate state changes the largest single |X_ia| but not the character; one
    orbital pair would name another hole and another weight."""
    occ = np.array([-1.0, -0.5, -0.5 + 1e-9, -0.5 - 1e-9 + 2e-9, -0.3])          # a t2 shell (1, 2, 3) below a fifth orbital
    vir = np.array([0.1, 0.2, 0.2, 0.4])
    assert orbital_shells(occ).tolist() == [0, 1, 1, 1, 2] and orbital_shells(vir).tolist() == [0, 1, 1, 2]
    rng = np.random.default_rng(3)
    X = np.zeros((5, 4))
    X[1:4, 0] = [0.6, 0.3, 0.1]                                                   # t2 -> the first virtual
    X[4, 3] = 0.2
    X *= np.sqrt(0.5) / np.linalg.norm(X)
    ref = excitation_character(X, occ, vir)
    assert ref[:2] == (1, 0) and ref[2] == pytest.approx(2 * np.sum(X[1:4, 0] ** 2))
    for _ in range(5):
        U, _r = np.linalg.qr(rng.normal(size=(3, 3)))                             # a rotation within the shell
        Y = X.copy()
        Y[1:4] = U @ X[1:4]
        c = excitation_character(Y, occ, vir)
        assert c[:2] == ref[:2] and c[2] == pytest.approx(ref[2], rel=1e-12)
    single = np.unravel_index(np.argmax(np.abs(Y)), Y.shape)                     # one orbital pair moves with the rotation
    assert single[0] in (1, 2, 3)


def test_tddft_adapters_round_trip():
    from ultrafastq.benchmarks.independent.tddft_outputs import format_checks
    out = format_checks()
    assert out["octopus_round_trip"] < 1e-10
    assert out["salmon_round_trip"] < 1e-10
    assert out["salmon_dm_is_minus_ddm_e"] < 1e-12
    assert out["kick_cross_section_closed_form"] < 1e-4


def test_xy4_modes_name_the_vibrations_by_symmetry():
    """The RHF/aug-cc-pVDZ Hessian of SiH4 of the independent-code runs
    (docs/long_runs/2026-11-03_independent_codes/data/raw/pc9.json, the frequencies as returned) puts the a1 stretch at
    index 8, above the t2 stretch; the bundle's worker took index 5."""
    from ultrafastq.manybody.nuclear_motion import degenerate_mode_groups, xy4_modes
    f = [983.4657417667102, 983.4657530512263, 983.4657537731264, 1030.5311224294194, 1030.531123916556,
         2333.22855298273, 2333.2285533353283, 2333.228554006106, 2341.28124143346]
    m = xy4_modes(f)
    assert m["a1_stretch"]["indices"] == [8] and m["t2_stretch"]["indices"] == [5, 6, 7]
    assert m["t2_bend"]["indices"] == [0, 1, 2] and m["e_bend"]["indices"] == [3, 4]
    assert abs(m["a1_stretch"]["freq_cm"] - 2341.281) < 1e-3 and m["t2_stretch"]["index"] == 5
    assert [g["degeneracy"] for g in degenerate_mode_groups(f)] == [3, 2, 3, 1]
    shuffled = [f[i] for i in (8, 0, 5, 3, 1, 6, 4, 2, 7)]
    assert xy4_modes(shuffled)["a1_stretch"]["indices"] == [0]
    with pytest.raises(ValueError):
        xy4_modes(f, tol_cm=10.0)                                     # the two stretches merge
    with pytest.raises(ValueError):
        degenerate_mode_groups([-12.0] + f[1:])

