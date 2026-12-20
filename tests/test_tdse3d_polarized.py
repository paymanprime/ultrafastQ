# SPDX-License-Identifier: MIT
"""The 3D atom in fields of any polarization (tdse3d.polarized)."""
import numpy as np
import pytest

from ultrafastq.tdse3d.fedvr import _HAVE_NB, TDSE3DFEDVR, graded_elements
from ultrafastq.tdse3d.polarized import PolarizedAtom, PolarizedPulse, angular_matrices, wigner_small_d
from ultrafastq.tdse3d.pulses import LibraryPulse

pytestmark = pytest.mark.skipif(not _HAVE_NB, reason="the FE-DVR propagator needs numba")
KW = dict(l_max=6, bounds=graded_elements(50.0, inner=2.0, h_inner=0.5, h_outer=4.0), order=8, r_abs=35.0, width=15.0, n_bound=3, l_bound=2)


def test_angular_matrices_and_wigner_rotations_against_quadrature():
    from ultrafastq.tdse3d.molecular_tilted import _ylm
    from ultrafastq.tdse3d.polarized import _d_matrix
    L = 4
    ang = angular_matrices(L)
    ls = np.concatenate([[l] * (2 * l + 1) for l in range(L + 1)])
    ms = np.concatenate([np.arange(-l, l + 1) for l in range(L + 1)])
    x, wq = np.polynomial.legendre.leggauss(L + 4)
    nph = 2 * L + 6
    ph = 2 * np.pi * np.arange(nph) / nph
    Y = np.array([_ylm(l, m, x, ph) for l, m in zip(ls, ms)])
    W = wq[:, None] * (2 * np.pi / nph)
    st = np.sqrt(1 - x**2)
    for key, f in (("z", np.outer(x, np.ones(nph))), ("p", np.outer(st, np.exp(1j * ph))), ("m", np.outer(st, np.exp(-1j * ph)))):
        assert np.max(np.abs(np.einsum("aij,bij->ab", np.conj(Y), Y * (f * W)[None]) - ang[key].toarray())) < 1e-13
    alpha, beta = 0.7, 1.1                                            # (D f)(r) = f(R^-1 r), R = R_z(alpha) R_y(beta)
    ca, sa, cb, sb = np.cos(alpha), np.sin(alpha), np.cos(beta), np.sin(beta)
    R = np.array([[ca, -sa, 0], [sa, ca, 0], [0, 0, 1]]) @ np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]])
    ct, pg = np.meshgrid(x, ph, indexing="ij")
    q = np.stack([np.sqrt(1 - ct**2) * np.cos(pg), np.sqrt(1 - ct**2) * np.sin(pg), ct], -1) @ R
    ct2, ph2 = np.clip(q[..., 2], -1, 1), np.arctan2(q[..., 1], q[..., 0])
    eig = wigner_small_d(L)
    for l in (1, 3, 4):
        D = np.exp(-1j * np.arange(-l, l + 1) * alpha)[:, None] * _d_matrix(eig[l], beta)
        for j, m in enumerate(range(-l, l + 1)):
            f = np.vectorize(lambda c, p: _ylm(l, m, np.array([c]), np.array([p]))[0, 0])(ct2, ph2)
            coef = np.array([np.sum(np.conj(_ylm(l, mp, x, ph)) * f * W) for mp in range(-l, l + 1)])
            assert np.max(np.abs(coef - D[:, j])) < 1e-13


def test_linear_fields_reproduce_the_linear_solver_in_any_direction():
    atom = PolarizedAtom(**KW)
    w, E0 = 0.114, 0.05
    rz = atom.run(PolarizedPulse(E0, w, 1, axis="z"), dt=0.05, pts_per_cycle=50)
    ref = TDSE3DFEDVR(**KW).run(LibraryPulse(E0, w, 1), dt=0.05, pts_per_cycle=50)
    scale = np.max(np.abs(ref["dipole"]))
    assert np.max(np.abs(rz["dipole"][:, 2] - ref["dipole"])) < 1e-12 * scale and np.max(np.abs(rz["dipole"][:, :2])) < 1e-13 * scale
    rx = atom.run(PolarizedPulse(E0, w, 1, axis="x"), dt=0.05, pts_per_cycle=50)
    assert np.max(np.abs(rx["dipole"][:, 0] - rz["dipole"][:, 2])) < 1e-12 * scale and np.max(np.abs(rx["dipole"][:, 1:])) < 1e-13 * scale
    assert np.max(np.abs(rx["norm"] - rz["norm"])) < 1e-13


def test_helicities_are_mirror_images():
    atom = PolarizedAtom(**KW)
    p, m = (atom.run(PolarizedPulse(0.05, 0.114, 1, eps=0.6, helicity=h), dt=0.05, pts_per_cycle=50) for h in (1, -1))
    scale = np.max(np.abs(p["dipole"]))
    assert np.max(np.abs(p["dipole"][:, 0] - m["dipole"][:, 0])) < 1e-13 * scale
    assert np.max(np.abs(p["dipole"][:, 1] + m["dipole"][:, 1])) < 1e-13 * scale
    assert np.max(np.abs(p["dipole"][:, 1])) > 1e-3 * scale
