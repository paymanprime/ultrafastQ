"""

Every tolerance is stated before the computation: closed forms and exact identities at round-off (1e-12 relative or the
stated multiple), the radial Poisson potentials at 1e-9 relative (the polynomial interpolation error of the order-10
elements on these grids), the Hartree-Fock energies at the target (1e-6 relative for the totals, the virial ratio 2
within 1e-6) and the orbital energies within 1e-6 hartree (the references carry six decimals)."""
import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import sph_harm_y

from ultrafastq.manybody.hartree_fock import (
    HF_REFERENCE,
    CentralPotentialReference,
    RadialPoisson,
    atomic_grid,
    clebsch_gordan,
    derivative_matrix,
    fedvr_values,
    gaunt,
    hartree_fock,
    inner_points,
    kinetic_matrix,
    wigner3j,
)
from ultrafastq.tdse3d.fedvr import FEDVRGrid
from ultrafastq.tdse3d.potentials import Coulomb

# a compact grid per atom: r_max 25, order 8, growth 1.4, h_max 3 (about 200 points)
SMALL = dict(order=8, growth=1.4, h_max=3.0)


def _hf(atom):
    Z = {"He": 2, "Ne": 10, "Ar": 18}[atom]
    return hartree_fock(atom, grid=atomic_grid(Z, 25.0, **SMALL))


def _angular_quadrature(l1, m1, l2, m2, l3, m3):
    """int Y*_{l1 m1} Y_{l2 m2} Y_{l3 m3} dOmega on a Gauss-Legendre x uniform grid (exact for these degrees)."""
    x, wx = np.polynomial.legendre.leggauss(30)
    ph = 2 * np.pi * np.arange(32) / 32
    th = np.arccos(x)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    f = np.conj(sph_harm_y(l1, m1, TH, PH)) * sph_harm_y(l2, m2, TH, PH) * sph_harm_y(l3, m3, TH, PH)
    return complex(np.sum(f * wx[:, None]) * 2 * np.pi / 32)


def test_gaunt_coefficients_against_angular_quadrature():
    """Gaunt integrals from the 3j symbols equal the direct quadrature of three spherical harmonics (1e-12)."""
    rng = np.random.default_rng(3)
    for _ in range(40):
        l1, l2, l3 = (int(v) for v in rng.integers(0, 6, 3))
        m2, m3 = int(rng.integers(-l2, l2 + 1)), int(rng.integers(-l3, l3 + 1))
        m1 = m2 + m3
        if abs(m1) > l1:
            continue
        q = _angular_quadrature(l1, m1, l2, m2, l3, m3)
        assert abs(gaunt(l1, m1, l2, m2, l3, m3) - q.real) < 1e-12 and abs(q.imag) < 1e-12


def test_wigner3j_orthogonality_and_spin_orbit_clebsch_gordan():
    """sum_{m1 m2} (j1 j2 j3; m1 m2 m3)(j1 j2 j3'; m1 m2 m3) = delta_{j3 j3'}/(2 j3 + 1), half-integers included, and the
    closed forms <l, mj-1/2; 1/2, 1/2|l+1/2, mj> = sqrt((l + mj + 1/2)/(2l + 1)), <l, mj+1/2; 1/2, -1/2|l-1/2, mj> =
    sqrt((l + mj + 1/2)/(2l + 1)) (exact identities, 1e-13)."""
    for j1, j2 in ((2, 1.5), (3, 2), (2.5, 0.5)):
        js = np.arange(abs(j1 - j2), j1 + j2 + 0.5)
        for j3 in js:
            for j3p in js:
                m3 = 0.5 if (j3 % 1) else 0.0
                s = sum(wigner3j(j1, j2, j3, m1, -m1 - m3, m3) * wigner3j(j1, j2, j3p, m1, -m1 - m3, m3)
                        for m1 in np.arange(-j1, j1 + 0.5) if abs(-m1 - m3) <= j2)
                assert abs(s - (1.0 / (2 * j3 + 1) if j3 == j3p else 0.0)) < 1e-13
    for l in (1, 2, 3):
        for mj in np.arange(-l + 0.5, l + 0.5):
            assert abs(clebsch_gordan(l, mj - 0.5, 0.5, 0.5, l + 0.5, mj) - math.sqrt((l + mj + 0.5) / (2 * l + 1))) < 1e-13
            assert abs(clebsch_gordan(l, mj + 0.5, 0.5, -0.5, l - 0.5, mj) - math.sqrt((l + mj + 0.5) / (2 * l + 1))) < 1e-13


def test_poisson_potentials_closed_forms():
    """Y^0(1s, 1s)/r = 1/r - (Z + 1/r) e^(-2Zr) of a hydrogenic 1s density (Z = 1, 10), and Y^2 of a 2p density against
    adaptive quadrature, on the whole grid and on an inner region with the multipole tail outside (1e-9 relative)."""
    for Z in (1.0, 10.0):
        g = atomic_grid(Z, 40.0)
        r = g.r
        c = 2 * Z**1.5 * r * np.exp(-Z * r) * np.sqrt(g.W)
        exact = 1 / r - (Z + 1 / r) * np.exp(-2 * Z * r)
        V = RadialPoisson(g).potential(c, c, 0)
        assert np.max(np.abs(V / exact - 1)) < 1e-9
        n_in = inner_points(g, 30.0 / Z)
        Vi = RadialPoisson(g, n_in).potential(np.where(np.arange(g.n) < n_in, c, 0.0), c, 0, full=True)
        assert np.max(np.abs(Vi / exact - 1)) < 1e-9
    g = atomic_grid(1.0, 60.0)
    P = g.r**2 * np.exp(-g.r / 2) / (2 * math.sqrt(6))
    c = P * np.sqrt(g.W)
    V2 = RadialPoisson(g).potential(c, c, 2)

    def Y2(rr):
        f = lambda s: (s**2 * np.exp(-s / 2) / (2 * math.sqrt(6))) ** 2                 # noqa: E731
        a = quad(lambda s: s**2 * f(s), 0, rr, epsabs=1e-16, epsrel=1e-13, limit=200)[0]
        b = quad(lambda s: s**-3.0 * f(s), rr, np.inf, epsabs=1e-16, epsrel=1e-13, limit=200)[0]
        return a / rr**3 + rr**2 * b
    idx = np.linspace(5, g.n - 40, 12).astype(int)
    ref = np.array([Y2(g.r[i]) for i in idx])
    assert np.max(np.abs(V2[idx] / ref - 1)) < 1e-9


def test_hartree_fock_energies_against_the_hf_limit():
    """He, Ne and Ar: total energies within 1e-6 relative of the Hartree-Fock limit (Saito, ADNDT 95, 836 (2009)),
    the orbital energies of the reference within 1e-6 hartree, and -V/T = 2 within 1e-6."""
    for atom in ("He", "Ne", "Ar"):
        hf = _hf(atom)
        ref = HF_REFERENCE[atom]
        assert hf.info["converged"]
        assert abs(hf.total_energy / ref["E"] - 1) < 1e-6
        for nl, e in ref["eps"].items():
            assert abs(hf.energies[nl] - e) < 1e-6
        assert abs(hf.virial_ratio - 2) < 1e-6


def test_fock_operator_is_symmetric_with_the_occupied_orbitals_as_eigenvectors():
    """F_l (dense) is symmetric to round-off; the matrix-free F_l u (exchange by Poisson solves) equals F_l @ u
    (1e-10 relative); the occupied orbitals are eigenvectors with the orbital energies (residual below 1e-6 of the
    orbital energy scale, the SCF stops at commutators of 1e-8) and orthonormal (1e-12)."""
    hf = _hf("Ar")
    rng = np.random.default_rng(0)
    for l in (0, 1, 2):
        F = hf.fock_matrix(l)
        assert np.max(np.abs(F - F.T)) <= 1e-12 * np.max(np.abs(F))
        u = rng.standard_normal(hf.grid.n) * np.exp(-0.2 * hf.r)
        Fu = hf.fock_apply(u, l)
        assert np.max(np.abs(Fu - F @ u)) < 1e-10 * np.max(np.abs(F @ u))
        for n in hf.occupied(l):
            c = hf.orbitals[(n, l)]
            assert np.linalg.norm(F @ c - hf.energies[(n, l)] * c) < 1e-6 * max(1.0, abs(hf.energies[(n, l)]))
    C = np.array(list(hf.orbitals.values()))
    S = np.array([[a @ b if k1[1] == k2[1] else 0.0 for k2, b in hf.orbitals.items()] for k1, a in hf.orbitals.items()])
    assert np.max(np.abs(S - np.eye(len(C)))) < 1e-12


def test_scf_on_a_larger_grid_from_interpolated_orbitals():
    """The neon orbitals interpolated onto a box twice as large (fedvr_values) start an SCF that converges in a few
    iterations to the same energy (1e-9 relative: both grids resolve the HF limit far better than that)."""
    hf = _hf("Ne")
    g2 = atomic_grid(10, 50.0, **SMALL)
    big = hartree_fock("Ne", grid=g2, initial=hf)
    assert big.info["iterations"] <= 6 and abs(big.total_energy / hf.total_energy - 1) < 1e-9
    P = fedvr_values(hf.grid, hf.orbitals[(2, 1)], g2.r)
    assert abs(abs(float(P * np.sqrt(g2.W) @ big.orbitals[(2, 1)])) - 1) < 1e-8


def test_central_potential_reference_is_hydrogen():
    """The one-electron reference of hydrogen: 1s at -1/2 and the virtual spectrum of l = 1 starting at -1/8 (1e-8, the
    grid's accuracy for n <= 2 in a box of 60); its Fock matrix is the kinetic matrix plus the potential."""
    g = atomic_grid(1.0, 60.0, h_max=2.0)
    ref = CentralPotentialReference(Coulomb(1.0), g)
    assert abs(ref.energies[(1, 0)] + 0.5) < 1e-8
    e, _ = ref.virtual_spectrum(1, n=2)
    assert abs(e[0] + 0.125) < 1e-8
    F = ref.fock_matrix(1)
    assert np.allclose(F, kinetic_matrix(g) + np.diag(-1 / g.r + 1 / g.r**2), atol=0, rtol=1e-14)


@pytest.mark.parametrize("bad", ["Fe", 26])
def test_refuses_open_shells(bad):
    with pytest.raises((KeyError, ValueError)):
        hartree_fock(bad)


def test_derivative_matrix_is_antisymmetric_and_differentiates():
    """D_ab = int chi_a chi_b' dr: D + D^T = 0 (integration by parts with the Dirichlet ends; 1e-12 of |D|), and D c
    gives u' of the smooth u = r^2 exp(-r/2), which vanishes at both ends of the box (3e-14 at r = 80), to 1e-8 (the
    order-10 elements of size 2)."""
    g = FEDVRGrid(np.arange(0, 80.0 + 1e-9, 2.0), 10)
    D = derivative_matrix(g)
    assert np.max(np.abs(D + D.T)) < 1e-12 * np.max(np.abs(D))
    u = g.r**2 * np.exp(-g.r / 2)
    du = (2 * g.r - g.r**2 / 2) * np.exp(-g.r / 2)
    assert np.max(np.abs(D @ (u * np.sqrt(g.W)) / np.sqrt(g.W) - du)) < 1e-8
