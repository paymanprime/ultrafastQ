""""""
import numpy as np
import pytest

from ultrafastq.tdse3d.continuum import (
    continuum_grid,
    coulomb_functions,
    elastic_amplitude,
    phase_shifts,
    photoionization_cross_section,
    quantum_defects,
    recombination_dipole,
    riccati_bessel,
    scattering_state,
)
from ultrafastq.tdse3d.potentials import Coulomb, CustomPotential, TongLin

AU_EV = 27.211386245988
FREE = CustomPotential(lambda r: 0 * r, lambda r: 0 * r, z_origin=0.0, name="free")


def test_coulomb_functions_wronskian_and_free_limit():
    for l, eta, rho in ((0, -1.0, 40.0), (2, -3.0, 80.0), (5, -0.5, 90.0)):
        cf = coulomb_functions(l, eta, rho)
        assert abs(cf["dF"][0] * cf["G"][0] - cf["F"][0] * cf["dG"][0] - 1.0) < 1e-13
        assert cf["error"][0] < 1e-14
    psi, _ = riccati_bessel(3, np.array([35.0, 50.0]))
    assert np.allclose(coulomb_functions(3, 0.0, np.array([35.0, 50.0]))["F"], psi, atol=1e-14)


def test_coulomb_functions_against_mpmath():
    mpmath = pytest.importorskip("mpmath")
    for l, eta, rho in ((1, -2.0, 60.0), (0, -10.0, 260.0)):
        cf = coulomb_functions(l, eta, rho)
        assert abs(cf["F"][0] - float(mpmath.coulombf(l, eta, rho))) < 1e-12
        assert abs(cf["G"][0] - float(mpmath.coulombg(l, eta, rho))) < 1e-12


def test_hydrogen_continuum_is_exact():
    """Coulomb waves have no short-range phase; the 1s cross-section is Stobbe's; the length and acceleration forms
    agree; the plane-wave dipole on the quadrature is the library's hydrogenic dipole."""
    from ultrafastq.semiclassical.coulomb_sfa import photoionization_cross_sections
    from ultrafastq.semiclassical.saddlepoint import Hydrogenic1s
    H = Coulomb(1.0)
    g = continuum_grid(H, [0.05, 1.0], lmax=3)
    for e in (0.05, 1.0):
        for l in (0, 1, 3):
            assert abs(scattering_state(H, e, l, grid=g).delta) < 1e-8
    w = np.array([0.6, 1.0, 2.0])
    k = np.sqrt(2 * (w - 0.5))
    pi = photoionization_cross_section(H, 1, 0, w)
    assert np.max(np.abs(pi["sigma"] / photoionization_cross_sections(k)["exact"] - 1)) < 1e-8
    pa = photoionization_cross_section(H, 1, 0, w, form="acceleration")
    assert np.max(np.abs(pa["sigma"] / pi["sigma"] - 1)) < 1e-8
    pw = recombination_dipole(H, 1, 0, w - 0.5, plane_wave=True)["d"]
    assert np.max(np.abs(pw / Hydrogenic1s(0.5).dipole(k) - 1)) < 1e-10


def test_free_waves_are_riccati_bessel():
    g = continuum_grid(FREE, [0.3], lmax=2)
    st = scattering_state(FREE, 0.3, 2, grid=g)
    psi, _ = riccati_bessel(2, st.k * g.r)
    assert abs(st.delta) < 1e-10
    assert np.max(np.abs(st.u() / np.sqrt(2 / (np.pi * st.k)) - psi)) < 1e-8


def test_seaton_threshold_phase_equals_the_rydberg_quantum_defect():
    """delta_l(E -> 0+) = pi mu_l (mod pi), the bound and continuum sides of one analytic function (argon, l = 1)."""
    V = TongLin("Ar")
    qd = quantum_defects(V, 1, 12)
    mu0 = np.polyfit(qd["energies"][-6:], qd["mu_mod_1"][-6:], 2)[-1]
    Es = np.array([0.001, 0.002, 0.004, 0.006, 0.01])
    d0 = np.mod(np.polyfit(Es, phase_shifts(V, Es, 1) / np.pi, 2)[-1], 1.0)
    assert abs((mu0 - d0 + 0.5) % 1 - 0.5) < 1e-4


def test_argon_cooper_minimum():
    """The d-wave radial dipole of argon's 3p (Tong-Lin potential) changes sign between 30 and 50 eV photon energy
    (38.2 eV in this potential), where the subshell cross-section has its minimum."""
    V = TongLin("Ar")
    w = np.linspace(30.0, 50.0, 21) / AU_EV
    pi = photoionization_cross_section(V, 3, 1, w)
    R2 = pi["R"][2]
    s = np.nonzero(np.diff(np.sign(R2)))[0]
    assert s.size == 1
    z = (w[s[0]] - R2[s[0]] * (w[s[0] + 1] - w[s[0]]) / (R2[s[0] + 1] - R2[s[0]])) * AU_EV
    assert 37.5 < z < 39.0
    assert abs(pi["bound_energy"] + 0.5792) < 1e-3


def test_qrs_identity_and_hydrogen():
    """Cell qrs-sfa-identity: with the continuum of no interaction and the plane-wave dipole the factor is one; for
    hydrogen with the SFA's hydrogenic dipole |C|^2 is the factor of coulomb_sfa and the phase of C the Coulomb phase of
    the p wave."""
    from ultrafastq.semiclassical.coulomb_sfa import recombination_correction
    from ultrafastq.semiclassical.qrs import qrs_factor
    from ultrafastq.tdse3d.continuum import coulomb_phase
    q = np.arange(11.0, 41.0, 4.0)
    f = qrs_factor(TongLin("Ar"), 3, 1, q, 0.057, Ip=0.5792, sfa_dipole="plane_wave", continuum_potential=FREE)
    assert f["above"].all() and np.max(np.abs(f["C"] - 1)) < 1e-7
    h = qrs_factor(Coulomb(1.0), 1, 0, q, 0.057, Ip=0.5)
    assert np.max(np.abs(np.abs(h["C"]) ** 2 / recombination_correction(q, 0.057, 0.5) - 1)) < 1e-7
    k = np.sqrt(2 * (q * 0.057 - 0.5))
    ph = np.angle(h["C"] * np.exp(-1j * coulomb_phase(1, -1 / k)))
    assert np.max(np.minimum(np.abs(ph), np.abs(np.abs(ph) - np.pi))) < 1e-8


def test_elastic_amplitude_obeys_the_optical_theorem():
    """A short-range (Yukawa) potential: sigma_tot = (4 pi / k) Im f(0)."""
    yuk = CustomPotential(lambda r: -2.0 * np.exp(-r) / r, lambda r: 2.0 * np.exp(-r) * (1 + r) / r**2, z_origin=2.0, name="yukawa")
    th = np.linspace(0.0, np.pi, 2001)
    el = elastic_amplitude(yuk, 0.8, th)
    tot = 2 * np.pi * np.trapezoid(el["dcs"] * np.sin(th), th)
    assert abs(tot / (4 * np.pi / el["k"] * el["f"][0].imag) - 1) < 1e-4


def test_backscatter_map():
    from ultrafastq.semiclassical.qrs import backscatter_map
    m = backscatter_map()
    assert abs(m["E_final"].max() - 10.007) < 2e-3 and abs(m["E_return"].max() - 3.173) < 2e-3
