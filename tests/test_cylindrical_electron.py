# SPDX-License-Identifier: MIT
"""The cylindrical (rho, z) electron and its few-mode QED engine."""
import numpy as np
from scipy.linalg import solve_banded

from ultrafastq.qedhhg.cylindrical import (
    CylindricalAtom,
    CylindricalGrid,
    CylindricalHarmonicQED,
    _cn_apply,
    _cn_factors,
    _cn_rows_numpy,
    radiated_spectrum,
    sin2_pulse,
)


def _small(h=0.3, rho=20.0, z=25.0, w=6.0):
    return CylindricalAtom(CylindricalGrid(rho_max=rho, z_max=z, spacing=h, absorber_width=w))


def test_crank_nicolson_solver_matches_a_banded_solve():
    g = CylindricalGrid(rho_max=12, z_max=10, spacing=0.4)
    for d, o, axis in ((*g.kinetic_rho(), 0), (*g.kinetic_z(), 1)):
        fac = _cn_factors(d, o, 0.07)
        x = np.random.default_rng(2).normal(size=(g.n_rho, g.n_z)) + 1j * np.random.default_rng(3).normal(size=(g.n_rho, g.n_z))
        xs = np.moveaxis(x, axis, 0)
        ab = np.zeros((3, d.size), complex)
        ab[0, 1:], ab[1], ab[2, :-1] = 0.035j * o, 1 + 0.035j * d, 0.035j * o
        rhs = (1 - 0.035j * d)[:, None] * xs
        rhs[:-1] += (-0.035j * o)[:, None] * xs[1:]
        rhs[1:] += (-0.035j * o)[:, None] * xs[:-1]
        ref = np.moveaxis(solve_banded((1, 1), ab, rhs), 0, axis)
        assert np.max(np.abs(_cn_apply(x, fac, axis) - ref)) < 1e-12
        assert np.max(np.abs(np.moveaxis(_cn_rows_numpy(np.ascontiguousarray(xs), *fac), 0, axis) - ref)) < 1e-12
        # unitary: the norm of the m = 0 measure is kept
        assert abs(np.sum(np.abs(_cn_apply(x, fac, axis)) ** 2) / np.sum(np.abs(x) ** 2) - 1) < 1e-12


def test_radial_operator_is_symmetric_and_second_order_up_to_the_axis():
    # a smooth m = 0 function psi = exp(-rho^2): -(1/2)(1/rho)(rho psi')' = (2 - 2 rho^2) exp(-rho^2), with phi = sqrt(rho) psi
    errs = []
    for h in (0.2, 0.1):
        g = CylindricalGrid(rho_max=6, z_max=2, spacing=h)
        d, o = g.kinetic_rho()
        rho = g.rho
        phi = np.sqrt(rho) * np.exp(-rho**2)
        Tphi = d * phi
        Tphi[:-1] += o * phi[1:]
        Tphi[1:] += o * phi[:-1]
        exact = np.sqrt(rho) * (2 - 2 * rho**2) * np.exp(-rho**2)
        errs.append(np.sqrt(np.sum((Tphi - exact) ** 2) * h))
    assert errs[0] / errs[1] > 3.5                                          # second order, the axis included
    H = g.hamiltonian(np.zeros((g.n_rho, g.n_z)))
    assert abs(H - H.T).max() < 1e-14


def test_calibrated_core_gives_exact_hydrogen():
    at = _small()
    gs = at.ground_state()
    assert abs(gs["energy"] + 0.5) < 1e-8 and abs(gs["mean_radius"] - 1.5) < 0.03
    assert 0 < gs["core"] < 0.2
    coarse = CylindricalAtom(CylindricalGrid(rho_max=20, z_max=25, spacing=0.5, absorber_width=6))
    assert coarse.core_parameter() > gs["core"]                            # the bare well overbinds more on a coarser grid
    fixed = CylindricalAtom(CylindricalGrid(rho_max=20, z_max=25, spacing=0.3, absorber_width=6), core=0.2)
    assert fixed.ground_state()["energy"] > -0.5                            # a larger core binds less


def test_field_free_stationarity_and_weak_field_response():
    at = _small()
    r = at.propagate(lambda t: 0.0, 60.0, 0.05, record_every=10)
    assert 1 - r["ground_population"] < 1e-5 and abs(r["norm"][-1] - 1) < 1e-5 and np.max(np.abs(r["dipole"])) < 1e-8
    # a weak static field polarizes hydrogen by alpha = 9/2 (adiabatic switch-on over 60 a.u.)
    F = 1e-3
    E = lambda t: F * min(t / 60.0, 1.0) ** 2 * (3 - 2 * min(t / 60.0, 1.0))       # noqa: E731
    r = at.propagate(E, 100.0, 0.05, record_every=10)
    alpha = -r["dipole"][-1] / F
    assert abs(alpha / 4.5 - 1) < 0.08
    q, S = radiated_spectrum(r["t"], r["acceleration"], 0.057)
    assert q.shape == S.shape and np.all(S >= 0)


def test_qed_engine_first_order_and_vacuum():
    at = _small(h=0.4, rho=15.0, z=20.0, w=5.0)
    zero = CylindricalHarmonicQED(at, omega=0.057, orders=(3, 5), intensity_w_cm2=1e13, fock_cutoff=1, dt=0.1, cycles=0.5, coupling=0.0)
    o = zero.propagate()
    rdm = o["photon_rdm"].reshape(4, 4).copy()
    assert abs(rdm[0, 0] - o["norm"]) < 1e-12
    rdm[0, 0] = 0.0
    assert np.max(np.abs(rdm)) < 1e-14                                      # no coupling: the modes stay in vacuum
    lam = 0.002
    q = CylindricalHarmonicQED(at, omega=0.057, orders=(3, 5), intensity_w_cm2=1e13, fock_cutoff=2, dt=0.05, cycles=1.0, coupling=lam)
    o = q.propagate()
    E = sin2_pulse(1e13, 0.057, 1.0)
    cl = at.propagate(E, E.duration, o["dt"])
    t, z = cl["t"], cl["dipole"]
    f = np.sin(np.pi * t / E.duration) ** 2
    a = np.diag(np.sqrt(np.arange(1, 3)), 1)
    amp = np.einsum("ik,kjij->", a, o["photon_rdm"])
    w = 3 * 0.057
    pred = -1j * lam * np.sqrt(w / 2) * np.exp(-1j * w * E.duration) * np.trapezoid(np.exp(1j * w * t) * f * z, t)
    assert abs(amp / pred - 1) < 2e-3
    assert abs(np.trace(o["photon_rdm"].reshape(9, 9)).real - o["norm"]) < 1e-12
