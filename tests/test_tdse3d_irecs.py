# SPDX-License-Identifier: MIT
"""Infinite-range exterior complex scaling in the velocity gauge (tdse3d.irecs)."""
from math import factorial

import numpy as np
import pytest

from ultrafastq.tdse3d.fedvr import _HAVE_NB, graded_elements
from ultrafastq.tdse3d.irecs import ECSRadialBasis, ECSVelocityAtom, radau_laguerre

pytestmark = pytest.mark.skipif(not _HAVE_NB, reason="the FE-DVR propagator needs numba")
R0 = 20.0
INNER = graded_elements(R0, inner=2.0, h_inner=0.5, h_outer=2.0)


def test_radau_laguerre_rule_is_exact_to_degree_2n_minus_2():
    n, a = 8, 0.7
    x, w = radau_laguerre(n, a)
    assert x[0] == 0.0
    for deg in range(2 * n - 1):
        exact = factorial(deg) / (2 * a) ** (deg + 1)
        assert abs(np.sum(w * x**deg) / exact - 1) < 1e-12


def test_scaled_basis_is_complex_symmetric_with_an_antisymmetric_derivative():
    b = ECSRadialBasis(INNER, order=8, R0=R0, theta=0.4, n_inf=20, alpha=0.5)
    assert np.max(np.abs(b.T - b.T.T)) < 1e-10 * np.max(np.abs(b.T)) and np.max(np.abs(b.D + b.D.T)) < 1e-10 * np.max(np.abs(b.D))
    assert np.all(np.imag(b.z[np.real(b.z) <= R0]) == 0) and np.all(np.imag(b.z[np.real(b.z) > R0 + 1e-9]) > 0)


@pytest.mark.parametrize("theta", [0.3, 0.5])
def test_bound_states_are_exact_and_independent_of_the_scaling(theta):
    at = ECSVelocityAtom(basis=ECSRadialBasis(INNER, order=8, R0=R0, theta=theta, n_inf=20, alpha=0.5), l_max=1, n_bound=4)
    for l in (0, 1):
        E, _ = at.bound[l]
        exact = [-0.5 / n**2 for n in range(l + 1, l + 1 + len(E))]
        assert len(E) >= 3 and np.max(np.abs(E - exact)) < 1e-9          # n = 3, 4 reach far into the scaled region


def test_outgoing_wavepacket_is_absorbed_without_reflection():
    big = np.concatenate([INNER, R0 + 1.0 * np.arange(1, 181)])          # the unscaled reference box to 200 bohr

    def f(r):
        return r * np.exp(-((r - 8.0) ** 2) / 4.0) * np.exp(1j * r)
    out = {}
    for name, b in (("box", ECSRadialBasis(big, order=8, R0=R0)), ("irecs", ECSRadialBasis(INNER, order=8, R0=R0, theta=0.4, n_inf=40, alpha=0.5))):
        at = ECSVelocityAtom(basis=b, l_max=1, n_bound=0)
        phi0 = at.state_from_function(f, 1)
        phi0 /= np.sqrt(np.sum(np.abs(phi0) ** 2))
        out[name] = (at.evolve_free(phi0, 40.0, dt=0.05, n_out=8), b)
    (box, bb), (ec, be) = out["box"], out["irecs"]
    assert box["inner_norm_final"] < 0.2                                   # most of the packet has left the inner region
    assert np.max(np.abs(ec["phi"][:, be.inner] - box["phi"][:, bb.inner])) < 1e-7
    assert be.n < bb.n / 8
