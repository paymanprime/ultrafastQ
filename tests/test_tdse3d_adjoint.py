# SPDX-License-Identifier: MIT
"""Adjoint gradients of the 3D FE-DVR propagation with respect to the field."""
import numpy as np
import pytest

from ultrafastq.tdse3d.adjoint import _objective, fedvr_field_gradient, fedvr_propagate_samples
from ultrafastq.tdse3d.fedvr import _HAVE_NB, TDSE3DFEDVR, graded_elements

pytestmark = pytest.mark.skipif(not _HAVE_NB, reason="the FE-DVR propagator needs numba")


@pytest.fixture(scope="module")
def setup():
    s = TDSE3DFEDVR(l_max=6, bounds=graded_elements(60.0, inner=2.0, h_inner=0.5, h_outer=4.0), order=8, r_abs=40.0, width=20.0,
                    n_bound=3, l_bound=2)
    w, h = 0.2, 0.1
    n = int(round(2 * np.pi / w / h))                                # one cycle
    t = (np.arange(n) + 0.5) * h
    E = 0.08 * np.sin(np.pi * t / (n * h)) ** 2 * np.sin(w * t)
    return s, E, h


@pytest.mark.parametrize("objective", ["ground", "dipole"])
def test_adjoint_gradient_equals_finite_differences(setup, objective):
    s, E, h = setup
    g = fedvr_field_gradient(s, E, h, objective)
    J0 = _objective(s, objective, fedvr_propagate_samples(s, E, h), s.grid.r)[0]
    assert abs(g["J"] - J0) < 1e-14
    for k in (3, E.size // 2, E.size - 4):
        eps = 1e-5
        Ep, Em = E.copy(), E.copy()
        Ep[k] += eps
        Em[k] -= eps
        fd = (_objective(s, objective, fedvr_propagate_samples(s, Ep, h), s.grid.r)[0]
              - _objective(s, objective, fedvr_propagate_samples(s, Em, h), s.grid.r)[0]) / (2 * eps)
        assert abs(g["gradient"][k] - fd) < 1e-5 * abs(fd) + 1e-10
    lam = 1e-5                                                        # a pulse parameter by the chain rule: the amplitude
    fd = (_objective(s, objective, fedvr_propagate_samples(s, E * (1 + lam), h), s.grid.r)[0]
          - _objective(s, objective, fedvr_propagate_samples(s, E * (1 - lam), h), s.grid.r)[0]) / (2 * lam)
    assert abs(np.dot(E, g["gradient"]) - fd) < 1e-6 * abs(fd)


def test_gradient_step_lowers_the_ground_population(setup):
    s, E, h = setup
    g = fedvr_field_gradient(s, E, h, "ground")
    step = 0.02 * g["gradient"] / np.max(np.abs(g["gradient"]))
    J1 = _objective(s, "ground", fedvr_propagate_samples(s, E - step, h), s.grid.r)[0]
    assert J1 < g["J"] - 0.5 * np.dot(step, g["gradient"])           # descent at least half of the linear prediction
