# SPDX-License-Identifier: MIT
"""Batched 3D runs (numba) and the JAX back-end."""
import warnings

import numpy as np
import pytest

from ultrafastq.tdse3d.batch import JAX_AVAILABLE, run_batch, run_batch_jax
from ultrafastq.tdse3d.propagate import HAVE_NUMBA
from ultrafastq.tdse3d.pulses import LibraryPulse
from ultrafastq.tdse3d.solver import TDSE3D

pytestmark = pytest.mark.skipif(not HAVE_NUMBA, reason="the batched kernels need numba")


@pytest.fixture(scope="module")
def runs():
    s = TDSE3D(l_max=8, dr=0.2, r_abs=30.0, width=15.0, n_bound=3, l_bound=2)
    pulses = [LibraryPulse(E0, 0.114, 1) for E0 in (0.03, 0.06, 0.09)]
    single = [s.run(p, dt=0.05, pts_per_cycle=40) for p in pulses]
    return s, pulses, single


def test_batch_reproduces_the_single_runs(runs):
    s, pulses, single = runs
    for a, b in zip(single, run_batch(s, pulses, dt=0.05, pts_per_cycle=40)):
        for key in ("dipole", "acceleration", "norm"):
            assert np.array_equal(a[key], b[key])
        assert a["ground_population"] == b["ground_population"] and a["ionization_fraction"] == b["ionization_fraction"]


@pytest.mark.skipif(not JAX_AVAILABLE, reason="JAX is optional")
def test_jax_backend_agrees_with_numba(runs):
    s, pulses, single = runs
    for a, b in zip(single, run_batch_jax(s, pulses, dt=0.05, pts_per_cycle=40)):
        assert np.max(np.abs(a["dipole"] - b["dipole"])) < 1e-12 * np.max(np.abs(a["dipole"]))
        assert abs(a["ground_population"] - b["ground_population"]) < 1e-12 and b["backend"].startswith("jax:")


def test_batch_needs_one_time_grid_and_the_length_gauge(runs):
    s, pulses, _ = runs
    with pytest.raises(ValueError):
        run_batch(s, [pulses[0], LibraryPulse(0.05, 0.2, 1)])
    with pytest.raises(NotImplementedError):
        run_batch(TDSE3D(l_max=4, dr=0.2, r_abs=20.0, width=10.0, gauge="velocity"), pulses)


def test_medium_response_batch_is_batched_without_changing_results():
    from ultrafastq.media.tdse3d import TDSEAtom3D
    warnings.simplefilter("ignore")
    m = TDSEAtom3D(grid=dict(l_max=8, dr=0.2, r_abs=30.0, width=15.0, dt=0.05), pts_per_cycle=40)
    a = m.response_batch([0.03, 0.06], 0.114, n_cycles=1)
    b = m.response_batch([0.03, 0.06], 0.114, n_cycles=1, batch=False)
    for x, y in zip(a, b):
        assert np.array_equal(x["acceleration"], y["acceleration"]) and np.array_equal(x["spectrum"], y["spectrum"])
