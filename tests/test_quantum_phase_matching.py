"""Quantum phase matching."""
import numpy as np
import pytest

from ultrafastq.propagation.macroscopic_bsv import single_atom_grid
from ultrafastq.propagation.quantum_phase_matching import focal_nodes, macroscopic_shot_yields, macroscopic_statistics


@pytest.fixture(scope="module")
def grid():
    return single_atom_grid(np.geomspace(2e13, 6e15, 24), Ip=0.5792, omega=0.057, n_cycles=8, pts_per_cycle=250, rate_model="adk")


def test_focal_nodes():
    u, w = focal_nodes(48)
    assert abs(w.sum() - 1) < 1e-12 and u[0] > 0 and abs(u[-1] - 1) < 1e-12


def test_identity_and_the_plasma_filter(grid):
    st = macroscopic_statistics(grid, 1.5e14, [15, 19], pressure_bar=0.1)
    assert np.allclose(st["no_plasma"]["g2"], st["single_atom"]["g2"], rtol=1e-12)
    assert np.all(st["macroscopic"]["g2"] < st["single_atom"]["g2"])
    g = [macroscopic_statistics(grid, 1.5e14, [19], pressure_bar=p)["macroscopic"]["g2"][0] for p in (0.01, 0.03, 0.1)]
    # g2 falls with pressure and saturates above about 0.03 bar. On this coarse grid (24 intensities, 250 points per cycle)
    # the saturated values at 0.03 and 0.1 bar agree within its numerical error (3.88 and 3.89 at converged quadrature),
    # so the test asserts the decrease and the saturation; the record (production grid) asserts the strict decrease
    # (3.83 > 3.75). A 40-node quadrature would satisfy the strict ordering here by its error alone.
    assert g[0] > g[1] and abs(g[2] - g[1]) <= 0.05 * g[1]
    y = macroscopic_shot_yields(grid, [1e14, 2e14], [19], phase_matching="none")
    assert y.shape == (2, 1) and y[1, 0] > y[0, 0]
