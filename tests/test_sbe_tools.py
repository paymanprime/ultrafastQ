"""Symmetry-reduced k-grids, step-size control and k x shot batching of the velocity-gauge SBE,
and the independent check against CUED's stored references."""
import numpy as np

from ultrafastq.solids import haldane, rice_mele, sbe_velocity_gauge
from ultrafastq.solids.sbe_tools import (
    candidate_operations,
    find_symmetries,
    sbe_velocity_gauge_adaptive,
    sbe_velocity_gauge_batch,
    symmetry_reduced_grid,
)

W = 0.0114


def test_candidate_operations_are_the_signed_permutations():
    for d, n in ((1, 2), (2, 8), (3, 48)):
        ops = candidate_operations(d)
        assert len(ops) == n and np.allclose(ops[0], np.eye(d))
        assert all(np.allclose(R @ R.T, np.eye(d)) for R in ops)


def test_mirror_reduced_grid_gives_the_full_current():
    m = haldane(t1=0.1, t2=0.0, M=0.05, d=2.68)                    # a gapped honeycomb: mirror y -> -y keeps a field along x
    ops = find_symmetries(m, [1.0, 0.0], 8)
    assert len(ops) == 1 and np.allclose(ops[0], np.diag([1.0, -1.0]))
    g = symmetry_reduced_grid(m, 8, [1.0, 0.0], ops)
    assert g["n_reduced"] < g["n_full"] and abs(g["k_weights"].sum() - 1) < 1e-15
    T = 2 * np.pi / W
    t = np.linspace(0, 3 * T, 900)

    def E(tt):
        return 0.004 * np.sin(np.pi * tt / t[-1]) ** 2 * np.cos(W * tt)
    full = sbe_velocity_gauge(m, E, t, direction=[1.0, 0.0], n_k=8, T2=200.0)
    red = sbe_velocity_gauge(m, E, t, direction=[1.0, 0.0], k_points=g["k_points"], k_weights=g["k_weights"], T2=200.0)
    assert np.max(np.abs(red["current"] - full["current"])) < 1e-11 * np.max(np.abs(full["current"]))
    # a field along y is mapped to -y by the mirror: not a symmetry of that drive; complex next-neighbour hopping breaks it
    assert not any(np.allclose(R, np.diag([1.0, -1.0])) for R in find_symmetries(m, [0.0, 1.0], 8))
    assert find_symmetries(haldane(t1=0.1, t2=0.02, phi=np.pi / 2, d=2.68), [1.0, 0.0], 8) == []


def test_step_control_converges_to_the_extrapolated_fixed_steps():
    rm = rice_mele()
    L = 2 * 2 * np.pi / W

    def E(t):
        return 0.003 * np.sin(np.pi * t / L) ** 2 * np.cos(W * t)
    fine = {n: sbe_velocity_gauge(rm, E, np.linspace(0, L, 100 * n + 1), n_k=32, record_every=n)["current"] for n in (100, 200)}
    rich = (4 * fine[200] - fine[100]) / 3
    errs = []
    for rtol in (1e-6, 1e-8):
        ad = sbe_velocity_gauge_adaptive(rm, E, np.linspace(0, L, 101), n_k=32, rtol=rtol)
        errs.append(np.max(np.abs(ad["current"] - rich)) / np.max(np.abs(rich)))
    assert errs[0] < 1e-5 and errs[1] < 1e-7 and errs[1] < errs[0] / 10


def test_batched_shots_equal_their_single_runs():
    rm = rice_mele()
    t = np.linspace(0, 4 * 2 * np.pi / W, 1200)
    fields = [lambda tt, a=a: a * np.sin(np.pi * tt / t[-1]) ** 2 * np.cos(W * tt) for a in (0.001, 0.003, 0.005)]
    bat = sbe_velocity_gauge_batch(rm, fields, t, n_k=32, T2=300.0, T1=1000.0)
    for b, f in zip(bat, fields):
        s = sbe_velocity_gauge(rm, f, t, n_k=32, T2=300.0, T1=1000.0)
        assert np.max(np.abs(b["current"] - s["current"])) < 1e-15 and np.max(np.abs(b["conduction_population"] - s["conduction_population"])) < 1e-15


def test_velocity_gauge_against_cued_references():
    from ultrafastq.benchmarks.independent.cued_sbe import compare_sbe_velocity_gauge
    r = compare_sbe_velocity_gauge(sub=1)
    assert r["passed"] and r["max"] < 1.5e-4 and set(r["by_test"]) == {"01", "02"}
