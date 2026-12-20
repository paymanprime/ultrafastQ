"""Numerics services: quadrature, grids, convergence, truncation."""

import ast
import os

import numpy as np
import pytest

from ultrafastq.capability import BudgetExceeded, ConvergenceFailure
from ultrafastq.numerics import (
    cdf_midpoint_nodes,
    component_guard,
    double,
    fock_guard,
    gaussian_phase_nodes,
    nyquist_report,
    rank_guard,
    refine,
    resolution_report,
    size_for,
    weights,
)


def test_trapezoid_weights_are_exact_for_linear_and_second_order_otherwise():
    t = np.linspace(0.0, 2.0, 41)
    w = weights(t)
    assert np.isclose(w.sum(), 2.0) and np.isclose(w[0], w[-1]) and np.isclose(w[0], 0.5 * w[1])
    assert np.isclose((3.0 * t + 1.0) @ w, 3.0 * 2.0 + 2.0)                                # exact for linear
    err = abs(np.exp(t) @ w - (np.exp(2.0) - 1.0))
    err2 = abs(np.exp(np.linspace(0, 2, 81)) @ weights(np.linspace(0, 2, 81)) - (np.exp(2.0) - 1.0))
    assert 3.5 < err / err2 < 4.5                                                              # second order
    K = np.outer(np.exp(-t), np.exp(-t))
    assert np.isclose(double(K, t, np.ones_like(t), np.ones_like(t)), (np.exp(-t) @ w) ** 2)


def test_grids_and_resolution_report():
    n = size_for(omega_max=0.5, t_total=100.0, margin=0.8)
    t = np.linspace(0.0, 100.0, n)
    assert nyquist_report(t, 0.5).ok and not nyquist_report(t, 3.0).ok
    rep = resolution_report(2.0 / 0.25, np.linspace(0, 3770, 72), name="cavity memory")   # the cavity case
    assert not rep.resolved and rep.samples_per_scale < 1.0
    assert resolution_report(500.0, np.linspace(0, 3770, 360), name="cavity memory").resolved


def test_gaussian_phase_nodes_keep_the_variance_and_the_phase_averages():
    # Gauss-Hermite for a narrow phase: the variance, the fourth moment and <e^{i phi}>, <e^{2i phi}> exact at 16 nodes
    for v in (1e-4, 0.005, 0.2, 1.0):
        phi, w, info = gaussian_phase_nodes(v, 16)
        assert info["scheme"] == "gauss_hermite" and np.all(w > 0) and abs(w.sum() - 1.0) < 1e-14
        assert np.isclose(w @ phi**2, v, rtol=1e-12) and np.isclose(w @ phi**4, 3 * v**2, rtol=1e-12)
        for k, c in ((1, np.exp(-v / 2)), (2, np.exp(-2 * v))):
            assert abs(w @ np.cos(k * phi) - c) < 1e-12 and abs(w @ np.sin(k * phi)) < 1e-14
    # a phase broader than the Hermite nodes resolve: the Gauss rule of the wrapped normal, exact for |k| < n
    for v in (3.0, 30.0):
        phi, w, info = gaussian_phase_nodes(v, 16)
        assert info["scheme"] == "wrapped_gauss" and np.all(w >= 0) and np.all(np.abs(phi) <= np.pi)
        assert max(abs(w @ np.cos(k * phi) - np.exp(-k**2 * v / 2)) for k in range(1, 16)) < 1e-12
    # CDF-midpoint nodes understate the variance by about 1.2/n
    g = np.linspace(-4 * np.sqrt(0.2), 4 * np.sqrt(0.2), 401)
    mid, wm, _ = cdf_midpoint_nodes(g, np.exp(-g**2 / 0.4), 16)
    assert -0.08 < wm @ mid**2 / 0.2 - 1 < -0.07
    with pytest.raises(ValueError, match="at least 3"):
        gaussian_phase_nodes(0.1, 2)

def test_refine_reports_history_and_raises_on_request():
    def f(n):
        return 1.0 + 1.0 / n**2
    rep = refine(f, "n", [2, 4, 8, 16, 32], tol=5e-3)
    assert rep.converged and len(rep.history) >= 3 and rep.history[-1][0] in (16, 32)
    bad = refine(lambda n: (-1.0) ** n, "n", [1, 2, 3, 4], tol=1e-3)
    assert not bad.converged
    with pytest.raises(ConvergenceFailure) as ex:
        refine(lambda n: (-1.0) ** n, "n", [1, 2, 3, 4], tol=1e-3, raise_on_failure=True)
    assert len(ex.value.history) == 4


def test_truncation_guards():
    p = np.array([0.9, 0.09, 0.009, 1e-9])
    assert fock_guard(p).ok and not fock_guard(np.array([0.5, 0.3, 0.2])).ok
    assert rank_guard(np.array([0.7, 0.2, 0.1]), rank=3).ok and not rank_guard(np.array([0.7, 0.2, 0.1]), rank=1).ok
    from ultrafastq.capability import Budget
    assert component_guard(10, Budget(components=16)).ok
    with pytest.raises(BudgetExceeded):
        component_guard(32, Budget(components=16))


def test_every_second_order_double_integral_uses_the_shared_weights():
    """The routes that once used rectangular sums now call numerics.quadrature.weights."""
    root = os.path.join(os.path.dirname(__file__), "..", "src", "ultrafastq")
    for rel in ("gaussian_multimode/harmonics.py", "theory/hubbard_hhg.py", "theory/cavity_ull.py"):
        src = open(os.path.join(root, rel)).read()
        assert "quadrature.weights(" in src, rel
        for node in ast.walk(ast.parse(src)):
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
                if isinstance(node.left, ast.Name) and node.left.id == "dt" and getattr(node.right, "value", None) == 2:
                    raise AssertionError(f"{rel}: a dt**2 rectangular sum remains")
