"""Uncertainty propagation, certification hooks, generated tables and the guard (CF checks)."""
import math

import numpy as np
import pytest

from ultrafastq.uq import (
    Budget,
    Contribution,
    UncertainValue,
    UncertifiedValueError,
    budget_rows,
    budget_table,
    certify,
    propagate_linear,
    propagate_sampling,
    require_certified,
)


def test_linear_propagation_is_exact_for_linear_functions():
    C = np.array([[0.04, 0.01], [0.01, 0.09]])
    uv = propagate_linear(lambda x: 3 * x[0] - 2 * x[1], [1.0, 2.0], C)
    assert abs(uv.error - math.sqrt(9 * 0.04 + 4 * 0.09 - 12 * 0.01)) < 1e-10


def test_first_order_propagation_of_a_quadratic_misses_exactly_the_second_order_term():
    mu, s = 2.0, 0.3
    uv = propagate_linear(lambda x: x[0] ** 2, [mu], np.array([[s * s]]))
    exact_var = 4 * mu**2 * s**2 + 2 * s**4
    assert abs(uv.error**2 - 4 * mu**2 * s**2) < 1e-9
    assert abs(exact_var - uv.error**2 - 2 * s**4) < 1e-9


def test_sampled_intervals_have_their_coverage():
    """CF: for x ~ N(0, 1) and f(x) = x, the central 68.27 % interval of the propagated value is +-1."""
    uv = propagate_sampling(lambda x: x, lambda r: r.normal(), n=40000, rng=np.random.default_rng(3))
    c = uv.budget.contributions[0]
    assert abs(c.low - 1.0) < 0.03 and abs(c.high - 1.0) < 0.03 and abs(uv.value) < 0.02


def test_certify_runs_a_schedule_and_returns_the_finest_result():
    res, cert = certify(lambda n: {"v": 1 + 1 / n**2}, lambda r: r["v"], "n", (2, 4, 8, 16, 32), 1e-2)
    assert cert.converged and cert.schedule[-1] == 32 and res["v"] == 1 + 1 / 1024
    res, cert = certify(lambda n: {"v": float(n)}, lambda r: r["v"], "n", (1, 2, 3), 0.5)
    assert not cert.converged


def test_tables_keep_model_ranges_apart_and_the_guard_refuses_uncertified_values():
    from ultrafastq.uq import Certificate
    good = Certificate("n_nodes", (24, 48), (1.27, 1.26), 0.02, True)
    v = UncertainValue(1.26, Budget((Contribution.symmetric("Monte Carlo", "statistical", 0.03),
                                     Contribution("rate model", "model", 0.1, 0.3))), (good,), "c")
    row = budget_rows([("c (3D)", v)])[0]
    assert row["ranges"] == {"rate model": (0.1, 0.3)} and abs(row["high"] - 0.03) < 1e-15 and row["certified"]
    assert "rate model" in budget_table([("c (3D)", v)]) and budget_table([("c (3D)", v)], "latex").endswith("\\\\")
    assert require_certified(v) is v
    bad = UncertainValue(1.33, Budget(), (Certificate("n_nodes", (16, 24), (1.33, 1.26), 0.02, False),), "c (16 nodes)")
    with pytest.raises(UncertifiedValueError):
        require_certified(bad)
    assert require_certified(bad, strict=False).label.endswith("(unconverged)")


def test_detector_contributions_enter_the_total_and_unknown_kinds_are_refused():
    """"""
    b = Budget((Contribution.symmetric("efficiency calibration", "detector", 0.02),
                Contribution.symmetric("shots", "statistical", 0.015),
                Contribution("estimator choice", "model", 0.0, 0.05)))
    assert b.total() == pytest.approx((0.025, 0.025)) and b.total("linear") == pytest.approx((0.035, 0.035))
    assert b.dominant().name == "efficiency calibration" and set(b.ranges()) == {"estimator choice"}
    with pytest.raises(ValueError):
        Contribution.symmetric("gain", "calibration", 0.1)
