"""Capability registry and error taxonomy."""

import pytest

from ultrafastq.capability import (
    CAPABILITIES,
    Budget,
    BudgetExceeded,
    Capability,
    ConventionMismatch,
    CostModel,
    RegimeViolation,
    Request,
    UltrafastQError,
    UnsupportedCapability,
    explain,
    plan,
    query,
    register_capability,
)


def test_error_taxonomy():
    for cls in (ConventionMismatch, RegimeViolation):
        assert issubclass(cls, UltrafastQError)


def test_registry_query_and_regime():
    cap = Capability("test.engine", frozenset({"state:G"}), frozenset({"qutip"}), {"coupling": (0.0, 1e-2)},
                     CostModel("n^2", 2.0))
    register_capability(cap)
    try:
        assert cap in query("state:G", available=["qutip"], coupling=5e-3)
        assert cap not in query("state:G", available=[], coupling=5e-3)           # requirement not met
        assert cap not in query("state:G", available=["qutip"], coupling=0.5)      # outside the regime
        ok, why = cap.in_regime(coupling=0.5)
        assert not ok and "coupling" in why[0]
    finally:
        CAPABILITIES.pop("test.engine")
    with pytest.raises(ValueError):
        register_capability(next(iter(CAPABILITIES.values())))


def test_shipped_engines_declare_capabilities_with_exercised_regimes():
    for key in ("gaussian_multimode.joint_harmonic_state_from_kernel", "theory.hubbard_quantum_state",
                "theory.cavity_ull_state", "experiment.run_experiment", "quantum_streaking.streaking_trace"):
        assert key in CAPABILITIES and CAPABILITIES[key].regime, key
    assert Budget(seconds=10).seconds == 10


@pytest.fixture
def probes():
    """Three engines of one target: linear cost with a regime in ``coupling``, constant cost with a regime in
    ``coupling`` and ``depth``, and one without a stated cost exponent."""
    caps = [Capability("probe.linear", frozenset({"probe_target"}), frozenset(), {"coupling": (0.0, 1e-2)}, CostModel("n", 1.0)),
            Capability("probe.constant", frozenset({"probe_target"}), frozenset(), {"coupling": (0.0, 1.0), "depth": (0.0, 5.0)},
                       CostModel("1", 0.0)),
            Capability("probe.unstated_cost", frozenset({"probe_other"}), frozenset(), {}, CostModel("?"))]
    for cap in caps:
        register_capability(cap, replace=True)
    yield caps
    for cap in caps:
        CAPABILITIES.pop(cap.engine, None)


def test_the_plan_names_the_regime_quantities_it_could_not_check(probes):
    """A regime quantity the request does not state is not tested: the route lists it as unchecked, and a strict plan
    rejects the engine instead; a quantity stated outside the bounds rejects it in both."""
    route = plan(Request("probe_target", {"coupling": 5e-3}, frozenset(), {"n": 1000}))
    assert route.engine == "probe.constant" and route.unchecked == ("regime: depth",)
    assert "not checked: regime: depth" in explain(route) and route.as_provenance()["unchecked"] == ["regime: depth"]
    strict = plan(Request("probe_target", {"coupling": 5e-3}, frozenset(), {"n": 1000}), strict=True)
    assert strict.engine == "probe.linear" and strict.unchecked == ()
    assert ("probe.constant", "regime: depth not stated") in strict.rejected
    full = plan(Request("probe_target", {"coupling": 5e-3, "depth": 1.0}, frozenset(), {"n": 1000}), strict=True)
    assert full.engine == "probe.constant" and full.unchecked == ()
    with pytest.raises(UnsupportedCapability, match="regime: coupling, depth not stated"):
        plan(Request("probe_target", {}, frozenset(), {"n": 10}), strict=True, engines=("probe.constant",))
    with pytest.raises(UnsupportedCapability, match="depth=9.0 outside"):
        plan(Request("probe_target", {"coupling": 5e-3, "depth": 9.0}, frozenset(), {"n": 10}), engines=("probe.constant",))
    kept = query("probe_target", coupling=5e-3)
    assert {c.engine for c in kept} == {"probe.linear", "probe.constant"}
    assert {c.engine for c in query("probe_target", strict=True, coupling=5e-3)} == {"probe.linear"}
    assert probes[1].unstated(coupling=1.0) == ("depth",) and probes[1].unstated(coupling=1.0, depth=0.0) == ()


def test_an_engine_of_constant_cost_is_cheaper_than_a_linear_one(probes):
    """The cost is n to the engine's exponent: 1 for the exponent 0, n for 1 and for an engine that states none."""
    route = plan(Request("probe_target", {"coupling": 5e-3, "depth": 1.0}, frozenset(), {"n": 1000}))
    assert route.engine == "probe.constant" and route.estimated_cost == 1.0
    assert ("probe.linear", "more expensive (1.00e+03 > 1.00e+00)") in route.rejected
    assert plan(Request("probe_other", {}, frozenset(), {"n": 50})).estimated_cost == 50.0
    with pytest.raises(UnsupportedCapability, match="exceeds the budget"):      # 1e3 units of cost against 1e-4 s
        plan(Request("probe_target", {"coupling": 5e-3}, frozenset(), {"n": 1000}), Budget(seconds=1e-4), engines=("probe.linear",))
    assert plan(Request("probe_target", {"coupling": 5e-3, "depth": 1.0}, frozenset(), {"n": 1000}), Budget(seconds=1e-4)).engine \
        == "probe.constant"


def test_the_plan_holds_the_budget_or_says_what_it_did_not_check(probes):
    """A request above a limit of the budget is refused; a limit that the request gives nothing to compare with, and
    the memory limit, for which no engine declares a model, are listed as unchecked."""
    req = Request("probe_target", {"coupling": 5e-3, "depth": 1.0, "fock_dimension": 64}, frozenset(), {"n": 10, "rank": 4})
    with pytest.raises(BudgetExceeded, match="fock_dimension 64 exceeds the budget 8"):
        plan(req, Budget(fock_dimension=8))
    with pytest.raises(BudgetExceeded, match="rank 4 exceeds the budget 2"):
        plan(req, Budget(rank=2))
    with pytest.raises(BudgetExceeded, match="fock_dimension 24 exceeds the budget 8"):
        plan(Request("probe_target", {"coupling": 5e-3, "depth": 1.0, "n_fock": 24}, frozenset(), {}), Budget(fock_dimension=8))
    ok = plan(req, Budget(fock_dimension=64, rank=4, components=16, memory_gb=1.0))
    assert ok.engine == "probe.constant" and ok.unchecked == ("budget: components", "budget: memory_gb")
    assert plan(req, Budget()).unchecked == ()

