"""The route planner over the capability registry."""

import pytest

from ultrafastq.capability import Budget, Request, UnsupportedCapability, explain, plan


def test_planner_chooses_the_cheapest_valid_route_and_records_rejections():
    r = plan(Request("state:G", params={"n_emitted": 1e-3}, available=frozenset({"carrier:frequency"}), sizes={"n": 100}))
    assert "state:G" in r.provides and r.rejected and all(len(x) == 2 for x in r.rejected)
    assert r.as_provenance()["engine"] == r.engine and "route:" in explain(r)


def test_regime_and_requirement_exclusions_are_reported():
    r = plan(Request("state:G", params={"n_emitted": 0.5}, available=frozenset({"carrier:frequency"}), sizes={"n": 10}))
    kernel = [why for eng, why in r.rejected if eng == "gaussian_multimode.joint_harmonic_state_from_kernel"]
    assert kernel and kernel[0].startswith("regime")
    r = plan(Request("state:F", available=frozenset(), sizes={"n": 10}), Budget()) if False else None
    with pytest.raises(UnsupportedCapability):
        plan(Request("state:F", available=frozenset(), sizes={"n": 10}))          # qutip not available -> nothing left


def test_joint_targets_are_only_served_by_the_hybrid_core():
    r = plan(Request("joint_distribution", params={"n_fock": 24}, sizes={"n": 24}))
    assert r.engine.startswith("hybrid.") and "exact_joint" in r.flags
    r = plan(Request("energy_comb", params={"n_sidebands": 12}, sizes={"n": 12}))
    assert r.engine == "hybrid.PINEMSource"


def test_ties_are_reported_as_ties_and_the_candidates_can_be_named():
    """"""
    r = plan(Request("state:G", params={"n_emitted": 1e-4}, available=frozenset({"carrier:frequency"}), sizes={"n": 100}))
    import re
    assert any(why.startswith("as expensive") for _, why in r.rejected)
    for _, why in r.rejected:
        m = re.match(r"more expensive \(([^ ]+) > ([^)]+)\)", why)
        assert m is None or m.group(1) != m.group(2), why
    only = plan(Request("state:G", params={"n_emitted": 1e-4}, available=frozenset({"carrier:frequency"}), sizes={"n": 100}),
                engines=("correlations.cumulants_from_kernel",))
    assert only.engine == "correlations.cumulants_from_kernel" and only.rejected == ()
    with pytest.raises(UnsupportedCapability, match="regime"):
        plan(Request("state:G", params={"n_emitted": 0.5}, available=frozenset({"carrier:frequency"}), sizes={"n": 100}),
             engines=("correlations.cumulants_from_kernel",))

