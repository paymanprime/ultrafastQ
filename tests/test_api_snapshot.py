"""Public-API snapshot and stability tiers: a symbol may leave a core
namespace only with a major version (listed in REMOVED); additions must be
committed to the snapshot deliberately (python -m ultrafastq.api_stability --update)."""

import json
import os
import warnings

import pytest

from ultrafastq.api_stability import (
    CORE,
    DEPRECATIONS,
    EXPERIMENTAL,
    REMOVED,
    compare_snapshot,
    deprecated,
    public_api_snapshot,
    stability,
)

SNAP = os.path.join(os.path.dirname(__file__), "api_snapshot.json")


def test_snapshot_is_current_and_core_symbols_are_kept():
    current = public_api_snapshot()
    committed = json.load(open(SNAP))
    diff = compare_snapshot(current, committed)
    assert diff["violations"] == [], f"core symbols removed without a major version: {diff['violations']}"
    assert diff["added"] == {}, f"new public symbols not in the committed snapshot: {diff['added']}"
    assert diff["removed"] == {} or all(ns in EXPERIMENTAL for ns in diff["removed"]), diff["removed"]


def test_every_namespace_has_a_tier_and_tiers_are_disjoint():
    import ultrafastq
    for ns in ultrafastq.__all__:
        if ns in ("__version__", "run_experiment", "ensemble_survival", "ensemble_convergence", "harmonic_quantum_state", "ati_spectrum_quantum_driver", "ensemble_node_statistics_error", "set_node_scheme", "cite"):
            continue
        assert stability(ns) in ("core", "experimental"), ns
    from ultrafastq.api_stability import import_graph
    untiered = sorted(set(import_graph("module")["edges"]) - (CORE | EXPERIMENTAL))
    assert not untiered, f"namespaces without a stability tier: {untiered}"     # every namespace has a tier
    assert not (CORE & EXPERIMENTAL)
    with pytest.raises(KeyError):
        stability("not_a_namespace")


def test_deprecation_decorator_records_and_warns():
    @deprecated(since="1.56.0", removal="2.0.0", alternative="new_fn")
    def old_fn(x):
        return 2 * x
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert old_fn(3) == 6
    assert any(issubclass(x.category, DeprecationWarning) and "new_fn" in str(x.message) for x in w)
    assert any(k.endswith("old_fn") for k in DEPRECATIONS) and isinstance(REMOVED, dict)
