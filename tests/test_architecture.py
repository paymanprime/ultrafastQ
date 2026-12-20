"""Architecture: the module-level import graph is acyclic, the layering of
Fig. 1 is a tested statement, every edge that runs from a lower layer to a
higher one is registered with its level and reason, and nothing in layers
0-2 imports a sink (expdata, optimize, benchmarks) at any level."""

from ultrafastq.api_stability import (
    INFRASTRUCTURE,
    LAYERS,
    SINKS,
    UPWARD_EDGES,
    import_graph,
    import_graph_text,
    layer_report,
)


def test_module_level_graph_is_acyclic():
    g = import_graph("module")
    assert g["acyclic"], g["cycles"]
    n_expected = sum(len(v) for v in LAYERS.values()) + len(INFRASTRUCTURE)
    assert g["n_nodes"] == n_expected and g["n_edges"] >= 40


def test_function_level_cycles_are_all_through_registered_upward_edges():
    ga = import_graph("all")
    # every cycle contains at least one function-level edge that is not a module-level edge
    gm = import_graph("module")
    for cyc in ga["cycles"]:
        pairs = list(zip(cyc[:-1], cyc[1:]))
        assert any(b not in gm["edges"][a] for a, b in pairs), cyc


def test_layering_is_complete_and_upward_edges_are_registered():
    r = layer_report()
    assert r["module_acyclic"]
    assert r["unlayered"] == [], r["unlayered"]
    assert r["unregistered"] == [], r["unregistered"]
    assert r["stale_registered"] == [], r["stale_registered"]
    assert r["level_mismatch"] == [], r["level_mismatch"]
    assert r["sink_violations"] == [], r["sink_violations"]
    assert sum(1 for v in UPWARD_EDGES.values() if v[0] == "module") == 4
    assert sum(1 for v in UPWARD_EDGES.values() if v[0] == "function") == 16        # fields -> propagation
    layered = {n for v in LAYERS.values() for n in v}
    assert not (layered & set(INFRASTRUCTURE)) and set(SINKS) <= layered


def test_listing_is_generated_from_the_code():
    txt = import_graph_text("module")
    assert "LAYER 0 - FOUNDATIONS" in txt and "acyclic" in txt.splitlines()[-1]
    assert "gaussian_multimode       <- capability, conventions, modes, numerics, states" in txt
    assert "channels                 <- conventions, modes" in txt
