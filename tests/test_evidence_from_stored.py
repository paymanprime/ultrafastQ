# SPDX-License-Identifier: MIT
"""Benchmarks.evidence.graph_from_stored, the evidence graph of the stored validation suite."""

import pytest

from ultrafastq.benchmarks.evidence import build_graph, graph_from_stored
from ultrafastq.benchmarks.runner import run_suite

KEYS = ["borzsonyi2008", "gorobtsov2018", "fleischer2014"]          # records that compute in milliseconds


def _graph_data(g):
    return g.nodes, sorted(g.edges)


def test_the_stored_graph_equals_the_live_graph_on_a_key_set():
    stored = graph_from_stored(keys=KEYS)
    live = build_graph(run_suite(keys=KEYS, recompute=True))
    assert _graph_data(stored) == _graph_data(live)
    assert stored.stored["records"] == len(KEYS)


def test_every_claims_checks_are_nodes_of_the_whole_stored_graph():
    g = graph_from_stored()
    claims = g.of_kind("claim")
    assert claims
    for cid in claims:
        for dst in g.out(cid, "supported_by"):
            if dst.startswith("check:"):
                assert dst in g.nodes, f"{cid} names {dst}, which the stored suite does not hold"
    assert g.stored["computed_with"]


def test_unknown_records_are_refused():
    with pytest.raises(KeyError, match="no records"):
        graph_from_stored(keys=["no_such_record"])
