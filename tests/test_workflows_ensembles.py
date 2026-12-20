# SPDX-License-Identifier: MIT
"""Ensembles of any medium in jobs (the native 3D solver and the undepleted average), the external references as jobs,
and the long-pulse points of the clamp scan."""
import json
import warnings
from pathlib import Path

import pytest

from ultrafastq import workflows as WF
from ultrafastq.workflows import clamp as C
from ultrafastq.workflows import ensemble as E
from ultrafastq.workflows import external as X

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("point", ["undepleted_small_H_800_2c_M1", "tdse3d_small_H_400_1c_M1"])
def test_an_ensemble_in_jobs_equals_the_one_in_process(point, tmp_path):
    warnings.simplefilter("ignore")
    direct = E.run_point(point)
    p1 = E.plan(point)
    assert len(p1["E0"]) == len(p1["options"]) >= E.POINTS[point]["n_samples"]       # the nodes and the coherent reference
    for k in range(len(p1["E0"])):
        E.node(point, p1, k, tmp_path / "store")
    jobs = E.collect(point, tmp_path / "store")
    assert jobs == direct
    assert E.accept(jobs, direct)["accepted"] and E.accept(jobs, None)["new"]
    bad = json.loads(json.dumps(direct))
    bad["plateau_end"] += 1.0
    assert not E.accept(jobs, bad)["accepted"]


def test_the_external_references_run_as_jobs():
    comps, refs = X.comparisons(), X.references()
    assert "sbe_velocity_gauge_agrees_with_cued" in comps and "qprop_round4" in refs and len(comps) >= 17
    v = X.verify("cued_dirac_velocity")
    assert v["ok"] and not v["changed"]
    fake = [{"check": "a", "available": True, "passed": True}, {"check": "b", "available": False, "passed": False}, v]
    rep = X.report(fake)
    assert rep["accepted"] and rep["skipped"] == ["b"] and rep["references_failed"] == []
    assert not X.report(fake + [{"check": "c", "available": True, "passed": False}])["accepted"]


def test_long_pulse_points_of_the_clamp_scan_match_their_stored_runs():
    stored = 0
    for p in C.LONG_PULSES:
        assert p in C.POINTS and C.cost_minutes(p, "node") > C.cost_minutes("H_800_8c_M1_adk", "node")
        f = ROOT / "docs" / "data" / "clamp_universality" / f"{p}.json"
        if f.exists():                                       # the cluster's run of the 3D hydrogen ensemble runs and trajectory-level runs: the same point definition
            stored += 1
            ref, cfg = json.loads(f.read_text()), C.config(p)
            assert all(ref[k] == cfg[k] for k in ("Ip", "omega", "n_cycles", "n_modes", "rate_model", "n_samples"))
            assert [e["mean_over_isat"] for e in ref["ensemble"]] == list(cfg["means"])
    assert stored == 7 and C.accept({"c": 1.0}, None)["new"]


def test_the_new_workflows_are_registered_with_snakefiles():
    for name in ("ensemble", "external_references"):
        assert name in WF.WORKFLOWS and (ROOT / "workflows" / name / "Snakefile").is_file()
        assert (ROOT / "workflows" / name / "config.yaml").is_file()
    cmd = WF.snakemake_command("ensemble", profile="della", root=ROOT, targets=["accept_all"], dry_run=True)
    assert cmd[-1] == "accept_all" and "--dry-run" in cmd


def test_ingest_plan_of_an_ensemble_run(tmp_path):
    (tmp_path / "results").mkdir()
    for name in ("p.json", "p.accepted.json", "p.json.prov.json"):
        (tmp_path / "results" / name).write_text("{}")
    plan = WF.ingest_plan("ensemble", tmp_path, root=ROOT)
    assert [d.name for _, d in plan] == ["p.json"] and plan[0][1].parent.name == "ensembles"
