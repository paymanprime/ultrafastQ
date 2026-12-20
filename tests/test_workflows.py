"""The workflows (ultrafastq.workflows, workflows/, profiles/): the content-keyed responses, the clamp scan and the
trajectory scan in jobs, provenance, ingestion, the Snakefiles and the site profiles."""
import importlib.util
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from ultrafastq import workflows as WF
from ultrafastq.cli import main
from ultrafastq.workflows import clamp as C
from ultrafastq.workflows import trajectory as T
from ultrafastq.workflows.store import ResponseStore, StoredMedium, ensemble_requests, medium_spec, response_key

ROOT = Path(__file__).resolve().parents[1]
HAVE_SNAKEMAKE = importlib.util.find_spec("snakemake") is not None


@pytest.fixture
def tiny_point(monkeypatch):
    """A cheap point of the clamp scan: hydrogen, 2 cycles, 3 nodes, one mean."""
    monkeypatch.setitem(C.POINTS, "tiny", dict(n_cycles=2.0, n_samples=3, means=(0.5,), grid_max=6e14))
    return "tiny"


def test_the_store_round_trips_responses_exactly(tmp_path):
    st = ResponseStore(tmp_path / "s")
    r = {"harmonics": np.linspace(0.5, 30, 60), "spectrum": np.exp(-np.arange(60.0)), "amplitude": None,
         "ionization_fraction": np.float64(0.123456789012345), "t": np.zeros(1000)}
    st.put("k1", r)
    back = st.get("k1")
    assert set(back) == {"harmonics", "spectrum", "amplitude", "ionization_fraction"}         # time series not kept
    assert np.array_equal(back["spectrum"], r["spectrum"]) and back["ionization_fraction"] == r["ionization_fraction"]
    assert back["amplitude"] is None and st.keys() == ["k1"] and st.has("k1") and not st.has("k2")
    with pytest.raises(KeyError):
        st.get("k2")


def test_the_response_key_is_the_content():
    from ultrafastq.media import GasJet
    m = GasJet(0.5, rate_model="adk")
    assert medium_spec(m)["class"].endswith("GasJet") and medium_spec(m)["params"]["rate_model"] == "adk"
    k = response_key(m, 0.05, 0.057, {"n_cycles": 8.0, "pts_per_cycle": 200})
    assert k == response_key(GasJet(0.5, rate_model="adk"), 0.05, 0.057, {"pts_per_cycle": 200, "n_cycles": 8.0})
    assert k != response_key(m, 0.05 * (1 + 1e-15), 0.057, {"n_cycles": 8.0, "pts_per_cycle": 200})
    assert k != response_key(GasJet(0.5, rate_model="ppt_exact"), 0.05, 0.057, {"n_cycles": 8.0, "pts_per_cycle": 200})


def test_an_ensemble_from_stored_responses_equals_the_one_in_process(tmp_path):
    from ultrafastq.drivers import BSVDriver, CoherentDriver
    from ultrafastq.experiment import run_experiment
    from ultrafastq.media import GasJet
    med, E0, w = GasJet(0.5), 0.0654, 0.057
    kw = dict(n_samples=5, mode="intensity", n_cycles=2.0, pts_per_cycle=200)
    direct = run_experiment(BSVDriver(1), med, E0, w, **kw)
    req, opts = ensemble_requests(lambda m: run_experiment(BSVDriver(1), m, E0, w, **kw), med)
    # the five nodes and, in the same batch, the coherent reference at the mean field
    assert len(req) == 6 and req[-1] == E0 and opts == {"n_cycles": 2.0, "pts_per_cycle": 200}
    jobs = StoredMedium(med, tmp_path / "store", compute=True)
    for E in req:                                            # the jobs, one per node
        jobs.response(E, w, **opts)
    run_experiment(CoherentDriver(), jobs, E0, w, mode="intensity", n_cycles=2.0, pts_per_cycle=200)
    stored = run_experiment(BSVDriver(1), StoredMedium(med, tmp_path / "store"), E0, w, **kw)
    for k in ("harmonics", "spectrum", "classical_spectrum"):
        assert np.array_equal(direct[k], stored[k]), k
    for k in ("cutoff", "classical_cutoff", "ionization_fraction", "ground_state_depletion"):
        assert direct[k] == stored[k], k
    with pytest.raises(KeyError):                           # the assembling job computes nothing
        run_experiment(BSVDriver(2), StoredMedium(med, tmp_path / "store"), E0, w, **kw)


def test_the_clamp_scan_in_jobs_equals_the_scan_in_one_process(tiny_point, tmp_path):
    one = C.run_point(tiny_point)
    jobs = C.run_point(tiny_point, store=tmp_path / "store")
    assert json.dumps(one, indent=1) == json.dumps(jobs, indent=1)
    assert C.accept(jobs, one)["accepted"]
    worse = json.loads(json.dumps(one))
    worse["c"] *= 1 + 1e-15
    assert not C.accept(worse, one)["accepted"]


def test_the_clamp_steps_from_the_command_line(tiny_point, tmp_path):
    store, runs = tmp_path / "store", tmp_path / "runs"
    rows = []
    for i in range(C.GRID_POINTS):
        assert C.main(["grid", "--point", tiny_point, "--index", str(i), "--store", str(store), "--out", str(runs / f"g{i}.json")]) == 0
        rows.append(str(runs / f"g{i}.json"))
    assert C.main(["stage", "--point", tiny_point, "--rows", *rows, "--out", str(runs / "stage.json")]) == 0
    s1 = json.loads((runs / "stage.json").read_text())
    (m,) = s1["means"]
    for k in range(len(m["nodes"])):
        assert C.main(["node", "--point", tiny_point, "--stage", str(runs / "stage.json"), "--x", str(m["x"]), "--k", str(k),
                       "--store", str(store), "--out", str(runs / f"n{k}.json")]) == 0
    assert C.main(["coherent", "--point", tiny_point, "--stage", str(runs / "stage.json"), "--x", str(m["x"]),
                   "--store", str(store), "--out", str(runs / "coh.json")]) == 0
    assert C.main(["collect", "--point", tiny_point, "--stage", str(runs / "stage.json"), "--coherent", str(runs / "coh.json"),
                   "--store", str(store), "--out", str(tmp_path / "point.json")]) == 0
    (tmp_path / "ref.json").write_text(json.dumps(C.run_point(tiny_point), indent=1))
    assert C.main(["accept", "--point", tiny_point, "--result", str(tmp_path / "point.json"), "--reference",
                   str(tmp_path / "ref.json")]) == 0
    prov = json.loads((tmp_path / "point.json.prov.json").read_text())
    assert prov["sha256"] and prov["library_version"] and str(runs / "stage.json") in prov["inputs"]


def test_the_stored_point_of_the_scan_is_the_library_s(tmp_path):
    """The 8-cycle hydrogen point of the scan, stored, against the library's run of it."""
    ref = json.loads((ROOT / "docs/data/clamp_universality/H_800_8c_M1_adk.json").read_text())
    assert ref["label"] == "H_800_8c_M1_adk" and set(C.config("H_800_8c_M1_adk")) >= {"Ip", "omega", "n_cycles"}
    assert C.cost_minutes("H_800_32c_M1_adk", "node") > C.cost_minutes("H_800_8c_M1_adk", "node")


@pytest.mark.crosscheck
def test_the_8_cycle_point_reproduces_the_stored_point():
    ref = json.loads((ROOT / "docs/data/clamp_universality/H_800_8c_M1_adk.json").read_text())
    assert C.accept(C.run_point("H_800_8c_M1_adk"), ref)["accepted"]


def test_the_trajectory_scan_steps(tmp_path):
    r = T.run(2, "adk", 0.35, seed=1, n=3, ppc=200)
    again = T.run(2, "adk", 0.35, seed=1, n=3, ppc=200)
    assert T.accept(again, r)["accepted"] and r["n"] == 3 and np.isfinite(r["end"])
    rows = [dict(r, x=x, seed=s, end=e) for x, e in ((0.35, 40.0), (0.5, 42.0)) for s in (0, 1)]
    out = T.collect(rows, ROOT / "docs/data/clamp_universality")
    assert out["M2_adk"]["means"][0.35]["seeds"] == 2 and out["M2_adk"]["clamp_level"] == 41.0
    assert T.run_name(4, "adk", 0.35, 0, 384) == "M4_adk_x0.35_n384_s0"
    assert (ROOT / "docs/long_runs/2026-09-26_trajectory_level/data/runs_traj" / (T.run_name(4, "adk", 0.35, 0, 384) + ".json")).is_file()


def test_provenance_records_the_job(tmp_path, monkeypatch):
    out, inp = tmp_path / "out.json", tmp_path / "in.json"
    out.write_text("{}")
    inp.write_text("[]")
    monkeypatch.setenv("ULTRAFASTQ_IMAGE", "ghcr.io/ultrafastq/ultrafastq:2.14.4@sha256:abc")
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    p = WF.provenance(out, command=["python", "-m", "x"], inputs=[inp], seconds=1.5)
    rec = json.loads(p.read_text())
    assert rec["image"].endswith("sha256:abc") and rec["resources"]["SLURM_JOB_ID"] == "123"
    assert rec["inputs"][str(inp)] and rec["seconds"] == 1.5 and rec["command"][-1] == "x"


def test_ingest_compares_and_brings_in_the_results(tmp_path):
    root, run = tmp_path / "checkout", tmp_path / "run"
    (root / "docs/data/clamp_universality").mkdir(parents=True)
    (run / "results").mkdir(parents=True)
    (root / "docs/data/clamp_universality/P.json").write_text(json.dumps({"c": 1.0, "secs": 5}))
    (run / "results/P.json").write_text(json.dumps({"c": 1.0, "secs": 9}))
    (run / "results/Q.json").write_text(json.dumps({"c": 2.0}))
    (run / "results/P.accepted.json").write_text("{}")
    rep = WF.ingest("clamp_scan", run, root)
    assert {Path(r["file"]).name: r["status"] for r in rep["files"]} == {"P.json": "unchanged", "Q.json": "new"}
    assert not (root / "docs/data/clamp_universality/Q.json").exists() and "| `" in rep["report"]
    WF.ingest("clamp_scan", run, root, apply=True)
    assert (root / "docs/data/clamp_universality/Q.json").is_file()
    assert json.loads((root / "docs/data/clamp_universality/P.json").read_text())["secs"] == 5      # unchanged: kept


def test_the_snakemake_command():
    cmd = WF.snakemake_command("clamp_scan", profile="della", root=ROOT, targets=["accept_all"], config={"points": ["A"]},
                               directory="/scratch/run", dry_run=True)
    assert cmd[1:3] == ["-m", "snakemake"] and cmd[-1] == "accept_all" and "--dry-run" in cmd
    assert cmd[cmd.index("--profile") + 1].endswith("profiles/della") and 'points=["A"]' in cmd
    with pytest.raises(KeyError):
        WF.snakemake_command("nothing")


def test_every_workflow_and_profile_is_in_the_repository():
    for name in WF.WORKFLOWS:
        assert (ROOT / "workflows" / name / "Snakefile").is_file(), name
    for p in WF.PROFILES:
        text = (ROOT / "profiles" / p / "config.yaml").read_text()
        assert ("executor: slurm" in text) == (p != "local"), p
    della = (ROOT / "profiles/della/config.yaml").read_text()
    assert "jobs: 900" in della and "node:runtime=61" in della         # the limits learned in the 3D hydrogen ensemble runs
    assert "nodes=1" in della and "nodes=60" not in della                # no job groups on Slurm (the headroom and replica runs of 2026-10-15)


@pytest.mark.skipif(not HAVE_SNAKEMAKE, reason="Snakemake is not installed (the workflows extra)")
@pytest.mark.parametrize("name", sorted(WF.WORKFLOWS))
def test_the_snakefiles_plan_their_jobs(name, tmp_path):
    cmd = WF.snakemake_command(name, profile="local", root=ROOT, directory=tmp_path, dry_run=True, cores=1)
    r = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "Job stats" in r.stdout + r.stderr


def test_the_command_line_lists_the_workflows(capsys):
    assert main(["workflow", "list"]) == 0
    out = capsys.readouterr().out
    assert all(n in out for n in WF.WORKFLOWS) and "della" in out
    assert main(["workflow", "command", "clamp_scan", "--profile", "della", "accept_all"]) == 0
    assert "profiles/della" in capsys.readouterr().out


def test_targets_after_the_settings_of_config_stay_targets(capsys):
    """``--config KEY=VALUE ... TARGET``, the order the documents give: the settings go to ``--config`` and the
    arguments after them are targets; ``--config`` without a setting is refused."""
    assert main(["workflow", "command", "clamp_scan", "--config", "points=3", "seed=7", "accept_all"]) == 0
    out = capsys.readouterr().out
    assert "points=3" in out and "seed=7" in out and "accept_all" in out
    assert "accept_all=" not in out                                    # a target, not a setting
    assert main(["workflow", "command", "clamp_scan", "accept_all", "--config", "points=3"]) == 0
    assert "points=3" in capsys.readouterr().out
    assert main(["workflow", "command", "clamp_scan", "--config", "accept_all"]) == 2
    assert "KEY=VALUE" in capsys.readouterr().err
