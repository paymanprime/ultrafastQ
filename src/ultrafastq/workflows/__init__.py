# SPDX-License-Identifier: MIT
"""Workflows for long runs.

The campaigns that ran on the cluster as hand-built bundles (``docs/long_runs/``) become Snakemake workflows in
the repository (``workflows/<name>/Snakefile``), versioned with the library.  Their rules are thin: each calls a worker
of this package, so the computation of a rule is library code with tests.

* :mod:`ultrafastq.workflows.store`: the single-shot responses of a medium, keyed by content, and a medium that answers
  ``run_experiment`` from them, so that an ensemble computed node by node in separate jobs equals, bit for bit, the one
  computed in one process.
* :mod:`ultrafastq.workflows.clamp`: the clamp scan (manuscript Fig. 2(c)) in jobs: the saturation curve, the nodes of
  the BSV ensembles, their average, and the acceptance against the stored point; also the long
  pulses of the long runs (64 and 100 cycles at 800 nm, 32 at 1600 nm).
* :mod:`ultrafastq.workflows.ensemble`: ensembles of any medium in jobs, the native 3D solver and the
  undepleted SFA average.
* :mod:`ultrafastq.workflows.external`: the comparisons with independent codes and the verification of
  the stored external outputs, one job each.
* :func:`provenance`: what every job records with its output (``<output>.prov.json``): the library version, the
  container image, the hashes of its inputs, its command, its resources and its run time.
* :data:`WORKFLOWS`, :func:`snakemake_command`: the workflows of the repository and the command that runs one with a
  site profile (``profiles/<site>``).
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

__all__ = ["WORKFLOWS", "PROFILES", "provenance", "image_reference", "workflow_dir", "snakemake_command", "ingest_plan",
           "ingest"]

#: The workflows of the repository: what each computes, its acceptance rule, and the campaign it replaces.
WORKFLOWS = {
    "clamp_scan": {"what": "the clamp factor c of the points of the scan (manuscript Fig. 2(c)): saturation curve, BSV "
                           "ensembles node by node, the point, and its acceptance against the stored one",
                   "accept": "accept", "replaces": "the 3D hydrogen ensemble runs and trajectory-level runs of the cluster"},
    "trajectory_scan": {"what": "the multimode clamp at the trajectory level: one job per number of modes, rate model, "
                                "mean and seed, the scan collected over seeds, and the acceptance against a stored run",
                        "accept": "accept_all", "replaces": "the trajectory-level runs of the cluster"},
    "reproduce": {"what": "level 2 of the reproduction: one job per rule of reproduce.toml, run in a copy of the checkout "
                          "and compared with the stored outputs",
                  "accept": "all", "replaces": "ultrafastq reproduce paper --level 2 on one node"},
    "validation_suite": {"what": "the validation suite: one job per record (a tier, the heavy one by default, or named "
                                 "records), each in a fresh process with its dependencies, then the stored suite with the "
                                 "run's records",
                         "accept": "all", "replaces": "the heavy records of the suite run one after the other"},
    "ensemble": {"what": "ensembles of any medium node by node: the native 3D solver on the grid of the "
                         "point's strongest node, and the undepleted SFA average; every response the ensemble asks for in "
                         "its own job, the average from the store, the acceptance against the stored point",
                 "accept": "accept_all", "replaces": "the 3D node ensembles of the Qprop noble-gas runs and native 3D TDSE runs (Qprop and native) and the "
                                                     "undepleted averages run by hand"},
    "external_references": {"what": "every comparison with an independent code in its own job, every stored external "
                                    "output verified against its hashes, and the report",
                            "accept": "all", "replaces": "the independent_codes record run as one job"},
}
#: The site profiles of ``profiles/``.
PROFILES = ("local", "della", "gpu", "generic-slurm")
_IMAGE_VARIABLES = ("ULTRAFASTQ_IMAGE", "APPTAINER_CONTAINER", "SINGULARITY_CONTAINER")
_RESOURCE_VARIABLES = ("SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID", "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE",
                       "SLURM_MEM_PER_CPU", "SLURM_JOB_PARTITION", "SLURM_JOB_QOS", "OMP_NUM_THREADS",
                       "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")


def image_reference() -> Optional[str]:
    """The container a job runs in: ``ULTRAFASTQ_IMAGE`` (set by the images of docker/ and apptainer/, with the
    digest when the release workflow pushed it), else Apptainer's own variable; None outside a container."""
    for v in _IMAGE_VARIABLES:
        if os.environ.get(v):
            return os.environ[v]
    return None


def _sha256(path: Path) -> Optional[str]:
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def provenance(output, *, command: Sequence[str], inputs: Sequence = (), seconds: Optional[float] = None,
               extra: Optional[dict] = None) -> Path:
    """Write ``<output>.prov.json``: the library version, the container image, the SHA-256 of the output and of each
    input, the command, the resources (the SLURM and thread variables), the host and the run time."""
    from .. import __version__
    out = Path(output)
    rec = {"output": str(out), "sha256": _sha256(out), "library_version": __version__, "image": image_reference(),
           "python": platform.python_version(), "host": platform.node(), "command": [str(c) for c in command],
           "inputs": {str(p): _sha256(Path(p)) for p in inputs},
           "resources": {v: os.environ[v] for v in _RESOURCE_VARIABLES if v in os.environ},
           "seconds": None if seconds is None else round(float(seconds), 3),
           "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **(extra or {})}
    p = out.with_name(out.name + ".prov.json")
    p.write_text(json.dumps(rec, indent=1) + "\n")
    return p


def workflow_dir(name: str, root=None) -> Path:
    """``workflows/<name>`` of the checkout."""
    if name not in WORKFLOWS:
        raise KeyError(f"no workflow {name!r} (one of {', '.join(WORKFLOWS)})")
    if root is None:
        from ..release import default_root
        root = default_root()
    return Path(root).resolve() / "workflows" / name


def snakemake_command(name: str, *, profile: str = "local", root=None, targets: Sequence[str] = (),
                      config: Optional[dict] = None, directory=None, dry_run: bool = False, cores: Optional[int] = None) -> list:
    """The command that runs workflow ``name`` with the site profile ``profiles/<profile>`` of the checkout."""
    if profile not in PROFILES:
        raise KeyError(f"no profile {profile!r} (one of {', '.join(PROFILES)})")
    wd = workflow_dir(name, root)
    cmd = [sys.executable, "-m", "snakemake", "--snakefile", str(wd / "Snakefile"),
           "--profile", str(wd.parent.parent / "profiles" / profile)]
    if directory is not None:
        cmd += ["--directory", str(directory)]
    if cores is not None:
        cmd += ["--cores", str(int(cores))]
    if config:
        cmd += ["--config", *[f"{k}={json.dumps(v) if not isinstance(v, str) else v}" for k, v in config.items()]]
    if dry_run:
        cmd.append("--dry-run")
    return cmd + list(targets)


def ingest_plan(name: str, run_dir, root=None, rules: Sequence[str] = ()) -> list:
    """The files a finished run of workflow ``name`` (its directory ``run_dir``) brings into the checkout: (source in
    the run, destination in the checkout).  clamp_scan: the points into docs/data/clamp_universality; trajectory_scan: the
    runs and the summary into docs/long_runs/2026-09-26_trajectory_level/data; reproduce: the recomputed outputs of ``rules`` (level 2's copy)."""
    run_dir = Path(run_dir)
    if root is None:
        from ..release import default_root
        root = default_root()
    root = Path(root).resolve()
    if name == "clamp_scan":
        return [(p, root / "docs/data/clamp_universality" / p.name) for p in sorted((run_dir / "results").glob("*.json"))
                if not p.name.endswith((".accepted.json", ".prov.json"))]
    if name == "trajectory_scan":
        runs = [(p, root / "docs/long_runs/2026-09-26_trajectory_level/data/runs_traj" / p.name) for p in sorted((run_dir / "runs_traj").glob("*.json"))
                if not p.name.endswith((".accepted.json", ".prov.json"))]
        return runs + [(run_dir / "traj_summary.json", root / "docs/long_runs/2026-09-26_trajectory_level/data/traj_summary.json")]
    if name == "reproduce":
        from ..reproduce import _expand, load_manifest
        man = {r["name"]: r for r in load_manifest(root)["rules"]}
        unknown = [r for r in rules if r not in man]
        if unknown:
            raise KeyError(f"no rules {unknown}")
        copy = run_dir / "level2" / "checkout"
        return [(copy / f, root / f) for r in rules for f in _expand(copy, man[r]["outputs"] + man[r]["updates"])]
    if name == "validation_suite":
        from ..benchmarks.runner import STORED_SUITE
        return [(run_dir / "validation_suite.json", root / STORED_SUITE)]
    if name == "ensemble":
        return [(p, root / "docs/data/ensembles" / p.name) for p in sorted((run_dir / "results").glob("*.json"))
                if not p.name.endswith((".accepted.json", ".prov.json"))]
    if name == "external_references":
        return [(run_dir / "report.json", root / "docs/data/external_references_report.json")]
    raise KeyError(f"no workflow {name!r}")


def ingest(name: str, run_dir, root=None, *, rules: Sequence[str] = (), apply: bool = False) -> dict:
    """Bring the results of a finished run into the checkout, with the report that a pull request carries: every file
    new, unchanged or changed (its largest relative difference and first differences against the stored one).  Without
    ``apply`` nothing is written."""
    import shutil

    from ..reproduce import compare_files
    plan = ingest_plan(name, run_dir, root, rules)
    rows = []
    for src, dst in plan:
        if not src.is_file():
            rows.append({"file": str(dst), "status": "missing in the run"})
            continue
        if not dst.is_file():
            row = {"status": "new"}
        elif name == "validation_suite":                    # check by check, within 1e-6 relative (another machine)
            from ..reproduce import compare_suites, load_stored_suite
            c = compare_suites(load_stored_suite(root, dst, check=False), load_stored_suite(root, src, check=False))
            bad = c["differ"] or c["verdict_changed"] or c["missing"]
            row = {"status": "unchanged" if c["identical"] == c["checks"] and not c["added"] else "differs" if bad else "within",
                   "max_rel": c["max_rel"], "diffs": c["differ"][:5]}
        else:
            c = compare_files(dst, src)
            row = {"status": "unchanged" if c["status"] in ("identical", "within") and not c["diffs"] and c.get("max_rel") == 0.0
                   else c["status"], "max_rel": c.get("max_rel"), "diffs": c.get("diffs", [])[:5]}
        row["file"] = str(dst)
        if apply and row["status"] != "unchanged":
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, dst)
        rows.append(row)
    lines = [f"# Ingest: {name}", "", f"From the run `{run_dir}` into the checkout ({'applied' if apply else 'not applied'}).", "",
             "| File | Status | Largest relative difference |", "|---|---|---|"]
    lines += [f"| `{r['file']}` | {r['status']} | {r.get('max_rel', '')} |" for r in rows]
    return {"workflow": name, "files": rows, "applied": apply, "report": "\n".join(lines) + "\n"}

