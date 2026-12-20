"""The xenon, RMT and absorber runs, R11-9: the trajectory scan rerun on the cluster with the workflow, ingested as the
scan's reference.

The converged-plateau runs found that the trajectory scan's stored reference, the trajectory-level runs' run with
ultrafastq 2.4.37 (docs/long_runs/2026-09-26_trajectory_level/data/runs_traj, traj_summary.json), was computed with an
end measure that differs from the library's: the workflow's accept rejected the rerun of M4_adk_x0.35_n384_s0 (end 68.97
against the stored 65.47), while the library gives the cluster's value bit for bit on the workstation. The xenon, RMT
and absorber runs reran the whole scan with the workflow and ultrafastq 2.24.0 on the cluster (profiles/della: 96 runs, the summary of the
six models); docs/long_runs/2026-10-31_xenon_rmt_absorbers/extract.py keeps the runs and the summary in
docs/long_runs/2026-10-31_xenon_rmt_absorbers/data/raw/traj_r11.json. This script writes them into a run directory and
brings them into the checkout with ``ultrafastq.workflows.ingest("trajectory_scan", ...)``, the route of a returned
workflow run, and writes the ingest's report to
docs/long_runs/2026-10-31_xenon_rmt_absorbers/data/ingest_trajectory_r11.md.

The trajectory-level runs' two node-study runs (M4_adk_I2.000e+14_n24_s0, ..._n48_s0) are not part of the scan and stay
as they are.

Usage: ``python docs/long_runs/2026-10-31_xenon_rmt_absorbers/ingest.py`` (``--dry-run``: the report without writing into the checkout).
"""
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "src"))
RAW = ROOT / "docs" / "long_runs" / "2026-10-31_xenon_rmt_absorbers" / "data" / "raw" / "traj_r11.json"
REPORT = ROOT / "docs" / "long_runs" / "2026-10-31_xenon_rmt_absorbers" / "data" / "ingest_trajectory_r11.md"
STORED = ROOT / "docs" / "long_runs" / "2026-09-26_trajectory_level" / "data" / "runs_traj"


def _ordered(run: dict, name: str) -> dict:
    """A run in the key order of the workflow's own output (that of the stored run of the same name, when it has the
    same keys)."""
    ref = STORED / name
    if ref.is_file():
        keys = list(json.loads(ref.read_text(encoding="utf-8")))
        if set(keys) == set(run):
            return {k: run[k] for k in keys}
    return run


def main(apply: bool = True) -> dict:
    from ultrafastq.workflows import ingest
    traj = json.loads(RAW.read_text(encoding="utf-8"))
    runs = {k.split("/", 1)[1]: v for k, v in traj.items() if k.startswith("runs_traj/") and not k.endswith(".prov.json")}
    with tempfile.TemporaryDirectory(prefix="r11_traj_") as tmp:
        run_dir = Path(tmp)
        (run_dir / "runs_traj").mkdir()
        for name, r in sorted(runs.items()):
            json.dump(_ordered(r, name), open(run_dir / "runs_traj" / name, "w"), indent=1)   # as the workflow writes them
        json.dump(traj["traj_summary.json"], open(run_dir / "traj_summary.json", "w"), indent=1)
        rep = ingest("trajectory_scan", run_dir, ROOT, apply=apply)
        text = rep["report"].replace(f"the run `{run_dir}`", "the trajectory scan of the xenon, RMT and absorber runs "
                                     "(docs/long_runs/2026-10-31_xenon_rmt_absorbers/data/raw/traj_r11.json)")
    text = text.replace(str(ROOT.resolve()) + os.sep, "")
    counts = {}
    for row in rep["files"]:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    text += ("\n" + f"{len(runs)} runs and the summary of {', '.join(sorted(traj['traj_summary.json']))} (ultrafastq 2.24.0, the xenon, RMT and absorber runs, "
             "R11-9) replace the trajectory-level runs' reference (ultrafastq 2.4.37): " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items()))
             + ".\n")
    if apply:
        REPORT.write_text(text, encoding="utf-8")
    return {"report": text, "counts": counts}


if __name__ == "__main__":
    out = main(apply="--dry-run" not in sys.argv[1:])
    print(out["report"][-400:])
