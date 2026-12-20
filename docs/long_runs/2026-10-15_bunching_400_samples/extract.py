"""The 400-sample bunching runs: the raw extracts kept in the repository
(docs/long_runs/2026-10-15_bunching_400_samples/data/raw/), from the returned runs.

The operator delivered the 400-sample bunching runs in part on 2026-10-15 at the user's request: stage A complete (119
tasks) and of stage B the 21 outputs of B3 finished by then (the photoelectron and bunching runs' replicas 5-8; B4 had
none). The archive ``ultrafastQ_round10_results.zip`` holds ``results_round10.tar.xz`` (every ``.npz`` and ``.json``
output, without R10-2's surface records and the split intermediates of the 400-sample bunching
runs), the merge ``summary_round10.json`` (stage A), the report, ``ops_r10_3b_axis.json`` (the operator's read of R10-3b's axis spectra) and ``tasks/stage_b_report.json``. This script reads them without running any
code of the archive and keeps what docs/long_runs/2026-10-15_bunching_400_samples/analysis.py re-analyses:

* ``r10_1.npz``: every task's driver rows and complex amplitudes H3-H25 (three models, 16 samples), with its sampling;
* ``r10_2.npz``, ``r10_3b.npz``: the tSURFF spectra (log10 in float16 over energies x angles), dP/dE and the axis views,
  with each run's numbers;
* ``r10_5.npz``, ``r10_6.npz``: the dipoles (float32) and norms of every run;
* ``b3.npz``: the spectra of stage B's finished R8-7 shots (log10 in float16), as the headroom and replica runs' r8_7.npz;
* beside raw/: ``summary_round10.json``, the report, ``ops_r10_3b_axis.json``, ``stage_b_report.json``.

Usage: ``python docs/long_runs/2026-10-15_bunching_400_samples/extract.py <ultrafastQ_round10_results.zip>``, or without
an argument: the deposit ``long-runs-2026-10-15-bunching-400-samples`` (the members this script reads, byte for byte, under their plain
file names) is fetched and verified by ``ultrafastq.data.fetch``; a directory of those members works as the archive
does.
"""
import io
import json
import os
import sys
import tarfile
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")
RAW = os.path.join(OUT, "raw")
PREFIX = "ultrafastQ_round10_results/"


def _tar_members(blob: bytes) -> dict:
    """The regular files of a .tar.xz held in memory (no extraction to disk, no links followed)."""
    out = {}
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:xz") as tf:
        for m in tf.getmembers():
            if m.isfile():
                out[m.name] = tf.extractfile(m).read()
    return out


def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return o


def _npz(blob: bytes) -> dict:
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _scalar_meta(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        v = np.asarray(v)
        if v.ndim == 0:
            x = v.item()
            if isinstance(x, (bytes, str)):
                try:
                    x = json.loads(x)
                except (ValueError, TypeError):
                    x = str(x)
            out[k] = _jsonable(x)
    return out


def _log16(x) -> np.ndarray:
    return np.log10(np.maximum(np.asarray(x, float), 1e-300)).astype(np.float16)


class _Returned:
    """The returned archive (the zip) or the directory of the deposit, which holds the members this script reads under
    their plain file names (``long-runs-2026-10-15-bunching-400-samples``)."""

    def __init__(self, path: str):
        self.dir = path if os.path.isdir(path) else None
        self.zf = None if self.dir else zipfile.ZipFile(path)

    def read(self, name: str) -> bytes:
        if self.dir:
            with open(os.path.join(self.dir, name.split("/")[-1]), "rb") as f:
                return f.read()
        return self.zf.read(PREFIX + name)


def main(path: str) -> None:
    os.makedirs(RAW, exist_ok=True)
    zf = _Returned(path)
    res = _tar_members(zf.read("results_round10.tar.xz"))
    summary = json.loads(zf.read("summary_round10.json"))
    report = zf.read("cluster_results_ultrafastQ_round10.md").decode("utf-8")
    axis = json.loads(zf.read("ops_r10_3b_axis.json"))
    stage_b = json.loads(zf.read("tasks/stage_b_report.json"))
    costs = zf.read("task_costs_round10_measured.tsv").decode("utf-8")
    fam: dict = {}
    for name, blob in res.items():
        parts = name.split("/")
        if len(parts) == 3 and parts[0] == "results_round10":
            fam.setdefault(parts[1], {})[parts[2]] = blob
    counts = {k: len(v) for k, v in sorted(fam.items())}
    print("outputs:", counts)
    # Rows and amplitudes
    a, meta = {}, {}
    for name, blob in sorted(fam["r10_1"].items()):
        z = _npz(blob)
        stem = name.removesuffix(".npz")
        a[f"{stem}__rows"] = np.asarray(z["rows"])
        a[f"{stem}__amplitudes"] = np.asarray(z["amplitudes"])
        a[f"{stem}__pts_per_cycle"] = np.asarray(z["pts_per_cycle"])
        meta[stem] = _scalar_meta(z)
    a["__meta__"] = np.asarray(json.dumps(meta, sort_keys=True))
    np.savez_compressed(os.path.join(RAW, "r10_1.npz"), **a)
    # Spectra
    for key in ("r10_2", "r10_3b"):
        a, meta = {}, {}
        for name, blob in sorted(fam[key].items()):
            if not name.endswith(".npz"):
                continue
            z = _npz(blob)
            stem = name.removesuffix(".npz")
            a[f"{stem}__energies"] = np.asarray(z["energies"], float)
            a[f"{stem}__cos_theta"] = np.asarray(z["cos_theta"], float)
            a[f"{stem}__log10_dPdEdOmega"] = _log16(z["dPdEdOmega"])
            for k in ("dPdE", "axis", "all_angles", "angle_weights"):
                if k in z:
                    a[f"{stem}__{k}"] = np.asarray(z[k], float).astype(np.float32) if k != "angle_weights" else np.asarray(z[k], float)
            meta[stem] = _scalar_meta(z)
        a["__meta__"] = np.asarray(json.dumps(meta, sort_keys=True))
        np.savez_compressed(os.path.join(RAW, f"{key}.npz"), **a)
    # Dipoles
    for key in ("r10_5", "r10_6"):
        a, meta = {}, {}
        for name, blob in sorted(fam[key].items()):
            z = _npz(blob)
            stem = name.removesuffix(".npz")
            for k, v in z.items():
                v = np.asarray(v)
                if v.ndim == 1 and v.size > 8:
                    a[f"{stem}__{k}"] = v.astype(np.float64 if k == "t" else np.float32)
            meta[stem] = _scalar_meta(z)
        a["__meta__"] = np.asarray(json.dumps(meta, sort_keys=True))
        np.savez_compressed(os.path.join(RAW, f"{key}.npz"), **a)
    # stage B: B3 (the photoelectron and bunching runs' format)
    a, meta = {}, {}
    for name, blob in sorted(fam.get("b3", {}).items()):
        d = json.loads(blob)
        stem = name.removesuffix(".json")
        a[f"{stem}__log10_spectrum"] = _log16(d["spectrum"])
        h = np.asarray(d["harmonics"], float)
        a[f"{stem}__harmonics_axis"] = np.array([h[0], h[1] - h[0], h.size], float)
        meta[stem] = _jsonable({k: v for k, v in d.items() if isinstance(v, (int, float, str, bool)) or v is None})
    a["__meta__"] = np.asarray(json.dumps(meta, sort_keys=True))
    np.savez_compressed(os.path.join(RAW, "b3.npz"), **a)
    for name, obj in (("summary_round10.json", summary), ("ops_r10_3b_axis.json", axis), ("stage_b_report.json", stage_b)):
        with open(os.path.join(OUT, name), "w") as f:
            json.dump(obj, f, indent=1, sort_keys=True)
    with open(os.path.join(OUT, "cluster_results_round10.md"), "w") as f:
        f.write(report)
    with open(os.path.join(OUT, "task_costs_round10_measured.tsv"), "w") as f:
        f.write(costs)
    with open(os.path.join(OUT, "outputs.json"), "w") as f:
        json.dump(counts, f, indent=1, sort_keys=True)
    for f in sorted(os.listdir(RAW)):
        print(f, os.path.getsize(os.path.join(RAW, f)))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
        from ultrafastq.data import fetch
        main(str(fetch("long-runs-2026-10-15-bunching-400-samples")))
