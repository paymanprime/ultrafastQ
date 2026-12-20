"""The SFA-level engines on the cluster: the raw extracts kept in the repository
(docs/long_runs/2026-10-14_qrs_scid_gpu/data/raw/).

The operator returned the QRS, SCID and GPU runs on 2026-10-14 (Princeton Della, ultrafastq 2.20.0, 187.5 core-h;
delivered 2026-10-18):
PA-1 (the engine harness on a GPU), PA-2 (harmonics of He and Ar in 3D, native and Qprop 3.2, against the QRS-corrected
SFA), PA-3 (argon's photoelectron plateau with the Coulomb tail kept and cut) and PA-4 (SCID-TDSE against the native
solver).  The archive ``ultrafastQ_phaseA_results.zip`` holds ``results_phase_a.tar.gz`` (every output without PA-3's
surface records), the merge ``summary_phase_a.json`` with its two earlier versions, the report, the measured task
costs and Qprop's time-step study.  This script reads them without running any code of the archive and keeps what
docs/long_runs/2026-10-22_converged_plateau/analysis.py and the papers read:

* ``pa1.json``: the harness on the MIG slice and on the full A100 with each node's CPU, and their agreement;
* ``pa2.npz``: the dipoles and accelerations (float32, with their time grids) of the native runs and of Qprop's runs,
  with each run's numbers;
* ``pa3.npz``: dP/dE (float32) and the axis spectrum (the two extreme angles, float64) of every run;
* ``pa4.npz``: the native runs and SCID-TDSE's (with its convergence partners): dipoles and accelerations, float64;
* beside raw/: ``summary_phase_a.json``, the report, ``task_costs_phase_a_measured.tsv``, ``qprop_dt_convergence.json``.

Usage: ``python docs/long_runs/2026-10-14_qrs_scid_gpu/extract.py <ultrafastQ_phaseA_results.zip>``, or without an
argument: the deposit ``long-runs-2026-10-14-qrs-scid-gpu`` (the members this script reads, byte for byte, under their plain file
names) is fetched and verified by ``ultrafastq.data.fetch``; a directory of those members works as the archive does.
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
PREFIX = "delivery_phaseA/"
MEMBERS = ("results_phase_a.tar.gz", "summary_phase_a.json", "report_phase_a.md", "task_costs_phase_a_measured.tsv",
           "qprop_dt_convergence.json")


def _tar_members(blob: bytes) -> dict:
    """The regular files of a .tar.gz held in memory (no extraction to disk, no links followed)."""
    out = {}
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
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


class _Returned:
    """The returned archive (the zip) or the directory of the deposit (``long-runs-2026-10-14-qrs-scid-gpu``)."""

    def __init__(self, path: str):
        self.dir = path if os.path.isdir(path) else None
        self.zf = None if self.dir else zipfile.ZipFile(path)

    def read(self, name: str) -> bytes:
        if self.dir:
            with open(os.path.join(self.dir, name.split("/")[-1]), "rb") as f:
                return f.read()
        return self.zf.read(PREFIX + name)


def _series(files: dict, dirs: tuple, path: str, dtype=np.float32) -> None:
    """Time series in ``dtype`` (float32 for PA-2, float64 for PA-4's comparison with an independent code) with their
    time grids (float64), keyed <dir>/<stem>, and each run's scalars."""
    a, meta = {}, {}
    for name, blob in sorted(files.items()):
        parts = name.split("/")
        if len(parts) < 3 or parts[1] not in dirs or not name.endswith(".npz"):
            continue
        z = _npz(blob)
        key = "/".join(parts[1:]).removesuffix(".npz").removesuffix("/acc")
        for k, v in z.items():
            v = np.asarray(v)
            if v.ndim == 1 and v.size > 8:
                a[f"{key}__{k}"] = v.astype(np.float64 if k == "t" else dtype)
        meta[key] = _scalar_meta(z)
        js = "/".join(parts[:-1]) + "/meta.json"
        if js in files:
            meta[key]["meta_json"] = json.loads(files[js])
    a["__meta__"] = np.asarray(json.dumps(meta, sort_keys=True))
    np.savez_compressed(path, **a)


def _pa3(files: dict) -> None:
    a, meta = {}, {}
    for name, blob in sorted(files.items()):
        parts = name.split("/")
        if len(parts) != 3 or parts[1] != "pa3" or not name.endswith(".npz"):
            continue
        z = _npz(blob)
        stem = parts[2].removesuffix(".npz")
        ct = np.asarray(z["cos_theta"], float)
        S = np.asarray(z["dPdEdOmega"], float)
        a[f"{stem}__energies"] = np.asarray(z["energies"], float)
        a[f"{stem}__dPdE"] = np.asarray(z["dPdE"], float).astype(np.float32)
        a[f"{stem}__axis"] = np.stack([S[:, int(np.argmax(ct))], S[:, int(np.argmin(ct))]], axis=1)    # float64: the measures
        a[f"{stem}__cos_theta"] = ct
        meta[stem] = _scalar_meta(z)
    a["__meta__"] = np.asarray(json.dumps(meta, sort_keys=True))
    np.savez_compressed(os.path.join(RAW, "pa3.npz"), **a)


def main(path: str) -> None:
    os.makedirs(RAW, exist_ok=True)
    src = _Returned(path)
    res = _tar_members(src.read("results_phase_a.tar.gz"))
    counts: dict = {}
    for name in res:
        parts = name.split("/")
        if len(parts) >= 3 and parts[0] == "results_phase_a":
            counts[parts[1]] = counts.get(parts[1], 0) + 1
    print("outputs:", dict(sorted(counts.items())))
    pa1 = {"/".join(n.split("/")[1:]): json.loads(b) for n, b in sorted(res.items())
           if n.split("/")[1] in ("pa1", "pa1_fullgpu") and n.endswith(".json")}
    with open(os.path.join(RAW, "pa1.json"), "w") as f:
        json.dump(pa1, f, indent=1, sort_keys=True)
    _series(res, ("pa2", "pa2_qprop", "pa2_qprop_check", "pa2_qprop_dt0.05"), os.path.join(RAW, "pa2.npz"))
    _pa3(res)
    _series(res, ("pa4", "pa4_scid", "pa4_scid_conv"), os.path.join(RAW, "pa4.npz"), np.float64)
    for name in ("summary_phase_a.json", "qprop_dt_convergence.json"):
        with open(os.path.join(OUT, name), "w") as f:
            json.dump(json.loads(src.read(name)), f, indent=1, sort_keys=True)
    with open(os.path.join(OUT, "cluster_results_phase_a.md"), "w") as f:
        f.write(src.read("report_phase_a.md").decode("utf-8"))
    with open(os.path.join(OUT, "task_costs_phase_a_measured.tsv"), "w") as f:
        f.write(src.read("task_costs_phase_a_measured.tsv").decode("utf-8"))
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
        main(str(fetch("long-runs-2026-10-14-qrs-scid-gpu")))
