"""The atom and medium engines on the cluster: the extracts kept in the repository
(docs/long_runs/2026-10-22_tdcis_uppe_orbits/data/).

The operator returned the TDCIS, UPPE and orbit runs on 2026-10-22 (Princeton Della, ultrafastq 2.22.0 with the
engines of ultrafastq 2.21.0; 340 library tasks, 1,521 core-h with the independent codes RMT, eTraj.jl and Luna.jl).  The compact archive
``ultrafastQ_phaseB_results.zip`` holds the merge ``summary_phase_b.json`` (and the one before the SAE references were
copied next to the results), the report, the measured task costs, the small outputs of PB-1, PB-2, PB-3, PB-7 and PB-8,
the independent codes' build logs, inputs and run metadata, and the eTraj.jl maps that PB-5 scores; PB-4's, PB-5's and
PB-6's outputs, Luna.jl's fields and RMT's binary outputs stay in the full tarball on the cluster.  This script reads
the archive without running any of its code and keeps:

* ``raw/pb1.npz`` ... ``raw/pb8.npz``: per run the scalars and the arrays the papers or a later analysis read, not the
  time series of the propagation: the weak-pulse cross-sections; the channel spectra dP/dE and the axis spectra
  (the two extreme angles) of every channel; the coherent amplitudes and the normal and pair moments; the
  3D response D(q) at the odd orders; the current of every hBN run (float32) and the dipoles of the tilted H2+
  runs;
* ``raw/external.json``: the run metadata of the six RMT weak-field runs and the operator's diagnostic of them, the
  Luna.jl runs' metadata and versions, eTraj.jl's README and inputs;
* ``raw/etraj_maps.npz``: the eTraj.jl maps the archive holds, reduced for the live comparison of
  record ``photoelectron_orbits_etraj``: ctmc3d/base as dP/dE dOmega on the cells of PB-5's comparison (E 0-0.85 a.u. in
  85 cells, cos(theta) from eTraj.jl's x in 40) and scts2d/base and /half as their 2D momentum spectra, with each file's
  SHA-256 and eTraj.jl's parameter text (``python docs/long_runs/2026-10-22_tdcis_uppe_orbits/extract.py --etraj <archive>`` writes this file alone);
* beside raw/: ``summary_phase_b.json``, ``summary_phase_b_merge15890669.json``, the report and the task costs.

Usage: ``python docs/long_runs/2026-10-22_tdcis_uppe_orbits/extract.py <ultrafastQ_phaseB_results.zip>``, or without an
argument: the deposit ``long-runs-2026-10-22-tdcis-uppe-orbits`` (the archive itself, byte for byte) is fetched and verified by
``ultrafastq.data.fetch``; a directory of those members works as the archive does.
"""
import io
import json
import os
import sys
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")
RAW = os.path.join(OUT, "raw")
PREFIX = "ultrafastQ_phaseB/"
ARCHIVE = "ultrafastQ_phaseB_results.zip"
SMALL = 2000                                             # arrays up to this many elements are kept as they are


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
        elif v.dtype.kind in "US" and v.size <= SMALL:
            out[k] = [str(s) for s in v.ravel()]
    return out


class _Returned:
    """The compact archive, given or in the directory of the deposit (``long-runs-2026-10-22-tdcis-uppe-orbits``, which
    holds the archive itself)."""

    def __init__(self, path: str):
        if os.path.isdir(path):
            path = os.path.join(path, ARCHIVE)
        self.zf = zipfile.ZipFile(path)

    def names(self) -> list:
        return [n[len(PREFIX):] for n in self.zf.namelist() if n.startswith(PREFIX) and not n.endswith("/")]

    def read(self, name: str) -> bytes:
        return self.zf.read(PREFIX + name)


def _keep(fam: str, stem: str, z: dict, a: dict) -> None:
    """The arrays of one run that the extract keeps (see the module docstring)."""
    for k, v in z.items():
        v = np.asarray(v)
        if v.ndim == 0 or v.dtype.kind in "US":
            continue
        if fam == "pb2" and k == "ch_dPdEdOmega":
            ct = np.asarray(z["cos_theta"], float)
            a[f"{stem}__ch_axis"] = np.stack([v[:, :, int(np.argmax(ct))], v[:, :, int(np.argmin(ct))]], axis=-1).astype(np.float32)
        elif fam == "pb7" and k in ("D", "axis") and "axis" in z and np.asarray(z["axis"]).shape == v.shape:
            ax = np.asarray(z["axis"], float)
            odd = np.isclose(ax, np.round(ax)) & (np.round(ax) % 2 == 1)
            a[f"{stem}__{k}_odd"] = v[odd]
        elif fam == "pb8" and k in ("current", "dipole_parallel", "dipole_perpendicular", "t") and (k != "t" or "current" in z
                                                                                                  or "dipole_parallel" in z):
            a[f"{stem}__{k}"] = v.astype(np.float64 if k == "t" else np.float32)
        elif v.size <= SMALL:
            a[f"{stem}__{k}"] = v


#: PB-5's comparison cells (families/pb5.py of the bundle: CELL_E, CELL_C)
ETRAJ_CELL_E = np.linspace(0.0, 0.85, 86)
ETRAJ_CELL_C = np.linspace(-1.0, 1.0, 41)


def etraj_maps(path: str) -> None:
    """``raw/etraj_maps.npz`` from the eTraj.jl outputs in the archive (read with external_outputs.read_etraj, which
    only reads arrays and strings from the HDF5 files; each file is written to a fresh temporary directory first)."""
    import hashlib
    import tempfile
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
    from ultrafastq.benchmarks.independent.external_outputs import etraj_to_tsurff_map, read_etraj
    src = _Returned(path)
    a, meta = {}, {}
    for mode, grid in (("ctmc3d", "base"), ("scts2d", "base"), ("scts2d", "half")):
        name = f"results_phase_b/external/etraj/{mode}/{grid}.h5"
        blob = src.read(name)
        with tempfile.TemporaryDirectory() as tmp:
            f = os.path.join(tmp, f"{mode}_{grid}.h5")
            with open(f, "wb") as fh:
                fh.write(blob)
            run = read_etraj(f)
        key = f"{mode}_{grid}"
        meta[key] = {"file": name, "sha256": hashlib.sha256(blob).hexdigest(), "version": run["version"],
                     "dimension": run["dimension"], "n": int(next(iter(run["axes"].values())).size),
                     "p_max": float(next(iter(run["axes"].values()))[-1]), "params_text": run["params_text"],
                     "ion_prob": run["ion_prob"], "num_effective_traj": run["num_effective_traj"]}
        if run["dimension"] == 3:
            mp = etraj_to_tsurff_map(run, ETRAJ_CELL_E, ETRAJ_CELL_C, field_axis="x")
            a[f"{key}__dPdE_dOmega"] = mp["dPdE_dOmega"]
            a[f"{key}__energy_edges"], a[f"{key}__cos_edges"] = ETRAJ_CELL_E, ETRAJ_CELL_C
        else:
            a[f"{key}__momentum_spec"] = np.asarray(run["momentum_spec"], float)
            a[f"{key}__axis"] = np.asarray(run["axes"]["px"], float)
        print(key, meta[key]["sha256"][:12], run["dimension"], meta[key]["n"])
    a["__meta__"] = np.asarray(json.dumps(meta, sort_keys=True))
    np.savez_compressed(os.path.join(RAW, "etraj_maps.npz"), **a)
    print("etraj_maps.npz", os.path.getsize(os.path.join(RAW, "etraj_maps.npz")))


def main(path: str) -> None:
    os.makedirs(RAW, exist_ok=True)
    src = _Returned(path)
    names = src.names()
    for fam in ("pb1", "pb2", "pb3", "pb7", "pb8"):
        a, meta = {}, {}
        for n in sorted(x for x in names if x.startswith(f"results_phase_b/{fam}/") and x.count("/") == 2):
            stem = n.split("/")[2]
            if n.endswith(".npz"):
                z = _npz(src.read(n))
                stem = stem.removesuffix(".npz")
                meta[stem] = _scalar_meta(z)
                _keep(fam, stem, z, a)
            elif n.endswith(".json"):
                meta[stem] = json.loads(src.read(n))
        a["__meta__"] = np.asarray(json.dumps(meta, sort_keys=True))
        np.savez_compressed(os.path.join(RAW, f"{fam}.npz"), **a)
        print(fam, len(meta), "runs")
    ext: dict = {}
    for n in sorted(names):
        if (n.startswith("results_phase_b/external_held/rmt/") and n.endswith(("run_meta.json", "README.md"))) \
                or n in ("external_build/rmt/rmt_weak_check.json",) \
                or (n.startswith("results_phase_b/external/luna/") and n.endswith("luna_run.json")) \
                or n in ("external_build/luna/versions.txt", "external_build/etraj/README_etraj.md") \
                or (n.startswith("external_build/etraj/inputs/") and n.endswith(".toml")):
            blob = src.read(n)
            ext[n] = json.loads(blob) if n.endswith(".json") else blob.decode("utf-8", "replace")
    with open(os.path.join(RAW, "external.json"), "w") as f:
        json.dump(ext, f, indent=1, sort_keys=True)
    print("external:", len(ext), "files")
    with open(os.path.join(OUT, "summary_phase_b.json"), "w") as f:
        json.dump(json.loads(src.read("summary_phase_b.json")), f, indent=1, sort_keys=True)
    with open(os.path.join(OUT, "summary_phase_b_merge15890669.json"), "w") as f:
        json.dump(json.loads(src.read("summary_phase_b.json.merge15890669")), f, indent=1, sort_keys=True)
    with open(os.path.join(OUT, "cluster_results_phase_b.md"), "w") as f:
        f.write(src.read("report_phase_b.md").decode("utf-8"))
    for n in ("task_costs_phase_b_measured.tsv", "core_hours_phase_b.tsv"):
        with open(os.path.join(OUT, n), "w") as f:
            f.write(src.read(n).decode("utf-8"))
    etraj_maps(path)
    for f in sorted(os.listdir(RAW)):
        print(f, os.path.getsize(os.path.join(RAW, f)))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--etraj":
        etraj_maps(sys.argv[2])
    elif len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
        from ultrafastq.data import fetch
        main(str(fetch("long-runs-2026-10-22-tdcis-uppe-orbits")))
