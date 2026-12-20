"""The headroom and replica runs: the raw extracts kept in the repository
(docs/long_runs/2026-10-15_headroom_replicas/data/raw/), from the returned runs.

The operator returned every result file of the headroom and replica runs (1,198 JSON files of the headroom and replica
runs to R9-8 and R8-7 to R8-9) packed losslessly as ``results_round9_packed/<family>.npz`` with
``<family>_skeleton.json`` (the JSON structure with every long list replaced by ``{"__npz__": key, "dtype": ...}``),
inside ``results_round9_packed.tar.xz`` of the returned archive ``ultrafastQ_round9_results.zip``, with the merge
``summary_round9.json``, the report, the calibration map of the headroom and replica runs and the outputs of the
commands of the photoelectron and bunching runs to R8-13 (``results_round9_commands.tar.xz``). This script reads them
without running any code of the archive (the skeletons are filled here) and keeps what
docs/long_runs/2026-10-15_headroom_replicas/analysis.py re-analyses:

* ``r8_7.npz``, ``r9_1.npz``, ``r9_8.npz``: the spectra (log10 in float16) with every run's numbers (intensity, weight,
  node, replica, output sampling, the merge's end and its flag, depletion, ionization);
* ``r9_2.npz``, ``r9_6.npz``: the dipole accelerations of the closed shell, 2 a0 + 4 a1 from the two channels of every
  shot (float32; t uniform from 0, its step stored), each channel's ground population and ionization;
* ``r9_7.npz``: the dipoles and accelerations of the three runs at 480 samples per cycle;
* ``r9_3.json``, ``r9_4.json``, ``r9_5.json``, ``r8_8.json``, ``r8_9.json``: the small results whole;
* ``commands.json``: R8-9's ATI result, R8-10's build logs (their last lines), R8-11's reproduction report, R8-12's
  ingest report and accounting, R8-13's timings;
* the merge ``summary_round9.json`` and the map ``ar_1600nm_13c_ppt_p_3d.json`` beside raw/ (docs/long_runs/2026-10-15_headroom_replicas/data/).

Usage: ``python docs/long_runs/2026-10-15_headroom_replicas/extract.py <ultrafastQ_round9_results.zip or a directory of
its members>``, or without an argument: the deposit ``long-runs-2026-10-15-headroom-replicas`` (the members this script reads, byte for
byte) is fetched and verified by ``ultrafastq.data.fetch``.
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
PREFIX = "ultrafastQ_round9_results/"
SPECTRA = {"r8_7", "r9_1", "r9_8"}
SERIES = {"r9_2", "r9_6"}
SMALL = {"r9_3", "r9_4", "r9_5", "r8_8", "r8_9"}


def _member(src, name: str) -> bytes:
    return src.read(name)

class _Returned:
    """The returned archive (the zip) or the directory of the deposit, which holds the members this script reads under
    their plain file names (``long-runs-2026-10-15-headroom-replicas``)."""

    def __init__(self, path: str):
        self.dir = path if os.path.isdir(path) else None
        self.zf = None if self.dir else zipfile.ZipFile(path)

    def read(self, name: str) -> bytes:
        if self.dir:
            with open(os.path.join(self.dir, name.split("/")[-1]), "rb") as f:
                return f.read()
        return self.zf.read(PREFIX + name)



def _tar_members(blob: bytes) -> dict:
    """The regular files of a .tar.xz held in memory (no extraction to disk, no links followed)."""
    out = {}
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:xz") as tf:
        for m in tf.getmembers():
            if m.isfile():
                out[m.name] = tf.extractfile(m).read()
    return out


def _families(packed: dict) -> dict:
    """{family: {file name: JSON object}} from the packed members (``results_round9_packed/<family>(.npz|_skeleton.json)``)."""
    fams = {}
    for name in packed:
        base = os.path.basename(name)
        if base.endswith("_skeleton.json"):
            fams[base[: -len("_skeleton.json")]] = name
    out = {}
    for fam, sk in sorted(fams.items()):
        npz = sk[: -len("_skeleton.json")] + ".npz"
        with np.load(io.BytesIO(packed[npz]), allow_pickle=False) as z:
            arr = {k: z[k] for k in z.files}

        def walk(o, arr=arr):
            if isinstance(o, dict):
                if "__npz__" in o:
                    return arr[o["__npz__"]].astype(o["dtype"])
                return {k: walk(v) for k, v in o.items()}
            if isinstance(o, list):
                return [walk(v) for v in o]
            return o
        out[fam] = {os.path.basename(k): walk(v) for k, v in json.loads(packed[sk]).items()}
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


def _scalars(d: dict) -> dict:
    return {k: v for k, v in d.items() if isinstance(v, (int, float, bool, str)) or v is None}


def _axis(h: np.ndarray) -> np.ndarray:
    """A uniform axis as (first, step, count); any other as itself (float64)."""
    d = np.diff(h)
    if h.size > 2 and np.allclose(d, d[0], rtol=0, atol=1e-9 * max(1.0, abs(float(h[-1])))):
        return np.array([h[0], d[0], h.size], float)
    return np.asarray(h, float)


def _save_spectra(path: str, runs: dict) -> None:
    """Spectra as log10 in float16 (a resolution of 0.004 decades, 0.04 dB, finer than any end measure reads), their
    axes as (first, step, count), every run's numbers in ``__meta__``."""
    a, meta = {}, {}
    for name, d in sorted(runs.items()):
        stem = name.removesuffix(".json")
        S = np.asarray(d["spectrum"], float)
        a[f"{stem}__log10_spectrum"] = np.log10(np.maximum(S, 1e-300)).astype(np.float16)
        a[f"{stem}__harmonics_axis"] = _axis(np.asarray(d["harmonics"], float))
        meta[stem] = _jsonable({**_scalars(d), "grid": d.get("grid"), "args": d.get("args")})
    a["__meta__"] = np.asarray(json.dumps(meta, sort_keys=True))
    np.savez_compressed(path, **a)


def _save_series(path: str, runs: dict, arrays: tuple, combine: bool) -> None:
    """Time series in float32 (t uniform from 0: its step and count stored).  ``combine``: the closed p shell's two
    channels of one shot (``..._m0`` and ``..._m1``, the same time grid) become one record, acceleration 2 a0 + 4 a1
    (the electron count of TDSEAtom3D(shell="closed")); each channel's numbers stay in ``__meta__``."""
    a, meta = {}, {}
    groups: dict = {}
    for name, d in sorted(runs.items()):
        stem = name.removesuffix(".json")
        meta[stem] = _jsonable({**_scalars(d), "grid": d.get("grid"), "args": d.get("args")})
        key = stem[:-3] if (combine and stem[-3:] in ("_m0", "_m1")) else stem
        groups.setdefault(key, {})[stem[-2:] if key != stem else ""] = d
    for key, g in sorted(groups.items()):
        if combine and set(g) == {"m0", "m1"}:
            t0, t1 = (np.asarray(g[m]["t"], float) for m in ("m0", "m1"))
            if t0.size != t1.size or not np.allclose(t0, t1, rtol=0, atol=1e-9):
                raise ValueError(f"{key}: the two channels have different time grids")
            parts = {k: 2 * np.asarray(g["m0"][k], float) + 4 * np.asarray(g["m1"][k], float) for k in arrays}
            t = t0
        else:
            d = next(iter(g.values()))
            parts = {k: np.asarray(d[k], float) for k in arrays if d.get(k) is not None}
            t = np.asarray(d["t"], float)
        a[f"{key}__dt"] = np.array(t[1] - t[0])
        a[f"{key}__n"] = np.array(t.size)
        for k, v in parts.items():
            a[f"{key}__{k}"] = v.astype(np.float32)
    a["__meta__"] = np.asarray(json.dumps(meta, sort_keys=True))
    np.savez_compressed(path, **a)


def main(path: str) -> None:
    os.makedirs(RAW, exist_ok=True)
    zf = _Returned(path)
    packed = _tar_members(_member(zf, "results_round9_packed.tar.xz"))
    cmds = _tar_members(_member(zf, "results_round9_commands.tar.xz"))
    summary = json.loads(_member(zf, "summary_round9.json"))
    report = _member(zf, "cluster_results_ultrafastQ_round9.md").decode("utf-8")
    mp = json.loads(_member(zf, "maps/ar_1600nm_13c_ppt_p_3d.json"))
    costs = _member(zf, "task_costs_round9_measured.tsv").decode("utf-8")
    fams = _families(packed)
    n = sum(len(v) for v in fams.values())
    assert n == 1198, f"{n} result files (the report counts 1,198)"
    for fam in sorted(SPECTRA):
        _save_spectra(os.path.join(RAW, f"{fam}.npz"), fams[fam])
    for fam in sorted(SERIES):
        _save_series(os.path.join(RAW, f"{fam}.npz"), fams[fam], ("acceleration",), True)
    _save_series(os.path.join(RAW, "r9_7.npz"), fams["r9_7"], ("dipole", "acceleration"), False)
    for fam in sorted(SMALL):
        with open(os.path.join(RAW, f"{fam}.json"), "w") as f:
            json.dump(_jsonable(fams[fam]), f, indent=None, sort_keys=True)
    c = {}
    for name, blob in sorted(cmds.items()):
        rel = name.split("commands/", 1)[-1]
        if rel.startswith(("r8_9_ati/r8_9_ati_result.json", "r8_11/reproduction-report.json", "r8_11/level2.json")) \
                or (rel.startswith("r8_13/") and rel.endswith(".json")):
            c[rel] = json.loads(blob)
        elif rel.startswith("r8_10/") and rel.endswith(".log"):
            c[rel] = blob.decode("utf-8", "replace").splitlines()[-40:]
        elif rel.startswith("r8_12/") and rel.endswith((".md", ".txt", ".psv")):
            c[rel] = blob.decode("utf-8", "replace")
        elif rel.startswith("r8_11/rules/") and rel.endswith(".log"):
            c[rel] = blob.decode("utf-8", "replace").splitlines()[-25:]
    with open(os.path.join(RAW, "commands.json"), "w") as f:
        json.dump(c, f, indent=None, sort_keys=True)
    with open(os.path.join(OUT, "summary_round9.json"), "w") as f:
        json.dump(summary, f, indent=1, sort_keys=True)
    with open(os.path.join(OUT, "cluster_results_round9.md"), "w") as f:
        f.write(report)
    with open(os.path.join(OUT, "ar_1600nm_13c_ppt_p_3d.json"), "w") as f:
        json.dump(mp, f, indent=1, sort_keys=True)
    with open(os.path.join(OUT, "task_costs_round9_measured.tsv"), "w") as f:
        f.write(costs)
    for f in sorted(os.listdir(RAW)):
        print(f, os.path.getsize(os.path.join(RAW, f)))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
        from ultrafastq.data import fetch
        main(str(fetch("long-runs-2026-10-15-headroom-replicas")))
