"""The converged-plateau runs: the raw extracts kept in the repository
(docs/long_runs/2026-10-22_converged_plateau/data/raw/), from the returned runs.

The operator delivered the supplement on 2026-10-22 (Princeton Della, library 2.22.0, 291 tasks, 796 core-h): S1-S8 and
the 400-sample bunching runs merged with it. The archive ``ultrafastQ_round10_supp_results.zip`` holds
``results_round10_supp.tar.xz`` (every ``.npz`` and ``.json`` output and S6's command outputs, without the surface
records of S1, which stay on the cluster), the merge ``summary_round10_supp.json`` (with S7's Qprop runs and the
400-sample bunching runs) and the one before the Qprop runs were read, the report, the measured task costs and the task
lists. This script reads them without running any code of the archive and keeps what
docs/long_runs/2026-10-22_converged_plateau/analysis.py re-analyses and what the papers show:

* ``s1.npz``: the axis spectra (the two extreme angles of tSURFF's grid) of the five hydrogen shots, assembled from
  their chunks in energy order, with each shot's propagation numbers;
* ``s2.npz``, ``s8.npz``: the angle-integrated (float32) and axis spectra of argon's runs (the two extreme angles,
  float64: the merge's measures read them), with each run's numbers;
* ``s3.npz``: the dipole accelerations of xenon's replica 2 (2 a0 + 4 a1 of the closed 5p shell, float32), in the
  format of the headroom and replica runs' ``r9_2.npz``;
* ``s7.npz``: the dipoles and accelerations of S7's three native runs (float32);
* ``s4.json``, ``s5.json``: the outputs of S4 and S5 (small);
* ``commands.json``: S6: level 2's report without its lists of read files, the workflows' outputs and logs, the
  container's build, version and smoke outputs;
* beside raw/: ``summary_round10_supp.json``, ``summary_round10_supp_without_qprop.json``, the report,
  ``task_costs_round10_supp_measured.tsv`` and ``s1_records.json``.

Usage: ``python docs/long_runs/2026-10-22_converged_plateau/extract.py <ultrafastQ_round10_supp_results.zip>``, or
without an argument: the deposit ``long-runs-2026-10-22-converged-plateau`` (the members this script reads, byte for byte, under
their plain file names) is fetched and verified by ``ultrafastq.data.fetch``; a directory of those members works as the
archive does.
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
PREFIX = "ultrafastQ_round10_supp_results/"
MEMBERS = ("results_round10_supp.tar.xz", "summary_round10_supp.json", "summary_round10_supp_without_qprop.json",
           "cluster_results_ultrafastQ_round10_supp.md", "task_costs_round10_supp_measured.tsv", "tasks/s1_records.json")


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


class _Returned:
    """The returned archive (the zip) or the directory of the deposit, which holds the members this script reads under
    their plain file names (``long-runs-2026-10-22-converged-plateau``)."""

    def __init__(self, path: str):
        self.dir = path if os.path.isdir(path) else None
        self.zf = None if self.dir else zipfile.ZipFile(path)

    def read(self, name: str) -> bytes:
        if self.dir:
            with open(os.path.join(self.dir, name.split("/")[-1]), "rb") as f:
                return f.read()
        return self.zf.read(PREFIX + name)


def _s1(files: dict) -> None:
    """The five shots: chunks in energy order (their ``idx``), the two angles of the axis, and prop.json."""
    a, meta = {}, {}
    shots = sorted({n.split("/")[2] for n in files if n.count("/") == 3 and n.split("/")[1] == "s1"})
    for shot in shots:
        mine = {n.split("/")[3]: b for n, b in files.items() if n.startswith(f"results_round10_supp/s1/{shot}/")}
        cs = [_npz(b) for k, b in sorted(mine.items()) if k.startswith("chunk_") and k.endswith(".npz")]
        n = int(cs[0]["n_chunks"])
        if len(cs) != n:
            raise ValueError(f"{shot}: {len(cs)} of {n} chunks")
        idx = np.concatenate([c["idx"] for c in cs])
        o = np.argsort(idx)
        if not np.array_equal(idx[o], np.arange(idx.size)):
            raise ValueError(f"{shot}: the chunks do not tile the energies")
        E = np.concatenate([c["energies"] for c in cs])[o]
        S = np.concatenate([c["dPdEdOmega"] for c in cs])[o]
        a[f"{shot}__energies"] = E
        a[f"{shot}__axis_two_angles"] = S                    # (n, 2): the two extreme angles of the grid
        prop = json.loads(mine["prop.json"]) if "prop.json" in mine else {}
        m0 = _scalar_meta(cs[0])
        meta[shot] = _jsonable({"prop": prop, "chunks": n, "time_strides": sorted({int(c["time_stride"]) for c in cs}),
                                "angles": (m0.get("meta") or {}).get("angles"), "e_top": m0.get("e_top"),
                                "library": m0.get("library"), "seconds_axis": float(sum(float(c["seconds"]) for c in cs))})
    a["__meta__"] = np.asarray(json.dumps(meta, sort_keys=True))
    np.savez_compressed(os.path.join(RAW, "s1.npz"), **a)


def _spectra(files: dict, fam: str) -> None:
    """Argon's runs: dP/dE and the axis (the two extreme angles), float32, with the scalars of each run."""
    a, meta = {}, {}
    for name, blob in sorted(files.items()):
        parts = name.split("/")
        if len(parts) != 3 or parts[1] != fam or not name.endswith(".npz"):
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
    np.savez_compressed(os.path.join(RAW, f"{fam}.npz"), **a)


def _s3(files: dict) -> None:
    """Xenon's replica 2 in the headroom and replica runs' format (``r9_2.npz``): 2 a0 + 4 a1 per shot, float32, t
    uniform from 0."""
    runs = {name.split("/")[2]: json.loads(b) for name, b in files.items() if name.startswith("results_round10_supp/s3/")
            and name.endswith(".json")}
    a, meta, groups = {}, {}, {}
    for name, d in sorted(runs.items()):
        stem = name.removesuffix(".json")
        meta[stem] = _jsonable({**{k: v for k, v in d.items() if isinstance(v, (int, float, str, bool)) or v is None},
                                "grid": d.get("grid"), "args": d.get("args")})
        groups.setdefault(stem[:-3], {})[stem[-2:]] = d
    for key, g in sorted(groups.items()):
        if set(g) != {"m0", "m1"}:
            raise ValueError(f"{key}: channels {sorted(g)}")
        t0, t1 = (np.asarray(g[m]["t"], float) for m in ("m0", "m1"))
        if t0.size != t1.size or not np.allclose(t0, t1, rtol=0, atol=1e-9):
            raise ValueError(f"{key}: the two channels have different time grids")
        acc = 2 * np.asarray(g["m0"]["acceleration"], float) + 4 * np.asarray(g["m1"]["acceleration"], float)
        a[f"{key}__dt"] = np.array(t0[1] - t0[0])
        a[f"{key}__n"] = np.array(t0.size)
        a[f"{key}__acceleration"] = acc.astype(np.float32)
    a["__meta__"] = np.asarray(json.dumps(meta, sort_keys=True))
    np.savez_compressed(os.path.join(RAW, "s3.npz"), **a)


def _s7(files: dict) -> None:
    a, meta = {}, {}
    for name, blob in sorted(files.items()):
        parts = name.split("/")
        if len(parts) != 3 or parts[1] != "s7" or not name.endswith(".npz"):
            continue
        z = _npz(blob)
        stem = parts[2].removesuffix(".npz")
        a[f"{stem}__t"] = np.asarray(z["t"], float)
        for k in ("dipole", "acceleration", "norm"):
            if k in z:
                a[f"{stem}__{k}"] = np.asarray(z[k], float).astype(np.float32)
        meta[stem] = _scalar_meta(z)
    a["__meta__"] = np.asarray(json.dumps(meta, sort_keys=True))
    np.savez_compressed(os.path.join(RAW, "s7.npz"), **a)


def _small(files: dict, fam: str) -> dict:
    return {name.split("/")[2].removesuffix(".json"): json.loads(b) for name, b in sorted(files.items())
            if name.count("/") == 2 and name.split("/")[1] == fam and name.endswith(".json")}


def _commands(files: dict) -> dict:
    """Level 2's report (its steps without the lists of files read), the logs' last lines, the workflows' outputs, the
    container's logs."""
    c = {}
    for name, blob in sorted(files.items()):
        if not name.startswith("results_round10_supp/commands/"):
            continue
        rel = name.split("commands/", 1)[1]
        if rel == "level2/level2_supp.json":
            d = json.loads(blob)
            for st in d.get("steps", {}).values():
                if isinstance(st, dict):
                    st.pop("reads", None)
            c[rel] = d
        elif rel.endswith((".json",)) and rel.startswith(("clamp_supp/", "traj_supp/", "level2/reproduce_runs")):
            c[rel] = json.loads(blob)
        elif rel.startswith("level2/rule_logs/") and rel.endswith(".log"):
            c[rel] = blob.decode("utf-8", "replace").splitlines()[-25:]
        elif rel.endswith((".log", ".out", ".stderr")):
            c[rel] = blob.decode("utf-8", "replace").splitlines()[-60:]
        elif rel.endswith((".txt", ".md", ".sha256")):
            c[rel] = blob.decode("utf-8", "replace")
    return c


def main(path: str) -> None:
    os.makedirs(RAW, exist_ok=True)
    src = _Returned(path)
    res = _tar_members(src.read("results_round10_supp.tar.xz"))
    counts: dict = {}
    for name in res:
        parts = name.split("/")
        if len(parts) >= 3 and parts[0] == "results_round10_supp" and parts[1] != "commands":
            counts[parts[1]] = counts.get(parts[1], 0) + 1
    print("outputs:", dict(sorted(counts.items())))
    _s1(res)
    _spectra(res, "s2")
    _spectra(res, "s8")
    _s3(res)
    _s7(res)
    for fam in ("s4", "s5"):
        with open(os.path.join(RAW, f"{fam}.json"), "w") as f:
            json.dump(_jsonable(_small(res, fam)), f, indent=None, sort_keys=True)
    with open(os.path.join(RAW, "commands.json"), "w") as f:
        json.dump(_commands(res), f, indent=None, sort_keys=True)
    for name in ("summary_round10_supp.json", "summary_round10_supp_without_qprop.json", "tasks/s1_records.json"):
        with open(os.path.join(OUT, os.path.basename(name)), "w") as f:
            json.dump(json.loads(src.read(name)), f, indent=1, sort_keys=True)
    with open(os.path.join(OUT, "cluster_results_round10_supp.md"), "w") as f:
        f.write(src.read("cluster_results_ultrafastQ_round10_supp.md").decode("utf-8"))
    with open(os.path.join(OUT, "task_costs_round10_supp_measured.tsv"), "w") as f:
        f.write(src.read("task_costs_round10_supp_measured.tsv").decode("utf-8"))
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
        main(str(fetch("long-runs-2026-10-22-converged-plateau")))
