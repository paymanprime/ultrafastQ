"""The independent-code runs: the extracts kept in the repository (docs/long_runs/2026-11-03_independent_codes/data/),
from the returned runs.

The operator returned the independent-code runs on 2026-11-03 (Princeton Della, ultrafastq 2.25.0; 573 task lines and
the runs of
the independent codes; 415.4 core-h).  The compact archive ``ultrafastQ_phase_c_results.zip`` holds the merge
``summary_phase_c.json``, the report, the measured task costs, ``results_phase_c.tar.gz`` (every output of the nine
families, the TDDFT stage logs and PC-8's files), ``logs.tar.gz`` (the array logs) and the independent codes' run
directories, inputs, build logs and wrappers (``external_build/independent_codes_runs_and_builds.tar.gz``, without the
codes' sources and binaries).  This script reads the archive and its tar members in memory, without running any of its
code or writing any of its paths, and keeps:

* ``raw/pc1.npz``: PC-1's eight library runs (He at l_max 4 and 8; N2 and CO at 12, 16 and 20): the dipole (float64),
  the norm (float32, with its last value in float64), the hole populations at every tenth step (float32) and at the
  end, the scalars (energies, dimensions, timings); the time axis as its first value, step and length; the field of
  each system once (float64);
* ``raw/pc2.json``: PC-2's library runs (TDCIS and the 3D SAE of neon and argon: kick and pulse) and the six TDDFT lines
  as they failed: each line's status, the inputs the runners wrote, run_meta.json and the tails of the codes' logs;
* ``raw/pc3.json``, ``raw/pc5.json``, ``raw/pc6.json``, ``raw/pc9.json``: the outputs of PC-3 (nine runs, with their
  momentum series), PC-5 (384 direct and 112 design nodes, without their repeated arguments), PC-6 (nine chains) and
  PC-9 (the Hessian and the 22 EOM-CCSD runs) as they were written;
* ``raw/pc4.npz``: PC-4's four TD-CASSCF runs (times, field, dipole, norm, occupations, the orthonormality defect);
* ``raw/pc7.npz``: PC-7's 24 runs: the fluxes, their errors, g2 and the exact cascade; the slice-averaged upper
  population and its last row; the photon numbers per trajectory as their mean, standard deviation and a 64-bin
  histogram; the linker runs' spectra and frequency grids;
* ``raw/pc8.json``: PC-8's status file and the pulse's parameters (``fields.json``; ``EField.inp`` by its SHA-256 and
  size, since ``phase_c_workers.pc8_field`` writes it again);
* ``raw/external.json``: the independent codes as the operator built them: tRecX (commit, hashes, the build's tail,
  the operator's notes, the data request, the haCC inputs and their batch script, the pulse check's inputs and logs),
  Octopus and SALMON (build scripts, logs' tails, sources' hashes, the TDDFT line script and the smoke runs' tails);
* ``raw/trecx_pulse_check_laser.txt``: tRecX's ``Laser`` file of the pulse check (the library's haCC pulse on tRecX's
  one-dimensional tutorial system), every fourth row with the header, for the reader of tRecX's field
  (``external_outputs.trecx_laser_field``);
* beside raw/: ``summary_phase_c.json``, the report (``cluster_results_phase_c.md``), ``task_costs_phase_c_measured.tsv``,
  ``sacct_phase_c_jobs.txt``, ``commands_phase_c.log``, ``tasks.json`` (the task lists by name and line count, the held
  and relabelled PC-9 lines in full) and ``outputs.json`` (the outputs per family).

Usage: ``python docs/long_runs/2026-11-03_independent_codes/extract.py <ultrafastQ_phase_c_results.zip>``, or without an argument: the deposit
``long-runs-2026-11-03-independent-codes`` (the archive itself, byte for byte) is fetched and verified by ``ultrafastq.data.fetch``.
"""
import hashlib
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
PREFIX = "ultrafastQ_phase_c_results/"
ARCHIVE = "ultrafastQ_phase_c_results.zip"
TAIL = 25                                                # lines kept of a log's end


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return o


class _Returned:
    """The archive (given, or the deposit's directory holding it) and the members of its three tar files."""

    def __init__(self, path: str):
        if os.path.isdir(path):
            path = os.path.join(path, ARCHIVE)
        self.zf = zipfile.ZipFile(path)
        self.tars = {}
        for name in ("results_phase_c.tar.gz", "logs.tar.gz", "external_build/independent_codes_runs_and_builds.tar.gz"):
            tf = tarfile.open(fileobj=io.BytesIO(self.zf.read(PREFIX + name)), mode="r:gz")
            self.tars[name] = {m.name.lstrip("./"): (tf, m) for m in tf.getmembers() if m.isfile()}

    def names(self) -> list:
        return [n[len(PREFIX):] for n in self.zf.namelist() if n.startswith(PREFIX) and not n.endswith("/")]

    def read(self, name: str) -> bytes:
        return self.zf.read(PREFIX + name)

    def text(self, name: str) -> str:
        return self.read(name).decode("utf-8", "replace")

    def members(self, tar: str) -> list:
        return sorted(self.tars[tar])

    def member(self, tar: str, name: str) -> bytes:
        tf, m = self.tars[tar][name]
        return tf.extractfile(m).read()


RES, LOGS, EXT = "results_phase_c.tar.gz", "logs.tar.gz", "external_build/independent_codes_runs_and_builds.tar.gz"


def _npz(blob: bytes) -> dict:
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _tail(blob: bytes, n: int = TAIL) -> list:
    return blob.decode("utf-8", "replace").splitlines()[-n:]


def _scalars(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        a = np.asarray(v)
        if a.ndim == 0:
            x = a.item()
            if k == "args":
                x = json.loads(x)
            out[k] = x
    return out


def _axis(t: np.ndarray) -> list:
    t = np.asarray(t, float)
    dt = float(t[1] - t[0])
    if not np.allclose(np.diff(t), dt, rtol=1e-9, atol=1e-12):
        raise ValueError("a non-uniform time axis")
    return [float(t[0]), dt, int(t.size)]


def _family(src: _Returned, fam: str) -> list:
    return [n for n in src.members(RES) if n.startswith(f"results_phase_c/{fam}/")]


def _pc1(src: _Returned) -> None:
    arrays, meta = {}, {}
    for n in _family(src, "pc1"):
        if not n.endswith(".npz"):
            continue
        key = os.path.basename(n)[:-4]                                     # library_<sys>_l<L>
        z = _npz(src.member(RES, n))
        system = key.split("_")[1]
        arrays[f"{key}/dipole"] = np.asarray(z["dipole"], float)
        arrays[f"{key}/norm"] = np.asarray(z["norm"], np.float32)
        hp = np.asarray(z["hole_populations"], float)
        arrays[f"{key}/hole_populations_every10"] = hp[::10].astype(np.float32)
        arrays[f"{key}/koopmans"] = np.asarray(z["koopmans"], float)
        arrays[f"{key}/holes"] = np.asarray(z["holes"])
        if f"field/{system}" not in arrays:
            arrays[f"field/{system}"] = np.asarray(z["field"], float)
            arrays[f"t_axis/{system}"] = np.asarray(_axis(z["t"]), float)
        elif not np.array_equal(arrays[f"field/{system}"], np.asarray(z["field"], float)):
            raise ValueError(f"{key}: the field differs from the system's other runs")
        m = _scalars(z)
        m.update(norm_last=float(z["norm"][-1]), norm_max=float(np.max(z["norm"])), hole_populations_last=hp[-1].tolist(),
                 t_axis=_axis(z["t"]))
        meta[key] = m
    arrays["meta"] = np.asarray(json.dumps(_jsonable(meta), sort_keys=True))
    np.savez_compressed(os.path.join(RAW, "pc1.npz"), **arrays)


def _pc2(src: _Returned) -> None:
    out = {"library": {}, "tddft": {}}
    for n in _family(src, "pc2"):
        rel = n[len("results_phase_c/pc2/"):]
        blob = src.member(RES, n)
        if rel.startswith("library_") and rel.endswith(".json"):
            out["library"][rel[len("library_"):-5]] = json.loads(blob)
        elif rel.startswith("tddft/"):
            sub = rel[len("tddft/"):]
            if sub.endswith(".json") and "/" not in sub:
                out["tddft"].setdefault("lines", {})[sub[:-5]] = json.loads(blob)
            elif sub.endswith("run_meta.json"):
                out["tddft"].setdefault("run_meta", {})[sub] = json.loads(blob)
            elif sub.endswith((".log", "parser.log")):
                out["tddft"].setdefault("logs", {})[sub] = _tail(blob)
            elif os.path.basename(sub).startswith(("inp", "oct-status")) or sub.endswith(".inp"):
                out["tddft"].setdefault("inputs", {})[sub] = blob.decode("utf-8", "replace")
    with open(os.path.join(RAW, "pc2.json"), "w") as f:
        json.dump(_jsonable(out), f, sort_keys=True)


def _jsons(src: _Returned, fam: str, drop=()) -> dict:
    out = {}
    for n in _family(src, fam):
        if n.endswith(".json"):
            d = json.loads(src.member(RES, n))
            for k in drop:
                d.pop(k, None)
            out[os.path.basename(n)[:-5]] = d
    return out


def _pc4(src: _Returned) -> None:
    arrays, meta = {}, {}
    for n in _family(src, "pc4"):
        if n.endswith(".npz"):
            key = os.path.basename(n)[:-4]
            z = _npz(src.member(RES, n))
            for k in ("t", "field", "dipole", "norm", "occupations", "defect"):
                arrays[f"{key}/{k}"] = np.asarray(z[k], float)
            meta[key] = _scalars(z)
    arrays["meta"] = np.asarray(json.dumps(_jsonable(meta), sort_keys=True))
    np.savez_compressed(os.path.join(RAW, "pc4.npz"), **arrays)


def _pc7(src: _Returned) -> None:
    arrays, meta = {}, {}
    for n in _family(src, "pc7"):
        if not n.endswith(".npz"):
            continue
        key = os.path.basename(n)[:-4]
        z = _npz(src.member(RES, n))
        for k in ("tau", "flux", "flux_err", "flux2", "g2", "flux_exact", "g2_exact", "closure", "spectrum", "frequency"):
            if k in z:
                arrays[f"{key}/{k}"] = np.asarray(z[k], float)
        if "pop_u" in z:
            pu = np.asarray(z["pop_u"], float)
            arrays[f"{key}/pop_u_mean"] = pu.mean(axis=1)
            arrays[f"{key}/pop_u_last"] = pu[-1]
        m = _scalars(z)
        if "photons" in z:
            ph = np.asarray(z["photons"], float)
            fin = ph[np.isfinite(ph)]
            m["photons"] = {"n": int(ph.size), "finite": int(fin.size), "mean": float(np.mean(fin)) if fin.size else None,
                            "std": float(np.std(fin)) if fin.size else None}
            if fin.size:
                h, e = np.histogram(fin, bins=64)
                arrays[f"{key}/photons_hist"] = h.astype(np.int64)
                arrays[f"{key}/photons_edges"] = e
        meta[key] = m
    arrays["meta"] = np.asarray(json.dumps(_jsonable(meta), sort_keys=True))
    np.savez_compressed(os.path.join(RAW, "pc7.npz"), **arrays)


def _pc8(src: _Returned) -> None:
    out = {}
    for n in _family(src, "pc8"):
        blob = src.member(RES, n)
        b = os.path.basename(n)
        if b == "EField.inp":
            out["EField.inp"] = {"sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob),
                                 "rows": len(blob.decode().splitlines())}
        elif b.endswith(".json"):
            out[b] = json.loads(blob)
        else:
            out[b] = blob.decode("utf-8", "replace")
    with open(os.path.join(RAW, "pc8.json"), "w") as f:
        json.dump(_jsonable(out), f, indent=1, sort_keys=True)


def _external(src: _Returned) -> None:
    out = {}
    laser = None
    for n in src.members(EXT):
        blob = src.member(EXT, n)
        rel = n[len("external_build/"):] if n.startswith("external_build/") else n
        base = os.path.basename(rel)
        if rel == "trecx/pulse_check/pulse_He/0000/Laser":
            laser = blob.decode("utf-8", "replace")
        if base in ("Laser", "chptC", "outf", "timer", "inpc", "mon"):
            out[rel] = {"bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()}
        elif base.endswith(".log") or base == "log" or rel.startswith(("logs/", "tests/")) and base.endswith(".out"):
            out[rel] = _tail(blob)
        else:
            text = blob.decode("utf-8", "replace")
            out[rel] = text if len(text) <= 20000 else text[:20000] + "\n[truncated]"
    with open(os.path.join(RAW, "external.json"), "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    if laser is not None:
        lines = laser.splitlines()
        head = [x for x in lines if x.startswith("#")]
        body = [x for x in lines if x.strip() and not x.startswith("#")]
        with open(os.path.join(RAW, "trecx_pulse_check_laser.txt"), "w") as f:
            f.write("\n".join(head + body[::4]) + "\n")


def _tasks(src: _Returned, names: list) -> dict:
    out = {}
    for n in sorted(names):
        if n.startswith("tasks/"):
            text = src.text(n)
            lines = [x for x in text.splitlines() if x.strip()]
            if "pc9" in n or "held" in n or "rerun" in n:
                out[n] = lines
            else:
                out[n] = {"lines": len(lines)}
    return out


def main(path: str) -> None:
    os.makedirs(RAW, exist_ok=True)
    src = _Returned(path)
    names = src.names()
    counts: dict = {}
    for n in src.members(RES):
        p = n.split("/")
        if len(p) >= 3:
            counts[p[1]] = counts.get(p[1], 0) + 1
    print("outputs:", dict(sorted(counts.items())))
    _pc1(src)
    _pc2(src)
    with open(os.path.join(RAW, "pc3.json"), "w") as f:
        json.dump(_jsonable(_jsons(src, "pc3")), f, sort_keys=True)
    _pc4(src)
    with open(os.path.join(RAW, "pc5.json"), "w") as f:
        json.dump(_jsonable(_jsons(src, "pc5", drop=("args", "task", "library", "wall_seconds"))), f, sort_keys=True)
    with open(os.path.join(RAW, "pc6.json"), "w") as f:
        json.dump(_jsonable(_jsons(src, "pc6")), f, sort_keys=True)
    _pc7(src)
    _pc8(src)
    with open(os.path.join(RAW, "pc9.json"), "w") as f:
        json.dump(_jsonable(_jsons(src, "pc9")), f, sort_keys=True)
    _external(src)
    with open(os.path.join(OUT, "summary_phase_c.json"), "w") as f:
        json.dump(json.loads(src.read("summary_phase_c.json")), f, indent=1, sort_keys=True)
    with open(os.path.join(OUT, "cluster_results_phase_c.md"), "w") as f:
        f.write(src.text("cluster_results_ultrafastQ_phaseC.md"))
    for name in ("task_costs_phase_c_measured.tsv", "sacct_phase_c_jobs.txt", "commands_phase_c.log"):
        with open(os.path.join(OUT, name), "w") as f:
            f.write(src.text(name))
    with open(os.path.join(OUT, "tasks.json"), "w") as f:
        json.dump(_tasks(src, names), f, indent=1, sort_keys=True)
    logs = src.members(LOGS)
    counts["logs"] = len(logs)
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
        main(str(fetch("long-runs-2026-11-03-independent-codes")))
