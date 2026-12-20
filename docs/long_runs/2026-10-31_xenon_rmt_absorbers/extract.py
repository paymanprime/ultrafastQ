"""The xenon, RMT and absorber runs: the extracts kept in the repository
(docs/long_runs/2026-10-31_xenon_rmt_absorbers/data/), from the returned runs.

The operator returned the xenon, RMT and absorber runs on 2026-10-31 (Princeton Della, ultrafastq 2.24.0; 903 array
tasks, R11-1's seven TDCIS tasks in the directory of the TDCIS, UPPE and orbit runs, RMT's diagnosis and strong-field run, nine Luna.jl runs, a Qprop run and the commands of
R11-9; 1,523 core-h).  The compact archive ``ultrafastQ_round11_results.zip`` holds the merges ``summary_round11.json``
and ``summary_phase_b_round11.json`` (the merge of pb1 and pb2 of the TDCIS, UPPE and orbit runs with these runs), the
report, the measured
task costs, the outputs of every family except the photoelectron surface records, Luna.jl's fields and RMT's binary outputs (on the
cluster), and R11-5's 768 outputs packed into ``r11_5_compact.npz``.  This script reads the archive without running any
of its code and keeps:

* ``raw/r11_1.npz``: R11-1's runs: the six strong-field TDCIS runs of xenon (PB-1) with their dipoles in both forms
  (float64), the ground and hole populations and the norm (float32), and the l_max partner of PB-2 (argon, x = 0.5) with
  its channel spectra (the axis: the two extreme angles, float32) and its small arrays;
* ``raw/r11_2.npz``: R11-2's strong-field RMT run (``xe_hhg_1690nm_3targets``) as the library reads it
  (``external_outputs.read_rmt``, ``rmt_to_library``): the length and velocity dipoles and the field at every fifth
  step (the spectrum to 150 eV changes by at most 4e-4 dB; every tenth step would move it by 0.13 dB), with the times as
  their first value and step, and the ground population;
* ``raw/r11_4.npz``: R11-4's three hydrogen shots: the axis spectra (the two extreme angles) assembled from their chunks
  in energy order, with each shot's propagation numbers;
* ``raw/r11_5.json``: R11-5's 768 outputs without their accelerations (the rows of ``r11_5_compact.npz``: every scalar
  of every output, its grid and arguments); the accelerations stay in the deposit;
* ``raw/r11_6.npz``, ``raw/r11_7.npz``: R11-6's six pairs (spectra, ends, depletions) and R11-7's native and Qprop runs
  (dipoles and accelerations);
* ``raw/r11_8.json``, ``raw/r11_10.json``: R11-8's 106 outputs and its six reproduction tasks; R11-10's exact runs and
  route files;
* ``raw/external.json``: Luna.jl's run metadata (R11-3) and versions, RMT's production metadata, input and log tail, and
  R11-2's diagnosis (timings, inputs, the runs' log tails);
* ``raw/commands.json``: R11-9: level 2's report without its lists of files read, the paper builds' reports, the rule
  logs, the container's build, digest, version and smoke outputs, the workflows' logs and the clamp ingest's report;
* ``raw/traj_r11.json``: the trajectory scan's 96 runs and its summary, for the ingest into
  docs/long_runs/2026-09-26_trajectory_level/data;
* beside raw/: ``summary_round11.json`` (and the merge of 2026-10-25 before R11-1's runs and the final merges),
  ``summary_phase_b_round11.json``, the report, ``task_costs_round11_measured.tsv``, ``sacct_round11_jobs.txt`` and
  the operator's ``commands_round11.log``.

Usage: ``python docs/long_runs/2026-10-31_xenon_rmt_absorbers/extract.py <ultrafastQ_round11_results.zip>``, or without an argument: the deposit
``long-runs-2026-10-31-xenon-rmt-absorbers`` (the archive itself, byte for byte) is fetched and verified by ``ultrafastq.data.fetch``.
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
PREFIX = "ultrafastQ_round11_results/"
ARCHIVE = "ultrafastQ_round11_results.zip"
SMALL = 2000                                             # arrays up to this many elements are kept as they are
RMT_STRIDE = 5                                           # every fifth step of RMT's 0.01 a.u.


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, complex):
        return [o.real, o.imag]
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
    """The compact archive, given or in the directory of the deposit (``long-runs-2026-10-31-xenon-rmt-absorbers``, which holds the
    archive itself)."""

    def __init__(self, path: str):
        if os.path.isdir(path):
            path = os.path.join(path, ARCHIVE)
        self.zf = zipfile.ZipFile(path)

    def names(self) -> list:
        return [n[len(PREFIX):] for n in self.zf.namelist() if n.startswith(PREFIX) and not n.endswith("/")]

    def read(self, name: str) -> bytes:
        return self.zf.read(PREFIX + name)

    def text(self, name: str) -> str:
        return self.read(name).decode("utf-8", "replace")


def _tail(text: str, n: int) -> list:
    return text.splitlines()[-n:]


# -----------------------------------------------------------------------------------------------------------
def _r11_1(src: _Returned, names: list) -> None:
    a, meta = {}, {}
    for n in sorted(x for x in names if x.startswith("phase_b_r11_1/pb") and x.endswith(".npz")):
        fam, stem = n.split("/")[1], n.split("/")[2].removesuffix(".npz")
        z = _npz(src.read(n))
        key = f"{fam}__{stem}"
        meta[key] = _scalar_meta(z)
        if fam == "pb1":
            for k in ("t", "dipole", "dipole_velocity"):
                a[f"{key}__{k}"] = np.asarray(z[k], float)
            for k in ("norm", "ground_population", "hole_populations"):
                a[f"{key}__{k}"] = np.asarray(z[k], float).astype(np.float32)
            for k in ("hole_multiplicity",):
                a[f"{key}__{k}"] = np.asarray(z[k])
            for k in ("ion_density_box", "ion_density_absorbed"):
                a[f"{key}__{k}"] = np.asarray(z[k], complex)
        else:
            for k, v in z.items():
                v = np.asarray(v)
                if v.ndim == 0 or v.dtype.kind in "US":
                    continue
                if k == "ch_dPdEdOmega":
                    ct = np.asarray(z["cos_theta"], float)
                    a[f"{key}__ch_axis"] = np.stack([v[:, :, int(np.argmax(ct))], v[:, :, int(np.argmin(ct))]], axis=-1).astype(np.float32)
                elif v.size <= SMALL:
                    a[f"{key}__{k}"] = v
    a["__meta__"] = np.asarray(json.dumps(meta, sort_keys=True))
    np.savez_compressed(os.path.join(RAW, "r11_1.npz"), **a)
    print("r11_1:", sorted(meta))


# -----------------------------------------------------------------------------------------------------------
def _r11_2(src: _Returned, names: list) -> dict:
    """RMT's production run through the library's reader (each file written to a fresh temporary directory first)."""
    import tempfile
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
    from ultrafastq.benchmarks.independent import external_outputs as eo
    pre = "r11_2_rmt_production/"
    mine = [n for n in names if n.startswith(pre)]
    ext = {}
    with tempfile.TemporaryDirectory() as tmp:
        for n in mine:
            base = n[len(pre):]
            if "/" in base:
                continue
            with open(os.path.join(tmp, base), "wb") as fh:
                fh.write(src.read(n))
        meta = json.load(open(os.path.join(tmp, "run_meta.json")))
        run = eo.read_rmt(tmp)
        lib = eo.rmt_to_library(run, sign=1, omega0=0.026960563626674282)
    t, tv, tf = (np.asarray(lib[k], float) for k in ("t", "t_velocity", "t_field"))
    for name, x in (("t", t), ("t_velocity", tv), ("t_field", tf)):
        d = np.diff(x)
        if not np.allclose(d, d[0], rtol=0, atol=1e-9):
            raise ValueError(f"RMT's {name} is not uniform")
    s = RMT_STRIDE
    a = {"t0": np.array(t[0]), "dt": np.array(s * (t[1] - t[0])), "n": np.array(t[::s].size),
         "dipole": np.asarray(lib["dipole"], float)[::s], "dipole_velocity": np.asarray(lib["dipole_velocity"], float)[::s],
         "t_field0": np.array(tf[0]), "dt_field": np.array(s * (tf[1] - tf[0])), "field": np.asarray(lib["field"], float)[::s],
         "steps": np.array(t.size), "stride": np.array(s)}
    if not (np.allclose(tv, t, rtol=0, atol=1e-12)):
        raise ValueError("RMT's velocity series has other times than its length series")
    rows = [ln.split() for ln in src.text(pre + "pop_GS.xe_hhg169000000000").splitlines()[1:] if ln.strip()]
    pop = np.array([[float(x) for x in r[:2]] for r in rows], float)          # RMT's header line, then time and P_ground
    a["ground_t"], a["ground_population"] = pop[::50, 0], pop[::50, 1]
    a["ground_final"] = np.array(pop[-1, 1])
    np.savez_compressed(os.path.join(RAW, "r11_2.npz"), **a)
    ext["rmt_production"] = {"run_meta": meta, "input_conf": src.text(pre + "input.conf"),
                             "log_tail": _tail(src.text(pre + "log.out.tail300"), 60),
                             "job_out_tail": _tail(src.text(pre + "rmt-16355543.out"), 40),
                             "config": _jsonable(run.get("config", {})), "files": sorted(n[len(pre):] for n in mine)}
    diag = {}
    for n in sorted(x for x in names if x.startswith("results_round11/r11_2/")):
        rel = n[len("results_round11/r11_2/"):]
        if rel.endswith(".json"):
            diag[rel] = json.loads(src.read(n))
        elif rel.endswith(("input.conf",)) or rel.startswith("input.conf"):
            diag[rel] = src.text(n)
        elif rel.endswith(("log.out",)) or rel.endswith(".out"):
            diag[rel] = _tail(src.text(n), 30)
    ext["rmt_diagnosis"] = diag
    print("r11_2:", a["n"], "samples of", int(a["steps"]), "steps; diagnosis files", len(diag))
    return ext


# -----------------------------------------------------------------------------------------------------------
def _r11_4(src: _Returned, names: list) -> None:
    a, meta = {}, {}
    shots = sorted({n.split("/")[2] for n in names if n.startswith("results_round11/s1/") and n.count("/") == 3})
    for shot in shots:
        mine = {n.split("/")[3]: n for n in names if n.startswith(f"results_round11/s1/{shot}/")}
        cs = [_npz(src.read(n)) for k, n in sorted(mine.items()) if k.startswith("chunk_") and k.endswith(".npz")]
        nch = int(cs[0]["n_chunks"])
        if len(cs) != nch:
            raise ValueError(f"{shot}: {len(cs)} of {nch} chunks")
        idx = np.concatenate([c["idx"] for c in cs])
        o = np.argsort(idx)
        if not np.array_equal(idx[o], np.arange(idx.size)):
            raise ValueError(f"{shot}: the chunks do not tile the energies")
        a[f"{shot}__energies"] = np.concatenate([c["energies"] for c in cs])[o]
        a[f"{shot}__axis_two_angles"] = np.concatenate([c["dPdEdOmega"] for c in cs])[o]
        prop = json.loads(src.read(mine["prop.json"])) if "prop.json" in mine else {}
        m0 = _scalar_meta(cs[0])
        meta[shot] = _jsonable({"prop": prop, "chunks": nch, "time_strides": sorted({int(c["time_stride"]) for c in cs}),
                                "angles": (m0.get("meta") or {}).get("angles"), "e_top": m0.get("e_top"),
                                "library": m0.get("library"), "seconds_axis": float(sum(float(c["seconds"]) for c in cs))})
    a["__meta__"] = np.asarray(json.dumps(meta, sort_keys=True))
    np.savez_compressed(os.path.join(RAW, "r11_4.npz"), **a)
    print("r11_4:", shots)


# -----------------------------------------------------------------------------------------------------------
def _r11_5(src: _Returned) -> None:
    z = _npz(src.read("results_round11/r11_5_compact.npz"))
    rows = json.loads(str(z["rows"]))
    if len(rows) != np.asarray(z["acceleration"]).shape[0]:
        raise ValueError("Rows and accelerations differ in number")
    for r, n, t0, dt in zip(rows, z["n_t"], z["t0"], z["dt"]):
        r["n_t"], r["t0"], r["dt"] = int(n), float(t0), float(dt)
    with open(os.path.join(RAW, "r11_5.json"), "w") as f:
        json.dump(_jsonable(rows), f, indent=None, sort_keys=True)
    print("r11_5:", len(rows), "outputs")


# -------------------------------------------------------------------------------------------------
def _arrays(src: _Returned, names: list, prefix: str, out: str, keep=None, f32=()) -> None:
    a, meta = {}, {}
    for n in sorted(x for x in names if x.startswith(prefix) and x.endswith(".npz")):
        stem = n[len(prefix):].removesuffix(".npz").replace("/", "__")
        z = _npz(src.read(n))
        meta[stem] = _scalar_meta(z)
        for k, v in z.items():
            v = np.asarray(v)
            if v.ndim == 0 or v.dtype.kind in "US" or (keep is not None and k not in keep):
                continue
            a[f"{stem}__{k}"] = v.astype(np.float32) if k in f32 else v
    a["__meta__"] = np.asarray(json.dumps(meta, sort_keys=True))
    np.savez_compressed(os.path.join(RAW, out), **a)
    print(out, sorted(meta))


def _jsons(src: _Returned, names: list, prefixes: tuple) -> dict:
    return {n.split("results_round11/", 1)[1]: json.loads(src.read(n)) for n in sorted(names)
            if n.startswith(prefixes) and n.endswith(".json")}


# -----------------------------------------------------------------------------------------------------------
def _commands(src: _Returned, names: list) -> tuple:
    c, traj = {}, {}
    pre = "results_round11/commands/"
    for n in sorted(x for x in names if x.startswith(pre)):
        rel = n[len(pre):]
        if rel.startswith("traj_r11/"):
            if rel.endswith(".json") and not rel.endswith(".prov.json"):
                traj[rel[len("traj_r11/"):]] = json.loads(src.read(n))
            elif rel.endswith(".prov.json"):
                traj[rel[len("traj_r11/"):]] = json.loads(src.read(n))
            continue
        if rel in ("level2_round11.json", "level2_round11_paper.json", "level2_round11_paper3.json", "reproduction-report.json"):
            d = json.loads(src.read(n))
            for st in (d.get("steps") or {}).values():
                if isinstance(st, dict):
                    st.pop("reads", None)
            c[rel] = d
        elif rel.startswith("level2_rule_logs/") and rel.endswith(".json"):
            c[rel] = json.loads(src.read(n))
        elif rel.startswith("level2_rule_logs/") and rel.endswith(".log"):
            c[rel] = _tail(src.text(n), 25)
        elif rel.endswith(".json"):
            c[rel] = json.loads(src.read(n))
        elif rel.endswith((".log", ".out", ".stderr", ".stdout")):
            c[rel] = _tail(src.text(n), 60)
        elif rel.endswith((".txt", ".md", ".sha256")):
            t = src.text(n)
            c[rel] = t if len(t) < 20000 else _tail(t, 200)
    return c, traj


def main(path: str) -> None:
    os.makedirs(RAW, exist_ok=True)
    src = _Returned(path)
    names = src.names()
    counts: dict = {}
    for n in names:
        p = n.split("/")
        if p[0] == "results_round11" and len(p) >= 3:
            counts[p[1]] = counts.get(p[1], 0) + 1
        elif p[0] in ("phase_b_r11_1", "r11_2_rmt_production"):
            counts[p[0]] = counts.get(p[0], 0) + 1
    print("outputs:", dict(sorted(counts.items())))
    _r11_1(src, names)
    ext = _r11_2(src, names)
    _r11_4(src, names)
    _r11_5(src)
    _arrays(src, names, "results_round11/r11_6/", "r11_6.npz")
    _arrays(src, names, "results_round11/r11_7/", "r11_7.npz")
    with open(os.path.join(RAW, "r11_8.json"), "w") as f:
        json.dump(_jsonable(_jsons(src, names, ("results_round11/r11_8/", "results_round11/r11_8_interp/"))), f, sort_keys=True)
    with open(os.path.join(RAW, "r11_10.json"), "w") as f:
        json.dump(_jsonable(_jsons(src, names, ("results_round11/r11_10/",))), f, sort_keys=True)
    for n in sorted(names):
        if n.startswith("results_round11/external/luna/"):
            rel = n[len("results_round11/external/"):]
            if n.endswith("luna_run.json"):
                ext[rel] = json.loads(src.read(n))
            elif n.endswith("versions.txt"):
                ext[rel] = src.text(n)
            elif n.endswith(".log"):
                ext[rel] = _tail(src.text(n), 15)
    with open(os.path.join(RAW, "external.json"), "w") as f:
        json.dump(_jsonable(ext), f, indent=1, sort_keys=True)
    cmds, traj = _commands(src, names)
    with open(os.path.join(RAW, "commands.json"), "w") as f:
        json.dump(_jsonable(cmds), f, sort_keys=True)
    with open(os.path.join(RAW, "traj_r11.json"), "w") as f:
        json.dump(_jsonable(traj), f, sort_keys=True)
    for name in ("summary_round11.json", "summary_round11.json.oct25", "summary_phase_b_round11.json"):
        dest = name.replace(".json.oct25", "_oct25.json")
        with open(os.path.join(OUT, dest), "w") as f:
            json.dump(json.loads(src.read(name)), f, indent=1, sort_keys=True)
    with open(os.path.join(OUT, "cluster_results_round11.md"), "w") as f:
        f.write(src.text("cluster_results_ultrafastQ_round11.md"))
    for name in ("task_costs_round11_measured.tsv", "sacct_round11_jobs.txt", "commands_round11.log"):
        with open(os.path.join(OUT, name), "w") as f:
            f.write(src.text(name))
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
        main(str(fetch("long-runs-2026-10-31-xenon-rmt-absorbers")))
