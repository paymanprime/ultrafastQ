"""The extract of the ladder and ground-state runs: docs/long_runs/2026-12-13_ladder_and_tddft_ground_states/data/extract.json.

The runs of docs/long_runs/2026-12-13_ladder_and_tddft_ground_states/specification.md returned as a directory of
results: the four TD-CASSCF runs of helium as ``f2_11/casscf_n<orbitals>_s<steps>.npz`` (the dipole, the norm, the
natural occupations and the orthonormality defect of a step every 0.5 a.u.), and the ground states of neon and argon
as ``f5_2/gs/<code>_<atom>_h<spacing>/`` (the inputs the library's runner wrote and what Octopus 15.1 or SALMON 2.2.2
wrote), with the attempts that ended without a result in a second directory.  This script reduces them to the extract
that ``analysis.py`` reads.

Of each TD-CASSCF run it keeps the settings, the ground state, the step the solver estimated, the natural
occupations at the start, the largest orthonormality defect of a step, the largest norm, the ionization yield, and
the harmonic lines H3 to H13 of the dipole (|A(q w)|^2 with a Hann window,
``ultrafastq.benchmarks.independent.external_outputs.harmonic_amplitude``); of each pair of runs that differ in the
step alone, the largest difference of the two dipoles over the largest dipole.  Of each ground state it keeps the
grid, the occupied eigenvalues and what the code says about its self-consistency, read from the code's own files
(``ultrafastq.benchmarks.independent.tddft_outputs``), the return code, and for SALMON the lines of its log that say
how it read the pseudopotential (the last row of the table, the column of the local potential) and why a run stopped.
The cluster's paths, job numbers and node names are not kept.

Usage: ``python docs/long_runs/2026-12-13_ladder_and_tddft_ground_states/extract.py RESULTS_DIR [FAILED_DIR [COSTS.tsv]]``.
"""
import csv
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "extract.json")
OMEGA_400 = 45.5633525 / 400.0                    # the photon energy of 400 nm (hartree)
ORDERS = list(range(3, 15, 2))                    # H3 to H13


def harmonic_lines(t, d):
    """|A(q w)|^2 of a dipole series at the odd orders H3 to H13 (the library's harmonic amplitude, Hann window)."""
    from ultrafastq.benchmarks.independent.external_outputs import harmonic_amplitude
    t, d = np.asarray(t, float), np.asarray(d, float)
    dt = float(np.median(np.diff(t)))
    tu = np.arange(t[0], t[-1] + 0.5 * dt, dt)
    sp = harmonic_amplitude(tu, np.interp(tu, t, d), OMEGA_400, form="length", dt=dt)
    w, s = np.asarray(sp["omega"]), np.asarray(sp["spectrum"])
    return [float(np.interp(q * OMEGA_400, w, s)) for q in ORDERS]


def ladder(results):
    runs, series = {}, {}
    for path in sorted(glob.glob(os.path.join(results, "f2_11", "casscf_n*_s*.npz"))):
        name = os.path.basename(path)[:-4]
        if name.endswith((".ck", ".tmp")):
            continue
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        defect = np.asarray(z["defect"], float)
        occ = np.asarray(z["occupations"], float)
        t = np.asarray(z["t"], float)
        d = np.asarray(z["dipole"], float)
        series[name] = (t, d)
        runs[name] = {
            "orbitals": int(z["orbitals"]), "m": meta["m"], "dt": meta["dt"], "steps_per_half_au": meta["steps_per_half_au"],
            "l_max": meta["l_max"], "r_max": meta["r_max"], "absorber_from": meta["absorber_from"], "cycles": meta["n_total"],
            "field_free": meta["post"], "theta_max": meta["theta_max"], "max_defect": meta["max_defect"],
            "norm_balance": meta["norm_balance"], "t_end": float(t[-1]), "samples": int(t.size),
            "energy": float(z["energy"]), "ground_state": json.loads(str(z["ground_state"])),
            "step_bound": json.loads(str(z["step_bound"])),
            "occupations_at_the_start": [float(x) for x in sorted(occ[0], reverse=True)],
            "weakest_occupation_over_the_run": float(occ.min()),
            "largest_defect": float(defect.max()), "time_of_the_largest_defect": float(t[int(defect.argmax())]),
            "norm_max_minus_1": float(np.max(z["norm"]) - 1.0), "yield": float(1.0 - z["norm"][-1]),
            "absorbed": float(z["absorbed"][-1]), "norm_drift": float(z["norm_drift"][-1]),
            "dipole_max": float(np.abs(d).max()), "hhg": harmonic_lines(t, d), "seconds_of_the_last_job": float(z["seconds"])}
    stopped = sorted(os.path.basename(p)[:-len(".npz.stopped.json")]
                     for p in glob.glob(os.path.join(results, "f2_11", "casscf_n*_s*.npz.stopped.json")))
    pairs = {}
    for name, r in runs.items():
        finer = f"casscf_n{r['orbitals']}_s{2 * r['steps_per_half_au']}"
        if finer in runs:
            (ta, a), (tb, b) = series[name], series[finer]
            if not np.array_equal(ta, tb):
                raise SystemExit(f"{name} and {finer} are sampled at different times")
            pairs[str(r["orbitals"])] = {"coarser": name, "finer": finer, "dt": [r["dt"], runs[finer]["dt"]],
                                         "dipole_rel_dev": float(np.max(np.abs(a - b)) / np.max(np.abs(b)))}
    return {"orders": ORDERS, "omega": OMEGA_400, "runs": runs, "stopped": stopped, "pairs": pairs}


_SALMON_LOG = {"last_row": re.compile(r"#?\s*Mr\s*=\s*(\d+)"), "local_column": re.compile(r"Lref\s*\(ik=\s*\d+\s*\)\s*is replaced to\s+(\d+)"),
               "projector_radius": re.compile(r"Rps\(ik\), NRps\(ik\)\s*=?\s*([0-9.]+)")}


def _ground_state(d, code):
    from ultrafastq.benchmarks.independent import tddft_outputs as T
    meta = json.load(open(os.path.join(d, "run_meta.json")))
    label = meta["case"]["label"]
    out = {"code": code, "atom": meta["case"]["element"], "spacing": meta["case"]["spacing"], "box_radius": meta["case"]["box_radius"]}
    eig = os.path.join(d, "static", "info") if code == "octopus" else os.path.join(d, f"{label}_eigen.data")
    log = eig if code == "octopus" else os.path.join(d, "dft.log")
    if os.path.isfile(eig):
        e = T.read_octopus_eigenvalues(eig) if code == "octopus" else T.read_salmon_eigenvalues(eig)
        occ = np.asarray(e["occupations"], float)
        out["eigenvalues"] = [float(x) for x in np.asarray(e["eigenvalues"], float)[occ > 0]]
    if os.path.isfile(log):
        out["scf"] = T.scf_convergence(code, log)
    if code == "salmon":
        out["grid_points"] = meta["grid"]["n"]
        out["box_edge"] = meta["grid"]["al"]
        text = open(os.path.join(d, "dft.log"), errors="replace").read() if os.path.isfile(os.path.join(d, "dft.log")) else ""
        ps = os.path.join(d, f"PS_{out['atom']}_ABINITPSP8_n.dat")
        if os.path.isfile(ps):
            text += open(ps, errors="replace").read(2000)
        out["pseudopotential_as_read"] = {k: (float(m.group(1)) if k == "projector_radius" else int(m.group(1)))
                                          for k, rx in _SALMON_LOG.items() for m in [rx.search(text)] if m}
        inp = open(os.path.join(d, f"{label}_dft.inp")).read()
        out["nscf"] = int(re.search(r"nscf\s*=\s*(\d+)", inp).group(1))
        out["threshold"] = float(re.search(r"threshold\s*=\s*([0-9.dDeE+-]+)", inp).group(1).lower().replace("d", "e"))
        if "MPI_Type_create_subarray" in text:
            out["stopped_in"] = "MPI_Type_create_subarray (MPI_ERR_ARG), after the eigenvalues were written"
        elif re.search(r"oom_kill|Out Of Memory", text):
            out["stopped_in"] = "out of memory"
    return out


def ground_states(results, failed):
    out = {}
    for d in sorted(glob.glob(os.path.join(results, "f5_2", "gs", "*_h*"))):
        if not os.path.isdir(d):
            continue
        name = os.path.basename(d)
        row = _ground_state(d, name.split("_")[0])
        rec = json.load(open(d + ".json")) if os.path.isfile(d + ".json") else {}
        row.update(status=rec.get("status", "ran"), returncode=rec.get("returncode"), seconds=rec.get("seconds"))
        out[name] = row
    attempts = []
    if failed:
        for d in sorted(glob.glob(os.path.join(failed, "f5_2", "gs", "salmon_*_h*"))):
            if not os.path.isdir(d):
                continue
            row = _ground_state(d, "salmon")
            rec = json.load(open(d + ".json")) if os.path.isfile(d + ".json") else {}
            row.update(status=rec.get("status", "failed"), returncode=rec.get("returncode"), seconds=rec.get("seconds"))
            attempts.append(row)
    return out, attempts


def costs(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["list"] not in ("casscf", "gs", "kick"):
                continue
            m = re.search(r"--out \S*?([^/\s]+)\.(?:npz|json)", r["command"])
            rows.append({"family": "F2-11" if r["list"] == "casscf" else "F5-2", "stage": r["list"], "task": m.group(1) if m else None,
                         "cores": int(r["cores"]), "estimated_hours": float(r["est_hours"]), "measured_hours": float(r["measured_hours"]),
                         "core_hours": float(r["core_hours"]), "jobs": int(r["attempts"]), "ran": not r["status"].startswith("NOT RUN")})
    return rows


def main(argv):
    if len(argv) < 2:
        raise SystemExit(__doc__)
    results = argv[1]
    failed = argv[2] if len(argv) > 2 else None
    gs, attempts = ground_states(results, failed)
    out = {"ladder": ladder(results), "ground_states": gs, "attempts_without_a_result": attempts}
    if len(argv) > 3:
        out["costs"] = costs(argv[3])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"wrote {OUT}: {len(out['ladder']['runs'])} TD-CASSCF runs, {len(gs)} ground states, {len(attempts)} attempts without a result")


if __name__ == "__main__":
    main(sys.argv)
