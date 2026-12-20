"""The extract of the convergence-partner runs: docs/long_runs/2026-11-29_convergence_partners/data/extract.json.

The runs of docs/long_runs/2026-11-29_convergence_partners/specification.md returned as an archive whose merge
(one JSON file, a block per family with the runs' values and the merge's verdicts) and whose level-2 report
(``results/f6_1/reproduction-report.json``, written by ``ultrafastq reproduce paper --level 2``) this script
reduces to the extract that ``analysis.py`` reads.  The extract keeps every family's values; it drops the cluster's
paths and job numbers, the operator's notes and the long spectra (cross-sections, per-order differences), and of the
level-2 report it keeps, per rule that differs, the outputs that differ with their largest relative difference and
their first differences.  From the directory of the returned results it adds what the two TDDFT codes wrote about their
own runs of neon and argon in a kick: the ground-state eigenvalues (Octopus's ``static/info``, SALMON's
``<case>_eigen.data``), SALMON's total energy over the run (``<case>_rt_energy.data``, thinned) and both codes'
dipoles over the first four atomic units of time; and from the records of the TD-CASSCF runs their step, their natural
occupations at the start and the largest orthonormality defect of a step with the time at which it first passes 1e-3.

Usage: ``python docs/long_runs/2026-11-29_convergence_partners/extract.py MERGE.json REPORT.json [COSTS.tsv [RESULTS_DIR]]``.
"""
import csv
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "extract.json")
FAMILIES = ("f1_1", "f1_2", "f1_3", "f1_4", "f1_5", "f1_6", "f2_1", "f2_2", "f2_3", "f2_4", "f2_5", "f2_6", "f2_7",
            "f2_8", "f2_9", "f2_10", "f3_1", "f4_1", "f5_1")
#: keys of the merge that the extract leaves out (texts, paths, long arrays, the cluster's bookkeeping)
DROP = {"decides", "operator_note", "input_conf", "slurm_job", "node", "build", "field", "inner_region", "run", "absorb",
        "axis_log10_by_Up", "tdcis_sigma_length", "sae_sigma", "octopus_sigma", "salmon_sigma", "differences_db_qrs",
        "orders", "time_strides", "missing", "hhg", "hole_populations", "koopmans_ev", "states", "bin_ratios"}
#: keys of the merge under the names of the extract
RENAME = {"r10_3b_growth": "single_shot_growth", "round7_max_spread_n128": "earlier_estimators_max_spread_n128",
          "round11_luna_minus_library_I": "looser_tolerances_luna_minus_library_I", "qprop_change_from_phase_a_db":
          "qprop_change_from_dr_0p0125_db", "qprop_phase_a_rms_db": "qprop_rms_db_at_dr_0p0125",
          "native_change_from_2.24.0_db": "native_change_from_its_earlier_run_db", "cell_C17": "tddft_against_tdcis",
          "f1_2_2p8_isat_end_on_the_grid": "end_at_2p8_isat_on_the_grid", "f2_3_coherence_against_0p63":
          "coherence_against_0p63", "f2_10_mtef_against_exact": "ehrenfest_against_exact",
          "f1_5_gpu_timing_documented": "gpu_timing"}


def _clean(o):
    if isinstance(o, dict):
        return {RENAME.get(k, k): _clean(v) for k, v in o.items() if k not in DROP}
    if isinstance(o, list):
        return [_clean(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def _level2(report):
    rules = {}
    for key, step in report["steps"].items():
        if not key.startswith("rule "):
            continue
        name = key[5:]
        row = {"status": step["status"], "seconds": step.get("seconds")}
        if step["status"] == "differs":
            outs = {}
            for path, o in step.get("outputs", {}).items():
                if o.get("status") == "within":
                    continue
                outs[path] = {"values": o.get("values"), "max_rel": o.get("max_rel"), "differences": len(o.get("diffs", [])),
                              "added": len(o.get("added", [])), "status": o.get("status"),
                              "first": [[d[0]] + [x if not isinstance(x, str) else x[:80] for x in d[1:]] for d in o.get("diffs", [])[:6]]}
            row["outputs"] = outs
        rules[name] = row
    return {"library": report["library_version"], "jobs": report["jobs"], "cpus": report["cpus"], "seconds": report["seconds"],
            "rules": rules}


def _numbers(path, columns):
    rows = []
    with open(path, errors="replace") as f:
        for line in f:
            tok = line.split()
            if not tok or tok[0].startswith("#"):
                continue
            try:
                rows.append([float(tok[i].replace("D", "E")) for i in columns])
            except (ValueError, IndexError):
                continue
    return rows


def _tddft_runs(results):
    """What Octopus and SALMON wrote about their kicked runs of neon and argon (see the module docstring)."""
    out = {}
    base = os.path.join(results, "pc2", "tddft")
    for atom in ("Ne", "Ar"):
        row = {}
        info = os.path.join(base, f"{atom}_kick_octopus", "static", "info")
        eig, on = [], False
        with open(info, errors="replace") as f:
            for line in f:
                if line.strip().startswith("Eigenvalues ["):
                    on = True
                    continue
                tok = line.split()
                if on and len(tok) >= 4 and tok[0].isdigit():
                    eig.append([float(tok[2]), float(tok[3])])
                elif on and eig:
                    break
        row["octopus_eigenvalues"] = eig
        sd = os.path.join(base, f"{atom}_kick_salmon")
        row["salmon_eigenvalues"] = [r[1:] for r in _numbers(os.path.join(sd, f"{atom}_kick_eigen.data"), (0, 1, 2))]
        en = _numbers(os.path.join(sd, f"{atom}_kick_rt_energy.data"), (0, 1))
        keep = sorted(set(list(range(0, 9)) + list(range(0, len(en), 400)) + [len(en) - 1]))
        row["salmon_energy"] = [en[i] for i in keep]
        for code in ("octopus", "salmon"):
            with open(os.path.join(base, f"{code}_{atom}_kick.json")) as f:
                d = json.load(f)
            n = sum(1 for t in d["t"] if t <= 4.0 + 1e-9)
            row[f"{code}_dipole_early"] = {"t": d["t"][:n], "dipole": d["dipole"][:n]}
        out[atom] = row
    return out


def _tdcasscf_runs(results):
    """The step, the natural occupations at the start and the orthonormality defect of every TD-CASSCF run."""
    import numpy as np
    out = {}
    base = os.path.join(results, "f2_6")
    for name in sorted(os.listdir(base)):
        if not name.endswith(".npz"):
            continue
        with np.load(os.path.join(base, name), allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            t, d = np.asarray(z["t"], float), np.asarray(z["defect"], float)
            over = np.nonzero(d > 1e-3)[0]
            out[name[:-4]] = {"dt": 0.5 / int(meta["steps_per_half_au"]),
                              "occupations_at_the_start": sorted((float(x) for x in z["occupations"][0]), reverse=True),
                              "largest_defect": float(d.max()),
                              "defect_passes_1e-3_at": float(t[over[0]]) if over.size else None}
    return out


def main(merge_path, report_path, costs_path=None, results=None):
    with open(merge_path) as f:
        merge = json.load(f)
    with open(report_path) as f:
        report = json.load(f)
    out = {"library": merge["library"], "returned": "2026-11-29", "cluster": "Princeton Della",
           "merge_passed": sorted(merge["passed_checks"]), "merge_failed": sorted(merge["failed_checks"])}
    for fam in FAMILIES:
        out[fam] = _clean(merge[fam])
    # the norms and the orthonormality of the TD-CASSCF runs, from the runs' logs (the returned report's table)
    out["f2_6"]["norm_history"] = {"casscf_n5_s10": {"pulse_end": 0.999973, "end": 0.999973, "orthonormality_defect": 3.7e-07},
                                   "casscf_n9_s10": {"pulse_end": 0.961303, "end": 0.939633, "orthonormality_defect": 3.5e-02}}
    out["f6_1"] = _level2(report)
    if costs_path:
        with open(costs_path) as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        done = [r for r in rows if r["status"] == "COMPLETED"]
        out["costs"] = {"tasks": len(rows), "completed": len(done),
                        "core_hours": sum(float(r["core_hours"] or 0) for r in rows if r["core_hours"] not in ("", "-"))}
    if results:
        out["f5_1"]["own_outputs"] = _tddft_runs(results)
        out["f2_6"]["records"] = _tdcasscf_runs(results)
    elif os.path.exists(OUT):                                   # keep what an earlier extraction read from the results
        with open(OUT) as f:
            old = json.load(f)
        for fam, key in (("f5_1", "own_outputs"), ("f2_6", "records")):
            if old.get(fam, {}).get(key):
                out[fam][key] = old[fam][key]
    with open(OUT, "w") as f:
        f.write(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("wrote", OUT, os.path.getsize(OUT), "bytes")


if __name__ == "__main__":
    main(*sys.argv[1:5])
