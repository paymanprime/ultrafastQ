"""The ladder and ground-state runs, analysed: docs/long_runs/2026-12-13_ladder_and_tddft_ground_states/data/derived.json
and its packaged copy src/ultrafastq/benchmarks/data/long_runs/2026-12-13_ladder_and_tddft_ground_states.json, read by
the comparisons of these runs (``benchmarks.long_runs.ladder_and_tddft_ground_states``).

The extract (``extract.py``) holds what the runs wrote; ``data/pseudo_atom.json`` (``local.py``) holds the radial
solution of the two pseudo-atoms.  This script applies the criteria of ``specification.md`` to them:

* the TD-CASSCF ladder (F2-11): every run accepted (no step leaves the orbitals' orthonormality by more than 1e-3,
  the norm at most 1 + 1e-12), each active space's dipole within 1e-3 between its two steps, and CAS(2,5) against
  CAS(2,9) within 1 dB rms at H3-H13 at the finer step of each, with the difference by order;
* the ground states of neon and argon (F5-2): each run's acceptance (the self-consistency converged, the outer p shell
  degenerate within 1e-4 hartree), each code's levels by grid spacing, the two codes' outer p levels against the 5e-3
  hartree stated before the runs, and (stated after the runs) Octopus's levels against the levels the pseudopotentials
  were fitted to and both codes' levels against the radial pseudo-atom with and without the Coulomb tail of the local
  potential beyond the table.

Usage: ``python docs/long_runs/2026-12-13_ladder_and_tddft_ground_states/analysis.py`` (seconds).
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(DATA, "derived.json")
PACKAGED = os.path.join(ROOT, "src", "ultrafastq", "benchmarks", "data", "long_runs", "2026-12-13_ladder_and_tddft_ground_states.json")

HELIUM_EXACT = -2.903724377034          # the nonrelativistic ground-state energy of helium (hartree)
DEFECT_BOUND, NORM_BOUND = 1e-3, 1e-12  # the acceptance of a TD-CASSCF run
STEP_TOL, LADDER_TOL_DB = 1e-3, 1.0
P_SPLIT_TOL = 1e-4                      # the acceptance of a ground state (hartree)
CODES_TOL = 5e-3                        # the two codes' outer p levels (hartree), stated before the runs
REFERENCE_TOL = 5e-4                    # a code against the pseudopotential's levels (hartree), stated after the runs
CUT_TOL = 2e-3                          # SALMON against the radial pseudo-atom without the Coulomb tail, stated after the runs
FINEST = ("0.2", "0.15")                # the spacings of the rule stated before the runs


def _db(a, b):
    return 10.0 * math.log10(a / b)


def _rms(x):
    return math.sqrt(sum(v * v for v in x) / len(x))


def ladder(e):
    runs = {}
    for name, r in e["runs"].items():
        runs[name] = {"orbitals": r["orbitals"], "dt": r["dt"], "energy": r["energy"], "energy_above_exact": r["energy"] - HELIUM_EXACT,
                      "weakest_occupation": r["occupations_at_the_start"][-1], "largest_defect": r["largest_defect"],
                      "norm_max_minus_1": r["norm_max_minus_1"], "yield": r["yield"], "step_estimate": r["step_bound"]["dt_max"],
                      "hhg": r["hhg"], "accepted": bool(r["largest_defect"] <= DEFECT_BOUND and r["norm_max_minus_1"] <= NORM_BOUND)}
    pairs = {}
    for n, p in e["pairs"].items():
        a, b = runs[p["coarser"]], runs[p["finer"]]
        by = [_db(x, y) for x, y in zip(a["hhg"], b["hhg"])]
        pairs[n] = {"coarser": p["coarser"], "finer": p["finer"], "dt": p["dt"], "dipole_rel_dev": p["dipole_rel_dev"],
                    "converged": bool(p["dipole_rel_dev"] <= STEP_TOL), "lines_db": by, "lines_rms_db": _rms(by),
                    "yield_rel_change": b["yield"] / a["yield"] - 1.0}
    fine5, fine9 = runs[pairs["5"]["finer"]], runs[pairs["9"]["finer"]]
    by = [_db(x, y) for x, y in zip(fine5["hhg"], fine9["hhg"])]
    worst = max(range(len(by)), key=lambda i: abs(by[i]))
    coarse = [_db(x, y) for x, y in zip(runs[pairs["5"]["coarser"]]["hhg"], runs[pairs["9"]["coarser"]]["hhg"])]
    weakest = min(range(len(by)), key=lambda i: fine9["hhg"][i])
    out = {"orders": e["orders"], "runs": runs, "stopped": e["stopped"], "pairs": pairs,
           "accepted": bool(all(r["accepted"] for r in runs.values()) and not e["stopped"] and len(runs) == 4),
           "largest_defect": max(r["largest_defect"] for r in runs.values()),
           "largest_norm_minus_1": max(r["norm_max_minus_1"] for r in runs.values()),
           "step_converged": bool(all(p["converged"] for p in pairs.values())),
           "largest_step_dev": max(p["dipole_rel_dev"] for p in pairs.values()),
           "ladder_db": by, "ladder_rms_db": _rms(by), "ladder_converged": bool(_rms(by) <= LADDER_TOL_DB),
           "ladder_rms_db_at_the_coarser_step": _rms(coarse),
           "largest_order": e["orders"][worst], "largest_order_db": by[worst],
           "ladder_rms_db_without_the_largest": _rms([v for i, v in enumerate(by) if i != worst]),
           "weakest_order": e["orders"][weakest],
           "weakest_order_below_the_strongest_db": {"5": _db(max(fine5["hhg"]), fine5["hhg"][weakest]),
                                                    "9": _db(max(fine9["hhg"]), fine9["hhg"][weakest])},
           "step_moves_the_largest_order_db": {n: p["lines_db"][worst] for n, p in pairs.items()},
           "yield_ratio_9_over_5": fine9["yield"] / fine5["yield"],
           "tolerances": {"defect": DEFECT_BOUND, "norm": NORM_BOUND, "step": STEP_TOL, "ladder_db": LADDER_TOL_DB}}
    out["verdict"] = ("pass" if out["accepted"] and out["step_converged"] and out["ladder_converged"] else
                      "uncertified" if out["accepted"] else "unsound")
    return out


def _levels(g):
    e = sorted(g["eigenvalues"])
    p = e[-3:]
    split = p[-1] - p[0]
    scf = g.get("scf", {}).get("converged")
    return {"s": e[-4], "p": sum(p) / 3.0, "p_levels": p, "p_splitting": split, "scf_converged": scf,
            "scf_iterations": g.get("scf", {}).get("iterations"), "scf_residual": g.get("scf", {}).get("residual"),
            "degenerate": bool(split <= P_SPLIT_TOL), "accepted": bool(split <= P_SPLIT_TOL and scf is not False),
            "completed": g.get("returncode") == 0}


def ground_states(e, attempts, atom_model):
    out = {}
    for atom in ("Ne", "Ar"):
        codes = {"octopus": {}, "salmon": {}}
        for g in e.values():
            if g["atom"] == atom:
                codes[g["code"]][f"{g['spacing']:g}"] = dict(_levels(g), grid_points=g.get("grid_points"))
        tried = []
        for g in attempts:
            if g["atom"] != atom:
                continue
            row = {"spacing": g["spacing"], "grid_points": g["grid_points"], "returncode": g["returncode"], "stopped_in": g.get("stopped_in"),
                   "completed": False}
            if "eigenvalues" in g:                              # written before the run stopped: no result of the run
                row.update(_levels(g), completed=False, accepted=False)
            tried.append(row)
        model = atom_model[atom]
        ref = model.get("generation_record")
        tail, cut = model["pz"]["coulomb_tail"], model["pz"]["cut_at_the_table"]
        o, s = codes["octopus"], codes["salmon"]
        last = next((t for t in tried if "p" in t), None)       # SALMON's levels at the finest spacing, from the run that stopped
        both = {h: abs(o[h]["p"] - s[h]["p"]) for h in o if h in s}
        if last is not None:
            both[f"{last['spacing']:g}"] = abs(o[f"{last['spacing']:g}"]["p"] - last["p"])
        converged = {h: v for h, v in s.items() if v["scf_converged"]}
        row = {"octopus": o, "salmon": s, "salmon_attempts_without_a_result": tried,
               "p_difference": both, "p_difference_at_the_finest": [both[h] for h in FINEST if h in both],
               "codes_agree": bool(all(both[h] <= CODES_TOL for h in FINEST if h in both) and all(h in both for h in FINEST)),
               "octopus_accepted": bool(all(v["accepted"] for v in o.values()) and len(o) == 4),
               "salmon_accepted": {h: v["accepted"] for h, v in s.items()},
               "octopus_change_0p2_to_0p15": {k: o["0.15"][k] - o["0.2"][k] for k in ("s", "p")},
               "radial": {"coulomb_tail": {k: tail[k] for k in ("s", "p")}, "cut_at_the_table": {k: cut[k] for k in ("s", "p")},
                          "shift_of_the_cut": {k: cut[k] - tail[k] for k in ("s", "p")},
                          "electrons_beyond_the_table": tail["electrons_beyond_the_table"], "table_ends_at": model["table_ends_at"],
                          "coulomb_tail_at_the_end": model["coulomb_tail_at_the_end"],
                          "perdew_wang": {k: model["pw"]["coulomb_tail"][k] for k in ("s", "p")}},
               "pseudopotential": {"file": model["file"], "sha256": model["sha256"], "model_core_density": model["model_core_density"]},
               "octopus_against_the_radial_tail": {h: max(abs(o[h][k] - tail[k]) for k in ("s", "p")) for h in o},
               "salmon_against_the_radial_cut": {h: max(abs(v[k] - cut[k]) for k in ("s", "p")) for h, v in converged.items()},
               "salmon_minus_octopus": {h: {k: s[h][k] - o[h][k] for k in ("s", "p")} for h in s if h in o},
               "salmon_splitting_over_spacing_squared": {h: v["p_splitting"] / float(h) ** 2 for h, v in s.items()}}
        row["salmon_against_the_radial_cut_largest"] = max(row["salmon_against_the_radial_cut"].values())
        row["octopus_against_the_radial_tail_at_the_finest"] = max(row["octopus_against_the_radial_tail"][h] for h in FINEST)
        if ref:
            row["reference"] = {"s": ref["s"]["all_electron"], "p": ref["p"]["all_electron"],
                                "pseudopotential": {"s": ref["s"]["pseudopotential"], "p": ref["p"]["pseudopotential"]},
                                "radial_perdew_wang_minus_reference": {k: model["pw"]["coulomb_tail"][k] - ref[k]["all_electron"] for k in ("s", "p")}}
            row["octopus_against_the_reference"] = {h: max(abs(o[h][k] - ref[k]["all_electron"]) for k in ("s", "p")) for h in o}
            row["octopus_against_the_reference_at_the_finest"] = max(row["octopus_against_the_reference"][h] for h in FINEST)
        out[atom] = row
    return out


def main():
    with open(os.path.join(DATA, "extract.json")) as f:
        e = json.load(f)
    with open(os.path.join(DATA, "pseudo_atom.json")) as f:
        model = json.load(f)
    lad = ladder(e["ladder"])
    gs = ground_states(e["ground_states"], e["attempts_without_a_result"], model["atoms"])
    summary = {
        "octopus_accepted": bool(all(a["octopus_accepted"] for a in gs.values())),
        "octopus_at_the_reference": bool(all(a["octopus_against_the_reference_at_the_finest"] <= REFERENCE_TOL for a in gs.values())),
        "octopus_against_the_reference_largest": max(a["octopus_against_the_reference_at_the_finest"] for a in gs.values()),
        "codes_agree": bool(all(a["codes_agree"] for a in gs.values())),
        "p_difference_largest": max(max(a["p_difference_at_the_finest"]) for a in gs.values()),
        "radial_accounts_for_both": bool(all(a["salmon_against_the_radial_cut_largest"] <= CUT_TOL
                                             and a["octopus_against_the_radial_tail_at_the_finest"] <= REFERENCE_TOL for a in gs.values())),
        "radial_largest_deviation": max(max(a["salmon_against_the_radial_cut_largest"], a["octopus_against_the_radial_tail_at_the_finest"])
                                        for a in gs.values()),
        "salmon_last_row_of_the_table": sorted({g["pseudopotential_as_read"]["last_row"] for g in e["attempts_without_a_result"]
                                                if "last_row" in g.get("pseudopotential_as_read", {})}),
        "salmon_local_column": sorted({g["pseudopotential_as_read"]["local_column"] for g in e["ground_states"].values()
                                       if "local_column" in g.get("pseudopotential_as_read", {})}),
        "tolerances": {"p_splitting": P_SPLIT_TOL, "codes": CODES_TOL, "reference": REFERENCE_TOL, "radial_cut": CUT_TOL},
        "stencil_check": model["stencil_check"], "pseudopotentials": model["source"]}
    summary["verdict"] = "pass" if summary["codes_agree"] else "agreement"
    costs = e.get("costs", [])
    ran = [c for c in costs if c["ran"]]
    out = {"runs": {"library": "3.2.0", "returned": "2026-12-13", "cluster": "Princeton Della", "codes": ["Octopus 15.1", "SALMON 2.2.2"],
                    "tasks": len(ran), "core_hours": round(sum(c["core_hours"] for c in ran), 1),
                    "core_hours_by_family": {f: round(sum(c["core_hours"] for c in ran if c["family"] == f), 1) for f in ("F2-11", "F5-2")},
                    "ladder_hours": {c["task"]: c["measured_hours"] for c in ran if c["family"] == "F2-11"},
                    "ladder_jobs": {c["task"]: c["jobs"] for c in ran if c["family"] == "F2-11"},
                    "kicks_not_run": len([c for c in costs if not c["ran"]]),
                    "kicks_not_run_core_hours": round(sum(c["estimated_hours"] * c["cores"] for c in costs if not c["ran"]))},
           "f2_11": lad, "f5_2": {"atoms": gs, **summary}}
    text = json.dumps(out, indent=1, sort_keys=True, default=float)
    for path in (OUT, PACKAGED):
        with open(path, "w") as f:
            f.write(text + "\n")
    print(f"F2-11: {lad['verdict']} (accepted {lad['accepted']}, steps {lad['largest_step_dev']:.1e}, ladder {lad['ladder_rms_db']:.3f} dB, "
          f"H{lad['largest_order']} {lad['largest_order_db']:+.2f} dB, {lad['ladder_rms_db_without_the_largest']:.3f} dB without it)")
    print(f"F5-2: {summary['verdict']} (p levels apart by up to {summary['p_difference_largest']:.4f} hartree; Octopus within "
          f"{summary['octopus_against_the_reference_largest']:.1e} of the reference; the radial pseudo-atom within "
          f"{summary['radial_largest_deviation']:.1e} of both codes)")


if __name__ == "__main__":
    main()
