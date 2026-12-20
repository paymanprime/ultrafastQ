"""The convergence-partner runs, re-analysed: docs/long_runs/2026-11-29_convergence_partners/data/derived.json and
its packaged copy src/ultrafastq/benchmarks/data/long_runs/2026-11-29_convergence_partners.json, read by the
comparisons of these runs (``benchmarks.long_runs.convergence_partners``).

The extract (docs/long_runs/2026-11-29_convergence_partners/extract.py) holds each family's values as the runs' merge
wrote them.  This script applies the criteria of docs/long_runs/2026-11-29_convergence_partners/specification.md,
stated before the runs, to those values, family by family, and compares its verdicts with the merge's; it adds the
quantities the comparisons quote (the largest change of a family, the spread of the estimators by the number of
waveforms, the routes' deviations by harmonic and box) and sorts the differences of level 2 of the reproduction by
their kind.

Usage: ``python docs/long_runs/2026-11-29_convergence_partners/analysis.py`` (seconds).
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(DATA, "derived.json")
PACKAGED = os.path.join(ROOT, "src", "ultrafastq", "benchmarks", "data", "long_runs", "2026-11-29_convergence_partners.json")


def _db(a, b):
    return 10.0 * math.log10(a / b)


def f1_1(e):
    r = e["runs"]
    ends = {k: v["end"] for k, v in r.items()}
    ch = {"lmax15_vs_base": ends["lmax15"] - ends["base"], "lmax2_vs_lmax15": ends["lmax2"] - ends["lmax15"],
          "dt2_vs_lmax2": ends["dt2_lmax2"] - ends["lmax2"], "lmax2_vs_base": ends["lmax2"] - ends["base"]}
    valid = all(v["status"] == "ok" for v in r.values())
    return {"ends": ends, "l_max": {k: v["l_max"] for k, v in r.items()}, "dt": {k: v["dt"] for k, v in r.items()},
            "depletion": {k: v["depletion"] for k, v in r.items()}, "changes": ch, "valid": valid, "tolerance": 0.1,
            "largest_change": max(abs(ch["lmax2_vs_lmax15"]), abs(ch["dt2_vs_lmax2"])),
            "certified": bool(valid and abs(ch["lmax2_vs_lmax15"]) <= 0.1 and abs(ch["dt2_vs_lmax2"]) <= 0.1)}


def f1_2(e):
    s, t, g = e["surface"], e["field_free_time"], e["end_at_2p8_isat_on_the_grid"]
    a = s["1.4"]["R90_vs_R60"]
    surface_ok = (abs(a["median_change_decades"]) <= 0.1 and a["end_change"] is not None and abs(a["end_change"]) <= 0.03)
    time_ok = all(abs(t[x]["median_change_decades"]) <= 0.1 for x in ("1.4", "2.8"))
    ends = [x for x in g["ends"] if x is not None]
    return {"surface": {x: {k: v for k, v in s[x].items()} for x in s}, "surface_converged": bool(surface_ok),
            "median_change_60_90": a["median_change_decades"], "end_change_60_90": a["end_change"],
            "field_free_time": t, "field_free_time_converged": bool(time_ok),
            "largest_field_free_median_change": max(abs(t[x]["median_change_decades"]) for x in t),
            "end_2p8": {"ends_up": g["ends"], "grid_top_up": g["grid_top_Up"][0], "on_the_grid": bool(g["on_the_grid"]),
                        "end_over_grid_top": (max(ends) / g["grid_top_Up"][0]) if ends else None,
                        "median_90_over_60_decades": s["2.8"]["R90_vs_R60"]["median_change_decades"]},
            "growth": dict(e["single_shot_growth"], tolerance=0.06),
            "runs": {k: {"R": v["R"], "post_time": v["post_time"], "end_over_up": v["end_over_up"], "median_5_8_Up": v["median_5_8_Up"],
                         "ionization": v["ionization"]} for k, v in e["runs"].items()}}


def f1_3(e):
    r = e["row"]
    return {"rms_db": r["qprop_rms_db"], "tolerance_db": 1.0, "within": bool(r["qprop_rms_db"] <= 1.0),
            "rms_db_at_dr_0p0125": r["qprop_rms_db_at_dr_0p0125"], "qprop_change_db": r["qprop_change_from_dr_0p0125_db"],
            "qprop_dr": r["qprop_grid"]["dr"], "qprop_initial_energy": r["qprop_initial_energy"],
            "qprop_initial_energy_minus_fe_dvr": r["qprop_initial_energy_minus_fe_dvr"], "l_max": r["l_max"], "n_c": r["n_c"],
            "depletion": r["depletion"]}


def f1_4(e):
    by = {}
    for key, row in e["table"].items():
        point, est, n = key.rsplit("|", 2)
        by.setdefault(est, {}).setdefault(n, {})[point] = row["spread"]
    worst = {est: {n: max(v.values()) for n, v in d.items()} for est, d in by.items()}
    best128 = min(w["n128"] for w in worst.values())
    return {"spread": by, "largest_spread": worst, "points": sorted({k.rsplit("|", 2)[0] for k in e["table"]}),
            "replicas": max(r["replicas"] for r in e["table"].values()), "tolerance": 0.5, "best_estimator_at_128": best128,
            "reaches": bool(best128 <= 0.5), "earlier_estimators_at_128": e["earlier_estimators_max_spread_n128"]}


def f1_5(e):
    r = e["runs"]
    dip = max(v["dipole_dev_max"] for v in r.values())
    acc = max(v["acceleration_dev_max"] for v in r.values())
    return {"runs": {k: {"l_max": v["l_max"], "dipole_dev_max": v["dipole_dev_max"], "acceleration_dev_max": v["acceleration_dev_max"],
                         "speedup": e["gpu_timing"][k]["speedup"], "gpu": v["gpu"], "cupy": v["cupy"], "numba_threads": v["numba_threads"]}
                     for k, v in r.items()},
            "dipole_dev_max": dip, "acceleration_dev_max": acc, "matches": bool(dip <= 1e-12 and acc <= 1e-11)}


def f1_6(e):
    v = e["velocity"]
    return {"bit_identical": bool(v["bit_identical"]), "speedup_1_thread": v["threads_1"]["speedup"], "cores": v["cores"],
            "speedup_all_threads": v["threads_192"]["speedup"], "l_max": v["l_max"], "n_radial": v["n_radial"]}


def f2_1(e):
    r = e["runs"]
    a, b = r["xe1690_full_ecut25"], r["xe1690_full_ecut30"]
    win = _db(a["yield_window_velocity"], b["yield_window_velocity"])
    rng = _db(a["yield_ps_range_velocity"], b["yield_ps_range_velocity"])
    ground = {k: v["ground_final"] for k, v in r.items()}
    g22 = min(v for k, v in ground.items() if k.startswith("xe2200"))
    enh = {k: {"window_ratio": v["velocity"]["window_ratio"], "max_bin_ratio": v["velocity"]["max_bin_ratio"],
               "max_bin_ev": v["velocity"]["max_bin_ev"],
               "decades_from_the_published_order": abs(math.log10(v["velocity"]["max_bin_ratio"] / 10.0))}
           for k, v in e["enhancement"].items()}
    e30 = enh["xe1690_ecut30"]
    return {"partner_window_db": win, "partner_range_db": rng, "partner_within_1db": bool(max(abs(win), abs(rng)) <= 1.0),
            "sequence_window_db": e["ecut_sequence_window_db_vs_last"], "ground_final": ground,
            "ground_final_2p2_um": g22, "below_saturation_2p2_um": bool(g22 >= 0.5), "enhancement": enh,
            "enhancement_within_half_a_decade": bool(e30["decades_from_the_published_order"] <= 0.5 and e30["window_ratio"] > 1.0)}


def f2_2(e):
    c = e["rmt_vs_tdcis_ecut30"]
    p = e["rmt_partners_rms_db"]
    return {"rms_db": c["rms_db_after_mean"], "mean_db": c["mean_db"], "tolerance_db": 3.0, "rmt_partners_db": p,
            "tdcis_partner_db": e["tdcis_ecut_partner_rms_db"], "partner_tolerance_db": 1.0,
            "partners_converged": bool(max(p.values()) <= 1.0 and e["tdcis_ecut_partner_rms_db"] <= 1.0),
            "within": bool(c["rms_db_after_mean"] <= 3.0),
            "rmt": {k: {"delta_t": v["delta_t"], "deltaR": v["deltaR"], "core_hours": v["core_hours"]} for k, v in e["rmt_runs"].items()}}


def f2_3(e):
    r = e["runs"]
    peak = {(v["l_max"], v["e_cut"]): v for v in r.values() if abs(v["intensity"] - 1.5e14) < 1e9}
    dg_l = peak[(18, 6.0)]["g"] - peak[(14, 6.0)]["g"]
    dr_l = peak[(18, 6.0)]["ratio"] / peak[(14, 6.0)]["ratio"] - 1.0
    de = {l: (peak[(l, 6.0)]["g"] - peak[(l, 4.0)]["g"], peak[(l, 6.0)]["ratio"] / peak[(l, 4.0)]["ratio"] - 1.0)
          for l in (14, 18) if (l, 4.0) in peak and (l, 6.0) in peak}
    l_e = min(de, key=lambda l: abs(de[l][0] - e["e_cut_4_to_6"]["dg"]))
    return {"g": {f"l{l}_e{int(c)}": v["g"] for (l, c), v in peak.items()}, "ratio": {f"l{l}_e{int(c)}": v["ratio"] for (l, c), v in peak.items()},
            "dg_l_max": dg_l, "dratio_l_max": e["l_max_14_to_18"]["dratio"], "dratio_l_max_relative": dr_l,
            "dg_e_cut": e["e_cut_4_to_6"]["dg"], "dratio_e_cut": e["e_cut_4_to_6"]["dratio"], "e_cut_pair_l_max": l_e,
            "converged_in_e_cut": bool(abs(e["e_cut_4_to_6"]["dg"]) <= 0.01 and abs(e["e_cut_4_to_6"]["dratio"]) <= 0.05),
            "converged_in_l_max": bool(abs(dg_l) <= 0.01 and abs(e["l_max_14_to_18"]["dratio"]) <= 0.05),
            "g_peak": e["g_peak_converged"], "g_focal": e["focal_average"]["g"], "ratio_focal": e["focal_average"]["ratio"],
            "measured": e["coherence_against_0p63"]["measured"], "focal_points": len(e["focal_average"]["intensities"])}


def f2_4(e):
    r = e["runs"]
    return {"chsh": {k: v["chsh_max"] for k, v in r.items()}, "ionized": {k: v["ionized"] for k, v in r.items()},
            "chsh_change": abs(r["14"]["chsh_max"] - r["12"]["chsh_max"]), "ionization_change": e["ionization_change_12_14"],
            "chsh_converged": bool(abs(r["14"]["chsh_max"] - r["12"]["chsh_max"]) <= 0.05),
            "converged": bool(abs(r["14"]["chsh_max"] - r["12"]["chsh_max"]) <= 0.05 and e["ionization_change_12_14"] <= 0.10)}


def f2_5(e):
    c = e["convergence"]
    return {"l_max": c["l_max"], "yield_rel": c["yield_rel"], "hhg_rms_db": c["hhg_rms_db"],
            "yields": {k: v["yield"] for k, v in e["library"].items()},
            "converged": bool(c["yield_rel"] <= 0.02 and c["hhg_rms_db"] <= 0.1)}


def f2_6(e):
    """A run is accepted when no step left the orbitals' orthonormality by more than 1e-3, the bound at which
    ``TDCASSCF.propagate`` stops a run since 3.2.0 (``max_defect``); the runs are of 3.1.3, which had no such bound."""
    r = e["runs"]
    nm = max(v["norm_max_minus_1"] for v in r.values())
    rec = e["records"]
    accepted = {k: bool(v["largest_defect"] <= 1e-3) for k, v in rec.items()}
    return {"norm_max_minus_1": {k: v["norm_max_minus_1"] for k, v in r.items()}, "largest_norm_minus_1": nm,
            "norm_at_most_one": bool(nm <= 1e-12), "dt_rel_dev": e["dt_rel_dev"], "step_converged": bool(e["dt_rel_dev"] <= 1e-3),
            "ladder_rms_db": e["ladder_rms_db_n5_n9"], "ladder_converged": bool(e["ladder_rms_db_n5_n9"] <= 1.0),
            "energy": {k: v["energy"] for k, v in r.items()}, "yield": {k: v["yield"] for k, v in r.items()},
            "norm_drift": {k: v["norm_drift"] for k, v in r.items()}, "norm_history": e["norm_history"],
            "records": rec, "accepted": accepted, "runs_accepted": bool(all(accepted.values())),
            "ladder_runs_accepted": bool(accepted["casscf_n5_s10"] and accepted["casscf_n9_s10"])}


def f2_7(e):
    lo, hi = 1.31, 1.39
    return {"beat_fs": e["beat_fs"], "sequence_fs": e["sequence_fs"], "gap_ev": e["gap_ev"], "bracket_fs": [lo, hi],
            "in_the_bracket": bool(lo <= e["beat_fs"] <= hi)}


def f2_8(e):
    return {"bond_dev_48_64": e["bond_dev_48_64"], "tolerance": 2e-2, "converged": bool(e["bond_dev_48_64"] <= 2e-2),
            "discarded": {k: v["discarded"] for k, v in e["runs"].items()}, "min_abs_C": {k: v["min_abs_C"] for k, v in e["runs"].items()},
            "full_coherence": e["full_coherence"]}


def f2_9(e):
    dev = {int(k): v["star_dev"] for k, v in e["cutoffs"].items()}
    seq = [dev[k] for k in sorted(dev)]
    return {"star_dev": {str(k): dev[k] for k in sorted(dev)}, "falls": bool(all(b < a for a, b in zip(seq, seq[1:]))),
            "at_cutoff_6": dev[6], "matches": bool(dev[6] <= 1e-4 and all(b < a for a, b in zip(seq, seq[1:]))),
            "mps_vs_chain": {k: v.get("mps_vs_chain") for k, v in e["cutoffs"].items() if v.get("mps_vs_chain") is not None}}


def f2_10(e):
    """The runs name a state by the library's s = e^(2 xi), the variance of the amplitude quadrature over the coherent
    state's.  The reference's results belong to the assignment of its Eq. (9), in which its s is the variance of the
    phase quadrature (record delapena2025qed): the reference's s is 1/s of the runs."""
    orders = sorted(int(k) for k in e["plateau_ratios_s5_by_order"])

    def plateau(run_s):
        by = {q: e["exact_ratios_by_s"][run_s][str(q)] for q in orders}
        return math.exp(sum(math.log(v) for v in by.values()) / len(by)), by
    ref = {}
    for run_s, ref_s in (("0.2", "5"), ("5", "0.2"), ("25", "0.04")):
        ratio, by = plateau(run_s)
        ref[ref_s] = {"plateau_ratio": ratio, "fundamental_ratio": e["exact_ratios_by_s"][run_s]["1"], "by_order": by,
                      "runs_s": float(run_s)}
    as_scored = e["plateau_ratio_s5"]
    return {"step_rms_decades": e["step_rms_decades"], "step_converged": bool(max(e["step_rms_decades"]) <= 0.1),
            "orders": orders, "by_reference_s": ref,
            "plateau_ratio": ref["5"]["plateau_ratio"], "fundamental_ratio": ref["5"]["fundamental_ratio"],
            "falls": bool(ref["5"]["plateau_ratio"] < 0.9 and abs(ref["5"]["fundamental_ratio"] - 1.0) < 0.05),
            "rises_at_the_inverse": bool(ref["0.2"]["plateau_ratio"] > 1.0),
            "falls_as_the_runs_scored_it": bool(as_scored < 0.9), "plateau_ratio_as_the_runs_scored_it": as_scored,
            "ehrenfest_ratio_at_reference_s_0p2": e["mtef_plateau_ratio_s5"],
            "norms": {k: v["norm"] for k, v in e["runs"].items()}}


def f3_1(e):
    tol = e["tolerance"]
    cases = {}
    for name, c in e["cases"].items():
        lib, par = c["luna_rtol1e-11"], c["luna_partner_1e-12_vs_1e-11"]
        cases[name] = {"library_vs_luna": {k: lib[k] for k in tol}, "luna_partner": {k: par[k] for k in tol},
                       "consistent": bool(all(abs(lib[k]) <= tol[k] for k in tol) and all(abs(par[k]) <= tol[k] / 4 for k in tol))}
    return {"cases": cases, "tolerance": tol, "consistent": bool(all(c["consistent"] for c in cases.values())),
            "largest": {k: max(abs(c["library_vs_luna"][k]) for c in cases.values()) for k in tol},
            "looser_tolerances_luna_minus_library_I": e["looser_tolerances_luna_minus_library_I"]}


def f4_1(e):
    photons = {"a14": 196, "a20": 400, "a28": 784}
    routes = ("P", "W16", "Q16")
    out = {}
    for name, c in e["cases"].items():
        box = c["box_change_240_480"]
        dev = c["480"]["deviation"]
        out[name] = {"photons": photons[name], "box_change": {k: max(v) for k, v in box.items()},
                     "box_change_largest": max(max(v) for v in box.values()),
                     "h3_h5_largest": max(max(dev[r][:2]) for r in routes),
                     "h7_h9_best": max(min(dev[r][i] for r in routes) for i in (2, 3)),
                     "deviation_480": {r: dev[r] for r in dev}, "norm_480": c["480"]["norm"]}
    t = e["tolerances"]
    return {"cases": out, "tolerances": t,
            "box_change_largest": max(c["box_change_largest"] for c in out.values()),
            "box_change_exact_largest": max(c["box_change"]["exact"] for c in out.values()),
            "h3_h5_largest": max(c["h3_h5_largest"] for c in out.values()),
            "h7_h9_best_largest": max(c["h7_h9_best"] for c in out.values()),
            "box_converged": bool(max(c["box_change_largest"] for c in out.values()) <= t["box"]),
            "routes_at_h3_h5": bool(max(c["h3_h5_largest"] for c in out.values()) <= t["h3_h5"]),
            "a_route_at_h7_h9": bool(max(c["h7_h9_best"] for c in out.values()) <= t["h7_h9"])}


def _tddft_acceptance(own):
    """The acceptance of the two codes' kicked runs from what they wrote about themselves (the checks of
    ``ultrafastq.benchmarks.independent.tddft_outputs``): the ground state's outer p shell degenerate, the two codes'
    p levels within 5e-3 hartree, SALMON's energy conserved after the kick within 1 % of what the kick gave; and how
    far the two dipoles agree while the response is still the kick's (the first two atomic units)."""
    from ultrafastq.benchmarks.independent.tddft_outputs import energy_conservation, ground_state_checks, ground_states_agree
    out = {}
    for atom, r in own.items():
        oc = ground_state_checks([x[0] for x in r["octopus_eigenvalues"]], [x[1] for x in r["octopus_eigenvalues"]])
        sa = ground_state_checks([x[0] for x in r["salmon_eigenvalues"]], [x[1] for x in r["salmon_eigenvalues"]])
        both = ground_states_agree(oc, sa)
        en = energy_conservation([x[0] for x in r["salmon_energy"]], [x[1] for x in r["salmon_energy"]])
        a, b = r["octopus_dipole_early"], r["salmon_dipole_early"]
        at_t = {round(t, 6): x for t, x in zip(b["t"], b["dipole"])}          # the two records start one sample apart
        pairs = [(x, at_t[round(t, 6)]) for t, x in zip(a["t"], a["dipole"]) if round(t, 6) in at_t and 0.0 < t <= 2.0 + 1e-9]
        top = max(abs(x) for x, _ in pairs)
        early = math.sqrt(sum((x - y) ** 2 for x, y in pairs) / len(pairs)) / top if top > 0 else float("nan")
        out[atom] = {"octopus_ground_state": oc, "salmon_ground_state": sa, "p_levels": both, "salmon_energy": en,
                     "early_dipole_rel_rms": early, "octopus_accepted": bool(oc["accepted"]),
                     "salmon_accepted": bool(sa["accepted"] and en["conserved"] and both["agree"])}
    return out


def f5_1(e):
    st = e["tddft_status"]
    at = {k: {"octopus_vs_salmon_rel_rms": v["octopus_vs_salmon_rel_rms"], "octopus_vs_tdcis_rms_db": v["octopus_vs_tdcis_rms_db"],
              "pulse_hhg_rms_db": v["pulse_hhg_rms_db"]} for k, v in e["atoms"].items()}
    acc = _tddft_acceptance(e["own_outputs"])
    return {"lines": st, "ran": sum(1 for v in st.values() if v == "ran"), "lines_ran": bool(all(v == "ran" for v in st.values())),
            "atoms": at, "codes_agree": bool(all(v["octopus_vs_salmon_rel_rms"] <= 0.10 for v in at.values())),
            "acceptance": acc, "octopus_accepted": bool(all(v["octopus_accepted"] for v in acc.values())),
            "salmon_accepted": bool(all(v["salmon_accepted"] for v in acc.values())),
            "tddft_against_tdcis": e["tddft_against_tdcis"], "octopus": "15.1", "salmon": "2.2.2",
            "environment_settings": ["Octopus's pseudopotential set pseudodojo_lda", "SALMON's restart directory for the TDDFT stage",
                                     "the bracket of the one unbracketed unit in the units row of Octopus's multipoles"]}


def _kind(first):
    """The kind of a rule's differences, from its first differences: text, structure, or the largest relative one."""
    kinds = set()
    for path, a, b, rel in first:
        if a == "missing in the rerun":
            kinds.add("a key the rerun does not write")
        elif isinstance(a, str) and a.startswith("length "):
            kinds.add("a list of another length")
        elif isinstance(a, str):
            kinds.add("a text")
        elif rel is not None and rel > 1e-2:
            kinds.add("a value beyond 1 %")
        else:
            kinds.add("a value within 1 %")
    return kinds


def _same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(a - b) <= 1e-9 * max(abs(a), abs(b), 1e-300)
    return a == b


def _against_the_release_machine(cluster_rule, local_rule):
    """A rule that differed on the cluster against its rerun on the release machine: for every difference from the stored
    output that the cluster's report lists (its first ones), whether the release machine's rerun gives the cluster's
    value (the stored output was older than the code) or the stored one (the machines differ), or neither."""
    equal = machine = neither = 0
    for out, c in cluster_rule["outputs"].items():
        lo = local_rule["outputs"].get(out, {})
        listed = {d[0]: d[2] for d in lo.get("first", [])}
        full = lo.get("differences", 0) <= len(lo.get("first", []))          # the release machine's report lists them all
        for path, stored, cl, _ in c["first"]:
            if path in listed:
                if _same(cl, listed[path]):
                    equal += 1
                else:
                    neither += 1
            elif full:                                           # not among this machine's differences: it gave the stored value
                machine += 1
    n = equal + machine + neither
    if n == 0:
        verdict = "not decided by the listed differences"
    elif equal == n:
        verdict = "the stored output was older than the code"
    elif machine == n:
        verdict = "the machines differ"
    else:
        verdict = "both"
    return {"listed": n, "the_cluster_s_value": equal, "the_stored_value": machine, "another_value": neither,
            "status_on_the_release_machine": local_rule["status"], "verdict": verdict}


#: Why each rule that differed on the cluster differed, assigned after the reruns on the release machine (the verdicts
#: of _against_the_release_machine and the differences each lists): its stored output was older than the code (the
#: rerun here gives the cluster's values; the outputs are regenerated in this release), a fault of the library that
#: made the result depend on the machine (corrected in this release), texts or package versions that the rule now
#: writes or ignores, or values that the round-off moves between machines beyond the rule's tolerance (quantities that
#: amplify it, ends at thresholds); the stored suite reads the others' outputs.
CAUSES = {
    "older": ("clamp_theory", "clamp_universality", "engine_numbers_sfa", "engines_supermodes", "ensemble_levels",
              "fock_convergence", "native_tdse3d_argon_grids", "node_scan", "observability_certified", "qed_mode_chain",
              "quantum_orbits", "sfa_electron_clamp", "tdse3d_kernels_and_fields"),
    "corrected": ("engines_kraken_argon", "engines_manybody", "engines_nuclear_motion", "engines_xuv_tdcis_sbe"),
    "texts": ("dyson_reference", "headroom_replicas_analysis", "native_tdse3d_analysis", "pyscf_h2plus"),
    "round_off": ("clamp_focusing", "engines_emulators", "engines_stochastic", "focused_end_measures", "ionic_coherence_ata"),
    "suite": ("validation_suite",),
}


def f6_1(e, reruns=None):
    rules = e["rules"]
    by = {}
    for n, r in rules.items():
        by.setdefault(r["status"], []).append(n)
    cause = {}
    for n in by.get("differs", []):
        kinds, largest = set(), 0.0
        for o in rules[n]["outputs"].values():
            kinds |= _kind(o["first"])
            largest = max(largest, o["max_rel"] or 0.0)
        if largest > 1e-2:
            kinds.add("a value beyond 1 %")
        if kinds <= {"a text"}:
            c = "texts only"
        elif kinds <= {"a text", "a key the rerun does not write"}:
            c = "keys the rerun does not write"
        elif "a value beyond 1 %" in kinds or "a list of another length" in kinds:
            c = "values beyond 1 %"
        else:
            c = "values within 1 %"
        cause[n] = {"cause": c, "largest_relative": largest, "outputs": len(rules[n]["outputs"])}
    by_cause = {}
    for n, c in cause.items():
        by_cause.setdefault(c["cause"], []).append(n)
    out = {"library": e["library"], "rules": len(rules), "by_status": {k: sorted(v) for k, v in by.items()},
           "counts": {k: len(v) for k, v in by.items()}, "seconds": e["seconds"], "jobs": e["jobs"], "cpus": e["cpus"],
           "differs": cause, "by_cause": {k: sorted(v) for k, v in sorted(by_cause.items())},
           "reproduces": bool(not by.get("differs") and not by.get("failed"))}
    if reruns:
        rows = {n: _against_the_release_machine(rules[n], reruns["rules"][n]) for n in by.get("differs", []) if n in reruns["rules"]}
        verdicts = {}
        for n, r in rows.items():
            verdicts.setdefault(r["verdict"], []).append(n)
        cause = {n: c for c, ns in CAUSES.items() for n in ns}
        unassigned = sorted(set(by.get("differs", [])) - set(cause))
        if unassigned:
            raise SystemExit(f"f6_1: rules without a cause: {unassigned}")
        out["release_machine"] = {"library": reruns["library"], "rules": rows, "not_rerun": sorted(set(by.get("differs", [])) - set(rows)),
                                  "by_verdict": {k: sorted(v) for k, v in sorted(verdicts.items())},
                                  "by_cause": {c: sorted(n for n in by.get("differs", []) if cause[n] == c) for c in CAUSES}}
    return out


#: the merge's verdicts beside this script's: (family, key of this analysis, the merge's check)
VERDICTS = (("f1_1", "certified", "check_f1_1_strong_node_certified"), ("f1_2", "surface_converged", "check_f1_2_end_converged_in_the_surface"),
            ("f1_2", "field_free_time_converged", "check_f1_2_converged_in_the_field_free_time"),
            ("f1_4", "reaches", "check_f1_4_trajectory_estimators_reach_half_an_order"),
            ("f1_5", "matches", "check_f1_5_cupy_matches_the_numba_batch"), ("f2_1", "partner_within_1db", "check_f2_1_e_cut_within_1db"),
            ("f2_1", "below_saturation_2p2_um", "check_f2_1_runs_below_saturation"), ("f2_3", "converged_in_l_max", "check_f2_3_coherence_converged"),
            ("f2_4", "converged", "check_f2_4_bell_value_converged_in_l"), ("f2_5", "converged", "check_f2_5_he_converged_in_l_max"),
            ("f2_6", "norm_at_most_one", "check_f2_6_norm_at_most_one"), ("f2_6", "step_converged", "check_f2_6_step_converged_1e-3"),
            ("f2_6", "ladder_converged", "check_f2_6_ladder_converged_1db"), ("f2_7", "in_the_bracket", "check_f2_7_beat_in_the_measured_bracket"),
            ("f2_8", "converged", "check_f2_8_degenerate_modes_converged"), ("f2_9", "matches", "check_f2_9_chain_matches_the_star"),
            ("f2_10", "step_converged", "check_f2_10_converged_in_the_step"), ("f2_10", "falls_as_the_runs_scored_it", "check_f2_10_plateau_falls_with_phase_squeezing"),
            ("f3_1", "consistent", "check_f3_1_uppe_against_luna_converged"), ("f4_1", "box_converged", "check_f4_1_box_converged"),
            ("f4_1", "routes_at_h3_h5", "check_f4_1_routes_at_h3_h5"), ("f4_1", "a_route_at_h7_h9", "check_f4_1_a_route_at_h7_h9"),
            ("f5_1", "lines_ran", "check_f5_1_tddft_lines_ran"), ("f5_1", "codes_agree", "check_f5_1_codes_agree_within_10pct"))


def main():
    import ultrafastq
    with open(os.path.join(DATA, "extract.json")) as f:
        e = json.load(f)
    reruns = None
    if os.path.exists(os.path.join(DATA, "level2_release_machine.json")):
        with open(os.path.join(DATA, "level2_release_machine.json")) as f:
            reruns = json.load(f)
    out = {"library": ultrafastq.__version__,
           "runs": {"library": e["library"], "returned": e["returned"], "cluster": e["cluster"], "tasks": e["costs"]["tasks"],
                    "completed": e["costs"]["completed"], "core_hours": e["costs"]["core_hours"]}}
    for name, fn in (("f1_1", f1_1), ("f1_2", f1_2), ("f1_3", f1_3), ("f1_4", f1_4), ("f1_5", f1_5), ("f1_6", f1_6), ("f2_1", f2_1),
                     ("f2_2", f2_2), ("f2_3", f2_3), ("f2_4", f2_4), ("f2_5", f2_5), ("f2_6", f2_6), ("f2_7", f2_7), ("f2_8", f2_8),
                     ("f2_9", f2_9), ("f2_10", f2_10), ("f3_1", f3_1), ("f4_1", f4_1), ("f5_1", f5_1), ("f6_1", f6_1)):
        out[name] = fn(e[name]) if name != "f6_1" else fn(e[name], reruns)
    rows = [[fam, key, check, bool(out[fam][key]), bool(e[fam][check])] for fam, key, check in VERDICTS]
    out["merge"] = {"verdicts": rows, "verdicts_equal": all(r[3] == r[4] for r in rows),
                    "passed": len(e["merge_passed"]), "failed": len(e["merge_failed"])}
    text = json.dumps(out, indent=1, sort_keys=True, default=float)
    for path in (OUT, PACKAGED):
        with open(path, "w") as f:
            f.write(text + "\n")
    print("verdicts equal to the merge's:", out["merge"]["verdicts_equal"], [r[:3] for r in rows if r[3] != r[4]])


if __name__ == "__main__":
    main()
