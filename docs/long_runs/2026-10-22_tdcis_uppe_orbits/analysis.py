"""The atom and medium engines on the cluster (returned 2026-10-22): the numbers the library and the papers take from
it.

Inputs: docs/long_runs/2026-10-22_tdcis_uppe_orbits/data/ (docs/long_runs/2026-10-22_tdcis_uppe_orbits/extract.py): the
operator's merge ``summary_phase_b.json`` (the bundle of ultrafastq 2.22.0, its measures, checks and cells stated in
the specification before the runs; the merge of PB-1, PB-7 and PB-8 reproduced bit for bit from the returned outputs
with the library), the report, the task costs, ``raw/external.json`` (the independent codes' run
metadata and the operator's diagnostic of the RMT runs, which the merge's reader refused).

What is re-analysed here:
* the cells and checks of the merge, condensed to their decisions, values and criteria;
* the cells tdcis-single-orbital and tdcis-xenon-giant-resonance against RMT, which the merge left incomplete (its reader required the field on the dipole's samples; RMT
  writes it at mid-step times): scored from the operator's cross-sections of RMT's base runs (outer
  box 403.2 a.u.) against the shipped TDCIS curves, with the cells' tolerances and RMT's convergence in the box
  (``rmt_cells``);
* the tasks and core-hours by family; what failed and why;
* the readings of the authors' decisions (``benchmarks.decisions``): PB-6's norm against a tolerance
  that scales with the step count (``norm_tolerance = steps``); PB-7's table rebuilt from the stored nodes
  (``raw/pb7.npz``) on the full grid (it reproduces the merge's held-out quantile) and on the grid trimmed to
  depletion below 0.7 (``table_depletion = trimmed``), and the criterion restated as intensity below I_sat
  (``below_isat``);
* eTraj.jl's measures for the live comparison of record ``photoelectron_orbits_etraj``: the asymmetry
  and <cos^2 theta> of the direct electrons of its ctmc3d and scts2d maps (``raw/etraj_maps.npz``) with PB-5's
  functions, which reproduce the merge's values, and their changes from the half-density grid.

Outputs: docs/long_runs/2026-10-22_tdcis_uppe_orbits/data/derived.json and its packaged copy
src/ultrafastq/benchmarks/data/long_runs/2026-10-22_tdcis_uppe_orbits.json, which the checks of these runs and the cells read.
"""
import csv
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(ROOT, "docs", "long_runs", "2026-10-22_tdcis_uppe_orbits", "data")
RAW = os.path.join(DATA, "raw")
PACKAGED = os.path.join(ROOT, "src", "ultrafastq", "benchmarks", "data", "long_runs/2026-10-22_tdcis_uppe_orbits.json")
SOURCE = "the TDCIS, UPPE and orbit runs (Princeton Della; ultrafastq 2.22.0; returned 2026-10-22)"
#: the shipped TDCIS weak-pulse curves the RMT cells compare with (peak, FWHM in eV; pb1/weak_route_* of the merge)
TDCIS = {"full": (108.63, 44.23), "full_4d": (105.56, 41.13)}
RMT_RUNS = {"tdcis-xenon-giant-resonance-rmt": ("xe_weak_3targets", "full"), "tdcis-xenon-4d-rmt": ("xe_weak_4d", "full_4d")}


def _round(x, n=6):
    if isinstance(x, dict):
        return {k: _round(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, n) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(f"{float(x):.{n}g}") if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _condense(x, depth=0):
    """Numbers, texts and flags; lists of at most 40 entries; nested to five levels."""
    if isinstance(x, dict):
        return {k: _condense(v, depth + 1) for k, v in x.items() if depth < 5}
    if isinstance(x, list):
        return [_condense(v, depth + 1) for v in x] if len(x) <= 40 else f"{len(x)} entries"
    return x


#: the record modules the merge names, under their names in the library
MODULES = {"records_phase_b_atoms": "records_engines_atoms", "records_phase_b_media": "records_engines_media"}


def _current_modules(text):
    """The merge's ``text`` with the library's record modules under their current names."""
    if isinstance(text, str):
        for old, new in MODULES.items():
            text = text.replace(old + ".", new + ".")
    return text


def rmt_cells(ext: dict) -> dict:
    """The cells tdcis-single-orbital and tdcis-xenon-giant-resonance against RMT: RMT's base runs (outer box 403.2 a.u.) against the shipped TDCIS curves, with the cells'
    tolerances (5 eV in the peak, 10 eV in the FWHM) and RMT's convergence rule (the peak and the FWHM move by less than
    1 eV when the box is doubled to 806.4 a.u.). The cross-sections are the operator's (each run's run_meta.json,
    "convergence"): the library's manybody.tdcis.absorption_cross_section on RMT's dipole with RMT's field interpolated
    to the dipole's times (60-200 eV, damping 0.005 a.u., the sign that makes the integral positive). The operator's
    check rmt_weak_check.json names the runs as they were before the renaming: its base is the 201.6 a.u. partner and its
    "_box2x" the base run, whose values must equal run_meta's; with the library's
    pulse at the dipole's times in place of RMT's field the peak moves by at most 6e-3 eV, so the half-step offset of
    RMT's field does not matter at this precision."""
    chk = ext.get("external_build/rmt/rmt_weak_check.json", {})
    metas = {k.split("/")[-2]: v for k, v in ext.items() if k.endswith("run_meta.json")}
    out = {}
    for cell, (run, curve) in RMT_RUNS.items():
        m = metas[run]
        conv = m["convergence"]
        base = conv[next(k for k in conv if k.endswith("(this run)"))]
        if abs(float(m["outer_box_au"]) - 403.2) > 1e-9:
            raise SystemExit(f"{run}: the base run's box is {m['outer_box_au']} a.u., not 403.2")
        same = chk[run + "_box2x"]
        ident = max(abs(same["peak"][k] - base[k]) for k in ("peak_ev", "fwhm_ev", "height_mb"))
        if ident > 1e-9:
            raise SystemExit(f"{run}: the operator's check of the base run differs from its run_meta ({ident})")
        p0, w0 = TDCIS[curve]
        dp, dw = base["peak_ev"] - p0, base["fwhm_ev"] - w0
        c806, c201 = conv["change_403_to_806"], conv["change_201_to_403"]
        converged = bool(abs(c806["peak_ev"]) < 1.0 and abs(c806["fwhm_ev"]) < 1.0)
        within = bool(abs(dp) <= 5.0 and abs(dw) <= 10.0)
        out[cell] = {"run": run, "outer_box_au": float(m["outer_box_au"]), "tdcis_curve": curve,
                     "rmt_peak_ev": base["peak_ev"], "rmt_fwhm_ev": base["fwhm_ev"], "rmt_height_mb": base["height_mb"],
                     "tdcis_peak_ev": p0, "tdcis_fwhm_ev": w0, "peak_difference_ev": dp, "fwhm_difference_ev": dw,
                     "tolerance_ev": {"peak": 5.0, "fwhm": 10.0}, "within_tolerance": within,
                     "box_806_change_ev": {"peak": c806["peak_ev"], "fwhm": c806["fwhm_ev"]},
                     "box_201_change_ev": {"peak": c201["peak_ev"], "fwhm": c201["fwhm_ev"]},
                     "converged_in_the_box": converged,
                     "library_pulse_peak_change_ev": abs(same["peak_with_library_pulse_at_dipole_times"]["peak_ev"] - base["peak_ev"]),
                     "operator_check_identity": ident,
                     "partner_201_quoted_in_2_23_0": {"peak_ev": chk[run]["peak"]["peak_ev"], "fwhm_ev": chk[run]["peak"]["fwhm_ev"]},
                     "field_deviation_over_E0": same.get("field_deviation_over_E0"), "sign_from_integral": same.get("sign_from_integral"),
                     "samples": same.get("n_samples"), "dt": same.get("dt"),
                     "verdict": ("consistent" if within else "inconsistent") if converged else "pending",
                     "source": "the operator's cross-sections of RMT's base run (run_meta.json): the library's absorption_cross_section "
                               "with RMT's field interpolated to the dipole's times"}
    out["runs"] = {k: {kk: v.get(kk) for kk in ("model", "targets", "L_max", "outer_box_au", "delta_t", "steps", "core_hours", "version")}
                   for k, v in sorted(metas.items())}
    return out


#: PB-6's runs (families/pb6.py of the bundle): two cycles of 200 samples, each sample 12 steps of dt <= 0.05 a.u.
PB6_STEPS = 2 * 200 * 12
#: PB-7 (families/pb7.py of the bundle): 24 intensities, four CEPs on [0, pi), odd orders to H61, I_sat of the pulse
PB7_INTENSITIES = tuple(float(f"{x:.6e}") for x in np.geomspace(1.0e14, 4.0e14, 24))
PB7_ORDERS = tuple(range(3, 62, 2))
PB7_ISAT = 4.8e14


def _pb7_held_out(base: dict, intensities) -> dict:
    """The merge's held-out test (families/pb7.py of the bundle): the table of the even intensity nodes predicts the odd
    ones inside it; the 95 % quantile of |D_pred - D| over the table's own estimate on the plateau entries (|D| at least
    1e-3 of the node's largest)."""
    import math

    from ultrafastq.media.response_table import ResponseTable, interpolation_error
    I = np.array(intensities)
    ceps = [k * math.pi / 4 for k in range(4)]
    full = tuple(ceps) + tuple(c + math.pi for c in ceps)

    def lookup(intensity, cep, wavelength, _I=I):
        i = int(np.argmin(np.abs(_I - intensity)))
        c, sign = float(cep), 1.0
        if c >= math.pi - 1e-9:
            c, sign = c - math.pi, -1.0
        ax, D, dep = base[(float(_I[i]), round(c, 10))]
        return ax, sign * D, {"depletion": dep}
    tab = ResponseTable.build(lookup, tuple(I), ceps=full, wavelengths=(800.0,), orders=PB7_ORDERS, model="TDSEAtom3D (pb7)")
    even = tab._subset("intensity", list(range(0, I.size, 2)))
    err = interpolation_error(even)
    odd = [i for i in range(1, I.size, 2) if i < I.size - 1]
    Ip, Cp = np.meshgrid(I[odd], np.array(full), indexing="ij")
    pred = even(Ip.ravel(), Cp.ravel(), np.full(Ip.size, 800.0))
    est = even.error_at(err, Ip.ravel(), Cp.ravel(), np.full(Ip.size, 800.0))
    true = np.stack([tab.D[:, i, j, 0] for i in odd for j in range(len(full))], axis=0)
    a = np.abs(true.T)
    plate = (a >= 1e-3 * np.max(a, axis=0, keepdims=True)).T
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.abs(pred - true) / est
    r = ratio[plate & np.isfinite(ratio)]
    return {"intensities": int(I.size), "intensity_max": float(I.max()), "held_out_nodes": len(odd),
            "quantile_95": float(np.quantile(r, 0.95)), "points": int(r.size), "largest": float(r.max())}


def decision_readings(S: dict) -> dict:
    """PB-6 and PB-7 under every option of benchmarks.decisions (the defaults are the merge's checks)."""
    import math
    eps = float(np.finfo(float).eps)
    norm = float(S["pb6"]["checks"]["norm_at_most_one"]["value"])
    tol_steps = max(1e-12, 10 * PB6_STEPS * eps)
    pb6 = {"norm_max": norm, "excess": norm - 1.0, "steps": PB6_STEPS, "tolerance_fixed": 1e-12, "tolerance_steps": tol_steps,
           "pass_fixed": bool(norm - 1.0 <= 1e-12), "pass_steps": bool(norm - 1.0 <= tol_steps)}
    z = np.load(os.path.join(RAW, "pb7.npz"), allow_pickle=False)
    meta = json.loads(str(z["__meta__"]))
    base = {}
    for I in PB7_INTENSITIES:
        for c in (k * math.pi / 4 for k in range(4)):
            n = f"node_I{I:.3e}_c{c:.4f}_base"
            base[(I, round(c, 10))] = (np.asarray(z[n + "__axis_odd"], float), np.asarray(z[n + "__D_odd"], complex),
                                       float(meta[n]["depletion"]), float(meta[n]["norm_max"]))
    dep = {I: max(base[(I, round(c, 10))][2] for c in (k * math.pi / 4 for k in range(4))) for I in PB7_INTENSITIES}
    norm7 = max(v[3] for v in base.values())
    full = _pb7_held_out({k: v[:3] for k, v in base.items()}, PB7_INTENSITIES)
    stored = float(S["pb7"]["cells"]["response-table-3d"]["held_out_ratio_quantile"])
    full["reproduces_the_merge"] = bool(abs(full["quantile_95"] / stored - 1) <= 1e-9)
    keep = [I for I in PB7_INTENSITIES if dep[I] < 0.7]
    trimmed = _pb7_held_out({k: v[:3] for k, v in base.items()}, keep)
    trimmed.update(depletion_max=max(dep[I] for I in keep), dropped_nodes=4 * (len(PB7_INTENSITIES) - len(keep)))
    norm_ok = bool(norm7 <= 1 + 1e-12)
    other_checks = all(v.get("pass") is not False for k, v in S["pb7"]["checks"].items() if k != "norm_and_depletion")
    pass7 = {"stated": bool(S["pb7"]["checks"]["norm_and_depletion"]["pass"]),
             "trimmed": bool(norm_ok and trimmed["depletion_max"] < 0.7),
             "below_isat": bool(norm_ok and max(PB7_INTENSITIES) < PB7_ISAT)}
    q = {"stated": full["quantile_95"], "trimmed": trimmed["quantile_95"], "below_isat": full["quantile_95"]}
    verdict = {k: ("consistent" if (pass7[k] and other_checks and q[k] <= 1.0) else "inconsistent") for k in pass7}
    return {"pb6_norm": pb6,
            "pb7_table": {"full": full, "trimmed": trimmed, "isat_wcm2": PB7_ISAT, "depletion_max": max(dep.values()),
                          "norm_max": norm7, "depletion_by_intensity": {f"{I:.3e}": dep[I] for I in PB7_INTENSITIES},
                          "check_passes": pass7, "quantile_used": q, "verdict": verdict}}


#: PB-5 (families/pb5.py of the bundle): 1e14 W/cm^2, 800 nm (omega 0.057), the window 0.02 a.u. <= E <= 2 U_p
PB5_OMEGA, PB5_E0 = 0.057, float(np.sqrt(1e14 / 3.50944758e16))


def _etraj_measures_3d(dPdE_dOmega, ee, cc):
    from ultrafastq.benchmarks.records_engines_atoms import _orbits_measures
    up = PB5_E0**2 / (4 * PB5_OMEGA**2)
    r = _orbits_measures(0.5 * (ee[1:] + ee[:-1]), 0.5 * (cc[1:] + cc[:-1]), np.diff(cc), dPdE_dOmega, PB5_OMEGA, 0.02, 2 * up)
    return {"asym": r["asym"], "cos2": r["cos2"]}


def _etraj_measures_2d(spec, axis):
    from ultrafastq.benchmarks.independent.external_outputs import etraj_momentum_density
    up = PB5_E0**2 / (4 * PB5_OMEGA**2)
    d = etraj_momentum_density({"axes": {"px": axis, "py": axis}, "momentum_spec": spec})
    px, py = np.meshgrid(d["centres"]["px"], d["centres"]["py"], indexing="ij")
    E = 0.5 * (px**2 + py**2)
    sel = (E >= 0.02) & (E <= 2 * up)
    P = np.where(sel, np.clip(d["density"], 0.0, None), 0.0)
    P = P / P.sum()
    p = np.sqrt(px**2 + py**2)
    c2 = np.where(p > 0, (px / np.where(p > 0, p, 1.0)) ** 2, 0.0)
    return {"asym": float(P[px > 0].sum() - P[px < 0].sum()), "cos2": float(np.sum(P * c2))}


def etraj_reference(S: dict) -> dict:
    """eTraj.jl's measures of PB-5's comparison (the maps in raw/etraj_maps.npz), checked against the merge's rows, with
    the change from the half-density grid (scts2d from both maps; ctmc3d's half map stayed on the cluster, so the
    merge's value)."""
    z = np.load(os.path.join(RAW, "etraj_maps.npz"), allow_pickle=False)
    meta = json.loads(str(z["__meta__"]))
    rows = S["cells"]["coulomb-orbits-etraj"]["rows"]
    c3 = _etraj_measures_3d(z["ctmc3d_base__dPdE_dOmega"], z["ctmc3d_base__energy_edges"], z["ctmc3d_base__cos_edges"])
    b2 = _etraj_measures_2d(z["scts2d_base__momentum_spec"], z["scts2d_base__axis"])
    h2 = _etraj_measures_2d(z["scts2d_half__momentum_spec"], z["scts2d_half__axis"])
    m3, m2 = rows["ctmc3d_etraj_start"], rows["scts2d_etraj_start"]
    dev = max(max(abs(c3[k] - m3["etraj"][k]) for k in ("asym", "cos2")), max(abs(b2[k] - m2["etraj"][k]) for k in ("asym", "cos2")),
              max(abs(abs(b2[k] - h2[k]) - m2["etraj_half_change"][k]) for k in ("asym", "cos2")))
    return {"ctmc3d": {**c3, "half_change": m3["etraj_half_change"], "half_change_source": "the merge (the half map stayed on the cluster)"},
            "scts2d": {**b2, "half_change": {k: abs(b2[k] - h2[k]) for k in ("asym", "cos2")}, "half_change_source": "the two maps"},
            "reproduces_the_merge": bool(dev <= 1e-12), "largest_difference_from_the_merge": dev,
            "library_at_cluster_scale": {"ctmc3d": {**m3["library"], "jackknife": m3["library_jackknife"]},
                                         "scts2d": {**m2["library"], "jackknife": m2["library_jackknife"]}},
            "files": {k: {kk: v[kk] for kk in ("file", "sha256", "version", "n", "p_max")} for k, v in meta.items()},
            "grids": {"ctmc3d": [meta["ctmc3d_base"]["p_max"], meta["ctmc3d_base"]["n"]],
                      "scts2d": [meta["scts2d_base"]["p_max"], meta["scts2d_base"]["n"]]}}


def tasks() -> dict:
    """Tasks and core-hours by family and class (task_costs_phase_b_measured.tsv)."""
    rows = list(csv.DictReader(open(os.path.join(DATA, "task_costs_phase_b_measured.tsv")), delimiter="\t"))
    by: dict = {}
    for r in rows:
        f = r.get("family", "?")
        e = by.setdefault(f, {"tasks": 0, "with_output": 0, "resubmitted": 0, "failed": 0, "estimated_core_hours": 0.0,
                              "measured_core_hours": 0.0})
        e["tasks"] += 1
        st = (r.get("status") or "").lower()
        e["with_output"] += int(st.startswith("completed"))
        e["resubmitted"] += int("resubmission" in st)
        e["failed"] += int(st.startswith("failed"))
        e["estimated_core_hours"] += float(r.get("estimated_core_hours") or 0.0)
        e["measured_core_hours"] += float(r.get("measured_hours") or 0.0)      # CPUTimeRAW: core-hours (the report)
    tot = {k: sum(v[k] for v in by.values()) for k in ("tasks", "with_output", "resubmitted", "failed", "estimated_core_hours",
                                                       "measured_core_hours")}
    return {"by_family": by, "total": tot}


def main():
    import ultrafastq
    p = os.path.join(DATA, "summary_phase_b.json")
    S = json.load(open(p))
    ext = json.load(open(os.path.join(RAW, "external.json")))
    cells = {k: _condense({kk: vv for kk, vv in v.items() if kk not in ("smoke",)}) for k, v in S["cells"].items()}
    checks = {k: {"pass": v.get("pass"), "value": _condense(v.get("value")), "criterion": _current_modules(v.get("criterion")),
                  "stop": v.get("stop")} for k, v in S["checks"].items()}
    failed = sorted(k for k, v in checks.items() if v["pass"] is False)
    fam = {}
    for f in ("pb1", "pb2", "pb3", "pb4", "pb5", "pb6", "pb7", "pb8"):
        d = {k: v for k, v in S[f].items() if k not in ("cells", "checks")}
        fam[f] = _condense(d)
    out = {"source": SOURCE, "library": ultrafastq.__version__, "merge_library": S["library"],
           "summary_sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(), "cells": cells,
           "verdicts": {k: v.get("verdict") for k, v in S["cells"].items()},
           "checks": checks, "n_checks": len(checks), "n_checks_passed": sum(1 for v in checks.values() if v["pass"]),
           "checks_failed": failed, "families": fam, "rmt": rmt_cells(ext), "decisions": decision_readings(S), "etraj_reference": etraj_reference(S), "tasks": tasks(),
           "totals": {"library_tasks": 340, "with_output": 333, "failed_bug1": 7, "core_hours": 1520.6,
                      "core_hours_arrays": 1182.2, "core_hours_estimate": 4540.6, "core_hours_independent_codes": 333.4,
                      "core_hours_rmt_calibrations": 310.5},
           "open_issues": {
               "hartree_fock_overflow": "manybody.hartree_fock.RadialPoisson formed R^(2k+1) as a float: OverflowError for k >= 58 "
                                        "on a 250 bohr box (exchange of l = 120 with the 4d shell needs k up to 122): the six "
                                        "strong-field TDCIS runs of PB-1 and PB-2's l_max partner did not run",
               "rmt_mid_step_field": "external_outputs.rmt_absorption_cross_section required the field on the dipole's samples; RMT "
                                     "writes it at t + dt/2: the cells tdcis-single-orbital and tdcis-xenon-giant-resonance were not "
                                     "merged (the library's transform takes each series on its own samples; the cells are scored from "
                                     "the operator's cross-sections of the base runs)",
               "pb6_norm_round_off": "the attoclock runs end with norm 1 + 1.1-1.4e-12 against the stop check's 1e-12",
               "pb7_depletion": "12 nodes at 3.55-4.0e14 W/cm^2 deplete hydrogen by 0.71-0.80, above the stated 0.7",
               "rmt_strong_field": "two 256-rank calibrations of RMT's strong-field runs gave no step output (310.5 core-h), not "
                                   "diagnosed; needed with the strong-field TDCIS",
               "luna_rtol": "Luna.jl's own rtol partner moves c10_40fs's dI by 1.19e-3, of the size of the gap of cell uppe-envelope-limit (1.7e-3)"}}
    out = _round(out)
    json.dump(out, open(os.path.join(DATA, "derived.json"), "w"), indent=1)
    json.dump(out, open(PACKAGED, "w"), separators=(",", ":"))
    print("written", os.path.join(DATA, "derived.json"), "and", PACKAGED, f"({len(cells)} cells, {len(checks)} checks, "
          f"{len(failed)} failed: {failed})")


if __name__ == "__main__":
    main()
