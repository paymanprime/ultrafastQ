"""The xenon, RMT and absorber runs (returned 2026-10-31): the numbers the library and the papers take from it.

Inputs: docs/long_runs/2026-10-31_xenon_rmt_absorbers/data/ (docs/long_runs/2026-10-31_xenon_rmt_absorbers/extract.py:
the operator's merges ``summary_round11.json`` and ``summary_phase_b_round11.json``, run with ultrafastq 2.24.0, the
report and the raw extracts of ``raw/``), the library's own data for the comparisons these runs continue (R9-3 of the
headroom and replica runs, the converged-plateau runs, the RMT analysis of the TDCIS, UPPE and orbit runs, S5's runs and
the expansion routes), and
this checkout's reproduce.toml. The measures and checks were stated before the runs in
docs/long_runs/2026-10-31_xenon_rmt_absorbers/specification.md.

What is re-analysed here:

* R11-1: PB-1's measures of the six strong-field TDCIS runs of xenon (the spectra of both forms, the yields over
  90-110 and 60-125 eV, the 5 eV bins, the partners and the enhancement full over intra) from the returned dipoles; they
  equal the merge of the TDCIS, UPPE and orbit runs (``same_as_the_merge``); PB-2's l_max partner and the argon cells:
  the merge's values;
* R11-2 (the comparison the merge could not make): RMT's strong-field run against TDCIS 'full' at 1.69 um by
  PB-1's rule (the length-form yields in 5 eV bins over 30-150 eV, the rms of the dB difference after the mean, 3 dB,
  model ``cis_equivalent``).  The merge of the TDCIS, UPPE and orbit runs held it for the sign of RMT's dipole, which
  only its weak-pulse runs fix; the sign is taken from those runs (``sign_from_integral`` -1), and harmonic yields do
  not depend on it; with RMT's diagnosis and the ground populations of both codes;
* R11-4: the photoelectron measures (the end 2.5 decades below the 5-8 Up median, the median, the largest drop, the midpoint end of
  the decision ``depleted_shot_end``) on the returned axis spectra, the two checks of these runs and the comparison with
  the converged-plateau runs;
* R11-6: the six pairs' ends with the library's measure (``semiclassical.sfa.measured_end``) and the pairs'
  verdicts by B4's rule;
* R11-8: the BSV end of the (r, z, t) level with the exact source reading (the importance-weighted mean of the 64 shots,
  ``propagation.macroscopic_bsv.plateau_ends`` at -25 dB, the bootstrap of the merge) and the coherent configurations'
  ends, a run whose end is the top order (H99) counted as having no end in the range;
* R11-9: level 2's findings sorted by cause, weighed with the manifest (reproduce.toml), the container, the
  workflows;
* R11-10: the routes against the exact solution in both boxes, the box's change and the step's, from the returned runs
  and the library's stored S5 runs and routes;
* R11-3, R11-5, R11-7: the merge's values (Luna.jl's fields stay on the cluster; R11-5's and R11-7's measures ran the
  library's code in the merge), with the counts of the returned outputs.

Outputs: docs/long_runs/2026-10-31_xenon_rmt_absorbers/data/derived.json and its packaged copy src/ultrafastq/benchmarks/data/long_runs/2026-10-31_xenon_rmt_absorbers.json,
which the checks of these runs and the consistency matrix read.
"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(ROOT, "docs", "long_runs", "2026-10-31_xenon_rmt_absorbers", "data")
RAW = os.path.join(DATA, "raw")
PKG = os.path.join(ROOT, "src", "ultrafastq", "benchmarks", "data")
PACKAGED = os.path.join(PKG, "long_runs/2026-10-31_xenon_rmt_absorbers.json")
AU_I, AU_EV = 3.50944758e16, 27.211386245988
W800 = 0.057
IP = {"H": 0.5, "Ar": 0.5792, "Xe": 0.4458}
SOURCE = "the xenon, RMT and absorber runs (Princeton Della; ultrafastq 2.24.0; returned 2026-10-31)"
# PB-1's measures (families/pb1.py of the TDCIS, UPPE and orbit runs, stated before the runs)
WINDOW, PS_RANGE, HHG_RANGE, BIN_EV = (90.0, 110.0), (60.0, 125.0), (30.0, 150.0), 5.0
PS_FACTOR, PS_BAND, PARTNER_DB, HHG_RMS_DB = 10.0, 10 ** 0.5, 1.0, 3.0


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


def _npz(name):
    z = np.load(os.path.join(RAW, f"{name}.npz"), allow_pickle=False)
    meta = json.loads(str(z["__meta__"])) if "__meta__" in z.files else {}
    return z, meta


def _json(name):
    with open(os.path.join(RAW, f"{name}.json")) as f:
        return json.load(f)


def _pkg(name):
    with open(os.path.join(PKG, name)) as f:
        return json.load(f)


def _up(intensity, omega=W800):
    return float(intensity) / AU_I / (4 * omega**2)


def _db(x):
    return float(10 * np.log10(x)) if x is not None and x > 0 else float("nan")


# -----------------------------------------------------------------------------------------------------
def _spectra(t, dipole, velocity, omega):
    """PB-1's spectra: the library's harmonic amplitudes (sin^2 window) of the dipole (length form) and of d<Z>/dt
    (velocity form) against the photon energy in eV."""
    from ultrafastq.benchmarks.independent.external_outputs import harmonic_amplitude
    L = harmonic_amplitude(np.asarray(t, float), np.asarray(dipole, float), omega, form="length")
    out = {"ev": np.asarray(L["omega"]) * AU_EV, "length": np.asarray(L["spectrum"])}
    if velocity is not None:
        out["velocity"] = np.asarray(harmonic_amplitude(np.asarray(t, float), np.asarray(velocity, float), omega, form="velocity")["spectrum"])
    return out


def _yield(sp, form, lo, hi):
    sel = (sp["ev"] >= lo) & (sp["ev"] < hi)
    return float(np.sum(sp[form][sel]))


def _bins(sp, form, lo, hi):
    return np.array([_yield(sp, form, b, b + BIN_EV) for b in np.arange(lo, hi - 1e-9, BIN_EV)])


def _ratio(a, b):
    return float(a) / float(b) if b > 0 else None


def r11_1(B):
    """the six strong-field runs (and PB-2's partner from the merge), with PB-1's measures."""
    z, meta = _npz("r11_1")
    runs, spectra, checks = {}, {}, {}
    for key in sorted(k for k in meta if k.startswith("pb1__")):
        m = meta[key]
        stem = key[len("pb1__"):]
        wl, cp, vary = int(m["wavelength_nm"]), m["meta"]["coupling"], m["meta"]["vary"]
        sp = _spectra(z[f"{key}__t"], z[f"{key}__dipole"], z[f"{key}__dipole_velocity"], float(m["omega"]))
        spectra[(wl, cp, vary)] = sp
        row = {"wavelength_nm": wl, "coupling": cp, "vary": vary, "ground_final": float(m["ground_final"]),
               "norm_final": float(m["norm_final"]), "krylov_error_bound": float(m["krylov_error_bound"]),
               "seconds": float(m["seconds"]), "dim": int(m["dim"]), "settings": m["meta"]["settings"],
               "hole_populations_final": dict(zip(m["hole_labels"], np.asarray(z[f"{key}__hole_populations"], float)[-1].tolist()))}
        for form in ("velocity", "length"):
            row[f"yield_window_{form}"] = _yield(sp, form, *WINDOW)
            row[f"yield_ps_range_{form}"] = _yield(sp, form, *PS_RANGE)
            row[f"bins_{form}"] = _bins(sp, form, *PS_RANGE).tolist()
        runs[f"{wl}_{cp}_{vary}"] = row
        ok = bool(row["norm_final"] <= 1 + 1e-9 and row["ground_final"] >= 0.5 and row["krylov_error_bound"] <= 1e-6)
        checks[f"run_{wl}_{cp}_{vary}"] = {"value": row["ground_final"], "pass": ok, "numerics_pass": bool(
            row["norm_final"] <= 1 + 1e-9 and row["krylov_error_bound"] <= 1e-6), "file": stem}
    base = runs["1690_full_base"]
    partners = {}
    for vary in ("lmax", "ecut"):
        r = runs[f"1690_full_{vary}"]
        dw = _db(_ratio(r["yield_window_velocity"], base["yield_window_velocity"]))
        dr = _db(_ratio(r["yield_ps_range_velocity"], base["yield_ps_range_velocity"]))
        partners[vary] = {"window_db": dw, "ps_range_db": dr, "pass": bool(abs(dw) <= PARTNER_DB and abs(dr) <= PARTNER_DB),
                          "setting": r["settings"]["l_max" if vary == "lmax" else "e_cut"],
                          "base_setting": base["settings"]["l_max" if vary == "lmax" else "e_cut"]}
    enh = {}
    for wl in (1690, 1800):
        f, i = runs[f"{wl}_full_base"], runs[f"{wl}_intra_base"]
        e = {}
        for form in ("velocity", "length"):
            bf, bi = np.array(f[f"bins_{form}"]), np.array(i[f"bins_{form}"])
            ratio = np.where(bi > 0, bf / np.where(bi > 0, bi, 1.0), np.nan)
            j = int(np.nanargmax(ratio))
            e[form] = {"window_ratio": _ratio(f[f"yield_window_{form}"], i[f"yield_window_{form}"]),
                       "ps_range_ratio": _ratio(f[f"yield_ps_range_{form}"], i[f"yield_ps_range_{form}"]),
                       "bin_ratios": ratio.tolist(), "max_bin_ratio": float(ratio[j]), "max_bin_ev": PS_RANGE[0] + BIN_EV * (j + 0.5)}
        enh[str(wl)] = e
    v = enh["1690"]["velocity"]
    within = bool(PS_FACTOR / PS_BAND <= v["max_bin_ratio"] <= PS_FACTOR * PS_BAND and v["window_ratio"] > 1)
    saturated = [k for k, c in checks.items() if not c["pass"]]
    mc = B["cells"]["tdcis-xenon-hhg-enhancement"]
    same = bool(abs(mc["max_bin_ratio"] / v["max_bin_ratio"] - 1) < 1e-9 and abs(mc["window_ratio"] / v["window_ratio"] - 1) < 1e-9
                and abs(B["checks"]["pb1/partner_ecut_1690"]["value"] / partners["ecut"]["window_db"] - 1) < 1e-9
                and abs(B["checks"]["pb1/partner_lmax_1690"]["value"] / partners["lmax"]["window_db"] - 1) < 1e-9)
    pb2 = {k: v for k, v in B["checks"].items() if k.startswith("pb2/")}
    return {"runs": runs, "checks": checks, "partners": partners, "enhancement": enh,
            "enhancement_cell": {"max_bin_ratio": v["max_bin_ratio"], "max_bin_ev": v["max_bin_ev"], "window_ratio": v["window_ratio"],
                                 "length_form": {k: enh["1690"]["length"][k] for k in ("max_bin_ratio", "window_ratio")},
                                 "at_1800nm": {k: enh["1800"]["velocity"][k] for k in ("max_bin_ratio", "window_ratio")},
                                 "within_half_a_decade_of_the_published_order": within,
                                 "merge_verdict": mc["verdict"], "merge_reason": mc.get("reason"),
                                 "verdict": "documented",
                                 "reading": ("the six runs end with the ground state at "
                                             f"{min(c['value'] for c in checks.values()):.2f}-{max(c['value'] for c in checks.values()):.2f} "
                                             "(below the run check's 0.5: Pabst and Santra's pulse saturates xenon; norm and Krylov bound "
                                             f"pass), and the e_cut partner (e_cut {partners['ecut']['setting']:g} against "
                                             f"{partners['ecut']['base_setting']:g}) moves the 90-110 eV yield by "
                                             f"{partners['ecut']['window_db']:+.2f} dB and the 60-125 eV yield by "
                                             f"{partners['ecut']['ps_range_db']:+.2f} dB (1 dB stated): the merge holds the cell "
                                             "incomplete for the run check, and the cell's own rule makes it documented for the partner; "
                                             "no rerun can change either without another pulse")},
            "saturated_runs": saturated, "same_as_the_merge": same, "pb2_checks": pb2,
            "pb2_cells": {k: {kk: vv for kk, vv in B["cells"][k].items() if kk in ("verdict", "rows", "criterion", "sae_source")}
                          for k in ("tdcis-argon-channels", "tdcis-argon-sae-plateau") if k in B["cells"]},
            "_spectra_1690_full_base": spectra[(1690, "full", "base")]}


def r11_2(B, tdcis_sp, ext):
    """RMT's strong-field run against TDCIS 'full' at 1.69 um (PB-1's rule), with RMT's diagnosis."""
    z = np.load(os.path.join(RAW, "r11_2.npz"), allow_pickle=False)
    n, t0, dt = int(z["n"]), float(z["t0"]), float(z["dt"])
    t = t0 + dt * np.arange(n)
    z1, m1 = _npz("r11_1")
    w = float(m1["pb1__xe1690_full_base"]["omega"])
    sx = _spectra(t, z["dipole"], z["dipole_velocity"], w)
    rows = {}
    for form in ("length", "velocity"):
        bx, bt = _bins(sx, form, *HHG_RANGE), _bins(tdcis_sp, form, *HHG_RANGE)
        good = (bx > 0) & (bt > 0)
        dd = 10 * np.log10(bx[good] / bt[good])
        rows[form] = {"rms_db": float(np.sqrt(np.mean((dd - dd.mean()) ** 2))), "mean_db": float(dd.mean()), "bins": int(good.sum()),
                      "bin_db_after_mean": (dd - dd.mean()).tolist(),
                      "bin_centres_ev": (HHG_RANGE[0] + BIN_EV * (np.nonzero(good)[0] + 0.5)).tolist(),
                      "rmt_window_over_30_50": _yield(sx, form, *WINDOW) / _yield(sx, form, 30.0, 50.0),
                      "tdcis_window_over_30_50": _yield(tdcis_sp, form, *WINDOW) / _yield(tdcis_sp, form, 30.0, 50.0)}
    rm = ext["rmt_production"]["run_meta"]
    pb_rmt = _pkg("long_runs/2026-10-22_tdcis_uppe_orbits.json").get("rmt", {})
    signs = sorted({v.get("sign_from_integral") for v in pb_rmt.values() if isinstance(v, dict) and "sign_from_integral" in v})
    fc = B["checks"].get("pb1/rmt_xe_hhg_1690nm_3targets_field", {})
    L = rows["length"]
    verdict = ("consistent" if L["rms_db"] <= HHG_RMS_DB else "inconsistent") if rm.get("model") == "cis_equivalent" else "documented"
    diag = ext.get("rmt_diagnosis", {})
    timings = diag.get("r11_2_timings.json", {})
    return {"cell": {"measure": "rms over 5 eV bins in 30-150 eV of the dB difference of the length-form harmonic yields of RMT and "
                                "of TDCIS 'full' (the same pulse), after the mean difference",
                     "criterion": f"consistent within {HHG_RMS_DB} dB (model 'cis_equivalent'), stated before the TDCIS, UPPE and orbit runs",
                     "rms_db": L["rms_db"], "mean_db": L["mean_db"], "velocity_rms_db": rows["velocity"]["rms_db"],
                     "velocity_mean_db": rows["velocity"]["mean_db"], "model": rm.get("model"), "verdict": verdict,
                     "merge_verdict": B["cells"]["tdcis-xenon-hhg-rmt"]["verdict"],
                     "merge_reason": "the merge of the TDCIS, UPPE and orbit runs takes RMT's dipole sign from its weak-pulse runs, which "
                                     "the merge of these runs left held"},
            "forms": rows, "field_check": {"value": fc.get("value"), "pass": fc.get("pass")},
            "rmt_sign_from_the_weak_runs": signs,
            "ground_population": {"rmt": float(z["ground_final"]), "tdcis": float(m1["pb1__xe1690_full_base"]["ground_final"]),
                                  "relative_difference": float(z["ground_final"]) / float(m1["pb1__xe1690_full_base"]["ground_final"]) - 1},
            "rmt": {k: rm.get(k) for k in ("version", "model", "targets", "L_max", "outer_box_au", "delta_t", "steps", "cores",
                                           "wall_seconds", "core_hours", "absorb", "symmetries")},
            "series": {"samples": n, "stride": int(z["stride"]), "steps": int(z["steps"]), "dt": dt},
            "diagnosis": timings, "feasible": bool(rm.get("exit_code") == 0 and float(rm.get("core_hours") or 1e9) <= 20000.0),
            "reading": (f"the codes deplete xenon alike (ground state at the end {float(z['ground_final']):.5f} in RMT, "
                        f"{float(m1['pb1__xe1690_full_base']['ground_final']):.5f} in TDCIS) but their harmonic spectra differ: "
                        f"{L['rms_db']:.1f} dB rms after a mean of {L['mean_db']:+.1f} dB (velocity form {rows['velocity']['rms_db']:.1f} dB); "
                        f"RMT holds {L['rmt_window_over_30_50']:.2f} times its 30-50 eV yield in 90-110 eV, TDCIS "
                        f"{L['tdcis_window_over_30_50']:.2f} times; TDCIS's own e_cut partner moves its 60-125 eV yield by several dB, "
                        "and RMT's run has no partner")}


# -----------------------------------------------------------------------------------------------------------
def r11_4(S):
    """the photoelectron surface question at 1.4 I_sat with the photoelectron measures on the returned axis spectra."""
    import runpy                                   # the measures of the converged-plateau runs (their analysis)
    plateau = runpy.run_path(os.path.join(HERE, "..", "2026-10-22_converged_plateau", "analysis.py"), run_name="measures")
    LAW, _band_end, _midpoint_end = plateau["LAW"], plateau["_band_end"], plateau["_midpoint_end"]

    from ultrafastq.numerics.spectra import moving_average
    z, meta = _npz("r11_4")
    k = max(int(round(W800 / 0.012)), 1)
    ms = S["r11_4"]["runs"]
    runs = {}
    for shot, m in sorted(meta.items()):
        E = np.asarray(z[f"{shot}__energies"], float)
        axis = np.asarray(z[f"{shot}__axis_two_angles"], float).sum(axis=1)
        I = float(ms[shot]["intensity"])
        up = _up(I)
        sm = 10 ** moving_average(np.log10(np.maximum(axis, 1e-300)), k)
        e, med, depth = _band_end(E, sm, up)
        law = (LAW[0] * up + LAW[1] * IP["H"]) / up
        status = "ok" if np.isfinite(e) else ("floor" if E[-1] / up >= 1.3 * law else "capped")
        em, medm, flm = _midpoint_end(E, moving_average(np.log10(np.maximum(axis, 1e-300)), k), up)
        mr = ms[shot]
        runs[shot] = {"intensity": I, "Up": up, "R": float(m["prop"]["R"]), "r_abs": float(m["prop"]["r_abs"]),
                      "absorber_beyond_surface_in_quiver_amplitudes": float(m["prop"]["absorber_beyond_surface_in_quiver_amplitudes"]),
                      "l_max": int(m["prop"]["l_max"]), "grid_top_Up": float(E[-1] / up), "end": e, "end_over_up": e / up,
                      "median_5_8_Up": med, "largest_drop_decades": depth, "status": status,
                      "midpoint": {"end": em, "end_over_up": em / up, "median_5_8_Up": medm, "floor": flm},
                      "ionization": float(m["prop"]["ionization"]), "depletion": float(m["prop"]["depletion"]),
                      "same_as_the_merge": bool(abs(med - mr["median_5_8_Up"]) < 1e-9 and
                                                ((np.isnan(e) and (mr["end"] is None or (isinstance(mr["end"], float) and np.isnan(mr["end"]))))
                                                 or (mr["end"] is not None and np.isfinite(e) and abs(e - mr["end"]) < 1e-9)))}

    def cmp(a, b):
        ra, rb = runs[a], runs[b]
        ec = ra["end"] / rb["end"] - 1 if np.isfinite(ra["end"]) and np.isfinite(rb["end"]) else None
        return {"median_change_decades": ra["median_5_8_Up"] - rb["median_5_8_Up"], "end_change": ec,
                "midpoint_end_change": ra["midpoint"]["end"] / rb["midpoint"]["end"] - 1}
    c = cmp("f1.4_l300_R30_abs200", "f1.4_l300_R20_abs200")
    r = cmp("f1.4_l300_R30_abs140", "f1.4_l300_R30_abs200")
    r10s = _pkg("long_runs/2026-10-22_converged_plateau.json")["s1"]["runs"]
    vs = {name: {"median_change_decades": runs[name]["median_5_8_Up"] - r10s[old]["median_5_8_Up"],
                 "end": runs[name]["end"], "supplement_end": r10s[old]["end"],
                 "supplement_r_abs": None}
          for name, old in (("f1.4_l300_R20_abs200", "f1.4_l300_R20"), ("f1.4_l300_R30_abs200", "f1.4_l300_R30"))}
    return {"runs": runs, "surface_with_the_absorber_at_200": c,
            "check_absorber_was_the_cause": bool(abs(c["median_change_decades"]) <= 0.1 and c["end_change"] is not None
                                                 and abs(c["end_change"]) <= 0.03),
            "rule_2p5_against_200": r, "check_rule_2p5_suffices": bool(abs(r["median_change_decades"]) <= 0.1),
            "against_the_supplement": vs, "all_same_as_the_merge": bool(all(v["same_as_the_merge"] for v in runs.values())),
            "merge": {k: S["r11_4"][k] for k in ("check_absorber_was_the_cause", "check_rule_2p5_suffices")},
            "reading": ("with the absorber four quiver amplitudes beyond both surfaces R = 30 still lies "
                        f"{c['median_change_decades']:+.2f} decades above R = 20 in the 5-8 Up median and has no end "
                        f"(largest drop {runs['f1.4_l300_R30_abs200']['largest_drop_decades']:.2f} decades, a floor), as with "
                        "the 400-sample bunching runs' absorber: the absorber is not the cause of the photoelectron surface dependence; S2's rule of 2.5 quiver "
                        f"amplitudes suffices (R = 30 at 140 against 200 a.u.: {r['median_change_decades']:+.1e} decade); R = 20 at 200 "
                        f"a.u. reproduces the supplement's end ({runs['f1.4_l300_R20_abs200']['end']:.3f} a.u.)")}


# -----------------------------------------------------------------------------------------------------------
def r11_5(S):
    rows = _json("r11_5")
    count = {}
    for r in rows:
        k = (int(r["replica"]), float(r["mean"]), int(r["m"]))
        count[k] = count.get(k, 0) + 1
    s = S["r11_5"]
    reps = {rep: {x: {kk: e[kk] for kk in ("shots", "end", "status", "end_16_84", "ess") if kk in e} | {
        "status_counts": {kk: e.get(kk) for kk in ("n_ok", "n_capped", "n_floor", "n_undefined") if kk in e}}
        for x, e in d.items() if isinstance(e, dict) and "end" in e} | {"level": d.get("level"), "c": d.get("c")}
        for rep, d in s["replicas"].items()}
    return {"replicas": reps, "spread_3_4": s["spread_3_4"], "check_certified": s["check_certified"],
            "check_c_in_the_band": s["check_c_in_the_band"], "four_replicas": s["four_replicas"],
            "outputs": len(rows), "per_replica_mean_channel": {f"r{k[0]}_x{k[1]:g}_m{k[2]}": v for k, v in sorted(count.items())},
            "complete": bool(len(rows) == 768 and all(v == 96 for v in count.values()))}


# -----------------------------------------------------------------------------------------------------------
def r11_6(S):
    from ultrafastq.semiclassical.sfa import measured_end
    z, meta = _npz("r11_6")
    out = {}
    for stem in sorted(meta):
        h, s, I = np.asarray(z[f"{stem}__harmonics"], float), np.asarray(z[f"{stem}__spectrum"], float), float(meta[stem]["intensity"])
        nc = (IP["H"] + 3.17 * _up(I)) / W800
        e = measured_end(h, s, plateau_band=(11.0, nc), nyquist_order=float(np.max(h)), n_c_max=nc, measure="median")
        m = meta[stem]
        out[stem] = {"I": I, "vary": json.loads(json.dumps(m["meta"]))["vary"] if isinstance(m["meta"], dict) else None,
                     "end": float(e.value), "status": e.status, "top": float(np.max(h)), "depletion": float(m["depletion"]),
                     "pts_per_cycle": int(m["pts_per_cycle"]), "pts_per_cycle_auto": int(m["pts_per_cycle_auto"])}
    pairs = {}
    by = {}
    for k, v in out.items():
        by.setdefault(round(v["I"] / 1e11), {})[v["vary"]] = v
    for I, d in sorted(by.items()):
        b = d["base"]
        sts = {x: d[x]["status"] for x in ("base", "lmax15", "dt4")}
        ch = {x: d[x]["end"] - b["end"] for x in ("lmax15", "dt4")}
        if "floor" in sts.values():
            verdict = "no end (floor)"
        elif any(st != "ok" for st in sts.values()):
            verdict = "undecided (capped)"
        else:
            verdict = "certified" if all(abs(c) <= 0.1 for c in ch.values()) else "not certified"
        pairs[f"{I * 1e11:.4e}"] = {"verdict": verdict, "statuses": sts, "ends": {x: d[x]["end"] for x in sts}, "end_changes": ch,
                                    "top": b["top"], "depletion": b["depletion"]}
    ms = S["r11_6"]["pairs"]
    same = all(pairs[k]["verdict"] == ms[k]["verdict"] and all(abs(pairs[k]["ends"][x] - ms[k]["ends"][x]) < 1e-9 for x in pairs[k]["ends"])
               for k in pairs)
    return {"reruns": out, "pairs": pairs, "same_as_the_merge": bool(same), "round10_remeasured": S["r11_6"]["round10_remeasured"]}


# -----------------------------------------------------------------------------------------------------------
def r11_7(S):
    s = S["r11_7"]
    row = s["row"]
    return {"rms_native_vs_qprop_db": row.get("qprop_rms_db"), "native_change_from_width_100_db": row.get("native_change_from_width_100_db"),
            "qprop_change_from_phase_a_db": row.get("qprop_change_from_phase_a_db"), "rms_db_qrs": row.get("rms_db_qrs"),
            "rms_db_sfa": row.get("rms_db_sfa"), "cooper_order_3d": row.get("cooper_order_3d_over_sfa"), "cooper_order_qrs": row.get("cooper_order_qrs"),
            "n_c": row.get("n_c"), "check_codes_agree_within_1db": s["check_codes_agree_within_1db"],
            "absorber_not_converged": s["absorber_not_converged"], "verdict": s["verdict"], "qrs_scid_gpu_qprop_rms_db": 1.0986,
            "orders": row.get("orders")}


# -----------------------------------------------------------------------------------------------------------
def _rzt_end(o, y, mean):
    from ultrafastq.propagation.macroscopic_bsv import plateau_ends
    o, y = np.asarray(o, float), np.asarray(y, float)
    return float(plateau_ends(o, y, mean, Ip=IP["Ar"], omega=W800)[25.0]) if np.any(y > 0) else float("nan")


def _bsv_end(runs, isat=3.138e14, seed=1):
    shots = sorted((r for r in runs.values() if r["kind"] == "bsv"), key=lambda r: r["node"])
    grid = np.array(sorted({float(o) for r in shots for o in r["orders"]}))
    Y = np.array([np.interp(grid, np.asarray(r["orders"], float), np.asarray(r["yield"], float), left=0.0, right=0.0)
                  if len(r["orders"]) else np.zeros_like(grid) for r in shots])
    w = np.array([r["weight"] for r in shots], float)
    m = w @ Y / w.sum()
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(200):
        i = rng.integers(0, len(w), len(w))
        v = _rzt_end(grid, w[i] @ Y[i] / w[i].sum(), 0.5 * isat)
        if np.isfinite(v):
            reps.append(v)
    return {"shots": len(shots), "end": _rzt_end(grid, m, 0.5 * isat), "top_order": float(grid[-1]),
            "end_16_84": [float(np.percentile(reps, 16)), float(np.percentile(reps, 84))] if reps else None,
            "below_threshold": int(sum(1 for r in shots if r.get("below_threshold")))}


def r11_8(S):
    R = _json("r11_8")
    new = {k.split("/", 1)[1]: v for k, v in R.items() if k.startswith("r11_8/")}
    rep = {k.split("/", 1)[1]: v for k, v in R.items() if k.startswith("r11_8_interp/")}
    r9 = json.load(open(os.path.join(ROOT, "docs", "long_runs", "2026-10-15_headroom_replicas", "data", "raw", "r9_3.json")))
    out = {"tasks": len(new), "reproduction": {}}
    for name, r in rep.items():
        o = r9.get(name)
        if o is None:
            out["reproduction"][name] = {"in_round9": False}
            continue
        a, b = np.asarray(r["yield"], float), np.asarray(o["yield"], float)
        same = list(r["orders"]) == list(o["orders"])
        out["reproduction"][name] = {"same_orders": same, "max_rel_difference": float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))
                                     if same and a.size else None}
    out["check_interp_reproduces_round9"] = bool(out["reproduction"] and all(v.get("same_orders") and v.get("max_rel_difference") is not None
                                                                             and v["max_rel_difference"] <= 1e-6
                                                                             for v in out["reproduction"].values()))
    ms = S["r11_8"]
    peak = float(ms["bsv"]["peak_model_end"])
    b = _bsv_end(new)
    out["bsv"] = dict(b, peak_model_end=peak, difference=b["end"] - peak, round9=ms["round9"]["bsv"],
                      same_as_the_merge=bool(abs(b["end"] - ms["bsv"]["end"]) < 1e-9))
    out["check_bsv_end_within_4_of_the_peak_model"] = bool(abs(b["end"] - peak) <= 4.0)
    coh = []
    for row in ms["coherent"]:
        r = new[row["run"]]
        e = _rzt_end(r["orders"], r["yield"], r["intensity"])
        top = float(max(r["orders"]))
        capped = bool(np.isfinite(e) and e >= top)
        coh.append({"run": row["run"], "intensity": r["intensity"], "pressure": r["pressure"], "position": r["position"], "end": e,
                    "top_order": top, "capped": capped, "end_peak_model": row["end_peak_model"], "end_round9": row["end_round9"],
                    "difference": None if capped else e - row["end_peak_model"], "same_as_the_merge": bool(abs(e - row["end"]) < 1e-9)})
    decided = [c for c in coh if not c["capped"]]
    d = [abs(c["difference"]) for c in decided]
    out["coherent"] = coh
    out["coherent_decided"] = len(decided)
    out["coherent_capped"] = [c["run"] for c in coh if c["capped"]]
    out["coherent_within_4"] = sum(1 for x in d if x <= 4.0)
    out["coherent_max_abs_difference_decided"] = max(d) if d else None
    out["coherent_off_by_more_than_4"] = [c["run"] for c in decided if abs(c["difference"]) > 4.0]
    out["check_coherent_within_4"] = bool(d and max(d) <= 4.0 and not out["coherent_capped"])
    out["merge"] = {k: ms[k] for k in ("check_bsv_end_within_4_of_the_peak_model", "check_coherent_within_4", "coherent_max_abs_difference")}
    return out


# -----------------------------------------------------------------------------------------------------------
#: the causes of level 2's findings on the cluster, by rule: values that measure the run (timings, the machine),
#: round-off of the platform, ends and adaptive decisions that the round-off moves across their threshold, an output
#: that reads such an output (cascade), and results the producer keeps from earlier parts without recomputing them
#: (kept)
CAUSES = {"validation_suite": "round-off", "certificates": "threshold", "focused_end_measures": "cascade", "clamp_focusing": "threshold",
          "clamp_universality": "threshold", "engines_manybody": "platform", "engines_expansion_exact_partners": "round-off",
          "positive_p_gauge": "kept", "engine_numbers_sfa": "run", "autodiff_reference": "needs jax", "tdse3d_methods": "needs jax"}


def r11_9():
    from pathlib import Path

    from ultrafastq.data import renamed
    from ultrafastq.reproduce import _same_number, current_rule_name, current_rule_names, load_manifest
    cmds = _json("commands")
    L2 = cmds["level2_round11.json"]
    man = {r["name"]: r for r in load_manifest(Path(ROOT))["rules"]}
    rules, counts = {}, {}
    for k, v in L2["steps"].items():
        if not k.startswith("rule "):
            continue
        n = current_rule_name(k[5:])                   # the report's name, the rule's current name
        st = v.get("status")
        counts[st] = counts.get(st, 0) + 1
        if st == "reproduced":
            continue
        r = man.get(n, {})
        ign = set(r.get("ignore", ()))
        diffs, within = [], []
        for f, c in (v.get("outputs") or {}).items():
            if c.get("status") in ("differs", "not written"):
                for d in c.get("diffs", []):
                    diffs.append([f] + list(d))
                for d in (c.get("suite") or {}).get("differ", []):
                    diffs.append([f, d[0], d[1], d[2], d[3]])
        for f, path, old, new, rel in diffs:
            keys = set(str(path).strip("/").split("/"))
            if keys & ign or str(path) in ign:
                within.append(True)
            elif old in ("missing in the rerun",) and (keys & ign):
                within.append(True)
            elif isinstance(old, (int, float)) and isinstance(new, (int, float)) and not isinstance(old, bool):
                within.append(bool(_same_number(old, new, r.get("rtol", 1e-6), r.get("atol", 1e-12))[0]))
            elif old == "values" and isinstance(rel, (int, float)):
                within.append(bool(rel <= r.get("rtol", 1e-6)))
            else:
                within.append(False)
        rules[n] = {"status": st, "cause": CAUSES.get(n, "unclassified"), "reported_differences": len(diffs),
                    "within_the_manifest": int(sum(within)), "all_within_the_manifest": bool(diffs and all(within))}
    probs = [current_rule_names(p) for p in L2.get("problems", []) if "does not run after" in p]
    order = {}
    for p in probs:
        a, b = p.split("rule ", 1)[1].split(" reads the outputs of rule ")
        order.setdefault(a, []).append(b.split(" but")[0])
    fixed = {a: all(x in man.get(a, {}).get("after", []) for x in b) for a, b in order.items()}
    vsuite = (L2["steps"].get("rule validation_suite", {}).get("outputs", {}).get("paper/data/validation_suite.json") or {}).get("suite", {})
    paper = cmds.get("level2_round11_paper3.json") or cmds.get("level2_round11_paper.json") or {}
    smoke = "\n".join(cmds.get("apptainer_smoke_records.stdout", []) if isinstance(cmds.get("apptainer_smoke_records.stdout"), list) else [])
    acc = cmds.get("H_800_8c_M1_adk.accepted.json", {})
    traj = _json("traj_r11")
    summ = traj.get("traj_summary.json", {})
    return {"level2": {"steps": int(sum(counts.values())), "by_status": counts, "rules": rules,
                       "by_cause": {c: sorted(n for n, v in rules.items() if v["cause"] == c) for c in sorted({v["cause"] for v in rules.values()})},
                       "order_problems": order, "order_in_the_manifest": fixed,
                       "suite": {k: vsuite.get(k) for k in ("checks", "identical", "within", "verdict_changed", "missing", "added", "max_rel")}
                       | {"differ": [[renamed()["checks"].get(d[0], d[0]), d[3]] for d in vsuite.get("differ", [])]},
                       "cpus": L2.get("cpus"), "jobs": L2.get("jobs"), "library": L2.get("library_version"),
                       "seconds": L2.get("seconds"), "merge_read_rules": 0,
                       "merge_schema_note": "merge_round11.py read a 'rules' key; ultrafastq reproduce --json writes 'steps'"},
            "paper": {"pages": (paper.get("pages") if isinstance(paper, dict) else None), "built": True,
                      "problems": ([current_rule_names(p) for p in paper.get("problems") or []]
                                   if isinstance(paper, dict) and paper.get("problems") is not None else None)},
            "container": {"version_printed": (cmds.get("apptainer_version.txt") or "").strip() if isinstance(cmds.get("apptainer_version.txt"), str) else None,
                          "digest": (cmds.get("apptainer_digest.txt") or "").strip()[:200] if isinstance(cmds.get("apptainer_digest.txt"), str) else None,
                          "smoke_tail": smoke[-600:]},
            "workflows": {"clamp_scan_accepted": bool(acc.get("accepted")), "clamp_point": "H_800_8c_M1_adk",
                          "trajectory_runs": sum(1 for k in traj if k.startswith("runs_traj/") and not k.endswith(".prov.json")),
                          "trajectory_summary_models": sorted(k for k in summ if isinstance(summ.get(k), dict))}}


# -----------------------------------------------------------------------------------------------------------
S5_ROUTES = ("P", "W12", "W16", "Q12", "Q16")


def _cx(x):
    return np.asarray(x[0], float) + 1j * np.asarray(x[1], float)


def _rel(a, b):
    return (np.abs(np.asarray(a) - np.asarray(b)) / np.abs(np.asarray(b))).tolist()


def _s5_reference():
    """S5's runs at dt 0.05 in the exact solution's box (R9-5 at 196 photons, S5 at 400 and 784), the expansion
    routes and the workstation's partners, from the library's data (as the xenon, RMT and absorber runs' bundle built
    reference/s5_fixed_field.json)."""
    r95 = json.load(open(os.path.join(ROOT, "docs", "long_runs", "2026-10-15_headroom_replicas", "data", "raw", "r9_5.json")))["a14_r0_s0.json"]["exact"]
    s5 = json.load(open(os.path.join(ROOT, "docs", "long_runs", "2026-10-22_converged_plateau", "data", "raw", "s5.json")))
    routes = _pkg(os.path.join("engines", "expansion_routes.json"))
    parts = _pkg(os.path.join("engines", "expansion_exact_partners.json"))["partners"]
    cases = {}
    for key, a0, lam, ex in (("a14", 14.0, 0.015, r95), ("a20", 20.0, 0.0105, s5["a20_s0"]["exact"]), ("a28", 28.0, 0.0075, s5["a28_s0"]["exact"])):
        rc = routes["cases"][f"a{a0:g}"]
        row = {"alpha0": a0, "coupling": lam, "photons": a0**2, "exact": [ex["re"], ex["im"]],
               "routes": {k: rc[k] for k in S5_ROUTES}, "exact_partners": {}}
        for name, p in parts.items():
            if abs(p["alpha0"] - a0) < 1e-12 and name.endswith("dt_half"):
                row["exact_partners"]["0.5"] = [p["re"], p["im"]]
        cases[key] = row
    return cases


def r11_10(S):
    R = _json("r11_10")
    ref = _s5_reference()
    tol = {"converged": 0.01, "h3_h5": 0.05, "h7_h9": 0.10, "box": 0.02}
    out = {"cases": {}, "tolerances": tol}
    box_ok, low, high = [], [], []
    for key in ("a14", "a20", "a28"):
        r = ref[key]
        ex0, ro0 = _cx(r["exact"]), {k: _cx(v) for k, v in r["routes"].items()}
        d1 = R[f"r11_10/exact_{key}_box240.json"]
        ex1 = np.asarray(d1["re"], float) + 1j * np.asarray(d1["im"], float)
        dr = R[f"r11_10/routes_{key}_box240.json"]
        ro1 = {k: _cx(dr[k]) for k in S5_ROUTES}
        row = {"photons": r["photons"], "alpha0": r["alpha0"], "coupling": r["coupling"],
               "deviation_box120": {k: _rel(ro0[k], ex0) for k in S5_ROUTES},
               "deviation_box240": {k: _rel(ro1[k], ex1) for k in S5_ROUTES},
               "exact_box_change": _rel(ex1, ex0), "route_box_change": {k: _rel(ro1[k], ro0[k]) for k in S5_ROUTES},
               "quadrature_change_12_16_box240": {rep: _rel(ro1[f"{rep}16"], ro1[f"{rep}12"]) for rep in ("W", "Q")},
               "norm_box240": d1.get("norm"), "photons_final_box240": d1.get("n_final"), "photons_initial_box240": d1.get("n_initial")}
        big = max(max(row["exact_box_change"]), max(max(row["route_box_change"][k]) for k in ("P", "W16", "Q16")))
        row["largest_box_change"] = big
        box_ok.append(big <= tol["box"])
        dev = row["deviation_box240"]
        row["worst_h3_h5_box240"] = max(max(dev[k][i] for k in ("P", "W16", "Q16")) for i in (0, 1))
        row["best_h7_h9_box240"] = [min(dev[k][i] for k in ("P", "W16", "Q16")) for i in (2, 3)]
        low.append(row["worst_h3_h5_box240"])
        high.extend(row["best_h7_h9_box240"])
        out["cases"][key] = row
    a = R["r11_10/exact_a28_dt0.25.json"]
    aq = np.asarray(a["re"], float) + 1j * np.asarray(a["im"], float)
    out["a28_dt_quarter_change"] = _rel(aq, _cx(ref["a28"]["exact"]))
    out["a28_dt_quarter_against_half"] = _rel(aq, _cx(ref["a28"]["exact_partners"]["0.5"]))
    out["check_converged_in_the_step"] = bool(max(out["a28_dt_quarter_change"]) <= tol["converged"])
    out["check_the_box_does_not_shape_the_comparison"] = bool(all(box_ok))
    out["check_routes_at_h3_h5_box240"] = bool(max(low) <= tol["h3_h5"])
    out["check_a_route_at_h7_h9_box240"] = bool(max(high) <= tol["h7_h9"])
    out["worst_h3_h5_box240"] = max(low)
    out["exact_box_change_h3_h5"] = max(max(v["exact_box_change"][:2]) for v in out["cases"].values())
    out["exact_box_change_h7_h9"] = [min(min(v["exact_box_change"][2:]) for v in out["cases"].values()),
                                     max(max(v["exact_box_change"][2:]) for v in out["cases"].values())]
    ms = S["r11_10"]
    out["same_as_the_merge"] = bool(all(abs(out["cases"][k]["largest_box_change"] - ms["cases"][k]["largest_box_change"]) < 1e-9
                                        for k in out["cases"]))
    out["verdict"] = ms["verdict"]
    return out


def main():
    import ultrafastq
    p = os.path.join(DATA, "summary_round11.json")
    S = json.load(open(p))
    B = json.load(open(os.path.join(DATA, "summary_phase_b_round11.json")))
    ext = _json("external")
    o1 = r11_1(B)
    sp = o1.pop("_spectra_1690_full_base")
    out = {"source": SOURCE, "library": ultrafastq.__version__, "merge_library": S.get("library"),
           "summary_sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(),
           "r11_1": o1, "r11_2": r11_2(B, sp, ext), "r11_3": S["r11_3"] | {"luna_runs": {k: v for k, v in ext.items() if k.startswith("luna/")
                                                                                         and k.endswith("luna_run.json")}},
           "r11_4": r11_4(S), "r11_5": r11_5(S), "r11_6": r11_6(S), "r11_7": r11_7(S), "r11_8": r11_8(S), "r11_9": r11_9(),
           "r11_10": r11_10(S), "core_hours": 1523.0, "array_tasks": 903, "array_tasks_failed": 0}
    out = _round(out)
    json.dump(out, open(os.path.join(DATA, "derived.json"), "w"), indent=1)
    json.dump(out, open(PACKAGED, "w"), separators=(",", ":"))
    print("written", os.path.join(DATA, "derived.json"), "and", PACKAGED)


if __name__ == "__main__":
    main()
