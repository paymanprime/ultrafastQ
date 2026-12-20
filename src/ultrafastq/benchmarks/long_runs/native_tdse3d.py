# SPDX-License-Identifier: MIT
"""The checks of the long runs returned on 2026-10-09 (ultrafastq 2.8.2): the native 3D TDSE of hydrogen, argon and
xenon, calibrated rates, unbiased clamp factors, the windowed kernel, the propagated driver and the (r, z, t) level.

They read the packaged analysis ``benchmarks/data/long_runs/2026-10-09_native_tdse3d.json``, which
``docs/long_runs/2026-10-09_native_tdse3d/analysis.py`` computes from the returned data; the specification is
``docs/long_runs/2026-10-09_native_tdse3d/specification.md``. The checks go to the topic records
``clamp_factor_estimators``, ``macroscopic_rzt``, ``qed_expansion_routes``, ``tdse3d_against_qprop``,
``tdse3d_clamp_factor``, ``tdse3d_saturation``."""
from __future__ import annotations

import numpy as np

from ..validation import ValidationResult
from ._common import analysis

__all__ = ["checks", "META"]


def checks() -> list:
    """The native 3D TDSE runs (native 3D TDSE of hydrogen, argon and xenon; calibrated rates; unbiased ensembles;
    windowed kernel; QED certificates; propagated driver and the (r, z, t) level; expansion routes; CEP at 1600 nm)
    against the library and against Qprop. The stored numbers are those of
    docs/long_runs/2026-10-09_native_tdse3d/analysis.py, which re-merges the returned runs with the end flags
    (docs/long_runs/2026-10-09_native_tdse3d/data/derived.json; the packaged copy
    benchmarks/data/long_runs/2026-10-09_native_tdse3d.json)."""

    from ..certificate_policy import POLICY
    out = []
    d = analysis("2026-10-09_native_tdse3d")
    tol_end = POLICY["driver_ensemble"].observables["end"][0]

    def fmt(seq, f):
        return ", ".join(f(x) for x in seq)

    # --- the native 3D TDSE of hydrogen against Qprop ----------------------------------------------------------------
    r10 = d["r7_10"]
    s = r10["saturation"]
    rel = s["I_sat_native"] / s["I_sat_qprop"] - 1.0
    out.append(ValidationResult("tdse3d_against_qprop", "native_saturation_matches_qprop", abs(rel) <= 0.01, float(rel), "within 1 %",
                                detail=f"I_sat (90 % depletion) of the native solver {s['I_sat_native']:.4e} W/cm^2 against Qprop's curve "
                                       f"{s['I_sat_qprop']:.4e} ({s['points']} intensities; stored value {s['stored']:.3e})"))
    ok_rows = [r for r in r10["rows"] if r["end_status"] == "ok"]
    capped_rows = [r for r in r10["rows"] if r["end_status"] != "ok"]
    dd = max(abs(r["depletion"] / r["qprop"]["depletion"] - 1.0) for r in r10["rows"])
    de = max(abs(r["end"] - r["qprop"]["end"]) for r in ok_rows)
    dp = max(abs(r["plateau_db"] - r["qprop"]["plateau_db"]) for r in ok_rows)
    rows_txt = fmt(r10["rows"], lambda r: "%.2e %s" % (r["I"], r["gauge"]))
    capped_txt = "; ".join("the %.1e W/cm^2 %s-gauge end is capped at the Nyquist order H110 (Qprop H%.1f): the row was stored "
                           "without its spectrum, so its floor is not diagnosed (the headroom and replica runs' reruns it)" % (r["I"], r["gauge"], r["qprop"]["end"])
                           for r in capped_rows)
    out.append(ValidationResult("tdse3d_against_qprop", "native_rows_match_qprop_at_220_samples", bool(dd <= 0.005 and de <= 0.1 and dp <= 0.2), float(de),
                                "depletion within 0.5 %, -25 dB end within 0.1 order, plateau within 0.2 dB",
                                detail=f"rows {rows_txt}: depletion within {100 * dd:.2f} %, ends within {de:.3f} order and plateaus within "
                                       f"{dp:.2f} dB where the end is measured; {capped_txt}"))
    ok = [e for e in r10["node_ensembles"] if e["status"] == "ok"]
    capped = [e for e in r10["node_ensembles"] if e["status"] != "ok"]
    out.append(ValidationResult("tdse3d_against_qprop", "native_node_ensembles_match_qprop", bool(r10["node_ensembles_max_abs_difference"] <= 0.2),
                                float(r10["node_ensembles_max_abs_difference"]), "within 0.2 order",
                                detail=f"{len(ok)} stored Gauss-node ensembles (means {fmt(ok, lambda e: '%.2e' % e['mean'])} W/cm^2, "
                                       f"{fmt(ok, lambda e: str(e['nodes']))} nodes) against Qprop's ends; capped at H110 and not compared: "
                                       + fmt(capped, lambda e: "%.2e (%d nodes, N_c of the strongest node %.0f)" % (e["mean"], e["nodes"], e["N_c_max"]))))
    a = r10["ati"]
    ry = a["yield_0p005_2au"] / a["stored_yield"] - 1.0
    rs = a["peak_spacing_au"] / a["omega_au"] - 1.0
    rd = a["E_drop_1e-3_au"] / a["stored_E_drop_1e-3_au"] - 1.0
    out.append(ValidationResult("tdse3d_against_qprop", "native_photoelectrons_match_qprop", bool(abs(ry) <= 0.05 and abs(rs) <= 0.03 and abs(rd) <= 0.1),
                                float(ry), "yield within 5 %, ATI spacing within 3 % of omega, the 1e-3 drop within 10 %",
                                detail=f"tSURFF (native) at 1e14 W/cm^2: yield over 0.005-2 a.u. {a['yield_0p005_2au']:.4f} against Qprop's "
                                       f"i-SURFV {a['stored_yield']:.4f}; peak spacing {a['peak_spacing_au']:.4f} a.u. (omega {a['omega_au']}); "
                                       f"the energy of the 1e-3 drop {a['E_drop_1e-3_au']:.3f} against {a['stored_E_drop_1e-3_au']:.3f} a.u. "
                                       f"({a['E_drop_1e-3_au'] / a['U_p_au']:.2f} U_p)"))
    # Every capped end of the round lies where the output sampling misses the headroom of its brightest shot
    every = r10["node_ensembles"] + r10["importance_ensembles"]
    bad = [e for e in every if e["status"] == "capped" and 1.3 * (e["N_c_max"] + 30) <= 110.0]
    n_cap = sum(e["status"] == "capped" for e in every)
    out.append(ValidationResult("tdse3d_against_qprop", "capped_ends_lie_beyond_the_output_headroom", not bad, float(len(bad)), "0",
                                detail=f"{n_cap} of {len(every)} ensemble ends of the native 3D TDSE runs are capped; each has a shot whose headroom 1.3 (N_c + 30) "
                                       "exceeds the Nyquist order H110 of the 220 output samples per cycle (the importance ensembles at 0.35 "
                                       f"and 0.5 I_sat reach N_c {fmt(r10['importance_ensembles'], lambda e: '%.0f' % e['N_c_max'])}); TDSEAtom3D "
                                       "samples its output by the headroom"))

    # --- argon and xenon in 3D -------------------------------------------------------------------------------------------
    from ...semiclassical.clamp_theory import saturation_intensity as _isat
    r11 = d["r7_11"]
    ar, xe = r11["Ar"], r11["Xe"]
    i_ar, i_xe = float(_isat(0.5792, 0.057, 8.0, "ppt_p")), float(_isat(0.4458, 0.057, 8.0, "ppt_p"))    # computed in the run
    out.append(ValidationResult("tdse3d_saturation", "ppt_p_saturates_below_the_3d_noble_gases", bool(i_ar < ar["I_sat_3d"] and i_xe < xe["I_sat_3d"]),
                                float(ar["I_sat_3d"] / i_ar), "the 3D atom saturates above the PPT p-shell rate (argon and xenon)",
                                detail=f"I_sat (90 % closed-shell depletion, 8-cycle sin^2 pulse at 800 nm): argon 3D {ar['I_sat_3d']:.3e} against "
                                       f"ppt_p {i_ar:.3e} W/cm^2 (ratio {ar['I_sat_3d'] / i_ar:.3f}), xenon 3D {xe['I_sat_3d']:.3e} against "
                                       f"{i_xe:.3e} (ratio {xe['I_sat_3d'] / i_xe:.3f}); the ppt_p values are computed in the run, the 3D ones "
                                       "are the native length-gauge FE-DVR runs of the native 3D TDSE runs (Tong-Lin potentials)"))
    q = ar["qprop_round4"]
    pm = fmt(q["high_intensity_P_m1"], lambda p: "%.2e: %.4f/%.4f" % (p["I"], p["P_m1_native"], p["P_m1_qprop"]))
    out.append(ValidationResult("tdse3d_saturation", "argon_length_gauge_saturation_confirms_the_velocity_gauge", bool(abs(ar["isat_against_qprop_noble_gas_runs"]) <= 0.02 and
                                                                              ar["max_abs_P_m1_difference"] <= 0.015),
                                float(ar["isat_against_qprop_noble_gas_runs"]), "I_sat within 2 % and P(m = 1) within 0.015 of Qprop",
                                detail=f"native length gauge {ar['I_sat_3d']:.4e} against the Qprop noble-gas runs' provisional velocity-gauge "
                                       f"{q['I_sat_closed_shell_qprop']:.4e} W/cm^2; P(m = 1) native/Qprop (dt 0.01) at {pm}; the merge's "
                                       f"linear interpolation gave {ar['I_sat_3d_merge']:.4e} (+{100 * (ar['I_sat_3d_merge'] / ar['I_sat_3d'] - 1):.1f} %)"))
    e = xe["ensembles"]
    have_c = xe.get("c") is not None
    c_txt = (f"level {xe['level']:.2f}, c = {xe['c']:.3f} [{xe['c_interval'][0]:.3f}, {xe['c_interval'][1]:.3f}] (bootstrap)" if have_c
             else "c not determined")
    out.append(ValidationResult("tdse3d_clamp_factor", "xenon_c_in_the_band_from_one_replica_of_48_shots", bool(have_c and 1.1 <= xe["c"] <= 1.8),
                                float(xe["c"]) if have_c else float("nan"), "1.2-1.7 +- 0.1 (the single-mode models)",
                                detail=f"xenon in 3D (closed shell, 48 importance-sampled shots per mean): ends {e['0.35']['end']:.2f} and "
                                       f"{e['0.5']['end']:.2f} at {e['0.35']['mean_over_isat']:.3f} and {e['0.5']['mean_over_isat']:.3f} I_sat, {c_txt}; "
                                       "one replica, so the end is not certified; argon's ensemble ends are capped at H110 and its c is not "
                                       f"determined (the merge's {r11['merge_c_values']['Ar']:.2f} and xenon's {r11['merge_c_values']['Xe']:.3f} used "
                                       "capped ends)",
                                certificate={"parameter": "replica", "schedule": [1], "observable": [float(xe["level"] or 0.0)], "tolerance": tol_end,
                                             "converged": False, "method": "driver_ensemble", "policy_observable": "end",
                                             "note": "one replica of 48 importance-sampled shots per mean (the native 3D TDSE runs of 2026-10-09)"}))

    # --- the calibration maps -------------------------------------------------------------------------------------------
    from ...strong_field.calibration import pulse_depletion
    worst_d, worst_i, rows = 0.0, 0.0, []
    for name, c in d["curves"].items():
        I, D = np.asarray(c["I"], float), np.asarray(c["depletion"], float)
        isat = d["maps"][name]["I_sat_parent"]
        sel = (I >= 0.5 * isat) & (I <= 2.0 * isat)
        Dm = pulse_depletion(I[sel], c["ip"], c["omega"], c["n_cycles"], "calibrated:" + name)
        err = float(np.max(np.abs(Dm / D[sel] - 1.0)))
        worst_d = max(worst_d, err)
        worst_i = max(worst_i, abs(d["maps"][name]["metrics"]["I_sat_rel_error"]))
        rows.append("%s %.1f %%" % (name, 100 * err))
    worst_name = max(d["maps"], key=lambda n: abs(d["maps"][n]["metrics"]["I_sat_rel_error"]))
    out.append(ValidationResult("tdse3d_saturation", "calibrated_maps_reproduce_their_3d_curves", bool(worst_d <= 0.05), worst_d,
                                "depletion within 5 % over 0.5-2 I_sat (the calibration's domain of use)",
                                detail="largest relative depletion error of each packaged map against its native 3D curve, computed in the "
                                       f"run: {', '.join(rows)}; the maps' own I_sat errors reach {100 * worst_i:.1f} % ({worst_name}; the "
                                       "uncalibrated ppt_exact rate is within 0.1 % at 16 and 32 cycles)"))
    r1 = d["r7_1"]
    parts, De, Ie = [], [], []
    for p in r1["pulses"].values():
        c = d["curves"][p["own_map_name"]]
        I, D = np.asarray(c["I"], float), np.asarray(c["depletion"], float)
        sel = (I >= 0.5 * p["I_sat_native"]) & (I <= 2.0 * p["I_sat_native"])
        Dm = pulse_depletion(I[sel], 0.5, c["omega"], c["n_cycles"], "calibrated:hydrogen_800nm_8c_ppt_exact")
        De.append(float(np.max(np.abs(Dm / D[sel] - 1.0))))
        Ie.append(abs(p["map_800nm_8c"]["I_sat_rel_error"]))
        parts.append("%d nm %g cycles (%.1f %%, I_sat %+.1f %%)" % (p["wavelength_nm"], p["cycles"], 100 * De[-1], 100 * p["map_800nm_8c"]["I_sat_rel_error"]))
    out.append(ValidationResult("tdse3d_saturation", "the_8_cycle_map_predicts_other_pulses", bool(max(De) <= r1["targets"]["depletion"] and max(Ie) <= r1["targets"]["I_sat"]),
                                float(max(De)), "depletion within 5 % over 0.5-2 I_sat and I_sat within 2 %, without refitting",
                                detail=f"the 800 nm, 8-cycle map of hydrogen against the native curves at {', '.join(parts)}; the uncalibrated "
                                       f"ppt_exact rate errs by up to {100 * r1['ppt_exact_worst_I_sat_error']:.1f} % in I_sat and "
                                       f"{100 * r1['ppt_exact_worst_depletion_error']:.1f} % in depletion"))

    # --- the clamp factors ---------------------------------------------------------------------------------------------
    r3 = d["r7_3"]
    out.append(ValidationResult("clamp_factor_estimators", "p_shell_correction_moves_c_within_the_uncertainty", bool(r3["max_abs_c_change"] <= 0.1 and r3["adk_unchanged"]),
                                float(r3["max_abs_c_change"]), "<= 0.1, the s-state points unchanged",
                                detail="c recomputed after the f(1, +-1) correction: "
                                       + fmt(r3["points"], lambda p: "%s %.4f -> %.4f" % (p["key"], p["stored_c"], p["c"]))))
    r7 = d["r7_7"]
    worst = max(r7["points"], key=lambda p: abs(p["change"]))
    out.append(ValidationResult("clamp_factor_estimators", "node_quadrature_bias_of_c_within_the_uncertainty", bool(abs(worst["change"]) <= 0.1),
                                float(abs(worst["change"])), "<= 0.1 (the stated uncertainty of c)",
                                detail=f"unbiased (importance-sampled) against the stored midpoint-node c at {len(r7['points'])} points: changes "
                                       f"{r7['change_range'][0]:+.3f} to {r7['change_range'][1]:+.3f}; single mode within "
                                       f"{r7['single_mode_max_abs_change']:.3f} ({r7['single_mode_worst_key']}); the largest is {worst['key']} "
                                       f"({worst['stored_c']:.3f} -> {worst['median']['c']:.3f}); unbiased single-mode c "
                                       f"{r7['single_mode_median'][0]:.2f}-{r7['single_mode_median'][1]:.2f} (median end) and "
                                       f"{r7['single_mode_peak_envelope'][0]:.2f}-{r7['single_mode_peak_envelope'][1]:.2f} (peak envelope)"))
    n_below = sum(p["peak_envelope"]["c"] <= p["median"]["c"] + 1e-9 for p in r7["points"])
    out.append(ValidationResult("clamp_factor_estimators", "peak_envelope_c_lies_below_the_median_c", bool(r7["peak_envelope_below_median_everywhere"]),
                                float(n_below), f"all {len(r7['points'])} points",
                                detail="the end measure is a definition range of c (the normal-order correction runs): with unbiased ensembles the peak-envelope c "
                                       "lies below the dense-median c at every point"))

    # --- estimators against the brute-force reference -------------------------------------------------------------------
    r4 = d["r7_4"]
    cov = {k: v for k, v in r4["by_method"].items() if k.startswith("intensity|") and k.endswith("n512") and ("|qmc" in k or "|stratified" in k)}
    out.append(ValidationResult("clamp_factor_estimators", "stratified_and_qmc_intervals_cover_the_reference", bool(min(v["min_coverage"] for v in cov.values()) >= 0.68),
                                float(min(v["min_coverage"] for v in cov.values())), ">= 0.68 at 512 shots",
                                detail="intensity level, single-mode BSV at 0.35 and 0.5 I_sat, against 1e4 plain shots (10 replicas): "
                                       + fmt(cov.items(), lambda kv: "%s coverage %.2f, bias up to %.2f orders (%.1f standard errors)"
                                             % (kv[0].split("|")[1], kv[1]["min_coverage"], kv[1]["worst_abs_bias"], kv[1]["worst_abs_bias_over_se"]))))
    imp = r4["by_method"]["trajectory|importance|n512"]
    out.append(ValidationResult("clamp_factor_estimators", "trajectory_importance_sampling_is_unbiased", bool(imp["worst_abs_bias_over_se"] <= 2.0),
                                float(imp["worst_abs_bias_over_se"]), "within 2 standard errors of the replica mean",
                                detail=f"importance sampling of the pulse energy at 512 waveforms, M = 2, 4, 10 at 0.35 and 0.5 I_sat: bias up to "
                                       f"{imp['worst_abs_bias']:.2f} orders; energy stratification up to "
                                       f"{r4['by_method']['trajectory|energy-stratified|n512']['worst_abs_bias_over_se']:.1f} and QMC up to "
                                       f"{r4['by_method']['trajectory|qmc|n512']['worst_abs_bias_over_se']:.1f} standard errors"))
    t128 = r4["summary"]["trajectory_n128"]
    out.append(ValidationResult("clamp_factor_estimators", "trajectory_estimators_reach_half_an_order_cheaply", bool(t128["max_spread"] <= 0.5), float(t128["max_spread"]),
                                "replica spread <= 0.5 order at 128 waveforms (the target: a quarter of the 384-waveform cost)",
                                detail="largest replica spread at 128 waveforms (and 512) over M = 2, 4, 10 at 0.35 and 0.5 I_sat: "
                                       + fmt(("importance", "qmc", "energy-stratified"),
                                             lambda m: "%s %.1f (%.1f)" % (m, r4["by_method"][f"trajectory|{m}|n128"]["max_spread"],
                                                                          r4["by_method"][f"trajectory|{m}|n512"]["max_spread"]))
                                       + " orders; the target is not met, so the trajectory level keeps its seeds and reports their spread"))

    # --- the windowed kernel ----------------------------------------------------------------------------------------------
    r5 = d["r7_5"]
    cw = r5["smallest_window_within_0p1_order"]
    pe = [cw["peak-envelope_100c"], cw["peak-envelope_300c"]]
    out.append(ValidationResult("clamp_factor_estimators", "windowed_kernel_is_certified_for_long_pulses", bool(all(pe) and max(pe) <= 3.0),
                                float(max(pe)) if all(pe) else float("nan"), "the peak-envelope end within 0.1 order from a window <= 3 cycles",
                                detail=f"hydrogen, ADK with depletion, 100 and 300 cycles at 0.5-1.5 I_sat against the full kernel: the peak-envelope end "
                                       f"from W = {pe[0]:g} and {pe[1]:g} cycles; the dense-median end needs W = {cw['median_100c']:g} and "
                                       f"{cw['median_300c']:g} (shorter windows put the kernel's broadband floor above the valleys between the "
                                       f"narrow lines: {r5['median_capped_runs']} capped runs); the full kernel takes {r5['seconds_full_300c']:.0f} s "
                                       "at 300 cycles"))

    # --- the QED certificates ---------------------------------------------------------------------------------------------
    r6 = d["r7_6"]
    g = r6["grid"]
    cert = {"parameter": "dx", "schedule": list(g["schedule"]), "observable": list(g["observable"]), "tolerance": 0.01 * g["observable"][-1],
            "converged": bool(r6["grid_last_change"] <= 0.01), "method": "fock", "policy_observable": "R", "value": float(g["observable"][-1]),
            "note": "two-mode engine at 7 quanta per mode, grid spacing 0.15 to 0.025 (the native 3D TDSE runs of 2026-10-09)"}
    out.append(ValidationResult("qed_expansion_routes", "seven_quanta_ratio_grid_certificate_converges", bool(r6["grid_last_change"] <= 0.01 and abs(r6["cluster_vs_local_limit"]) <= 0.01),
                                float(g["observable"][-1]), "last change <= 1 % and within 1 % of the local grid limit",
                                detail=f"R = {fmt(g['observable'], lambda x: '%.4f' % x)} at spacings {fmt(g['schedule'], lambda x: '%g' % x)} (last "
                                       f"change {100 * r6['grid_last_change']:.2f} %); local second-order limit {r6['local_grid_limit']:.4f} "
                                       f"({100 * r6['cluster_vs_local_limit']:+.2f} %); the Fock cutoff series at spacing 0.15 ends at "
                                       f"R = {r6['fock_R_series'][-1]:.4f} (last change {100 * r6['fock_R_last_change']:.2f} %, tail weight "
                                       f"{r6['fock']['observable'][-1]:.1e})", certificate=cert))

    # --- propagation ---------------------------------------------------------------------------------------------------
    r9 = d["r7_9"]
    out.append(ValidationResult("macroscopic_rzt", "propagated_driver_keeps_the_ends", bool(r9["max_abs_end_change"] <= 2.0), float(r9["max_abs_end_change"]),
                                "<= 2 orders (one harmonic)",
                                detail=f"{len(r9['configurations'])} single-mode BSV ensembles (argon, 0.2-1 I_sat, 1-100 mbar, -2 to +2 z_R): the -25 dB "
                                       "end with the propagated driver against the analytic focus; the yields H11-H31 change by up to "
                                       f"{fmt(r9['max_plateau_factor_by_pressure'].values(), lambda v: '%.2fx' % v)} and H11-H61 by up to "
                                       f"{fmt(r9['max_yield_factor_by_pressure'].values(), lambda v: '%.2fx' % v)} at 1, 10 and 100 mbar"))
    r12 = d["r7_12"]
    out.append(ValidationResult("macroscopic_rzt", "rzt_reproduces_the_peak_model_for_coherent_drivers", bool(r12["coherent_max_abs_end_difference"] <= 4.0),
                                float(r12["coherent_max_abs_end_difference"]), "<= 4 orders (two harmonics)",
                                detail=f"argon, 0.5-2 I_sat, 1 and 10 mbar, -1, 0 and +1 z_R: the (r, z, t) end against the peak-intensity model "
                                       f"(propagated driver), within one harmonic in {r12['coherent_within_one_harmonic']} of "
                                       f"{r12['coherent_configurations']} configurations"))
    b = r12["bsv"]
    out.append(ValidationResult("macroscopic_rzt", "rzt_bsv_end_with_the_output_at_220_samples", bool(abs(r12["bsv_end_difference"]) <= 4.0),
                                float(r12["bsv_end_difference"]), "<= 4 orders (two harmonics)",
                                detail=f"single-mode BSV at 0.5 I_sat, 10 mbar, +1 z_R ({b['shots']} shots): (r, z, t) H{b['end_rzt']:.0f} against "
                                       f"H{b['end_peak_model']:.0f}; yields (r, z, t)/peak model "
                                       f"{fmt(b['yield_ratio_rzt_over_peak'].items(), lambda kv: '%s %.2g' % kv)}; shots with N_c > 80 "
                                       f"({100 * b['bright_weight_share']:.0f} % of the weight) carry "
                                       f"{fmt(b['bright_yield_share'].items(), lambda kv: '%s %.0f %%' % (kv[0], 100 * kv[1]))} of the (r, z, t) yield; "
                                       "the envelope and CEP of the single-atom grid do not account for it (docs/long_runs/2026-10-09_native_tdse3d/data/rzt_pairing.json); "
                                       "the headroom and replica runs' reruns the ensemble"))

    # --- expansion routes -------------------------------------------------------------------------------------------------
    r13 = d["r7_13"]
    big = r13["at_largest_alpha0"]
    dev, se = big["order0_wigner_deviation"], big["relative_stat_error"]
    low = [i for i, o in enumerate(big["orders"]) if o <= 5]
    by_a0 = fmt([(k, v) for k, v in r13["median_order0_deviation_by_alpha0"].items() if k.endswith("|0")],
                lambda kv: "%.2f at alpha_0 %s" % (kv[1], kv[0].split("|")[0]))
    out.append(ValidationResult("qed_expansion_routes", "expansion_converges_at_low_orders_with_109_photons",
                                bool(all(dev[i] <= max(0.05, 3 * se[i]) for i in low) and r13["max_abs_driver_relative_change"] <= 1e-5),
                                float(max(dev[i] for i in low)), "H3-H5 within 5 % or three standard errors at n = 109; driver photon change <= 1e-5",
                                detail=f"order-0 Wigner route against the exact SingleModeQED at alpha_0 = {big['alpha0']:g} (n = {big['n_bar']:.0f}): "
                                       + fmt(range(len(dev)), lambda i: "H%d %.3f (%.3f)" % (big["orders"][i], dev[i], se[i]))
                                       + f" (statistical error); median deviation over H3-H9 {by_a0}; the driver's relative photon change stays below "
                                       f"{r13['max_abs_driver_relative_change']:.0e}, so the deviation at few photons is not photon loss; H7-H9, near the "
                                       "cutoff, are not converged"))

    # --- CEP at 1600 nm ---------------------------------------------------------------------------------------------------
    r14 = d["r7_14"]
    sp = max(r14["c_spread_over_cep"].values())
    out.append(ValidationResult("clamp_factor_estimators", "cep_moves_c_at_1600nm_by_at_most_0p05", bool(sp <= 0.05), float(sp), "<= 0.05",
                                detail=f"argon at 1600 nm, 13 cycles, 47-point grid with the current p-shell rates, CEP 0, pi/4, pi/2, 3pi/4: c "
                                       f"{r14['c_range'][0]:.3f}-{r14['c_range'][1]:.3f}, spread over CEP "
                                       f"{fmt(r14['c_spread_over_cep'].items(), lambda kv: '%s %.3f' % kv)}; R {r14['R_range'][0]:.2f}-{r14['R_range'][1]:.2f}; "
                                       f"I_sat (CEP 0) {r14['I_sat_cep0_curve']:.4e} W/cm^2 against {r14['I_sat_stored']:.4e} before the p-shell correction"))
    return out


#: the metadata of the checks
META = {
    ("tdse3d_against_qprop", "native_saturation_matches_qprop"): dict(kind="reference", parameter_source="external reference: the native 3D TDSE (ultrafastq 2.8.2, the native 3D TDSE runs) against Qprop 3.2 (the 3D hydrogen ensemble runs and Qprop noble-gas runs), stored outputs, no library computation"),
    ("tdse3d_against_qprop", "native_rows_match_qprop_at_220_samples"): dict(kind="reference", parameter_source="external reference: the native 3D TDSE (ultrafastq 2.8.2, the native 3D TDSE runs) against Qprop 3.2 (the 3D hydrogen ensemble runs and Qprop noble-gas runs), stored outputs, no library computation"),
    ("tdse3d_against_qprop", "native_node_ensembles_match_qprop"): dict(kind="reference", parameter_source="external reference: the native 3D TDSE (ultrafastq 2.8.2, the native 3D TDSE runs) against Qprop 3.2 (the 3D hydrogen ensemble runs and Qprop noble-gas runs), stored outputs, no library computation"),
    ("tdse3d_against_qprop", "native_photoelectrons_match_qprop"): dict(kind="reference", parameter_source="external reference: the native 3D TDSE (ultrafastq 2.8.2, the native 3D TDSE runs) against Qprop 3.2 (the 3D hydrogen ensemble runs and Qprop noble-gas runs), stored outputs, no library computation"),
    ("tdse3d_saturation", "argon_length_gauge_saturation_confirms_the_velocity_gauge"): dict(kind="reference", parameter_source="external reference: the native 3D TDSE (ultrafastq 2.8.2, the native 3D TDSE runs) against Qprop 3.2 (the 3D hydrogen ensemble runs and Qprop noble-gas runs), stored outputs, no library computation"),
    ("tdse3d_against_qprop", "capped_ends_lie_beyond_the_output_headroom"): dict(kind="signature", parameter_source="chosen: the output sampling of the native 3D TDSE runs' workers (220 per cycle) against the headroom"),
    ("tdse3d_saturation", "ppt_p_saturates_below_the_3d_noble_gases"): dict(kind="signature", parameter_source="chosen: the library's native 3D TDSE (the native 3D TDSE runs of 2026-10-09) against its ppt_p rate computed in the run (not an independent code)"),
    ("tdse3d_clamp_factor", "xenon_c_in_the_band_from_one_replica_of_48_shots"): dict(kind="signature", parameter_source="chosen: the library's native 3D TDSE of xenon (the native 3D TDSE runs of 2026-10-09) against the band of the single-mode models"),
    ("tdse3d_saturation", "calibrated_maps_reproduce_their_3d_curves"): dict(kind="signature", parameter_source="fitted: the packaged calibration maps against the native 3D curves they were fitted to (the native 3D TDSE runs of 2026-10-09)"),
    ("tdse3d_saturation", "the_8_cycle_map_predicts_other_pulses"): dict(kind="signature", parameter_source="chosen: the 8-cycle, 800 nm map against native 3D curves it was not fitted to (the native 3D TDSE runs of 2026-10-09)"),
    ("clamp_factor_estimators", "p_shell_correction_moves_c_within_the_uncertainty"): dict(kind="signature", parameter_source="chosen: the library's clamp factors before and after the p-shell correction (the native 3D TDSE runs of 2026-10-09)"),
    ("clamp_factor_estimators", "node_quadrature_bias_of_c_within_the_uncertainty"): dict(kind="signature", parameter_source="chosen: the library's unbiased clamp factors (the native 3D TDSE runs of 2026-10-09) against its stored midpoint-node ones"),
    ("clamp_factor_estimators", "peak_envelope_c_lies_below_the_median_c"): dict(kind="signature", parameter_source="chosen: the library's unbiased clamp factors with two end measures (the native 3D TDSE runs of 2026-10-09)"),
    ("clamp_factor_estimators", "stratified_and_qmc_intervals_cover_the_reference"): dict(kind="signature", parameter_source="chosen: a brute-force reference of 1e4 plain shots (the native 3D TDSE runs of 2026-10-09)"),
    ("clamp_factor_estimators", "trajectory_importance_sampling_is_unbiased"): dict(kind="signature", parameter_source="chosen: a brute-force reference of 1e4 waveforms (the native 3D TDSE runs of 2026-10-09)"),
    ("clamp_factor_estimators", "trajectory_estimators_reach_half_an_order_cheaply"): dict(kind="signature", parameter_source="chosen: the target for the trajectory-level estimators (the native 3D TDSE runs of 2026-10-09)"),
    ("clamp_factor_estimators", "windowed_kernel_is_certified_for_long_pulses"): dict(kind="signature", parameter_source="chosen: the full SFA kernel as the limit of the windowed one (docs/long_runs/2026-10-09_native_tdse3d/windows.py)"),
    ("qed_expansion_routes", "seven_quanta_ratio_grid_certificate_converges"): dict(kind="signature", parameter_source="chosen: the two-mode engine's grid certificate (the native 3D TDSE runs of 2026-10-09) against the local grid limit"),
    ("macroscopic_rzt", "propagated_driver_keeps_the_ends"): dict(kind="signature", parameter_source="chosen: the propagated driver against the analytic focus (the native 3D TDSE runs of 2026-10-09)"),
    ("macroscopic_rzt", "rzt_reproduces_the_peak_model_for_coherent_drivers"): dict(kind="signature", parameter_source="chosen: the (r, z, t) level (the native 3D TDSE runs of 2026-10-09) against the peak-intensity model on the same configurations"),
    ("macroscopic_rzt", "rzt_bsv_end_with_the_output_at_220_samples"): dict(kind="signature", parameter_source="chosen: the (r, z, t) level (the native 3D TDSE runs of 2026-10-09) against the peak-intensity model on the same shots"),
    ("qed_expansion_routes", "expansion_converges_at_low_orders_with_109_photons"): dict(kind="signature", parameter_source="chosen: the expansion routes against the exact SingleModeQED of the library (the native 3D TDSE runs of 2026-10-09; not an independent code)"),
    ("clamp_factor_estimators", "cep_moves_c_at_1600nm_by_at_most_0p05"): dict(kind="signature", parameter_source="chosen: the experiment-facing ensembles at four CEPs (the native 3D TDSE runs of 2026-10-09)"),
}
