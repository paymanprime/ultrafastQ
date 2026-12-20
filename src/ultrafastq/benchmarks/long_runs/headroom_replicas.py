# SPDX-License-Identifier: MIT
"""The checks of the long runs returned on 2026-10-15 (ultrafastq 2.15.1): the 3D runs again with the output sampled by
the headroom, replicas of the 3D ensembles, argon at 1600 nm, the reproduction on the cluster.

They read the packaged analysis ``benchmarks/data/long_runs/2026-10-15_headroom_replicas.json``, which
``docs/long_runs/2026-10-15_headroom_replicas/analysis.py`` computes from the returned data; the specification is
``docs/long_runs/2026-10-15_headroom_replicas/specification.md``. The checks go to the topic records
``clamp_factor_estimators``, ``macroscopic_rzt``, ``qed_expansion_routes``, ``quantum_driver_bunching``,
``reproduction_at_scale``, ``tdse3d_against_qprop``, ``tdse3d_clamp_factor``, ``tdse3d_saturation``."""
from __future__ import annotations

import numpy as np

from ..validation import ValidationResult
from ._common import analysis

__all__ = ["checks", "META"]


def checks() -> list:
    """The headroom and replica runs against Qprop, the library's local models and stated tolerances. Every end is
    measured with the library's end measure (the moving average shortened at the ends of the range; capped and floor
    told apart by the strongest member's cutoff and the headroom):
    docs/long_runs/2026-10-15_headroom_replicas/analysis.py,
    docs/long_runs/2026-10-15_headroom_replicas/data/derived.json (the packaged copy
    benchmarks/data/long_runs/2026-10-15_headroom_replicas.json)."""
    out = []
    d = analysis("2026-10-15_headroom_replicas")

    def fmt(seq, f):
        return ", ".join(f(x) for x in seq)

    # --- native 3D hydrogen with sampled output ----------------------------------------------------------------------------
    r1 = d["r9_1"]
    ens = r1["ensembles"]
    out.append(ValidationResult("tdse3d_against_qprop", "ensembles_with_the_output_by_the_headroom_match_qprop", bool(r1["ensembles_within_0p2"]), float(r1["max_abs_ensemble_difference"]),
                                "within 0.2 order of Qprop's end",
                                detail="3D hydrogen, single-mode BSV, 16 nodes, output by the headroom (the native 3D TDSE runs' capped both at H110): "
                                       + fmt(ens, lambda e: "%.1e W/cm^2 H%.3f against Qprop's H%.3f (%s; nodes %s)" % (
                                           e["mean_I"], e["end"], e["end_qprop"], e["status"],
                                           ", ".join(f"{v} {k}" for k, v in e["nodes_by_status"].items() if v)))))
    rows = r1["rows"]
    out.append(ValidationResult("tdse3d_against_qprop", "velocity_rows_with_the_output_by_the_headroom_match_qprop", bool(r1["rows_within_0p1"] and r1["max_rel_row_depletion_difference"] <= 0.005),
                                float(r1["max_abs_row_difference"]), "end within 0.1 order and depletion within 0.5 % of Qprop's",
                                detail="velocity gauge, output by the headroom: " + fmt(rows, lambda r: "%.1e W/cm^2 H%.3f against H%.3f (depletion %+.2f %%)" % (
                                    r["I"], r["end"], r["qprop"]["end"], 100 * r["depletion_rel_difference"]))
                                       + "; the workers flagged the 2e14 row capped at H200: the zero-padded average of the earlier end "
                                         "measure raised the top of its range"))
    pr = r1["pairs"]
    cert = [p for p in pr if all(p.get(v, {}).get("certified") for v in ("l_max", "dt"))]
    out.append(ValidationResult("tdse3d_clamp_factor", "strong_nodes_certified_at_l_max_and_dt_partners", len(cert) == len(pr), float(len(cert)),
                                f"every strong node within 0.1 order and 1 % in depletion under l_max and dt ({len(pr)} nodes)",
                                detail=fmt(pr, lambda p: "%.2e W/cm^2 (N_c %.0f) base H%s %s: l_max %s, dt %s" % (
                                    p["I"], p["N_c"], "%.2f" % p["base"]["end"] if p["base"]["end"] is not None else "-", p["base"]["status"],
                                    "%+.3f" % p["l_max"]["end_change"] if p["l_max"]["end_change"] is not None else p["l_max"]["status"],
                                    "%+.3f" % p["dt"]["end_change"] if p["dt"]["end_change"] is not None else p["dt"]["status"]))
                                + "; the 400-sample bunching runs run l_max x 1.5 and dt / 4 at the three nodes"))

    # --- argon and xenon in 3D ----------------------------------------------------------------------------------------------
    r2 = d["r9_2"]
    ar, xe = r2["Ar"], r2["Xe"]
    dI = max(abs(ar["I_sat_3d"] / ar["I_sat_3d_round7"] - 1), abs(xe["I_sat_3d"] / xe["I_sat_3d_round7"] - 1))
    out.append(ValidationResult("tdse3d_saturation", "saturation_unchanged_by_the_headroom_points", bool(dI <= 0.01), float(dI), "<= 1 %",
                                detail=f"argon {ar['I_sat_3d']:.4e}, xenon {xe['I_sat_3d']:.4e} W/cm^2 with the five bright points per atom "
                                       f"rerun at the headroom (the native 3D TDSE runs: {ar['I_sat_3d_round7']:.4e}, {xe['I_sat_3d_round7']:.4e}); "
                                       f"of the curves' ends {ar['curve_by_status']['ok']} and {xe['curve_by_status']['ok']} are ok, "
                                       f"{ar['curve_by_status']['floor']} and {xe['curve_by_status']['floor']} are floors (fully depleted)"))
    x1 = xe["ensembles"]["1"]
    have = x1.get("c") is not None
    out.append(ValidationResult("tdse3d_clamp_factor", "xenon_c_in_the_band_with_the_output_by_the_headroom", bool(have and 1.1 <= x1["c"] <= 1.8), float(x1["c"]) if have else float("nan"),
                                "1.2-1.7 +- 0.1 (the single-mode models)",
                                detail=f"xenon, replica 1 (48 shots per mean, output by the headroom): ends H{x1['0.35']['end']:.2f} "
                                       f"[{x1['0.35']['end_16_84'][0]:.1f}, {x1['0.35']['end_16_84'][1]:.1f}] and H{x1['0.5']['end']:.2f} "
                                       f"[{x1['0.5']['end_16_84'][0]:.1f}, {x1['0.5']['end_16_84'][1]:.1f}] at 0.35 and 0.5 I_sat, level "
                                       f"{x1['level']:.2f}, c = {x1['c']:.3f} [{x1['c_interval'][0]:.3f}, {x1['c_interval'][1]:.3f}]"
                                       if have else "xenon's ensemble ends are not both ok"))
    a1 = ar["ensembles"]["1"]
    out.append(ValidationResult("tdse3d_clamp_factor", "argon_and_xenon_c_with_one_replica", bool(ar["certified"] and xe["certified"]), float(ar["replicas"]),
                                "a replica spread of the level within one order (two replicas at least)",
                                detail=f"one replica per atom (replica 2 held back); argon's ensemble ends H{a1['0.35']['end']:.0f} and "
                                       f"H{a1['0.5']['end']:.0f} are floors: the shots whose own end is a floor (fully depleted, "
                                       f"{100 * a1['0.35']['floor_shots_weight_share']:.1f} and {100 * a1['0.5']['floor_shots_weight_share']:.1f} % "
                                       "of the weight) carry the ensemble spectrum at its end, so argon's 3D c is not determined"))

    # --- the (r, z, t) level ------------------------------------------------------------------------------------------------
    r3 = d["r9_3"]
    b = r3["bsv"]
    out.append(ValidationResult("macroscopic_rzt", "rzt_bsv_end_with_the_output_by_the_headroom", bool(abs(b["difference_to_the_peak_model"]) <= 4.0),
                                float(b["difference_to_the_peak_model"]), "<= 4 orders (two harmonics)",
                                detail=f"single-mode BSV at 0.5 I_sat, 10 mbar, +1 z_R, {b['shots']} shots with the output by the headroom and "
                                       f"{b['below_threshold']} below the jet's threshold (zero yield): (r, z, t) H{b['end']:.0f} [{b['end_16_84'][0]:.0f}, "
                                       f"{b['end_16_84'][1]:.0f}] against the peak-intensity model's H{b['peak_model_end']:.0f} (the native 3D TDSE runs: "
                                       f"H{b['round7_end']:.0f}); the difference shrinks from {b['difference_native_runs']:.0f} to "
                                       f"{b['difference_to_the_peak_model']:.0f} orders but survives"))
    out.append(ValidationResult("macroscopic_rzt", "shots_below_the_threshold_have_no_yield", bool(b["below_threshold"] >= 1), float(b["below_threshold"]),
                                ">= 1 shot below the threshold, with zero yield, kept in the ensemble",
                                detail=f"{b['below_threshold']} of {b['shots']} shots; bright shots (N_c > 80) carry {100 * b['bright_weight_share']:.1f} % "
                                       "of the weight"))

    # --- the unbiased clamp factors -----------------------------------------------------------------------------------------
    r4 = d["r9_4"]
    ch = {k: v for k, v in r4["long_pulse_changes_median"].items()}
    worst = max(ch.values(), key=abs)
    one = r4["tdse1d"]["median"]
    out.append(ValidationResult("clamp_factor_estimators", "stored_c_within_their_uncertainty", bool(abs(worst) <= 0.1 and abs(one["c_ground"] - one["stored_c_ground"]) <= 0.1),
                                float(worst), "the unbiased c within 0.1 of the stored midpoint-node c (their stated uncertainty)",
                                detail="dense-median end, importance sampling to 0.5 order: " + fmt(ch.items(), lambda kv: "%s %+.3f" % kv)
                                       + f"; the 1D TDSE, referred to its ground-state I_sat ({one['I_sat_ground']:.3e} W/cm^2; the workers "
                                         f"used its ionization, {one['I_sat_ionization']:.3e}), c = {one['c_ground']:.3f} "
                                         f"[{one['c_ground_interval'][0]:.3f}, {one['c_ground_interval'][1]:.3f}] against the stored "
                                         f"{one['stored_c_ground']:.3f}"))

    # --- the expansion routes with more photons ----------------------------------------------------------------------------
    r5 = d["r9_5"]
    s14 = next(s for s in r5["states"] if s["alpha0"] == 14 and s["squeezing"] == 0)
    dev = s14["W"]["last"]
    out.append(ValidationResult("qed_expansion_routes", "expansion_converges_at_low_orders_with_196_photons", bool(max(dev[:2]) <= 0.1), float(max(dev[:2])),
                                "H3-H5 within 10 % of the exact solution at 196 driver photons",
                                detail="alpha_0 = 14 (196 photons), W route to second order: " + fmt(zip(s14["orders"], dev), lambda od: "H%d %.3f" % od)
                                       + " (the native 3D TDSE runs at 109 photons: H7 0.20, H9 0.88); at 400 photons 2 % of the electron ionizes and H3 "
                                         "deviates by 0.30"))
    dr = r5["driver"]
    ppe = [v["photons_per_ionized_electron"] for v in dr.values() if v["photons_per_ionized_electron"] is not None]
    out.append(ValidationResult("qed_expansion_routes", "driver_loses_the_photons_of_the_ionized_fraction", bool(all(4.4 <= v <= 26.4 for v in ppe)), float(max(ppe)),
                                "between Ip/(2 omega) and 3 Ip/omega photons per ionized electron (post hoc)",
                                detail=fmt(dr.items(), lambda kv: "alpha_0 %s: %.3g photons (relative %.2g), ionized %.3g, %.1f per electron" % (
                                    kv[0], kv[1]["delta_n"], kv[1]["relative_change"], kv[1]["ionized"], kv[1]["photons_per_ionized_electron"]))
                                       + "; the check of the runs (1e-5) assumed no ionization"))

    # --- argon in 3D at 1600 nm ---------------------------------------------------------------------------------------------
    r6 = d["r9_6"]
    tr = r6["transfer"]["calibrated:ar_800nm_8c_ppt_p_3d"]
    out.append(ValidationResult("tdse3d_saturation", "the_800_nm_map_transfers_to_1600_nm", bool(r6["map_800nm_transfers"]), float(tr["I_sat_rel_error"]),
                                "I_sat within 2 % and depletion within 5 % over 0.5-2 I_sat, without refitting",
                                detail=f"3D argon at 1600 nm, 13 cycles: I_sat {r6['I_sat_3d']:.4e} W/cm^2; the calibrated 800 nm map gives "
                                       f"{tr['I_sat']:.4e} ({100 * tr['I_sat_rel_error']:+.1f} %, depletion within {100 * tr['max_rel_depletion_error_0p5_2_Isat']:.1f} %), "
                                       f"the plain ppt_p {r6['transfer']['ppt_p']['I_sat']:.4e} ({100 * r6['transfer']['ppt_p']['I_sat_rel_error']:+.1f} %); "
                                       f"the 1600 nm map fits its curve with rms ln Y {r6['map']['metrics']['rms_lnY']:.4f}"))
    out.append(ValidationResult("tdse3d_saturation", "ends_measured_below_saturation_at_1600_nm", bool(r6["by_status"]["capped"] == 0), float(r6["by_status"]["ok"]),
                                "no capped end (the output by the headroom)",
                                detail=f"{r6['by_status']['ok']} ends ok (H{r6['ok_end_range'][0]:.0f}-{r6['ok_end_range'][1]:.0f} at "
                                       f"{r6['ok_intensity_range'][0]:.2e}-{r6['ok_intensity_range'][1]:.2e} W/cm^2), {r6['by_status']['floor']} floors "
                                       "(from 0.73 I_sat up: the spectrum stays within 25 dB of its plateau up to the top)"))

    # --- the output sampling of the photoelectron and bunching runs' amplitudes ---------------------------------------------
    r7 = d["r9_7"]
    lo = max(max(r["H3_H5"]) for r in r7["tdse3d"])
    out.append(ValidationResult("quantum_driver_bunching", "low_order_amplitudes_hold_at_120_samples", bool(lo <= 0.1), float(lo), "H3-H5 within 10 % at 120 samples per cycle",
                                detail=fmt(r7["tdse3d"], lambda r: "%.2e W/cm^2: H3-H5 %s, largest %.2f at H%d" % (
                                    r["intensity"], "/".join("%.3f" % v for v in r["H3_H5"]), r["max"], r["argmax_order"]))
                                       + "; the 400-sample bunching runs reran the 3D part at >= 400 samples per cycle"))

    # --- the 1600 nm trajectory level ---------------------------------------------------------------------------------------
    r8 = d["r9_8"]
    out.append(ValidationResult("clamp_factor_estimators", "trajectory_level_c_with_the_corrected_rates", bool(abs(r8["c"] - r8["round5"]["c"]) <= 0.1), float(r8["c"]),
                                "within 0.1 of the experiment-facing clamp runs' c (the earlier rates)",
                                detail="argon, 1600 nm, 13 cycles, 1.5 modes (Kern et al.), 384 waveforms x 4 seeds: ends "
                                       + fmt(r8["ends"].items(), lambda kv: "H%.1f +- %.1f at %s" % (kv[1]["mean"], kv[1]["se"], kv[0]))
                                       + f" I_sat; level H{r8['level']:.1f}, c = {r8['c']:.3f}, R = {r8['R']:.3f} (the experiment-facing clamp runs: c = {r8['round5']['c']:.3f}, "
                                         f"R = {r8['round5']['R']:.3f})"))

    # --- the node certificate of the 3D clamp -------------------------------------------------------------------------------
    n7 = d["r8_7"]
    tol_end = 1.0
    out.append(ValidationResult("tdse3d_clamp_factor", "hydrogen_level_certified_by_four_replicas", bool(n7["certified"]), float(n7["level_spread"]),
                                f"a replica spread of the level within {tol_end:g} order",
                                detail="3D hydrogen, four replicas of 64 importance-sampled shots per mean: levels "
                                       + fmt(n7["levels"], lambda v: "H%.2f" % v) + ", c " + fmt(n7["c_values"], lambda v: "%.3f" % v)
                                       + f"; single shots {n7['single_atom_by_status']['ok']} ok, {n7['single_atom_by_status']['floor']} floors, "
                                         f"{n7['single_atom_by_status']['undefined']} undefined (the workers flagged {n7['single_atom_worker_capped']} capped); "
                                         "each replica's bootstrap interval spans 3-8 orders, as the spread does",
                                certificate={"parameter": "replica", "schedule": [1, 2, 3, 4], "observable": [float(v) for v in n7["levels"]],
                                             "tolerance": tol_end, "converged": bool(n7["certified"]), "method": "driver_ensemble",
                                             "policy_observable": "end", "note": "the headroom and replica runs (64 shots per mean and replica)"}))
    out.append(ValidationResult("tdse3d_clamp_factor", "hydrogen_c_stable_across_four_replicas", bool(n7["c_spread"] <= 0.2), float(n7["c_spread"]),
                                "c within +-0.1 across replicas",
                                detail=f"c = {min(n7['c_values']):.3f}-{max(n7['c_values']):.3f} (mean {np.mean(n7['c_values']):.3f}) against Qprop's "
                                       "1.26 (24-48 nodes): the level spreads, its intensity does not, since the single-atom end rises by "
                                       "about 70 orders per decade of intensity there"))

    # --- node certificates of the SFA clamp scans ---------------------------------------------------------------------------
    n8 = d["r8_8"]
    pts = n8["points"]
    out.append(ValidationResult("tdse3d_clamp_factor", "every_point_node_certified", bool(all(p["certified"] for p in pts)),
                                float(sum(bool(p["certified"]) for p in pts)), "192 against 384 nodes within one order at every point",
                                detail=fmt(pts, lambda p: "%s %.1e %+.2f%s" % (p["rate_model"], p["intensity"], p["change_192_384"], "" if p["certified"] else " (no)"))
                                       + f"; the stored 12- and 48-node ends are off by up to {n8['max_abs_error_12']:.0f} and "
                                         f"{n8['max_abs_error_48']:.0f} orders (low intensities, where few nodes reach the tail)"))

    # --- the Qprop references --------------------------------------------------------------------------------------------------
    n9 = d["r8_9"]
    out.append(ValidationResult("tdse3d_against_qprop", "qprop_references_reproduce", bool(n9["all_reproduce"]), float(max(abs(r["end"] - r["stored_end"]) for r in n9["rows"])),
                                "ends within 0.01 order, depletion and the 1s energies as stored",
                                detail=fmt(n9["rows"], lambda r: "%.1e W/cm^2 H%.3f (stored %.3f)" % (r["I"], r["end"], r["stored_end"]))
                                       + "; Qprop 3.2 rebuilt from its tarball with the recorded flags, the ATI run's yields equal the stored "
                                         "ones exactly"))

    # --- containers, level 2, workflows, batched kernels --------------------------------------------------------------------
    c = d["commands"]
    l2 = c["r8_11"]["by_status"]
    out.append(ValidationResult("reproduction_at_scale", "level_2_reproduces_on_the_cluster_with_2_15_1", not l2.get("failed") and not l2.get("differs"),
                                float(len(l2.get("failed", [])) + len(l2.get("differs", []))), "every rule reproduced",
                                detail=f"{c['r8_11']['rules']} rules on 32 processes (library 2.15.1): "
                                       + "; ".join(f"{k} {len(v)}" for k, v in sorted(l2.items()))
                                       + "; native_tdse3d_argon_grids' control compared spectra down to their floor at 1e-8 relative (4.66 on "
                                         "another CPU) and its failure removed the grids of nine rules; the control compares above the floor "
                                         "and the manifest orders the rules by what they read"))
    acc = c["r8_12"]["ingest_rows"]
    out.append(ValidationResult("reproduction_at_scale", "workflows_accept_on_the_cluster_with_2_15_1", bool(acc and all(r["status"] != "differs" for r in acc)),
                                float(sum(r["status"] == "differs" for r in acc)), "the ingested clamp points equal the stored ones",
                                detail=c["r8_12"]["profile"] + "; " + c["r8_12"]["accept"]))
    built = c["r8_10"]["built"]
    out.append(ValidationResult("reproduction_at_scale", "containers_build", bool(all(built.values())), float(sum(built.values())),
                                "both images built (the library's and Qprop's)",
                                detail=c["r8_10"]["ultrafastq_sif"] + "; " + c["r8_10"]["qprop_sif"]))
    p1, p32 = c["r8_13"]["kernel_seconds_by_threads"]["1"], c["r8_13"]["kernel_seconds_by_threads"]["32"]
    sp = p1["sfa_ensemble_batch"] / p32["sfa_ensemble_batch"]
    out.append(ValidationResult("reproduction_at_scale", "batched_kernels_scale", bool(sp >= 8.0), float(sp), "the SFA batch at least 8 times faster on 32 threads",
                                detail=f"SFA batch {p1['sfa_ensemble_batch']:.3f} s on 1 thread, {p32['sfa_ensemble_batch']:.3f} s on 32; ensemble layer "
                                       f"{p1['ensemble_layer']:.2f} to {p32['ensemble_layer']:.3f} s; " + c["r8_13"]["note"]))
    return out


#: the metadata of the checks
META = {
    ("tdse3d_against_qprop", "ensembles_with_the_output_by_the_headroom_match_qprop"): dict(kind="reference", parameter_source="external reference: the native 3D TDSE (ultrafastq 2.15.1, the headroom and replica runs) against Qprop 3.2 (the 3D hydrogen ensemble runs and Qprop noble-gas runs), stored outputs, no library computation"),
    ("tdse3d_against_qprop", "velocity_rows_with_the_output_by_the_headroom_match_qprop"): dict(kind="reference", parameter_source="external reference: the native 3D TDSE (ultrafastq 2.15.1, the headroom and replica runs) against Qprop 3.2 (the 3D hydrogen ensemble runs and Qprop noble-gas runs), stored outputs, no library computation"),
    ("tdse3d_clamp_factor", "strong_nodes_certified_at_l_max_and_dt_partners"): dict(kind="signature", parameter_source="chosen: the certificate's tolerances (0.1 order, 1 % in depletion; the library's own runs (ultrafastq 2.15.1, the headroom and replica runs))"),
    ("tdse3d_saturation", "saturation_unchanged_by_the_headroom_points"): dict(kind="reproduction", parameter_source="the library's own runs: the native 3D TDSE runs (ultrafastq 2.8.2) and the headroom and replica runs"),
    ("tdse3d_clamp_factor", "xenon_c_in_the_band_with_the_output_by_the_headroom"): dict(kind="signature", parameter_source="chosen: the band of the single-mode models (the library's own runs (ultrafastq 2.15.1, the headroom and replica runs))"),
    ("tdse3d_clamp_factor", "argon_and_xenon_c_with_one_replica"): dict(kind="signature", parameter_source="chosen: the certificate's tolerance, one order (the library's own runs (ultrafastq 2.15.1, the headroom and replica runs))"),
    ("macroscopic_rzt", "rzt_bsv_end_with_the_output_by_the_headroom"): dict(kind="signature", parameter_source="chosen: two harmonics (the library's own runs (ultrafastq 2.15.1, the headroom and replica runs) against the local peak-intensity model)"),
    ("macroscopic_rzt", "shots_below_the_threshold_have_no_yield"): dict(kind="signature", parameter_source="chosen: the library's own runs (ultrafastq 2.15.1, the headroom and replica runs)"),
    ("clamp_factor_estimators", "stored_c_within_their_uncertainty"): dict(kind="signature", parameter_source="chosen: the stored c's stated uncertainty, 0.1 (the library's own runs (ultrafastq 2.15.1, the headroom and replica runs))"),
    ("qed_expansion_routes", "expansion_converges_at_low_orders_with_196_photons"): dict(kind="reference", parameter_source="independent method: the exact electron-photon solution (qedhhg.SingleModeQED; the library's own runs (ultrafastq 2.15.1, the headroom and replica runs))"),
    ("qed_expansion_routes", "driver_loses_the_photons_of_the_ionized_fraction"): dict(kind="analytic", parameter_source="energy conservation, post hoc (the library's own runs (ultrafastq 2.15.1, the headroom and replica runs))"),
    ("tdse3d_saturation", "the_800_nm_map_transfers_to_1600_nm"): dict(kind="signature", parameter_source="chosen: 2 % in I_sat and 5 % in depletion, stated before the runs (the library's own runs (ultrafastq 2.15.1, the headroom and replica runs))"),
    ("tdse3d_saturation", "ends_measured_below_saturation_at_1600_nm"): dict(kind="signature", parameter_source="chosen: the library's own runs (ultrafastq 2.15.1, the headroom and replica runs)"),
    ("quantum_driver_bunching", "low_order_amplitudes_hold_at_120_samples"): dict(kind="signature", parameter_source="chosen: 10 % at H3-H5 (the library's own runs (ultrafastq 2.15.1, the headroom and replica runs))"),
    ("clamp_factor_estimators", "trajectory_level_c_with_the_corrected_rates"): dict(kind="reproduction", parameter_source="the library's own runs of the experiment-facing clamp runs and headroom and replica runs (the p-shell rates before and after their correction)"),
    ("tdse3d_clamp_factor", "hydrogen_level_certified_by_four_replicas"): dict(kind="signature", parameter_source="chosen: the certificate policy's tolerance of the end, one order (the library's own runs (ultrafastq 2.15.1, the headroom and replica runs))"),
    ("tdse3d_clamp_factor", "hydrogen_c_stable_across_four_replicas"): dict(kind="signature", parameter_source="chosen: c within +-0.1 (the library's own runs (ultrafastq 2.15.1, the headroom and replica runs))"),
    ("tdse3d_clamp_factor", "every_point_node_certified"): dict(kind="signature", parameter_source="chosen: one order between 192 and 384 nodes (the library's own runs (ultrafastq 2.15.1, the headroom and replica runs))"),
    ("tdse3d_against_qprop", "qprop_references_reproduce"): dict(kind="reproduction", parameter_source="external reference: Qprop 3.2 rebuilt on the cluster from its tarball with the recorded commands (the headroom and replica runs of 2026-10-15) against its stored outputs, no library computation"),
    ("reproduction_at_scale", "level_2_reproduces_on_the_cluster_with_2_15_1"): dict(kind="reproduction", parameter_source="level 2 of the reproduction on the cluster (ultrafastq 2.15.1, the headroom and replica runs)"),
    ("reproduction_at_scale", "workflows_accept_on_the_cluster_with_2_15_1"): dict(kind="reproduction", parameter_source="the workflows on the cluster with profiles/della (ultrafastq 2.15.1, the headroom and replica runs)"),
    ("reproduction_at_scale", "containers_build"): dict(kind="reproduction", parameter_source="the Apptainer definitions built on the cluster (the headroom and replica runs of 2026-10-15)"),
    ("reproduction_at_scale", "batched_kernels_scale"): dict(kind="signature", parameter_source="chosen: 8 times on 32 threads (ultrafastq perf run, the headroom and replica runs)"),
}
