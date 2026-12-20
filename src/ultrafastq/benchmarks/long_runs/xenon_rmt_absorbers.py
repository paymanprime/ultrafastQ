# SPDX-License-Identifier: MIT
"""The checks of the long runs returned on 2026-10-31 (ultrafastq 2.24.0): xenon's strong-field TDCIS against RMT, the
absorbers and the surface, xenon's replicas 3 and 4, the strong nodes, the exact (r, z, t) reading.

They read the packaged analysis ``benchmarks/data/long_runs/2026-10-31_xenon_rmt_absorbers.json``, which
``docs/long_runs/2026-10-31_xenon_rmt_absorbers/analysis.py`` computes from the returned data; the specification is
``docs/long_runs/2026-10-31_xenon_rmt_absorbers/specification.md``. The checks go to the topic records
``macroscopic_rzt``, ``photoelectron_plateau_3d``, ``qed_expansion_routes``, ``reproduction_at_scale``,
``tdcis_argon_channels``, ``tdcis_xenon_hhg``, ``tdse3d_against_qprop``, ``tdse3d_clamp_factor``,
``uppe_against_luna``."""
from __future__ import annotations

import math

from ..decisions import current, describe
from ..validation import ValidationResult
from ._common import analysis
from ._common import fmt as _f

__all__ = ["checks", "META"]

R11 = "the library's own runs (ultrafastq 2.24.0, the xenon, RMT and absorber runs)"
_RMT11 = ("external reference: TDCIS of xenon with interchannel coupling (ultrafastq 2.24.0 on the cluster) against RMT "
          "(git b8090be, model cis_equivalent) run on the cluster with the same pulse: RMT's dipole read by "
          "external_outputs.read_rmt, its sign fixed by its weak-pulse runs, stored outputs")
_LUNA11 = ("external reference: the library's UPPE (ultrafastq 2.22.0 on the cluster) against Luna.jl v0.6.2 at rtol 1e-8, "
           "1e-9 and 1e-10 run on the cluster with the driver of the TDCIS, UPPE and orbit runs, stored outputs, no library computation")
_QP11 = ("external reference: the native 3D TDSE (ultrafastq 2.24.0 on the cluster) against Qprop 3.2 run on the cluster, "
         "both with the absorber 200 a.u. wide, stored outputs, no library computation")
_EXACT11 = ("independent method: the exact electron-photon solution (qedhhg.SingleModeQED) in a box of 240 a.u. with an absorber "
            "40 a.u. wide of fixed strength per unit time (" + R11 + ")")


def checks() -> list:
    out = []
    d = analysis("2026-10-31_xenon_rmt_absorbers")
    if not d:
        return out

    def add(record, name, passed, value, criterion, detail):
        out.append(ValidationResult(record, name, bool(passed), float(value), criterion, detail=detail))

    # ----------------------------------------------------------------------------------------------------
    a = d["r11_1"]
    runs, checks = a["runs"], a["checks"]
    kry = max(r["krylov_error_bound"] for r in runs.values())
    nrm = max(r["norm_final"] for r in runs.values())
    gs = {k: c["value"] for k, c in checks.items()}
    add("tdcis_xenon_hhg", "strong_field_runs_numerically_sound", all(c["numerics_pass"] for c in checks.values()), kry,
        "the six strong-field TDCIS runs of xenon end with norm <= 1 and a summed Krylov error bound <= 1e-6 (the run check)",
        f"six runs complete (1.69 um: full and intra coupling, the l_max 150 and e_cut 20 partners; 1.8 um: full and intra), "
        f"norm at the end at most {nrm:.3f}, Krylov bound at most {kry:.2e}")
    add("tdcis_xenon_hhg", "strong_field_runs_below_saturation", not a["saturated_runs"], min(gs.values()),
        "the ground state at the end at least 0.5 in every run (the run check: below saturation)",
        "the ground state ends at " + ", ".join(f"{v:.3f}" for v in gs.values())
        + " (1690 full, e_cut, l_max, intra; 1800 full, intra): Pabst and Santra's pulse saturates xenon in TDCIS, and no "
          "rerun with this pulse can change it")
    p = a["partners"]
    worst = max(max(abs(v["window_db"]), abs(v["ps_range_db"])) for v in p.values())
    add("tdcis_xenon_hhg", "partners_within_1db", all(v["pass"] for v in p.values()), worst,
        "the l_max and e_cut partners change the velocity-form yields over 90-110 eV and 60-125 eV by at most 1 dB",
        f"l_max {p['lmax']['base_setting']} -> {p['lmax']['setting']}: {p['lmax']['window_db']:+.2f} and {p['lmax']['ps_range_db']:+.3f} dB; "
        f"e_cut {p['ecut']['base_setting']:g} -> {p['ecut']['setting']:g}: {p['ecut']['window_db']:+.2f} and {p['ecut']['ps_range_db']:+.2f} dB: "
        "the energy cutoff of the TDCIS basis is not converged for the 90-110 eV yields")
    e = a["enhancement_cell"]
    add("tdcis_xenon_hhg", "enhancement_within_half_a_decade", e["within_half_a_decade_of_the_published_order"],
        abs(math.log10(e["max_bin_ratio"] / 10.0)),
        "the largest 5 eV bin ratio full over intra over 60-125 eV within half a decade of the published order of magnitude (10) "
        "and the 90-110 eV ratio above 1 (Pabst and Santra 2013)",
        f"1.69 um, velocity form: largest bin ratio {e['max_bin_ratio']:.2f} at {e['max_bin_ev']:g} eV, 90-110 eV ratio "
        f"{e['window_ratio']:.2f} (length form {e['length_form']['max_bin_ratio']:.2f} and {e['length_form']['window_ratio']:.2f}; "
        f"1.8 um {e['at_1800nm']['max_bin_ratio']:.2f} and {e['at_1800nm']['window_ratio']:.2f}); the cell "
        "tdcis-xenon-hhg-enhancement is documented: the runs saturate and the e_cut partner moves the yields by more than 1 dB")
    q = a["pb2_checks"]["pb2/partner_lmax_x0.5"]
    add("tdcis_argon_channels", "l_max_partner_within_tolerance", q["pass"], abs(q["value"]),
        "the l_max partner of argon at x = 0.5 (full coupling) moves the plateau measure by at most 15 %",
        f"plateau {100 * q['value']:+.2f} %, yield {100 * q['yield_change']:+.4f} %: the channel cell tdcis-argon-channels is complete")
    # ----------------------------------------------------------------------------------------------------
    b = d["r11_2"]
    rmt, dg = b["rmt"], b["diagnosis"]
    add("tdcis_xenon_hhg", "rmt_strong_field_run_feasible", b["feasible"], rmt["core_hours"],
        "RMT's 1.69 um strong-field run completes within the limit of 20,000 core-h after the diagnosis of its start",
        f"the diagnosis (100 steps on 64, 128 and 256 ranks, {dg['total_core_h_r11_2']:.1f} core-h) found no start-up fault: "
        f"{dg['runs']['run_128ranks']['later_steps_s_per_step']:.4f} s per step on 128 ranks, a 1,000-step calibration extrapolating to "
        f"{dg['extrapolation']['core_h_128']:.0f} core-h; the run took {rmt['wall_seconds'] / 3600:.2f} h on {rmt['cores']} cores "
        f"({rmt['core_hours']:.0f} core-h, {rmt['steps']} steps of {rmt['delta_t']} a.u., L_max {rmt['L_max']})")
    c = b["cell"]
    add("tdcis_xenon_hhg", "rmt_and_tdcis_harmonics_within_3db", c["verdict"] == "consistent", c["rms_db"],
        "the rms over 5 eV bins in 30-150 eV of the dB difference of RMT's and TDCIS's length-form harmonic yields after the mean, "
        "at most 3 dB (model cis_equivalent)",
        f"{c['rms_db']:.2f} dB after a mean of {c['mean_db']:+.2f} dB (velocity form {c['velocity_rms_db']:.2f} dB after "
        f"{c['velocity_mean_db']:+.2f}); RMT holds {b['forms']['length']['rmt_window_over_30_50']:.2f} times its 30-50 eV yield in "
        f"90-110 eV, TDCIS {b['forms']['length']['tdcis_window_over_30_50']:.2f} times; TDCIS's e_cut partner moves its yields by "
        "1.5-2.6 dB and RMT's run has no partner, so neither code's spectrum is shown converged")
    add("tdcis_xenon_hhg", "rmt_field_is_the_library_pulse", b["field_check"]["pass"], b["field_check"]["value"],
        "RMT's field equals the library's pulse within 1e-3 of E0", f"largest difference {b['field_check']['value']:.1e} of E0")
    g = b["ground_population"]
    add("tdcis_xenon_hhg", "rmt_ground_population_agrees", abs(g["relative_difference"]) <= 0.01, abs(g["relative_difference"]),
        "RMT's ground population at the end within 1 % of TDCIS's (the same model, cis_equivalent)",
        f"RMT {g['rmt']:.5f}, TDCIS {g['tdcis']:.5f} ({g['relative_difference']:+.1e}): the codes deplete xenon alike")
    # ----------------------------------------------------------------------------------------------------
    r3 = d["r11_3"]
    cs, tol3 = r3["cases"], r3["tolerance"]
    i9 = max(v["luna_rtol1e-9"]["I"] for v in cs.values())
    i10 = max(v["luna_rtol1e-10"]["I"] for v in cs.values())
    mv = max(v["luna_partner_1e-10_vs_1e-9"]["I"] for v in cs.values())
    add("uppe_against_luna", "envelope_cell_decided_at_rtol_1e9", r3["cells"]["uppe-luna-c10"]["verdict"] == "consistent", i9,
        "C10's three cases within 2e-4 (peak intensity), 2e-5 (energy) and 0.2 dB (exit spectrum) of the library's UPPE with "
        "Luna.jl at rtol 1e-9, counted when Luna.jl's 1e-10 run moves each measure by at most a quarter of its tolerance",
        "dI at rtol 1e-8, 1e-9, 1e-10: " + "; ".join(
            f"{k[4:]} {v['luna_rtol1e-8']['I']:.2e}, {v['luna_rtol1e-9']['I']:.2e}, {v['luna_rtol1e-10']['I']:.2e}" for k, v in sorted(cs.items()))
        + f" (tolerance {tol3['I']:.0e}); the 1e-10 run moves dI by up to {mv:.2e}, more than a quarter of the tolerance, so the cell "
          f"is incomplete by its rule; at rtol 1e-10 every case lies within the tolerance (largest {i10:.2e}), energies within "
        + _f(max(v["luna_rtol1e-10"]["U"] for v in cs.values()), "%.1e") + " and spectra within "
        + _f(max(v["luna_rtol1e-10"]["S_db"] for v in cs.values()), "%.1e") + " dB: Luna.jl approaches the library's UPPE as its "
          "tolerance tightens")
    el = r3["cells"]["uppe-luna-envelope-limit"]
    add("uppe_against_luna", "envelope_limit_against_luna_at_rtol_1e9", el["verdict"] == "consistent", el["value"],
        "|dI(40)/dI(20) - 1/2| <= 0.15 with Luna.jl's UPPE at rtol 1e-9 against the envelope driver (C10's measure)",
        f"ratios {el['ratio_40_20']:.3f} (40/20 fs) and {el['ratio_80_40']:.3f} (80/40 fs); dI at rtol 1e-9 "
        + ", ".join(f"{v['luna_1e-9']:.2e}" for _, v in sorted(el["dI"].items())) + ": the first-order envelope limit that Luna.jl's "
        "floor at rtol 1e-7 masked in the TDCIS, UPPE and orbit runs")
    # ----------------------------------------------------------------------------------------------------
    r4 = d["r11_4"]
    rr = r4["runs"]
    s, s20, s30 = r4["surface_with_the_absorber_at_200"], rr["f1.4_l300_R20_abs200"], rr["f1.4_l300_R30_abs200"]
    add("photoelectron_plateau_3d", "absorber_tested_as_the_cause", r4["check_absorber_was_the_cause"], abs(s["median_change_decades"]),
        "with the absorber at 200 a.u. (four quiver amplitudes beyond either surface) R = 30 meets R = 20 within 0.1 decade in the "
        "5-8 Up median and within 3 % in the end (the photoelectron surface measure): the absorber was the cause of the photoelectron surface dependence",
        f"R = 30 lies {s['median_change_decades']:+.2f} decades above R = 20 in the median and has no end (largest drop "
        f"{s30['largest_drop_decades']:.2f} decades, a floor), as with the absorber at 127.6 a.u. in the converged-plateau runs: the absorber "
        "is not the cause; the surface dependence at 1.4 I_sat remains open")
    alt = current("depleted_shot_end") == "midpoint"
    add("photoelectron_plateau_3d", "end_at_1p4_isat_against_the_surface", (abs(s["midpoint_end_change"]) <= 0.03) if alt else (s["end_change"] is not None and abs(s["end_change"]) <= 0.03),
        abs(s["midpoint_end_change"]) if alt else s30["largest_drop_decades"],
        "the 1.4 I_sat end within 3 % with the surface at 30 a.u. (the absorber at 200 a.u. for both surfaces)"
        + (" (the midpoint end)" if alt else ""),
        f"R = 20: end {s20['end']:.3f} a.u. ({s20['end_over_up']:.2f} Up); R = 30: no end (largest drop {s30['largest_drop_decades']:.2f} "
        f"decades); with the midpoint end (decision depleted_shot_end = midpoint) the ends are {s20['midpoint']['end']:.3f} and "
        f"{s30['midpoint']['end']:.3f} a.u. ({100 * s['midpoint_end_change']:+.1f} %) while the plateau stays "
        f"{s['median_change_decades']:.2f} decades higher [{describe('depleted_shot_end')}]")
    r2 = r4["rule_2p5_against_200"]
    add("photoelectron_plateau_3d", "absorber_rule_2p5_suffices", r4["check_rule_2p5_suffices"], abs(r2["median_change_decades"]),
        "R = 30 with the absorber at 140 a.u. (the converged-plateau rule, 2.5 quiver amplitudes beyond the surface) within 0.1 decade of the absorber "
        "at 200 a.u. in the 5-8 Up median",
        f"{r2['median_change_decades']:+.1e} decade, the midpoint end unchanged: the converged grids rule suffices")
    sup = r4["against_the_supplement"]["f1.4_l300_R20_abs200"]
    add("photoelectron_plateau_3d", "wider_absorber_reproduces_the_converged_grid", abs(sup["end"] / sup["supplement_end"] - 1) <= 0.03 and abs(sup["median_change_decades"]) <= 0.01,
        abs(sup["median_change_decades"]),
        "R = 20 with the absorber at 200 a.u. reproduces the converged-plateau runs (the absorber at 127.6 a.u.) within 3 % in the end and "
        "0.01 decade in the median",
        f"end {sup['end']:.3f} against {sup['supplement_end']:.3f} a.u., median {sup['median_change_decades']:+.1e} decade")
    # ----------------------------------------------------------------------------------------------------
    r5 = d["r11_5"]
    reps, four = r5["replicas"], r5["four_replicas"]
    se_rule = current("ensemble_level") == "standard_error"
    add("tdse3d_clamp_factor", "xenon_level_certified_by_four_replicas", (four["standard_error"] <= 1.0) if se_rule else r5["check_certified"],
        four["standard_error"] if se_rule else r5["spread_3_4"],
        ("the mean of the four replicas' levels (weighted by their shots) with a standard error within one order"
         if se_rule else "replicas 3 and 4 of 96 importance-sampled shots per mean within one order of each other (the certificate "
                         "policy's spread rule for the larger replicas)"),
        f"replica 3 H{reps['3']['level']:.3f}, replica 4 H{reps['4']['level']:.3f} (spread {r5['spread_3_4']:.2f} orders); with replicas 1 "
        f"and 2 of 48 shots (H{four['levels']['1']:.2f}, H{four['levels']['2']:.2f}) the four spread by {four['spread']:.2f}, and their "
        f"shot-weighted mean H{four['weighted_mean']:.2f} has a standard error of {four['standard_error']:.2f} orders: xenon's 3D level is "
        f"certified under both readings [{describe('ensemble_level')}]")
    add("tdse3d_clamp_factor", "xenon_c_in_the_band_from_replicas_3_and_4", r5["check_c_in_the_band"], max(reps["3"]["c"], reps["4"]["c"]),
        "both replicas' c within the band of the single-mode models (1.1-1.8)",
        f"c = {reps['3']['c']:.3f} and {reps['4']['c']:.3f} (replicas 1 and 2: 1.419 and 1.478); ends at 0.35 and 0.5 I_sat "
        f"H{reps['3']['0.35']['end']:.2f}, H{reps['3']['0.5']['end']:.2f} and H{reps['4']['0.35']['end']:.2f}, H{reps['4']['0.5']['end']:.2f}")
    # ----------------------------------------------------------------------------------------------------
    r6 = d["r11_6"]
    rm10 = r6["round10_remeasured"]
    for I, name in (("1.1607e+15", "strong_node_at_1p16e15_certified"), ("2.5000e+15", "strong_node_at_2p5e15_certified")):
        pr = r6["pairs"][I]
        ch = pr["end_changes"]
        old = [v for v in rm10.values() if abs(v["I"] / float(I) - 1.0) < 1e-3]
        add("tdse3d_clamp_factor", name, pr["verdict"] == "certified", max(abs(v) for v in ch.values()),
            f"at {float(I):.3g} W/cm^2 the partners l_max x 1.5 and dt/4 end ok and within 0.1 order of the base, all measured with "
            "the end at twice the output range of the medium's rule",
            f"base H{pr['ends']['base']:.3f}, l_max x 1.5 H{pr['ends']['lmax15']:.3f}, dt/4 H{pr['ends']['dt4']:.3f} (all ok, the range to "
            f"H{pr['top']:.0f}, depletion {pr['depletion']:.4f}); the 400-sample bunching runs' partners remeasured with that end: "
            + ", ".join(f"H{v['end_2.24.0']:.3f} ({v['status_2.24.0']}; stored H{v['end_as_stored']:.0f} {v['status_as_stored']})" for v in old))
    # ----------------------------------------------------------------------------------------------------
    r7 = d["r11_7"]
    add("tdse3d_against_qprop", "codes_within_1db_with_the_wider_absorber", r7["check_codes_agree_within_1db"], r7["rms_native_vs_qprop_db"],
        "with the absorber 200 a.u. wide in both codes, argon at 1600 nm and 0.8e14 W/cm^2: the native 3D TDSE and Qprop within 1 dB "
        "rms over the plateau harmonics after the mean",
        f"{r7['rms_native_vs_qprop_db']:.3f} dB ({r7['qrs_scid_gpu_qprop_rms_db']:.3f} with the absorber 100 a.u. wide, the QRS, SCID and GPU runs at l_max "
        "120): the absorber is not the cause of the "
        f"code-to-code difference; the configuration stays out of the cell qrs-3d-harmonics (QRS {r7['rms_db_qrs']:.2f} dB, the SFA "
        f"{r7['rms_db_sfa']:.2f} dB; the Cooper minimum at H{r7['cooper_order_3d']:.0f} in both)")
    add("tdse3d_against_qprop", "absorber_converged", not r7["absorber_not_converged"],
        max(abs(r7["native_change_from_width_100_db"]), abs(r7["qprop_change_from_phase_a_db"])),
        "each code's change from its run with the absorber 100 a.u. wide at most 0.5 dB",
        f"native {r7['native_change_from_width_100_db']:.1e} dB, Qprop {r7['qprop_change_from_phase_a_db']:.1e} dB")
    # ----------------------------------------------------------------------------------------------------
    r8 = d["r11_8"]
    bs = r8["bsv"]
    add("macroscopic_rzt", "rzt_bsv_end_with_the_exact_reading", r8["check_bsv_end_within_4_of_the_peak_model"], abs(bs["difference"]),
        "the (r, z, t) BSV end of the headroom and replica runs' 64 shots with the exact source reading within 4 orders of the peak-intensity model's "
        "(the cell peak-model-rzt-bsv)",
        f"H{bs['end']:.0f} [{bs['end_16_84'][0]:.0f}, {bs['end_16_84'][1]:.0f}] against H{bs['peak_model_end']:.0f} (the headroom and replica runs' interpolated reading: "
        f"H{bs['round9']['end']:.0f}; the native 3D TDSE runs': 14 orders above); {bs['below_threshold']} shots below threshold: the exact reading "
        "raises the end by four orders, and the difference grows to 12")
    co = r8["coherent"]
    moved = [abs(x["end"] - x["end_round9"]) for x in co if not x["capped"] and x["end_round9"] < x["top_order"]]
    add("macroscopic_rzt", "rzt_coherent_ends_with_the_exact_reading", r8["check_coherent_within_4"],
        r8["coherent_max_abs_difference_decided"] if r8["coherent_max_abs_difference_decided"] is not None else float("nan"),
        "the 24 coherent configurations' ends within 4 orders of the peak-intensity model's (the native 3D TDSE runs' rule)",
        f"{r8['coherent_within_4']} of the {r8['coherent_decided']} with an end in the range within 4 orders; "
        + ", ".join(x.replace(".json", "") for x in r8["coherent_off_by_more_than_4"]) + " 12 orders below the model's H77 (2 I_sat at "
        "the focus); " + ", ".join(x.replace(".json", "") for x in r8["coherent_capped"]) + " end at the top order H99 (no end in the "
        f"range); the exact reading moves the decided ends by at most {max(moved):.0f} orders from the headroom and replica runs'")
    rp = r8["reproduction"]
    add("macroscopic_rzt", "interpolated_reading_reproduces_the_headroom_runs", r8["check_interp_reproduces_round9"], max(v["max_rel_difference"] for v in rp.values()),
        "six of the headroom and replica runs' tasks with the interpolated reading reproduce the headroom and replica runs' yields within 1e-6 relative at every order",
        f"{len(rp)} tasks, the same orders, largest relative difference {max(v['max_rel_difference'] for v in rp.values()):.1e}: the SFA "
        "path is unchanged, and only the reading moves the ends")
    # ----------------------------------------------------------------------------------------------------
    r9 = d["r11_9"]
    L2 = r9["level2"]
    st = L2["by_status"]
    rules = L2["rules"]
    differ = [n for n, v in rules.items() if v["status"] == "differs"]
    left = sorted(n for n in differ if not rules[n].get("all_within_the_manifest"))
    n_rep = sum(v["reported_differences"] for v in rules.values())
    n_in = sum(v["within_the_manifest"] for v in rules.values())
    add("reproduction_at_scale", "level_2_reproduces_on_the_cluster_with_2_24_0", not differ and not st.get("failed"), len(differ),
        "level 2 of the reproduction with ultrafastq 2.24.0 on one node: every rule reproduced (the skipped JAX rules aside)",
        f"{L2['steps']} rules: {st.get('reproduced', 0)} reproduced, {len(differ)} differ, {st.get('skipped (needs jax)', 0)} skipped "
        f"(JAX), none failed ({L2['seconds'] / 3600:.1f} h with {L2['jobs']} jobs on one node); the {n_rep} reported differences by cause: "
        + "; ".join(f"{c} ({', '.join(ns)})" for c, ns in sorted(L2["by_cause"].items()) if c != "needs jax")
        + f"; the manifest takes {n_in} of them within its tolerances and ignore lists, and {len(left)} rules remain "
          f"({', '.join(left)}: ends and certificates whose thresholds the platform's round-off crosses); the suite's "
          f"{L2['suite']['checks']} checks: {L2['suite']['identical']} identical, {L2['suite']['within']} within 2.24.0's tolerance, "
          f"{len(L2['suite']['differ'])} beyond it ({sum(1 for x in L2['suite']['differ'] if x[1] <= 1e-4)} at 1e-6 to 1e-4 relative, the rest "
          "values near zero or a residual in units of its own round-off bound), no verdict changed")
    of = L2["order_in_the_manifest"]
    add("reproduction_at_scale", "rule_orders_in_the_manifest", all(of.values()), sum(1 for v in of.values() if not v),
        "every rule that reads another rule's outputs runs after it in the reproduction manifest (the reads that level 2 found unordered)",
        "; ".join(f"{a} after {', '.join(b)}" for a, b in sorted(L2["order_problems"].items())) + ": ordered in reproduce.toml "
        "")
    ct = r9["container"]
    smoke = ct.get("smoke_tail") or ""
    add("reproduction_at_scale", "container_runs_the_smoke_records_with_2_24_0", "undocumented failures: []" in smoke, 0.0 if "undocumented failures: []" in smoke else 1.0,
        "the Apptainer image built from the library's wheel runs the smoke records with no undocumented failure",
        f"ultrafastq 2.24.0 in the image (perf extra installed): {smoke.strip()}")
    wf = r9["workflows"]
    add("reproduction_at_scale", "workflows_accept_on_the_cluster_with_2_24_0", wf["clamp_scan_accepted"] and wf["trajectory_runs"] == 96, wf["trajectory_runs"],
        "the clamp scan's point accepted on the cluster, and the trajectory scan rerun with the workflow (96 runs and the summary)",
        f"clamp_scan accepts {wf['clamp_point']} (128 values; its ingest unchanged); trajectory_scan's 96 runs and the summary of "
        f"{', '.join(wf['trajectory_summary_models'])}, the scan's reference (the trajectory-level runs' scan, ultrafastq 2.4.37, "
        "with an end measure the library does not use)")
    # ----------------------------------------------------------------------------------------------------
    r10 = d["r11_10"]
    cz, tl = r10["cases"], r10["tolerances"]
    add("qed_expansion_routes", "the_box_does_not_shape_the_comparison", r10["check_the_box_does_not_shape_the_comparison"],
        max(v["largest_box_change"] for v in cz.values()),
        "doubling the box (240 a.u., the absorber 40 a.u. wide) moves the exact amplitudes and the routes P, W16 and Q16 by at most "
        "2 % at H3-H9",
        "the exact amplitudes move by " + "; ".join(
            f"{v['photons']:.0f} photons " + ", ".join(f"{x:.3f}" for x in v["exact_box_change"]) for _, v in sorted(cz.items(), key=lambda kv: kv[1]["photons"]))
        + " (H3-H9), the routes P, W16 and Q16 by up to " + ", ".join(
            f"{max(max(v['route_box_change'][k]) for k in ('P', 'W16', 'Q16')):.2f}" for _, v in sorted(cz.items(), key=lambda kv: kv[1]["photons"]))
        + ": the exact solution's box of 120 a.u. shapes the amplitudes, and the comparison in the doubled box counts")
    add("qed_expansion_routes", "routes_at_h3_h5_in_the_doubled_box", r10["check_routes_at_h3_h5_box240"], r10["worst_h3_h5_box240"],
        "in the doubled box every route (P, W16, Q16) within 5 % of the exact solution at H3 and H5 (196, 400 and 784 photons)",
        "the largest deviation at H3-H5: " + ", ".join(f"{v['worst_h3_h5_box240']:.3f} ({v['photons']:.0f})"
                                                       for _, v in sorted(cz.items(), key=lambda kv: kv[1]["photons"]))
        + "; in the exact solution's box the routes met H3-H5 within 4.7 %")
    add("qed_expansion_routes", "a_route_at_h7_h9_in_the_doubled_box", r10["check_a_route_at_h7_h9_box240"],
        max(max(v["best_h7_h9_box240"]) for v in cz.values()),
        "in the doubled box the best of P, W16 and Q16 within 10 % at H7 and H9 (196, 400 and 784 photons)",
        "the best route deviates at H7 and H9 by " + "; ".join(f"{v['best_h7_h9_box240'][0]:.3f}, {v['best_h7_h9_box240'][1]:.3f} ({v['photons']:.0f})"
                                                              for _, v in sorted(cz.items(), key=lambda kv: kv[1]["photons"])))
    add("qed_expansion_routes", "exact_amplitudes_converged_in_the_step", r10["check_converged_in_the_step"], max(r10["a28_dt_quarter_change"]),
        f"a quarter of the step moves the 784-photon exact amplitudes in the exact solution's box by at most {tl['converged']:g} (relative)",
        "H3-H9 " + ", ".join(f"{x:.1e}" for x in r10["a28_dt_quarter_change"]) + "; against half the step "
        + ", ".join(f"{x:.1e}" for x in r10["a28_dt_quarter_against_half"]) + " (the absorber of fixed strength per unit time)")
    return out


#: the metadata of the checks
META = {
    ("tdcis_xenon_hhg", "strong_field_runs_numerically_sound"): dict(kind="analytic", parameter_source="probability conservation and the Krylov bound, stated before the runs (" + R11 + ")"),
    ("tdcis_xenon_hhg", "strong_field_runs_below_saturation"): dict(kind="signature", parameter_source="stated before the runs: the ground state at the end at least 0.5 (" + R11 + ")"),
    ("tdcis_xenon_hhg", "partners_within_1db"): dict(kind="signature", parameter_source="stated before the runs: 1 dB (" + R11 + ")"),
    ("tdcis_xenon_hhg", "enhancement_within_half_a_decade"): dict(kind="signature", parameter_source="stated before the runs: half a decade of the published order of magnitude (Pabst and Santra 2013; " + R11 + ")"),
    ("tdcis_argon_channels", "l_max_partner_within_tolerance"): dict(kind="signature", parameter_source="stated before the runs: 15 % (" + R11 + ")"),
    ("tdcis_xenon_hhg", "rmt_strong_field_run_feasible"): dict(kind="reproduction", parameter_source="the run as specified, within the limit of 20,000 core-h (RMT on the cluster)"),
    ("tdcis_xenon_hhg", "rmt_and_tdcis_harmonics_within_3db"): dict(kind="reference", parameter_source=_RMT11),
    ("tdcis_xenon_hhg", "rmt_field_is_the_library_pulse"): dict(kind="reproduction", parameter_source="stated before the runs: 1e-3 of E0 (RMT on the cluster)"),
    ("tdcis_xenon_hhg", "rmt_ground_population_agrees"): dict(kind="reference", parameter_source=_RMT11 + "; 1 % chosen"),
    ("uppe_against_luna", "envelope_cell_decided_at_rtol_1e9"): dict(kind="reference", parameter_source=_LUNA11),
    ("uppe_against_luna", "envelope_limit_against_luna_at_rtol_1e9"): dict(kind="reference", parameter_source=_LUNA11),
    ("photoelectron_plateau_3d", "absorber_tested_as_the_cause"): dict(kind="signature", parameter_source="stated before the runs: 0.1 decade and 3 % (docs/long_runs/2026-10-31_xenon_rmt_absorbers/specification.md; " + R11 + ")"),
    ("photoelectron_plateau_3d", "end_at_1p4_isat_against_the_surface"): dict(kind="signature", parameter_source="stated before the runs: 3 % (the photoelectron surface rule; " + R11 + ")"),
    ("photoelectron_plateau_3d", "absorber_rule_2p5_suffices"): dict(kind="signature", parameter_source="stated before the runs: 0.1 decade (docs/long_runs/2026-10-31_xenon_rmt_absorbers/specification.md; " + R11 + ")"),
    ("photoelectron_plateau_3d", "wider_absorber_reproduces_the_converged_grid"): dict(kind="reproduction", parameter_source="chosen: 3 % and 0.01 decade, against the converged-plateau runs (" + R11 + ")"),
    ("tdse3d_clamp_factor", "xenon_level_certified_by_four_replicas"): dict(kind="signature", parameter_source="stated before the runs: the certificate policy's one order for the larger replicas (docs/long_runs/2026-10-31_xenon_rmt_absorbers/specification.md; " + R11 + ")"),
    ("tdse3d_clamp_factor", "xenon_c_in_the_band_from_replicas_3_and_4"): dict(kind="signature", parameter_source="chosen: the band of the single-mode models (" + R11 + ")"),
    ("tdse3d_clamp_factor", "strong_node_at_1p16e15_certified"): dict(kind="signature", parameter_source="stated before the runs: both partners within 0.1 order of the base, measured alike (" + R11 + ")"),
    ("tdse3d_clamp_factor", "strong_node_at_2p5e15_certified"): dict(kind="signature", parameter_source="stated before the runs: both partners within 0.1 order of the base, measured alike (" + R11 + ")"),
    ("tdse3d_against_qprop", "codes_within_1db_with_the_wider_absorber"): dict(kind="reference", parameter_source=_QP11),
    ("tdse3d_against_qprop", "absorber_converged"): dict(kind="signature", parameter_source="stated before the runs: 0.5 dB (docs/long_runs/2026-10-31_xenon_rmt_absorbers/specification.md; " + R11 + ")"),
    ("macroscopic_rzt", "rzt_bsv_end_with_the_exact_reading"): dict(kind="signature", parameter_source="stated before the runs: the cell's 4 orders (" + R11 + ")"),
    ("macroscopic_rzt", "rzt_coherent_ends_with_the_exact_reading"): dict(kind="signature", parameter_source="stated before the runs: the native 3D TDSE runs' 4 orders (; " + R11 + ")"),
    ("macroscopic_rzt", "interpolated_reading_reproduces_the_headroom_runs"): dict(kind="reproduction", parameter_source="stated before the runs: 1e-6 relative at every order, against the headroom and replica runs' runs"),
    ("reproduction_at_scale", "level_2_reproduces_on_the_cluster_with_2_24_0"): dict(kind="reproduction", parameter_source="level 2 of the reproduction on the cluster (ultrafastq 2.24.0, the xenon, RMT and absorber runs)"),
    ("reproduction_at_scale", "rule_orders_in_the_manifest"): dict(kind="reproduction", parameter_source="n/a: the orders of the manifest, for the reads level 2 found on the cluster (the xenon, RMT and absorber runs)"),
    ("reproduction_at_scale", "container_runs_the_smoke_records_with_2_24_0"): dict(kind="reproduction", parameter_source="the Apptainer image built from the library's wheel, on the cluster (the xenon, RMT and absorber runs)"),
    ("reproduction_at_scale", "workflows_accept_on_the_cluster_with_2_24_0"): dict(kind="reproduction", parameter_source="the workflows on the cluster with profiles/della (ultrafastq 2.24.0, the xenon, RMT and absorber runs)"),
    ("qed_expansion_routes", "the_box_does_not_shape_the_comparison"): dict(kind="signature", parameter_source="stated before the runs: 2 % (docs/long_runs/2026-10-31_xenon_rmt_absorbers/specification.md; " + R11 + ")"),
    ("qed_expansion_routes", "routes_at_h3_h5_in_the_doubled_box"): dict(kind="reference", parameter_source=_EXACT11),
    ("qed_expansion_routes", "a_route_at_h7_h9_in_the_doubled_box"): dict(kind="reference", parameter_source=_EXACT11),
    ("qed_expansion_routes", "exact_amplitudes_converged_in_the_step"): dict(kind="signature", parameter_source="stated before the runs: 1 % (docs/long_runs/2026-10-31_xenon_rmt_absorbers/specification.md; " + R11 + ")"),
}
