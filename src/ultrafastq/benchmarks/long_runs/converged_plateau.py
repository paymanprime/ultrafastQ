# SPDX-License-Identifier: MIT
"""The checks of the long runs returned on 2026-10-22 (ultrafastq 2.22.0): argon's plateau on converged grids, xenon's
second replica, the 1D clamp factor, 784 driver photons, eight hydrogen replicas.

They read the packaged analysis ``benchmarks/data/long_runs/2026-10-22_converged_plateau.json``, which
``docs/long_runs/2026-10-22_converged_plateau/analysis.py`` computes from the returned data; the specification is
``docs/long_runs/2026-10-22_converged_plateau/specification.md``. The checks go to the topic records
``clamp_factor_estimators``, ``photoelectron_plateau_3d``, ``qed_expansion_routes``, ``reproduction_at_scale``,
``tdse3d_clamp_factor``."""
from __future__ import annotations

import math

from ..decisions import current, describe
from ..validation import ValidationResult
from ._common import analysis
from ._common import fmt as _f

__all__ = ["checks", "META"]

R10S = "the library's own runs (ultrafastq 2.22.0, the converged-plateau runs)"


def checks() -> list:
    out = []
    d = analysis("2026-10-22_converged_plateau")
    if not d:
        return out
    s1 = d["s1"]
    r = s1["runs"]
    mp = s1.get("midpoint") or {}
    alt = current("depleted_shot_end") == "midpoint" and bool(mp)
    s1_mid = ("" if not mp else
              f"; with the midpoint end (decision depleted_shot_end = midpoint) the 2.8 I_sat end is {mp['end_2p8_over_up']:.2f} Up "
              f"({mp['end_2p8']:.1f} a.u.), within {100 * mp['change_in_l_max_2p8']:.1f} % over l_max 200-400, a growth from 0.35 I_sat of "
              f"{mp['growth_0p35_to_2p8']:.2f} (orbit model {mp['orbit_growth_0p35_to_2p8']:.2f}, SFA {mp['sfa_growth_0p35_to_2p8']:.2f})")
    out.append(ValidationResult("photoelectron_plateau_3d", "end_at_2p8_isat_on_the_grid",
                                bool(mp["end_2p8_found"] and mp["converged_in_l_max_2p8"]) if alt else bool(s1["end_2p8_found"]),
                                float(mp["end_2p8_over_up"]) if alt else float(s1["largest_drop_2p8"]),
                                ("an end (the midpoint between the 5-8 Up median and the floor) at 2.8 I_sat, within 3 % over l_max 200-400"
                                 if alt else "an end (2.5 decades below the 5-8 Up median, above 8 Up) on the grid to 100 a.u. at 2.8 I_sat"),
                                detail="l_max 200, 300, 400: the axis spectrum falls at most "
                                       + ", ".join(f"{r[s]['largest_drop_decades']:.2f}" for s in ("f2.8_l200_R20", "f2.8_l300_R20", "f2.8_l400_R20"))
                                       + f" decades up to {r['f2.8_l300_R20']['grid_top_Up']:.0f} Up, {r['f2.8_l300_R20']['grid_top_Up'] / r['f2.8_l300_R20']['law_Up']:.1f} "
                                       "times the law's end: a floor (ground state left 3e-4); with the stated measure the growth to 2.8 I_sat "
                                       "is undetermined" + s1_mid + f" [{describe('depleted_shot_end')}]"))
    mc = s1["median_change_decades_in_l_max_2p8"]
    out.append(ValidationResult("photoelectron_plateau_3d", "median_at_2p8_isat_converged_in_l_max", bool(s1["converged_in_l_max_2p8"]), float(max(abs(v) for v in mc.values())),
                                "the 5-8 Up median within 0.01 decade from l_max 200 to 300 and 300 to 400 at 2.8 I_sat",
                                detail=f"{mc['l200_to_l300']:+.4f} and {mc['l300_to_l400']:+.4f} decades"))
    g = s1["growth_0p35_to_1p4"]
    out.append(ValidationResult("photoelectron_plateau_3d", "end_at_2p8_isat_against_the_surface",
                                bool(mp["surface_converged_1p4"]) if alt else bool(s1["surface_converged_1p4"]),
                                float(mp["surface_change_1p4"]) if alt else float(s1["surface_median_change_decades_1p4"]),
                                "the 1.4 I_sat end within 3 % with the surface at 30 a.u. (l_max 300)"
                                + (" (the midpoint end)" if alt else ""),
                                detail=f"R = 30 has no end (largest drop {r['f1.4_l300_R30']['largest_drop_decades']:.2f} decades) and its median lies "
                                       f"{s1['surface_median_change_decades_1p4']:+.2f} decades above R = 20's ({s1['median_change_R30_l150_400_samples']:+.2f} "
                                       f"at l_max 150): not an l_max effect; R = 20's end moves from {s1['end_1p4']['l_max_150_400_samples']:.2f} to "
                                       f"{s1['end_1p4']['l_max_300']:.2f} a.u. from l_max 150 to 300, a growth from 0.35 I_sat of "
                                       f"{g['l_max_300']:.2f} (the 400-sample bunching runs: {g['l_max_150_400_samples']:.2f}; orbit model {g['orbit']:.2f})"
                                       + ("" if not mp else f"; with the midpoint end R = 30 moves the 1.4 I_sat end by "
                                          f"{100 * mp['surface_change_1p4']:+.1f} % ({mp['runs']['f1.4_l300_R20']['end_over_up']:.2f} Up at R = 20), "
                                          "while its plateau stays 0.64 decades higher") + f" [{describe('depleted_shot_end')}]"))
    s2 = d["s2"]
    rows = s2["rows"]
    worst = max(rows.values(), key=lambda v: abs(v["deviation_from_law"]))
    out.append(ValidationResult("photoelectron_plateau_3d", "plateau_end_within_6pct_of_the_law_on_converged_grids", not s2["outside_6pct_of_the_law_at"],
                                float(worst["deviation_from_law"]), "within 6 % of 10.007 Up + 0.538 Ip at 0.35-0.8 x 4.25e14 W/cm^2",
                                detail="converged grids (the absorber 1.25-1.5 excursions beyond the surface): "
                                       + ", ".join(f"{x} {100 * v['deviation_from_law']:+.1f} %" for x, v in sorted(rows.items()))
                                       + "; the 400-sample bunching runs' ends at 0.7 and 0.8 (7.83 and 7.41 Up) were the absorber fault"))
    ws = max(rows.values(), key=lambda v: abs(v["deviation_from_sfa"]))
    out.append(ValidationResult("photoelectron_plateau_3d", "plateau_end_within_6pct_of_the_sfa_on_converged_grids", len(s2["within_6pct_of_the_sfa_at"]) == len(rows),
                                float(ws["deviation_from_sfa"]), "within 6 % of the SFA of the same pulses with the p-shell depletion",
                                detail=", ".join(f"{x} {100 * v['deviation_from_sfa']:+.1f} %" for x, v in sorted(rows.items()))))
    out.append(ValidationResult("photoelectron_plateau_3d", "converged_grids_converged", bool(s2["converged"]), float(max(v["partner_end_change_max"] for v in rows.values())),
                                "l_max 200 and R = 80 move the end by at most 3 % and the plateau height by at most 20 %",
                                detail="end " + ", ".join(f"{x} {100 * v['partner_end_change_max']:.2f} %" for x, v in sorted(rows.items()))
                                       + "; height up to " + f"{100 * max(v['partner_height_change_max'] for v in rows.values()):.1f} %"))
    out.append(ValidationResult("photoelectron_plateau_3d", "yields_at_most_one_on_converged_grids", bool(s2["yields_at_most_one"]),
                                float(max(v["yield"] for v in s2["runs"].values())), "every closed-shell yield at most 1",
                                detail="largest at 0.8 x 4.25e14 W/cm^2 with R = 80"))
    pr = s2.get("plateau_rescore") or {}
    if pr:
        xs = sorted(pr)
        hy = [pr[x]["ratio_3d_over_sfa_yukawa"] for x in xs]
        out.append(ValidationResult("photoelectron_plateau_3d", "plateau_height_against_the_first_born_sfa_on_converged_grids", bool(max(hy) <= 3.0 and min(hy) >= 1 / 3.0),
                                    float(max(hy)), "the converged 3D plateau within a factor of 3 of the SFA with a Yukawa core, "
                                    "relative to the direct yield (the photoelectron and bunching runs' measure and tolerance)",
                                    detail="the yield at 4-8 Up along the polarization over the yield below 2 Up on the converged grids, 3D "
                                           "over SFA: " + ", ".join(f"{v:.0f}" for v in hy) + " with the Yukawa core, "
                                           + ", ".join(f"{pr[x]['ratio_3d_over_sfa_tonglin']:.2f}" for x in xs)
                                           + " with the Tong-Lin potential at " + ", ".join(x[1:] for x in xs) + " x 4.25e14 W/cm^2 "
                                           "(the photoelectron and bunching runs: " + ", ".join(f"{pr[x]['photoelectron_runs_ratio_3d_over_sfa_tonglin']:.1f}" for x in xs)
                                           + "); the converged 3D height is " + ", ".join(f"{pr[x]['s2_over_photoelectron_runs']:.2f}" for x in xs)
                                           + " times the photoelectron and bunching runs'"))
        lq = [abs(math.log10(pr[x]["ratio_3d_over_qrs"])) for x in xs]
        out.append(ValidationResult("photoelectron_plateau_3d", "plateau_height_against_qrs_on_converged_grids", bool(max(lq) <= math.log10(3.0)), float(max(lq)),
                                    "the converged 3D plateau within a factor of 3 of the QRS-corrected SFA (|log10 3D/QRS|; the "
                                    "tolerance of cell qrs-3d-photoelectron-plateau)",
                                    detail="3D over SFA x QRS " + ", ".join(f"{pr[x]['ratio_3d_over_qrs']:.2f}" for x in xs)
                                           + " (QRS factors " + ", ".join(f"{pr[x]['qrs_factor']:.2f}" for x in xs) + "; with the photoelectron and bunching runs' "
                                           "3D " + ", ".join(f"{pr[x]['photoelectron_runs_ratio_3d_over_qrs']:.1f}" for x in xs)
                                           + "): the converged grids narrow the gap at 0.35 and 0.7 and leave it at 0.5"))
    s3 = d["s3"]
    out.append(ValidationResult("tdse3d_clamp_factor", "xenon_level_certified_by_two_replicas", bool(s3["check_certified"]), float(s3["level_spread"]),
                                "the two replicas' levels within one order",
                                detail=f"replica 2 H{s3['level']:.2f} (ends: 0.35 H{s3['ensembles']['0.35']['end']:.2f}, 0.5 "
                                       f"H{s3['ensembles']['0.5']['end']:.2f}) against replica 1's H{s3['level_replica1']:.2f}: marginal"))
    out.append(ValidationResult("tdse3d_clamp_factor", "xenon_c_in_the_band_from_two_replicas", bool(s3["check_c_in_the_band"]), float(s3["c"]),
                                "both replicas' c within 1.1-1.8 (the single-mode models)",
                                detail=f"c = {s3['c']:.3f} (replica 1: {s3['c_replica1']:.3f})"))
    s4 = d["s4"]
    t1 = s4["tdse1d"]["median"]
    out.append(ValidationResult("clamp_factor_estimators", "tdse1d_c_within_0p1_of_the_derived", bool(s4["check_tdse1d_c_within_0p1_of_the_derived"]),
                                float(t1["c"]), "within 0.1 of the value derived from the headroom and replica runs' ensembles (1.206)",
                                detail=f"c = {t1['c']:.3f} [{t1['c_interval'][0]:.3f}, {t1['c_interval'][1]:.3f}], I_sat {t1['I_sat']:.3e} W/cm^2 "
                                       f"(90 % ground-state depletion); the stored midpoint-node value was {t1['stored_c']:.2f}"))
    lg = {x["key"]: x for x in s4["long"]}
    out.append(ValidationResult("clamp_factor_estimators", "dense_median_c_at_1000_cycles", all(x["complete"] for x in s4["long"]),
                                float(lg["H_800_1000c_M1_ppt"]["c"]), "documented: the dense-median c (W = 60) of the 1000-cycle points",
                                detail="; ".join(f"{k}: {v['c']:.3f} against the peak-envelope {v['peak_envelope_c_round9']:.3f} ({v['minus_peak_envelope']:+.3f}) "
                                                 f"and the stored {v['stored_c']:.3f}" for k, v in sorted(lg.items()))))
    s5 = d["s5"]
    out.append(ValidationResult("qed_expansion_routes", "expansion_not_worse_with_784_photons", bool(s5["check_not_larger_at_784_photons"]),
                                float(s5["deviation_784"][-1]),
                                "at 784 photons no order deviates more than at 196 photons by more than twice its statistical error",
                                detail="H3-H9: " + ", ".join(f"H{o} {a:.3f} (196: {b:.3f}, 2 sigma {2 * s:.3f})" for o, a, b, s in
                                                             zip(s5["orders"], s5["deviation_784"], s5["deviation_196"], s5["stat_error_784"]))
                                       + "; the merge's statistical error was NaN (it expected one per expansion order): here from the "
                                         "four seeds"))
    out.append(ValidationResult("qed_expansion_routes", "h3_h5_within_10pct_with_784_photons", bool(s5["check_h3_h5_within_10pct"]), float(max(s5["deviation_784"][:2])),
                                "H3-H5 within 10 % of the exact solution at 784 photons",
                                detail=f"driver photon number conserved within {_f(s5['driver_relative_change_max'], '%.1e')}"))
    s6 = d["s6"]
    lv = s6["level2"]
    out.append(ValidationResult("reproduction_at_scale", "level_2_reproduces_on_the_cluster_with_2_22_0", bool(lv["by_status"].get("reproduced", 0) == lv["steps"] -
                                                                                   lv["by_status"].get("skipped (needs jax)", 0)),
                                float(lv["by_status"].get("reproduced", 0)), "every rule reproduced (those that need JAX skipped)",
                                detail=f"{lv['steps']} rules: " + ", ".join(f"{v} {k}" for k, v in sorted(lv["by_status"].items()))
                                       + "; causes: " + "; ".join(f"{c} ({', '.join(n)})" for c, n in lv["by_cause"].items())
                                       + "; the manifest adds the missing orders, ignores the keys that measure the run, sets the round-off "
                                         "tolerances from these differences, and the clamp scan's points are stored with the keys it writes"))
    c = s6["container"]
    out.append(ValidationResult("reproduction_at_scale", "container_runs_the_smoke_records_with_2_22_0", not c["smoke_import_error"], float(c["smoke_import_error"]),
                                "the image built from the library's wheel runs the smoke records",
                                detail="ultrafastq-local.def built (sha256 " + (c["image_sha256"] or "?")[:12] + "...) and printed its version; "
                                       "the smoke records stopped at an import of the tilted-molecule solver without numba: the image "
                                       "installs the perf extra, and the solver imports without numba"))
    w = s6["workflows"]
    out.append(ValidationResult("reproduction_at_scale", "workflows_accept_on_the_cluster_with_2_22_0", bool(w["clamp_scan_accepted"] and w["trajectory_run"]["end"] ==
                                                                                 w["trajectory_level_reference"]["end"]),
                                float(w["trajectory_run"]["end"] or float("nan")),
                                "the clamp scan and the trajectory scan accept their configured runs value for value",
                                detail="clamp_scan accepted H_800_8c_M1_adk (136 jobs); trajectory_scan: end "
                                       f"{w['trajectory_run']['end']:.4f} against the trajectory-level runs' stored {w['trajectory_level_reference']['end']:.4f} "
                                       "(ultrafastq 2.4.37, with an end measure the library does not use); the workstation gives the cluster's "
                                       "value"))
    b = d["stage_b"]
    se_rule = current("ensemble_level") == "standard_error"
    out.append(ValidationResult("tdse3d_clamp_factor", "hydrogen_level_certified_by_eight_replicas",
                                bool(b["b3"]["certified_by_standard_error"]) if se_rule else bool(b["b3"]["certified"]),
                                float(b["b3"]["level_standard_error"]) if se_rule else float(b["b3"]["level_spread"]),
                                "the standard error of the replicas' mean level within one order" if se_rule
                                else "the levels of the replicas within one order",
                                detail=f"{b['b3']['replicas']} replicas of 64 shots per mean: levels H"
                                       + ", H".join(f"{x:.2f}" for x in b["b3"]["levels"]) + f" (spread {b['b3']['level_spread']:.2f} orders); "
                                       f"their mean H{b['b3']['level_mean']:.2f} has a standard error of {b['b3']['level_standard_error']:.2f} "
                                       f"orders, which would certify it [{describe('ensemble_level')}]"))
    out.append(ValidationResult("tdse3d_clamp_factor", "hydrogen_c_stable_across_eight_replicas", bool(b["b3"]["c_max_abs_from_median"] <= 0.1),
                                float(b["b3"]["c_max_abs_from_median"]), "every replica's c within 0.1 of the median",
                                detail="c " + ", ".join(f"{x:.3f}" for x in b["b3"]["c"]) + f" (median {b['b3']['c_median']:.3f})"))
    pairs = b["b4"]["pairs"]
    out.append(ValidationResult("tdse3d_clamp_factor", "strong_nodes_certified_at_finer_partners", not b["b4"]["not_certified"] and not b["b4"]["undecided"],
                                float(len(b["b4"]["certified"])), "every finer pair within 0.1 order and 1 % in depletion of its base",
                                detail="; ".join(f"{k}: {('end change %+.3f' % v['end_change']) if v.get('end_change') is not None else 'partner ' + str(v['end_status'])}"
                                                 f" (base {v['base_status']})" for k, v in sorted(pairs.items()))
                                       + "; the l_max x 1.5 pair at 5.93e14 W/cm^2 moves the end by one step of the order grid (1/8)"))
    return out


#: the metadata of the checks
META = {
    ("photoelectron_plateau_3d", "end_at_2p8_isat_on_the_grid"): dict(kind="signature", parameter_source="stated before the runs: the 400-sample bunching runs' measure (" + R10S + ")"),
    ("photoelectron_plateau_3d", "median_at_2p8_isat_converged_in_l_max"): dict(kind="signature", parameter_source="chosen: 0.01 decade (" + R10S + ")"),
    ("photoelectron_plateau_3d", "end_at_2p8_isat_against_the_surface"): dict(kind="signature", parameter_source="stated before the runs: 3 % (" + R10S + ")"),
    ("photoelectron_plateau_3d", "plateau_end_within_6pct_of_the_law_on_converged_grids"): dict(kind="reference", parameter_source="closed form: 10.007 Up + 0.538 Ip (Busuladzic et al. 2006), 6 % stated before the runs (" + R10S + ")"),
    ("photoelectron_plateau_3d", "plateau_end_within_6pct_of_the_sfa_on_converged_grids"): dict(kind="signature", parameter_source="stated before the runs: 6 % (" + R10S + ")"),
    ("photoelectron_plateau_3d", "converged_grids_converged"): dict(kind="signature", parameter_source="stated before the runs: 3 % and 20 % (" + R10S + ")"),
    ("photoelectron_plateau_3d", "yields_at_most_one_on_converged_grids"): dict(kind="analytic", parameter_source="probability conservation (" + R10S + ")"),
    ("photoelectron_plateau_3d", "plateau_height_against_the_first_born_sfa_on_converged_grids"): dict(
        kind="signature", parameter_source="chosen: the photoelectron and bunching runs' factor 3 (post hoc in the photoelectron and bunching runs, before these runs); " + R10S
                                           + " against the library's SFA of the photoelectron and bunching runs"),
    ("photoelectron_plateau_3d", "plateau_height_against_qrs_on_converged_grids"): dict(
        kind="signature", parameter_source="stated before the runs: a factor 3 (cell qrs-3d-photoelectron-plateau); " + R10S),
    ("tdse3d_clamp_factor", "xenon_level_certified_by_two_replicas"): dict(kind="signature", parameter_source="chosen: the certificate's tolerance, one order (" + R10S + ")"),
    ("tdse3d_clamp_factor", "xenon_c_in_the_band_from_two_replicas"): dict(kind="signature", parameter_source="chosen: the band of the single-mode models (" + R10S + ")"),
    ("clamp_factor_estimators", "tdse1d_c_within_0p1_of_the_derived"): dict(kind="reproduction", parameter_source="stated before the runs: 0.1, against the derivation from the headroom and replica runs (" + R10S + ")"),
    ("clamp_factor_estimators", "dense_median_c_at_1000_cycles"): dict(kind="signature", parameter_source="chosen: documented (" + R10S + ")"),
    ("qed_expansion_routes", "expansion_not_worse_with_784_photons"): dict(kind="reference", parameter_source="independent method: the exact electron-photon solution (qedhhg.SingleModeQED; " + R10S + ")"),
    ("qed_expansion_routes", "h3_h5_within_10pct_with_784_photons"): dict(kind="reference", parameter_source="independent method: the exact electron-photon solution (qedhhg.SingleModeQED; " + R10S + ")"),
    ("reproduction_at_scale", "level_2_reproduces_on_the_cluster_with_2_22_0"): dict(kind="reproduction", parameter_source="level 2 of the reproduction on the cluster (ultrafastq 2.22.0, the converged-plateau runs)"),
    ("reproduction_at_scale", "container_runs_the_smoke_records_with_2_22_0"): dict(kind="reproduction", parameter_source="the Apptainer image built from the library's wheel, on the cluster (the converged-plateau runs of 2026-10-22)"),
    ("reproduction_at_scale", "workflows_accept_on_the_cluster_with_2_22_0"): dict(kind="reproduction", parameter_source="the workflows on the cluster with profiles/della (ultrafastq 2.22.0, the converged-plateau runs)"),
    ("tdse3d_clamp_factor", "hydrogen_level_certified_by_eight_replicas"): dict(kind="signature", parameter_source="chosen: the certificate policy's tolerance of the end, one order (" + R10S + ", the 400-sample bunching runs)"),
    ("tdse3d_clamp_factor", "hydrogen_c_stable_across_eight_replicas"): dict(kind="signature", parameter_source="chosen: c within +-0.1 (" + R10S + ", the 400-sample bunching runs)"),
    ("tdse3d_clamp_factor", "strong_nodes_certified_at_finer_partners"): dict(kind="signature", parameter_source="chosen: the certificate's tolerances (0.1 order, 1 % in depletion; " + R10S + ", the 400-sample bunching runs)"),
}
