# SPDX-License-Identifier: MIT
"""The checks of the long runs returned on 2026-10-10 (ultrafastq 2.12.9): the photon statistics of argon's harmonics in
3D, argon's 3D photoelectrons, ZnO's zone average, tilted and two-colour H2+.

They read the packaged analysis ``benchmarks/data/long_runs/2026-10-10_bunching_photoelectrons.json``, which
``docs/long_runs/2026-10-10_bunching_photoelectrons/analysis.py`` computes from the returned data; the specification is
``docs/long_runs/2026-10-10_bunching_photoelectrons/specification.md``. The checks go to the topic records
``photoelectron_plateau_3d``, ``quantum_driver_bunching``, ``solid_zone_average``, ``two_centre_minimum_3d``,
``two_colour_even_harmonics``."""
from __future__ import annotations

from pathlib import Path as _Path

from ..validation import ValidationResult
from ._common import analysis

__all__ = ["checks", "META"]


def checks() -> list:
    """The photoelectron and bunching runs (the 3D harmonic statistics; argon photoelectrons in 3D; the electron
    clamp; the zone-averaged solid clamp of ZnO; tilted and two-colour H2+) against the library's local models and
    against stated tolerances. The stored numbers are those of
    docs/long_runs/2026-10-10_bunching_photoelectrons/analysis.py, which re-analyses the returned runs where the merge's
    measure or design was wrong (docs/long_runs/2026-10-10_bunching_photoelectrons/data/derived.json; the packaged copy
    benchmarks/data/long_runs/2026-10-10_bunching_photoelectrons.json)."""
    import json as _json
    import os as _os
    out = []
    d = analysis("2026-10-10_bunching_photoelectrons")

    def fmt(seq, f):
        return ", ".join(f(x) for x in seq)

    # --- the 3D harmonic statistics ----------------------------------------------------------------------------------
    r1 = d["r8_1"]
    tol = r1["local_model_spread"]["tolerance"]
    orders = r1["orders"]
    for model, label, diff in (("tdse1d", "1D TDSE", r1["log10_1d_minus_3d"]), ("sfa", "SFA with depletion", r1["log10_sfa_minus_3d"])):
        bad = [o for o, x in zip(orders, diff) if abs(x) > tol]
        out.append(ValidationResult("quantum_driver_bunching", f"{model}_g2_within_the_model_spread_at_120_samples", not bad, float(max(abs(x) for x in diff)),
                                    f"|log10 g2 - log10 g2(3D)| <= {tol:.2f} at H3-H25 (post hoc)",
                                    detail=f"argon under single-mode BSV at {r1['mean_intensity']:.3e} W/cm^2, the same {r1['n_samples']} driver samples: "
                                           f"{label} against the 3D TDSE, log10 ratio "
                                           + fmt(zip(orders, diff), lambda od: "H%d %+.2f" % od)
                                           + f". The tolerance is the largest SFA-1D difference of the local runs at one absolute intensity "
                                           f"({r1['local_model_spread']['intensity']:.3e} W/cm^2; median {r1['local_model_spread']['median_abs']:.2f}), "
                                           "set after the results returned (no tolerance was stated before the runs); "
                                           + (f"outside at {fmt(bad, lambda o: 'H%d' % o)}" if bad else "every order within")))
    out.append(ValidationResult("quantum_driver_bunching", "no_squeezing_in_any_model_at_120_samples", all(r1["squeezing_coefficient_positive"].values()),
                                float(min(r1["kappa_min"]["tdse3d"])),
                                "the squeezing coefficient lambda_min(K) > 0 at every order in 3D, 1D and SFA",
                                detail="3D: " + fmt(zip(orders, r1["kappa_min"]["tdse3d"]), lambda ok: "H%d %.2g" % ok)
                                       + "; a single atom's harmonics under BSV carry excess noise in every quadrature, in 3D as in "
                                       "the models"))
    out.append(ValidationResult("quantum_driver_bunching", "depletion_clamps_the_3d_bunching_at_120_samples", bool(r1["high_orders_3d_g2_max"] < r1["undepleted_sfa_g2_min_local"]),
                                float(r1["high_orders_3d_g2_max"]), "the largest 3D g2 at H9-H25 below the smallest undepleted SFA g2",
                                detail=f"3D g2 at H9-H25 up to {r1['high_orders_3d_g2_max']:.2f} (H3-H7: "
                                       f"{fmt(r1['g2']['tdse3d'][:3], lambda g: '%.1f' % g)}); the undepleted SFA of the local flagship has "
                                       f"g2 >= {r1['undepleted_sfa_g2_min_local']:.1f} at H3-H25 ({r1['undepleted_sfa_intensity']:.3e} W/cm^2): "
                                       "the depletion ceiling limits the bunching the high orders inherit in 3D as in the SFA with depletion. "
                                       "The 3D amplitudes were read from 120 output samples per cycle (the 400-sample bunching runs' reruns them at the headroom)"))

    # --- argon photoelectrons in 3D ---------------------------------------------------------------------------------------
    r2 = d["r8_2"]
    L = {k: v for k, v in r2["runs"].items() if v["gauge"] == "length"}
    out.append(ValidationResult("photoelectron_plateau_3d", "length_gauge_yields_at_most_one", bool(r2["length_gauge_yields_at_most_one"]),
                                float(max(v["yield"] for v in L.values())), "<= 1",
                                detail="argon, closed 3p shell (m = 0 + 2 x m = 1), FE-DVR, length gauge, tSURFF at 60 a.u.: total yields "
                                       + fmt(L.values(), lambda v: "%.4f at %.3e W/cm^2" % (v["yield"], v["intensity"]))))
    vr = r2["velocity_gauge_yield_dt_over_dt2"]
    out.append(ValidationResult("photoelectron_plateau_3d", "velocity_gauge_needs_half_the_step", bool(vr is not None and vr > 10.0), float(vr or float("nan")),
                                "the yield at the grid's dt > 10 x the yield at dt/2 (the artefact of the Qprop noble-gas runs)",
                                detail=f"0.5 I_sat on the uniform grid in the velocity gauge: yield {r2['runs']['x0.5_velocity_dt1']['yield']:.2f} at dt and "
                                       f"{r2['runs']['x0.5_velocity_dt0.5']['yield']:.4f} at dt/2 (length gauge on FE-DVR "
                                       f"{r2['runs']['x0.5_length_dt1']['yield']:.4f}): the artefact of the Qprop noble-gas runs also sets the photoelectrons, so "
                                       "the velocity-gauge runs are not used"))
    dev = r2["plateau_end_against_law"]
    tol2 = r2["tolerance_plateau_end"]
    out.append(ValidationResult("photoelectron_plateau_3d", "plateau_end_follows_the_cutoff_law_on_a_12_up_grid", bool(all(abs(x) <= tol2 for x in dev.values())),
                                float(max(abs(x) for x in dev.values())), f"within {100 * tol2:.0f} % at every intensity (the resolution of the photoelectron end measure)",
                                detail="the break point of the comb-averaged spectrum along the polarization (the photoelectron end measure; the merge's scale-free "
                                       "end found the direct electrons' edge at "
                                       + fmt(L.values(), lambda v: "%.1f" % v["end_half_axis_Up"]) + " Up): "
                                       + fmt(L.values(), lambda v: "%.2f Up against %.2f Up (%+.1f %%; cones of 13-28 degrees %s)"
                                             % (v["plateau_end_axis_Up"], v["law_Up"], 100 * (v["plateau_end_axis_Up"] / v["law_Up"] - 1),
                                                "/".join("%.2f" % c for c in v["plateau_end_cone_Up"].values())))
                                       + f" at x = {fmt(L.values(), lambda v: '%g' % v['x'])}; the SFA of the same pulses "
                                       + fmt([k for k in r2["sfa"] if k.endswith("yukawa_depl")], lambda k: "%.2f" % r2["sfa"][k]["plateau_end_axis_Up"])
                                       + " Up. " + r2["note"][0].upper() + r2["note"][1:]))
    hy, ht = r2["plateau_height_3d_over_sfa_yukawa"], r2["plateau_height_3d_over_sfa_tonglin"]
    out.append(ValidationResult("photoelectron_plateau_3d", "plateau_height_against_the_first_born_sfa_on_a_12_up_grid", bool(max(hy.values()) <= 3.0 and min(hy.values()) >= 1 / 3.0),
                                float(max(hy.values())), "the 3D plateau within a factor of 3 of the SFA with a Yukawa core, relative to the direct yield (post hoc)",
                                detail="the yield at 4-8 Up along the polarization over the yield below 2 Up, 3D over SFA: "
                                       + fmt(hy.items(), lambda kv: "%.0f" % kv[1]) + " with the Yukawa core of unit charge (screening 1), "
                                       + fmt(ht.items(), lambda kv: "%.1f" % kv[1]) + " with the Tong-Lin potential of the 3D TDSE "
                                       "(core=TongLin('Ar')): the first-Born rescattering amplitude underestimates argon's "
                                       "backscattering even with the right potential. The plateau ends agree within "
                                       + fmt(r2["plateau_end_against_sfa"].values(), lambda x: "%+.0f %%" % (100 * x)) + "; the merge's split at 2 Up is "
                                       "dominated by the direct electrons' tail and does not measure the plateau"))

    # --- the electron clamp ------------------------------------------------------------------------------------------------
    r3 = d["r8_3"]
    a = r3["r8_3a"]
    h_single, ens_tr = a["H_x0"], [v for k, v in a.items() if not k.endswith("_x0")]
    explained = bool(h_single["aliased"] == h_single["shots"] and all(v["truncated"] > 0 for v in ens_tr))
    out.append(ValidationResult("photoelectron_plateau_3d", "design_limits_explain_the_undetermined_c_e", explained, float(h_single["aliased"]),
                                "every hydrogen single shot's grid past its alias onset, and strong shots beyond the ensembles' grids",
                                detail=f"In the SFA: the ensemble shots' energies end at 14 Up of the mean (hydrogen "
                                       f"{a['H_x0.35']['grid_top']:.2f} and {a['H_x0.5']['grid_top']:.2f} a.u., argon {a['Ar_x0.35']['grid_top']:.2f} and "
                                       f"{a['Ar_x0.5']['grid_top']:.2f} a.u. at x = 0.35 and 0.5), below the 10 Up ends of "
                                       f"{fmt(ens_tr, lambda v: str(v['truncated']))} of 24 shots per ensemble ({100 * ens_tr[0]['truncated_weight_share']:.0f} % "
                                       f"of the weight); the single shots run to 14 Up of I_sat with 200-500 time points per cycle, and "
                                       f"{h_single['aliased']} of {h_single['shots']} hydrogen and {a['Ar_x0']['aliased']} of {a['Ar_x0']['shots']} argon single "
                                       "shots reach past the energy where the step aliases the spectrum (semiclassical.sfa_photoelectrons.alias_onset_energy; "
                                       f"{h_single['rising_at_top']} hydrogen spectra rise at the top of their grids). In 3D the ensemble "
                                       f"grids end at {fmt(r3['r8_3b'].values(), lambda v: '%.2f' % v['ensemble_grid_top'])} a.u., below the 10 Up ends of "
                                       f"{fmt(r3['r8_3b'].values(), lambda v: str(v['ensemble_truncated']))} shots; the tSURFF record is taken at every "
                                       "propagation step, so no Nyquist limit applies. c_e is not determined in either model; the merge also mixed "
                                       "x = 0.35 and 0.5 in the SFA ensemble. The SFA part is computed locally (alias-free, zero-range core; "
                                       "docs/sfa_electron_clamp.py); the 400-sample bunching runs tests the single-shot growth in 3D"))

    # --- the zone-averaged solid clamp of ZnO ---------------------------------------------------------------------------
    r4 = d["r8_4"]
    gm, ga = r4["ZnO_GammaM"], r4["ZnO_GammaA"]
    fbd = gm["F_bd_vpa"]["1"]
    dm, da = gm["carrier_density"], ga["carrier_density"]
    sampling = max(abs(v["at_field_over_nc_512_lines"] - 1.0) for v in (dm, da))
    out.append(ValidationResult("solid_zone_average", "breakdown_field_matches_the_line_estimate", bool(sampling <= 0.01), float(fbd),
                                "the carrier density at this field within 1 % of n_c with twice the transverse sampling, on both cuts",
                                detail=f"the zone-averaged, dephasing-free carrier density reaches n_c at {fbd:.4f} V/A along Gamma-M (3 n_c: "
                                       f"{gm['F_bd_vpa']['3']:.4f}, 10 n_c: {gm['F_bd_vpa']['10']:.4f}) and at {ga['F_bd_vpa']['1']:.4f} V/A along "
                                       f"Gamma-A ({ga['F_bd_vpa']['3']:.4f}, {ga['F_bd_vpa']['10']:.4f}), the transverse average taken over 256 "
                                       "lines that stand for the gap offsets of 256 x 256 momenta of the transverse zone. At these fields "
                                       f"512 lines of 512 x 512 momenta give {dm['at_field_over_nc_512_lines']:.4f} n_c and "
                                       f"{da['at_field_over_nc_512_lines']:.4f} n_c, 128 lines of 128 x 128 momenta "
                                       f"{dm['at_field_over_nc_128_lines']:.3f} n_c and {da['at_field_over_nc_128_lines']:.3f} n_c. The bisection "
                                       "of the runs averaged the 25 lines of a closed 5 x 5 grid, which holds both edges of the zone with equal "
                                       f"weights, and ended at {gm['F_bd_vpa_runs']['1']:.4f} and {ga['F_bd_vpa_runs']['1']:.4f} V/A, where the "
                                       f"density is {dm['at_runs_field_over_nc']:.2f} n_c and {da['at_runs_field_over_nc']:.2f} n_c; the spectra of "
                                       "the runs, at fixed fields, are averages over the same 25 lines"))
    cpath = _os.path.join(_os.path.dirname(_os.path.dirname(__file__)), "data", "certificates", "solid_clamp_share.json")
    cert = _json.loads(_Path(cpath).read_text())
    line, line_field = float(cert["value"]), float(cert["inputs"]["breakdown_field_vpa"])
    zone = gm["fixed_mean_0p2_ibd_nc"]["crit1_M1"]
    dz = zone["share_interband_to_H20"] - line
    same_field = bool(abs(line_field / fbd - 1.0) <= 0.01)       # the line's answer and the zone's share split their shots at one field
    out.append(ValidationResult("solid_zone_average", "zone_average_keeps_the_interband_share", bool(abs(dz) <= 0.02 and same_field),
                                float(zone["share_interband_to_H20"]),
                                f"within 0.02 of the line's certified share {line:.3f}, both split at the critical-density field of the zone average",
                                detail=f"ZnO along Gamma-M, single-mode BSV at 0.2 I_bd (n_c): the share of the above-gap interband yield carried by "
                                       f"shots beyond the critical-density field ({fbd:.4f} V/A) is {zone['share_interband_to_H20']:.3f} over H9-H20 and "
                                       f"{zone['share_interband']:.3f} over H9-H40 with the zone-averaged spectra (the 25 lines of the runs), against "
                                       f"{line:.3f} on the k_perp = 0 line (the certified answer of solid_clamp_share, split at {line_field:.3f} V/A). "
                                       "The merge's 0.322 used the total spectra, computed with amplitudes "
                                       "that kept a boundary term (a static final polarization radiating at every order), which "
                                       "inflated the intraband part of the shots below breakdown; the interband shares do not depend on it. "
                                       f"At the same mean intensity, breakdown at 3 n_c gives "
                                       f"{gm['fixed_mean_0p2_ibd_nc']['crit3_M1']['share_interband']:.2f} and at 10 n_c "
                                       f"{gm['fixed_mean_0p2_ibd_nc']['crit10_M1']['share_interband']:.2f} (the definition range); four modes "
                                       f"{gm['fixed_mean_0p2_ibd_nc']['crit1_M4']['share_interband']:.3f}"))
    qc = max(max(v["quadrature_change_interband"] for v in t["ensembles"].values()) for t in (gm, ga))
    fc = max(max(abs(v["field_grid_change_interband"]) for v in t["ensembles"].values()) for t in (gm, ga))
    out.append(ValidationResult("solid_zone_average", "shares_converge_in_the_nodes", bool(qc <= 0.01), float(qc), "<= 0.01 between 102 and 774 nodes",
                                detail=f"the largest change of the 48 interband shares from 102 to 774 nodes of the split quadrature is {qc:.4f} (the "
                                       "merge's flags compared 54 with 102 nodes); the field grid matters more: the spectra at the midpoints of "
                                       f"0.28-0.62 V/A (docs/long_runs/2026-10-10_bunching_photoelectrons/local.py) move the shares by up to {fc:.3f} (Gamma-A), and the log-log "
                                       "interpolation misses the above-gap yield there by "
                                       + fmt(ga["interpolation_at_midpoints"].items(), lambda kv: "%.2f" % kv[1]["above_gap_yield_interpolated_over_computed"])
                                       + " (Gamma-A) and "
                                       + fmt(gm["interpolation_at_midpoints"].items(), lambda kv: "%.2f" % kv[1]["above_gap_yield_interpolated_over_computed"])
                                       + " (Gamma-M)"))
    cl, em, reach = ga["interband_ceiling"], gm["interband_end_to_field_of"]["1"], gm["field_where_end_reaches_max_gap_order"]
    ea, fa = cl["ends"], cl["fields_vpa"]
    ceiling = bool(ea[0] >= ga["q_max_gap"] and ea[1] <= ga["q_max_gap"] + 4.0 and fa[1] >= ga["F_bd_vpa"]["3"] and reach > fbd)
    out.append(ValidationResult("solid_zone_average", "interband_end_meets_the_band_ceiling", ceiling, float(ea[1] - ga["q_max_gap"]),
                                "Gamma-A: the end within 4 orders above the maximum-gap order up to a field beyond that of 3 n_c; Gamma-M: the "
                                "maximum-gap order reached only beyond the field of n_c",
                                detail=f"the interband end (2.5 decades below the strongest above-gap order) of the zone-averaged single shots: "
                                       f"along Gamma-A H{ea[0]:.1f}-H{ea[1]:.1f} at the {cl['n_fields']} fields of {fa[0]:.2f}-{fa[1]:.2f} V/A "
                                       f"(maximum-gap order {ga['q_max_gap']:.1f}), a ceiling of the band structure that holds past the fields of "
                                       f"n_c ({ga['F_bd_vpa']['1']:.3f}) and 3 n_c ({ga['F_bd_vpa']['3']:.3f}); at the next field of the grid, "
                                       f"{cl['first_field_beyond_vpa']:.3f} V/A, below that of 10 n_c ({ga['F_bd_vpa']['10']:.3f}), the end is "
                                       f"H{cl['end_beyond']:.1f}. Along Gamma-M the end is H{em[0]:.1f}-H{em[1]:.1f} up to the field of n_c "
                                       f"({fbd:.3f}) and reaches the maximum-gap order {gm['q_max_gap']:.1f} at {reach:.2f} V/A, beyond it. "
                                       "Below about 0.1 V/A every above-gap order lies within "
                                       "2.5 decades of the strongest, so no end is measured. The merge's 'ceiling order' 1 was the argmax over all "
                                       "orders, which the fundamental's below-gap response takes. These runs computed the spectra with "
                                       "amplitudes that kept the boundary term; on the line, the amplitudes without it move the interband end by at "
                                       "most 0.6 orders up to 0.6 V/A (docs/data/solid_saturation/zno_single_shot.json)"))
    gh = gm["ghimire_zone_average"]
    out.append(ValidationResult("solid_zone_average", "zone_average_against_ghimire_2011", bool(21 <= gh["full_end"] <= 29), float(gh["full_end"]),
                                "H21-H29 at 0.6 V/A (the criterion of solids, stated before that comparison)",
                                detail=f"ZnO along Gamma-M at 3.25 um, the zone average over 25 transverse lines: the full single-shot spectrum "
                                       f"(intraband + interband) at {gh['field_vpa']:.3f} V/A, the field of the round's grid nearest 0.6 V/A, ends at "
                                       f"H{gh['full_end']:.0f}, the highest order computed: it falls by only {gh['full_log10_H21_minus_H40']:.1f} "
                                       f"decades from H21 to H{gh['top_order']:.0f}, where Ghimire et al. observe a cutoff around H25. The zone "
                                       f"average does not change the outcome of the one-line comparison (solids/cutoff_against_ghimire_2011); "
                                       f"the interband end there is H{gh['interband_end']:.1f} (context only)",
                                kind="reference", parameter_source="paper: Ghimire et al., Nat. Phys. 7, 138 (2011): cutoff around H25 at ~0.6 V/A"))

    # --- tilted H2+ -------------------------------------------------------------------------------------------------------
    r5 = d["r8_5"]
    out.append(ValidationResult("two_centre_minimum_3d", "aligned_minimum_reproduced", bool(1.27 <= r5["theta0_minimum"] <= 1.37), float(r5["theta0_minimum"]),
                                "1.27-1.37 a.u. (the local aligned runs)",
                                detail="H2+ at R = 2, 780 nm, 2e14 W/cm^2, single-trajectory gate, the tilted solver at 0 degrees "
                                       "(l_max 50, m_max 10)"))
    out.append(ValidationResult("two_centre_minimum_3d", "tilted_80_degrees_converged_in_m", bool(r5["theta80_m_change"] <= 0.05), float(r5["theta80_m_change"]),
                                "the minimum moves < 0.05 a.u. from m_max 10 to 13",
                                detail=f"at 80 degrees the minimum moves by {r5['theta80_m_change']:.3f} a.u. with m_max 13 and {r5['theta80_l_change']:.3f} "
                                       "with l_max 60; the k R cos(theta) = pi bracket lies at 41 a.u. there, far beyond the plateau, so the feature "
                                       "is not the two-centre minimum"))
    ins = r5["inside_plateau_minima"]
    out.append(ValidationResult("two_centre_minimum_3d", "gated_minimum_follows_the_two_centre_bracket", bool(r5["inside_plateau_largest_miss"] <= 0.1),
                                float(r5["inside_plateau_largest_miss"]), "within 10 % of pi^2 / (8 cos^2 theta) wherever it lies inside the plateau",
                                detail="minimum against the bracket at " + fmt(ins.items(), lambda kv: "%s deg %.3f/%.3f" % (kv[0], kv[1][0], kv[1][1]))
                                       + f" a.u.; the harmonic cutoff is {r5['cutoff_au']:.2f} a.u., so beyond about "
                                       f"{r5['largest_angle_inside']:.0f} degrees the bracket leaves the plateau and the finder tracks other features. "
                                       "The merge smoothed over 0.05 a.u., less than the interference fringes of the gated burst (about 2 omega "
                                       "apart), and its minima follow the fringes (1.86 a.u. at 20-30 degrees); smoothed over 0.12-0.20 a.u. the "
                                       f"minimum lies at {r5['smoothed_minimum_0_to_60_deg'][0]:.2f}-{r5['smoothed_minimum_0_to_60_deg'][1]:.2f} a.u. at "
                                       "every angle from 0 to 60 degrees instead of moving with the alignment; the 400-sample bunching runs' repeats the scan in full "
                                       "8-cycle pulses, which a gate does not shape"))

    # --- two-colour H2+ ----------------------------------------------------------------------------------------------------
    r6 = d["r8_6"]
    w = r6["windows"]["2-18"]
    common = max(v["common_part"] / v["induced"] for v in w.values())
    out.append(ValidationResult("two_colour_even_harmonics", "norm_conserved", bool(r6["norm_max"] <= 1.0 + 1e-6), float(r6["norm_max"]), "<= 1",
                                detail=f"the largest norm of the {r6['phases'] + 1} runs (aligned H2+, 20 cycles, 780 nm, 2e14 W/cm^2, 2 omega at eps 0.01)"))
    out.append(ValidationResult("two_colour_even_harmonics", "induced_even_harmonics_are_the_2w_response", bool(common <= 1e-4), float(common),
                                "the phase-independent part of D(eps) - D(0) <= 1e-4 of its phase average at H20-H32",
                                detail="exact harmonic frequencies on the flat top (cycles 2-18, Hann): averaged over the eight phases of the 2 omega "
                                       "field, the difference to the eps = 0 run leaves "
                                       + fmt(w.items(), lambda kv: "H%s %.0e" % (kv[0], kv[1]["common_part"] / kv[1]["induced"]))
                                       + " of the induced intensity: the eps = 0 run's even floor (H30 "
                                       f"{w['30']['floor_eps0']:.1e} of the odd neighbours) cancels exactly, and the even harmonics of the "
                                       "difference are the response to the 2 omega field"))
    ref_ok = all(v["floor_eps0"] <= 1e-2 for o, v in w.items() if 20 <= int(o) <= 30)
    out.append(ValidationResult("two_colour_even_harmonics", "reference_even_floor_100_times_below_odd", ref_ok,
                                float(max(v["floor_eps0"] for o, v in w.items() if 20 <= int(o) <= 30)),
                                "eps = 0: even/odd <= 1e-2 at H20-H30 (the check stated before the runs)",
                                detail="the eps = 0 run's even harmonics on exact frequencies over the flat top: "
                                       + fmt([(o, v) for o, v in w.items() if 20 <= int(o) <= 30], lambda ov: "H%s %.1e" % (ov[0], ov[1]["floor_eps0"]))
                                       + " (the merge's measure, a window maximum and a denominator at the two-centre minimum near H23, gave up to "
                                       "8e-2). The floor cancels in the difference, but by the rule stated before the runs the scores are not "
                                       f"used: the 2 omega-induced H30 even/odd ratio is {r6['H30']:.2e} ({fmt(r6['windows'].items(), lambda kv: '%.2e' % kv[1]['30']['induced'])} "
                                       f"over three windows; phases {min(w['30']['induced_by_phase']):.1e}-{max(w['30']['induced_by_phase']):.1e}) against "
                                       f"the registered {r6['prediction_877f0f4a']['value']:.2e} of prediction 877f0f4a, which the 400-sample bunching runs scores with this "
                                       "measure stated before its runs"))
    return out


#: the metadata of the checks
META = {
    ("quantum_driver_bunching", "tdse1d_g2_within_the_model_spread_at_120_samples"): dict(kind="signature", parameter_source="post hoc: the tolerance from the local SFA-1D spread, set after the library's own runs (ultrafastq 2.12.9, the photoelectron and bunching runs) returned"),
    ("quantum_driver_bunching", "sfa_g2_within_the_model_spread_at_120_samples"): dict(kind="signature", parameter_source="post hoc: the tolerance from the local SFA-1D spread, set after the library's own runs (ultrafastq 2.12.9, the photoelectron and bunching runs) returned"),
    ("quantum_driver_bunching", "no_squeezing_in_any_model_at_120_samples"): dict(kind="signature", parameter_source="chosen: the library's own runs (ultrafastq 2.12.9, the photoelectron and bunching runs) and the local models on the same driver samples"),
    ("quantum_driver_bunching", "depletion_clamps_the_3d_bunching_at_120_samples"): dict(kind="signature", parameter_source="chosen: the library's own runs (ultrafastq 2.12.9, the photoelectron and bunching runs) against the local undepleted SFA (docs/data/harmonic_statistics)"),
    ("photoelectron_plateau_3d", "length_gauge_yields_at_most_one"): dict(kind="analytic", parameter_source="probability conservation (the library's own runs (ultrafastq 2.12.9, the photoelectron and bunching runs))"),
    ("photoelectron_plateau_3d", "velocity_gauge_needs_half_the_step"): dict(kind="signature", parameter_source="chosen: the library's own runs (ultrafastq 2.12.9, the photoelectron and bunching runs) at the grid's step and its half"),
    ("photoelectron_plateau_3d", "plateau_end_follows_the_cutoff_law_on_a_12_up_grid"): dict(kind="reference", parameter_source="closed form: 10.007 Up + 0.538 Ip (Busuladzic et al. 2006) against the library's own runs (ultrafastq 2.12.9, the photoelectron and bunching runs)"),
    ("photoelectron_plateau_3d", "plateau_height_against_the_first_born_sfa_on_a_12_up_grid"): dict(kind="signature", parameter_source="post hoc: the library's own runs (ultrafastq 2.12.9, the photoelectron and bunching runs) against the library's SFA of the same pulses (docs/long_runs/2026-10-10_bunching_photoelectrons/local.py)"),
    ("photoelectron_plateau_3d", "design_limits_explain_the_undetermined_c_e"): dict(kind="signature", parameter_source="chosen: the grids and time steps of the library's own runs (ultrafastq 2.12.9, the photoelectron and bunching runs) against the alias condition"),
    ("solid_zone_average", "breakdown_field_matches_the_line_estimate"): dict(kind="signature", parameter_source="chosen: the critical-density fields in the analysis of the library's own runs (the photoelectron and bunching runs) against the transverse average at twice the sampling"),
    ("solid_zone_average", "zone_average_keeps_the_interband_share"): dict(kind="signature", parameter_source="chosen: the library's own runs (ultrafastq 2.12.9, the photoelectron and bunching runs) against the certified answer of solid_clamp_share (k_perp = 0 line)"),
    ("solid_zone_average", "shares_converge_in_the_nodes"): dict(kind="analytic", parameter_source="quadrature convergence of the library's own runs (ultrafastq 2.12.9, the photoelectron and bunching runs)'s re-merge"),
    ("solid_zone_average", "interband_end_meets_the_band_ceiling"): dict(kind="signature", parameter_source="chosen: the library's own runs (ultrafastq 2.12.9, the photoelectron and bunching runs) against the band model's maximum gap"),
    ("solid_zone_average", "zone_average_against_ghimire_2011"): dict(kind="reference", parameter_source="paper: Ghimire et al., Nat. Phys. 7, 138 (2011): cutoff around H25 at ~0.6 V/A"),
    ("two_centre_minimum_3d", "aligned_minimum_reproduced"): dict(kind="signature", parameter_source="chosen: the library's own runs (ultrafastq 2.12.9, the photoelectron and bunching runs) against the local aligned runs (molecules)"),
    ("two_centre_minimum_3d", "tilted_80_degrees_converged_in_m"): dict(kind="signature", parameter_source="chosen: the library's own runs (ultrafastq 2.12.9, the photoelectron and bunching runs), convergence partners"),
    ("two_centre_minimum_3d", "gated_minimum_follows_the_two_centre_bracket"): dict(kind="reference", parameter_source="closed form: k R cos(theta) = pi with the Ip-corrected momentum, against the library's own runs (ultrafastq 2.12.9, the photoelectron and bunching runs)"),
    ("two_colour_even_harmonics", "norm_conserved"): dict(kind="analytic", parameter_source="unitarity (the library's own runs (ultrafastq 2.12.9, the photoelectron and bunching runs))"),
    ("two_colour_even_harmonics", "induced_even_harmonics_are_the_2w_response"): dict(kind="signature", parameter_source="chosen: the library's own runs (ultrafastq 2.12.9, the photoelectron and bunching runs), the phase average of the difference to the eps = 0 run"),
    ("two_colour_even_harmonics", "reference_even_floor_100_times_below_odd"): dict(kind="signature", parameter_source="chosen: the reference check stated before the library's own runs (ultrafastq 2.12.9, the photoelectron and bunching runs)"),
}
