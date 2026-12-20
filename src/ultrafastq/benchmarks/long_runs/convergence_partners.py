# SPDX-License-Identifier: MIT
"""The comparisons of the long runs returned on 2026-11-29 (ultrafastq 3.1.3): the convergence partners of the 3D
TDSE, of the many-electron methods and of the expansion routes, independent codes at tighter settings, and the
reproduction on the cluster.

They read the packaged analysis ``benchmarks/data/long_runs/2026-11-29_convergence_partners.json``, which
``docs/long_runs/2026-11-29_convergence_partners/analysis.py`` computes from the returned values; the specification
is ``docs/long_runs/2026-11-29_convergence_partners/specification.md``.  A comparison that meets the criterion stated
before the runs is a check of the suite; one that does not is a limit of validity (``benchmarks.limits``).  Two
comparisons rested on a run that was not sound (the CAS(2,9) run of the TD-CASSCF ladder, SALMON's kicks) and are
repeated by the runs of 2026-12-13 (``long_runs.ladder_and_tddft_ground_states``).  The
comparisons go to the topic records ``clamp_factor_estimators``, ``molecular_channels_against_trecx``,
``photoelectron_plateau_3d``, ``qed_expansion_routes``, ``records_at_scale``, ``reproduction_at_scale``,
``silane_vibronic_coherence``, ``tdcasscf_ladder``, ``tdcis_xenon_hhg``, ``tddft_lines``, ``tdse3d_against_qprop``,
``tdse3d_clamp_factor``, ``uppe_against_luna``."""
from __future__ import annotations

from ..validation import ValidationResult
from ._common import analysis
from ._common import fmt as _f

__all__ = ["checks", "META"]

NAME = "2026-11-29_convergence_partners"
RUNS = "the library's own runs (ultrafastq 3.1.3, the convergence-partner runs)"
_STATED = "stated before the runs: "


def checks() -> list:
    out = []
    d = analysis(NAME)
    if not d:
        return out

    def add(record, name, passed, value, criterion, detail):
        out.append(ValidationResult(record, name, bool(passed), float(value), criterion, detail=detail))

    # ------------------------------------------------------------------------------------------------ 3D TDSE
    a = d["f1_1"]
    e, lm, ch = a["ends"], a["l_max"], a["changes"]
    add("tdse3d_clamp_factor", "strong_node_at_2p5e15_certified_in_l_max_and_the_step", a["certified"], a["largest_change"],
        "hydrogen's node at 2.5e15 W/cm^2 (8-cycle sin^2 pulse at 800 nm) with l_max at 1.5 and 2 times the grid rule's and "
        "half the time step at the largest: the ends valid, within 0.1 order between the two l_max and within 0.1 order at half "
        "the step",
        f"the ends H{e['base']:.3f} (l_max {lm['base']}), H{e['lmax15']:.3f} ({lm['lmax15']}), H{e['lmax2']:.3f} ({lm['lmax2']}) "
        f"and H{e['dt2_lmax2']:.3f} ({lm['dt2_lmax2']}, half the step), all valid: the grid at 1.5 times the rule moves the end by "
        f"{abs(ch['lmax15_vs_base']):.2f} orders while the grids at 1 and 2 times agree ({ch['lmax2_vs_base']:+.2f}), and half the "
        f"step moves it by {ch['dt2_vs_lmax2']:.2f} order; the end of this node is a threshold crossing that the grid moves in steps")
    b = d["f1_2"]
    s14 = b["surface"]["1.4"]
    add("photoelectron_plateau_3d", "end_at_1p4_isat_converged_in_the_surface", b["surface_converged"], abs(b["median_change_60_90"]),
        "hydrogen's photoelectron spectrum at 1.4 I_sat (l_max 300, 400 a.u. of field-free propagation): the 5-8 Up median within "
        "0.1 decade and the end within 3 % between the recording surfaces at 60 and 90 a.u.",
        "the median moves by " + ", ".join(f"{s14[k]['median_change_decades']:+.3f}" for k in ("R45_vs_R30", "R60_vs_R45", "R90_vs_R60"))
        + " decade from the surface at 30 to 45, 45 to 60 and 60 to 90 a.u.; with the surface at 90 a.u. the spectrum has no end "
        "2.5 decades below that median, so the change of the end is not defined")
    ft = b["field_free_time"]
    add("photoelectron_plateau_3d", "median_converged_in_the_field_free_time", b["field_free_time_converged"],
        b["largest_field_free_median_change"],
        "the 5-8 Up median within 0.1 decade between 400 and 800 a.u. of field-free propagation (the surface at 60 a.u.), at 1.4 "
        "and 2.8 I_sat",
        f"{ft['1.4']['median_change_decades']:+.3f} decade at 1.4 I_sat and {ft['2.8']['median_change_decades']:+.3f} decade at 2.8 I_sat")
    g = b["end_2p8"]
    add("photoelectron_plateau_3d", "end_at_2p8_isat_on_the_grid_of_the_largest_surfaces", g["on_the_grid"],
        g["end_over_grid_top"] if g["end_over_grid_top"] is not None else float("nan"),
        "at 2.8 I_sat an end (2.5 decades below the 5-8 Up median, above 8 Up) on the momentum grid with the surfaces at 60 and "
        "90 a.u.",
        f"the surface at 60 a.u. gives no end; the surface at 90 a.u. gives {_f(g['ends_up'][1], '%.1f')} Up against the grid's top "
        f"at {g['grid_top_up']:.1f} Up, its median {g['median_90_over_60_decades']:.2f} decades above the one at 60 a.u.")
    gr = b["growth"]
    add("photoelectron_plateau_3d", "single_shot_growth_within_the_model_term_at_the_partners", gr["within_the_model_term"],
        abs(gr["over_orbit"]),
        "the growth of the end from 0.35 to 2.8 I_sat within 6 % of the orbit model's (the model term of the photoelectron "
        "predictions' budget), with the end at 2.8 I_sat from these runs",
        f"growth {gr['growth']:.3f}: {100 * abs(gr['over_orbit']):.1f} % below the orbit model's and {100 * abs(gr['over_sfa']):.1f} % "
        "below the SFA's, from an end at 2.8 I_sat that the surface and the grid do not hold")
    c = d["f1_3"]
    add("tdse3d_against_qprop", "codes_within_1db_at_half_the_radial_step", c["within"], c["rms_db"],
        "argon at 1600 nm and 0.8e14 W/cm^2, Qprop 3.2 with half the radial step (0.00625 a.u.) and the absorber 200 a.u. wide in "
        "both codes: the plateau harmonics of the native 3D TDSE and Qprop within 1 dB rms after the mean",
        f"{c['rms_db']:.3f} dB; halving Qprop's radial step moved its spectrum by {c['qprop_change_db']:.3f} dB "
        f"({c['rms_db_at_dr_0p0125']:.3f} dB at 0.0125 a.u.), so the difference is not Qprop's radial grid; Qprop's initial energy "
        f"{c['qprop_initial_energy']:.6f} hartree, {abs(c['qprop_initial_energy_minus_fe_dvr']):.1e} below the FE-DVR's")
    f4 = d["f1_4"]
    w = f4["largest_spread"]
    add("clamp_factor_estimators", "stratified_and_qmc_importance_reach_half_an_order_at_128", f4["reaches"], f4["best_estimator_at_128"],
        "the trajectory level of hydrogen (800 nm, 8 cycles; 2, 4 and 10 modes at 0.35 and 0.5 I_sat; ten replicas): the replicas' "
        "spread of the end at most 0.5 order at 128 waveforms for the stratified or the quasi-Monte Carlo importance estimator at "
        "every point",
        f"the largest spread at 128 waveforms: {w['stratified-importance']['n128']:.2f} orders (stratified) and "
        f"{w['qmc-importance']['n128']:.2f} (quasi-Monte Carlo); at 512 waveforms {w['stratified-importance']['n512']:.2f} and "
        f"{w['qmc-importance']['n512']:.2f}")
    g5 = d["f1_5"]
    add("reproduction_at_scale", "gpu_batch_matches_the_compiled_batch", g5["matches"], g5["dipole_dev_max"],
        "the array-namespace batch of tdse3d with CuPy on one GPU against the compiled batch (l_max 20 and 60): the dipole within "
        "1e-12 and the acceleration within 1e-11 of their largest values",
        f"dipole within {g5['dipole_dev_max']:.1e}, acceleration within {g5['acceleration_dev_max']:.1e}; the GPU against the "
        "compiled batch on " + ", ".join(f"{v['numba_threads']} threads at l_max {v['l_max']}: {v['speedup']:.2f} times the speed"
                                         for _, v in sorted(g5["runs"].items(), key=lambda kv: kv[1]["l_max"]))
        + f" ({next(iter(g5['runs'].values()))['gpu']}, CuPy {next(iter(g5['runs'].values()))['cupy']})")
    g6 = d["f1_6"]
    add("reproduction_at_scale", "velocity_kernels_bit_identical_on_a_node", g6["bit_identical"], g6["speedup_all_threads"],
        "the shared-work velocity-gauge kernel bit for bit equal to the reference kernel on an exclusive node (the timing is "
        "documented)",
        f"bit identical at l_max {g6['l_max']} and {g6['n_radial']} radial points; its speed against the reference kernel "
        f"{g6['speedup_1_thread']:.3f} on one thread and {g6['speedup_all_threads']:.3f} on {g6['cores']}: on this node it is not "
        "faster")
    # ------------------------------------------------------------------------------------------- many electrons
    x = d["f2_1"]
    sq = x["sequence_window_db"]
    en = x["enhancement"]
    add("tdcis_xenon_hhg", "e_cut_partners_within_1db", x["partner_within_1db"], max(abs(x["partner_window_db"]), abs(x["partner_range_db"])),
        "xenon's strong-field TDCIS in the pulse of Pabst and Santra (1.69 um, 1.7e14 W/cm^2; holes 4d, 5s, 5p; l_max 120): the "
        "velocity-form yields over 90-110 eV and 60-125 eV within 1 dB between the energy cutoffs 25 and 30 hartree",
        f"{x['partner_window_db']:+.3f} dB over 90-110 eV and {x['partner_range_db']:+.3f} dB over 60-125 eV; the 90-110 eV yield "
        "against the cutoff 30: " + ", ".join(f"{sq[k]:+.2f} dB at {k.rsplit('ecut', 1)[1]}" for k in sorted(sq) if sq[k] != 0.0)
        + f"; the full against the intrachannel yield over 60-125 eV at the cutoff 30: {en['xe1690_ecut30']['window_ratio']:.2f} at "
          f"1.69 um and {en['xe2200_ecut30']['window_ratio']:.2f} at 2.2 um (largest 5 eV bin {en['xe1690_ecut30']['max_bin_ratio']:.2f} "
          f"and {en['xe2200_ecut30']['max_bin_ratio']:.2f})")
    add("tdcis_xenon_hhg", "runs_at_2p2_um_below_saturation", x["below_saturation_2p2_um"], x["ground_final_2p2_um"],
        "at 2.2 um and 1.0e14 W/cm^2 the ground state at the end at least 0.5 in the full and the intrachannel run (below "
        "saturation)",
        f"{x['ground_final']['xe2200_full_ecut30']:.4f} (full) and {x['ground_final']['xe2200_intra_ecut30']:.4f} (intrachannel); at "
        f"1.69 um and 1.7e14 W/cm^2 the ground state ends at {x['ground_final']['xe1690_full_ecut30']:.3f}")
    e30, e15, e22 = en["xe1690_ecut30"], en["xe1690_ecut15"], en["xe2200_ecut30"]
    add("tdcis_xenon_hhg", "enhancement_within_half_a_decade_at_the_cutoff_30", x["enhancement_within_half_a_decade"],
        e30["decades_from_the_published_order"],
        "the largest 5 eV bin ratio full over intra over 60-125 eV within half a decade of the published order of magnitude (10) "
        "and the 60-125 eV ratio above 1 (Pabst and Santra 2013), at the energy cutoff 30 hartree",
        f"1.69 um, velocity form: largest bin ratio {e30['max_bin_ratio']:.2f} at {e30['max_bin_ev']:g} eV, 60-125 eV ratio "
        f"{e30['window_ratio']:.2f} (at the cutoff 15: {e15['max_bin_ratio']:.2f} and {e15['window_ratio']:.2f}); below saturation at "
        f"2.2 um: {e22['max_bin_ratio']:.2f} at {e22['max_bin_ev']:g} eV and {e22['window_ratio']:.2f}; the enhancement falls as the "
        "cutoff converges")
    y = d["f2_2"]
    add("tdcis_xenon_hhg", "rmt_and_tdcis_within_3db_with_converged_partners", y["within"] and y["partners_converged"], y["rms_db"],
        "the rms over 5 eV bins in 30-150 eV of the dB difference of RMT's and TDCIS's length-form harmonic yields after the "
        "mean at most 3 dB (TDCIS at the energy cutoff 30 hartree), counted when each code's partners move its bins by at most 1 dB",
        f"{y['rms_db']:.2f} dB after a mean of {y['mean_db']:+.1f} dB; RMT's partners move its bins by {y['rmt_partners_db']['dt_half']:.3f} dB "
        f"(half the time step) and {y['rmt_partners_db']['dr_half']:.3f} dB (half the outer radial spacing), TDCIS's cutoff partner "
        f"(25 hartree) by {y['tdcis_partner_db']:.2f} dB over these bins")
    k3 = d["f2_3"]
    add("records_at_scale", "krypton_coherence_converged_in_the_energy_cutoff", k3["converged_in_e_cut"], abs(k3["dg_e_cut"]),
        "krypton's ionic coherence by TDCIS at 1.5e14 W/cm^2: the degree of coherence within 0.01 and the population ratio "
        "within 5 % between the energy cutoffs 4 and 6 hartree",
        f"at l_max {k3['e_cut_pair_l_max']}: the degree of coherence changes by {k3['dg_e_cut']:+.1e} and the ratio by "
        f"{100 * k3['dratio_e_cut']:+.3f} %")
    add("records_at_scale", "krypton_coherence_converged_in_l_max", k3["converged_in_l_max"], abs(k3["dg_l_max"]),
        "krypton's ionic coherence by TDCIS at 1.5e14 W/cm^2 (energy cutoff 6 hartree): the degree of coherence within 0.01 and "
        "the population ratio within 5 % between l_max 14 and 18",
        f"the degree of coherence {k3['g']['l14_e6']:.4f} at l_max 14 and {k3['g']['l18_e6']:.4f} at 18 ({k3['dg_l_max']:+.4f}); the "
        f"ratio changes by {100 * k3['dratio_l_max']:+.1f} %; the focal average over {k3['focal_points']} intensities {k3['g_focal']:.3f} "
        f"(measured {k3['measured']:.2f})")
    k4 = d["f2_4"]
    add("records_at_scale", "argon_bell_value_converged_in_l_max", k4["converged"], k4["ionization_change"],
        "argon's Bell test by circular-field TDCIS: the largest CHSH value within 0.05 and the ionization within 10 % between "
        "l_max 12 and 14",
        f"the CHSH value {k4['chsh']['12']:.4f} and {k4['chsh']['14']:.4f} (a change of {k4['chsh_change']:.4f}: converged); the "
        f"ionized fraction {k4['ionized']['12']:.2e} and {k4['ionized']['14']:.2e} (a change of {100 * k4['ionization_change']:.1f} %)")
    k5 = d["f2_5"]
    add("molecular_channels_against_trecx", "he_converged_in_l_max_20_24", k5["converged"], k5["yield_rel"],
        "helium's channels from l_max 20 to 24: the yield within 2 % and the harmonics H3-H13 within 0.1 dB rms",
        f"yield {100 * k5['yield_rel']:.2f} %, H3-H13 {k5['hhg_rms_db']:.3f} dB")
    k6 = d["f2_6"]
    nh = k6["norm_history"]
    add("tdcasscf_ladder", "norm_at_most_1_with_the_norm_balance", k6["norm_at_most_one"], k6["largest_norm_minus_1"],
        "the norm of every TD-CASSCF run at most 1 + 1e-12 with the norm balance (helium in the pulse of the channel comparison: "
        "CAS(2,2), CAS(2,5) at two time steps, CAS(2,9))",
        "the largest norm 1 " + _f(k6["largest_norm_minus_1"], "%+.1e") + " over the four runs")
    add("tdcasscf_ladder", "cas_2_5_converged_in_the_step", k6["step_converged"], k6["dt_rel_dev"],
        "the dipole of CAS(2,5) within 1e-3 between the two time steps",
        f"{k6['dt_rel_dev']:.1e}")
    r9, r5 = k6["records"]["casscf_n9_s10"], k6["records"]["casscf_n5_s10"]
    add("tdcasscf_ladder", "ladder_converged_1db_with_cas_2_9", k6["ladder_converged"] and k6["ladder_runs_accepted"], k6["ladder_rms_db"],
        "CAS(2,5) against CAS(2,9) within 1 dB rms at H3-H13, with both runs accepted (no step leaves the orbitals' "
        "orthonormality by more than 1e-3, the bound at which TDCASSCF.propagate stops a run)",
        f"the CAS(2,9) run is not accepted: its steps leave orthonormality by up to {r9['largest_defect']:.1e}, by more than 1e-3 "
        f"from t = {r9['defect_passes_1e-3_at']:.1f} a.u. on (CAS(2,5): {r5['largest_defect']:.1e}), and it ends with the norm "
        f"{nh['casscf_n9_s10']['end']:.3f} (CAS(2,5): {nh['casscf_n5_s10']['end']:.5f}). The step of these runs, on every "
        f"eigenmode of the grid, is unstable for a natural orbital as weakly occupied as CAS(2,9)'s "
        f"({r9['occupations_at_the_start'][-1]:.1e}; CAS(2,5): {r5['occupations_at_the_start'][-1]:.1e}); since 3.2.0 a step "
        "keeps the modes it resolves (manybody.tdcasscf, Stability). The spectra of the two runs differ by "
        f"{k6['ladder_rms_db']:.2f} dB, which says nothing about the ladder: the comparison is repeated with runs that are "
        "accepted (tdcasscf_ladder/cas_2_5_against_cas_2_9_within_1db, the ladder and ground-state runs of 2026-12-13)")
    k7 = d["f2_7"]
    sf = k7["sequence_fs"]
    add("silane_vibronic_coherence", "beat_in_the_measured_bracket_at_aug_cc_pvqz", k7["in_the_bracket"], k7["beat_fs"],
        "the B-C gap of SiH4 at the equilibrium (EOM-CCSD, aug-cc-pVQZ) gives a beat within the measured 1.31-1.39 fs "
        "(Matselyukh et al. 2022)",
        f"{sf['aug-cc-pvdz']:.3f}, {sf['aug-cc-pvtz']:.3f} and {sf['aug-cc-pvqz']:.3f} fs in aug-cc-pVDZ, aug-cc-pVTZ and aug-cc-pVQZ: "
        "the vertical beat leaves the bracket as the basis grows")
    k8 = d["f2_8"]
    fc = k8["full_coherence"]
    add("silane_vibronic_coherence", "degenerate_modes_converged_at_bond_64", k8["converged"], k8["bond_dev_48_64"],
        "SiH4's eight degenerate modes together as one matrix product state (two-site TDVP, 0-80 fs): the coherence of the "
        "degenerate modes within 2e-2 between bond dimensions 48 and 64",
        f"{k8['bond_dev_48_64']:.4f}; the discarded weight " + ", ".join(f"{k8['discarded'][b_]:.3f} at {b_}" for b_ in ("32", "48", "64"))
        + f"; with these modes the full coherence falls by {fc['decoherence_fs']:.1f} fs and revives at {fc['revival_fs']:.1f} fs "
          f"(measured: {fc['measured']['decoherence_fs']:.0f} fs and {fc['measured']['revival_fs'][0]:.0f}-{fc['measured']['revival_fs'][1]:.0f} fs)")
    k9 = d["f2_9"]
    sd = k9["star_dev"]
    add("records_at_scale", "chain_matches_the_star_at_cutoff_6", k9["matches"], k9["at_cutoff_6"],
        "the chain of three harmonic modes against the star in the original modes: the photon numbers within 1e-4 at the Fock "
        "cutoff 6, the difference falling from cutoff to cutoff",
        "the largest difference " + ", ".join(f"{sd[k]:.1e} at {k}" for k in sorted(sd, key=int)))
    k10 = d["f2_10"]
    add("records_at_scale", "squeezed_driver_plateau_converged_in_the_step", k10["step_converged"], max(k10["step_rms_decades"]),
        "the squeezed driver at the settings of de la Pena et al. (nine cycles, alpha_0 = 10.46, a 120 a.u. box), the exact "
        "single-mode engine: the H13-H29 yields within 0.1 decade rms between the time steps 0.05 and 0.025",
        " and ".join(f"{v:.4f}" for v in k10["step_rms_decades"]) + " decade for the coherent state and for the reference's s = 0.2")
    by = k10["by_reference_s"]
    bo = by["5"]["by_order"]
    add("records_at_scale", "phase_squeezing_lowers_the_plateau", k10["falls"], k10["plateau_ratio"],
        "at those settings the plateau's geometric-mean yield ratio (H13-H29) between the reference's s = 5 and the coherent "
        "state below 0.9 with the fundamental within 5 % (the suppression de la Pena et al. report for s > 1), s in the "
        "assignment of the reference's Eq. (9): the variance of the phase quadrature over the coherent state's",
        f"the ratio is {k10['plateau_ratio']:.3f} ({min(bo.values()):.3f} to {max(bo.values()):.2f} over the orders) with the "
        f"fundamental at {k10['fundamental_ratio']:.4f}; at s = 0.2 the plateau rises by {by['0.2']['plateau_ratio']:.2f} and at "
        f"s = 0.04 by {by['0.04']['plateau_ratio']:.2f}, as the reference reports for s < 1 (2,000 Ehrenfest trajectories at "
        f"s = 0.2: {k10['ehrenfest_ratio_at_reference_s_0p2']:.2f}). The reference's text names s > 1 phase squeezing, the narrow "
        f"phase quadrature; with that assignment the ratio at s = 5 is {k10['plateau_ratio_as_the_runs_scored_it']:.2f} and the "
        "reported results are not reproduced (record delapena2025qed)")
    # ----------------------------------------------------------------------------- propagation, routes, codes
    u = d["f3_1"]
    add("uppe_against_luna", "envelope_cell_against_luna_at_rtol_1e11", u["consistent"], u["largest"]["I"],
        "the three cases of the envelope cell: Luna.jl's runs at the relative tolerances 1e-11 and 1e-12 within a quarter of "
        "each tolerance of one another, and the library's UPPE within 2e-4 (peak intensity), 2e-5 (energy) and 0.2 dB (exit "
        "spectrum) of the 1e-11 run",
        f"the library against Luna.jl at 1e-11: at most {u['largest']['I']:.1e} (peak intensity), {u['largest']['U']:.1e} (energy) and "
        f"{u['largest']['S_db']:.1e} dB (exit spectrum) over the cases " + ", ".join(sorted(u["cases"])))
    r = d["f4_1"]
    cs = r["cases"]
    order = sorted(cs, key=lambda k: cs[k]["photons"])
    add("qed_expansion_routes", "box_converged_between_240_and_480", r["box_converged"], r["box_change_largest"],
        "the exact single-mode amplitudes and the routes P, W16 and Q16 at H3-H9 within 2 % between the boxes of 240 and 480 a.u. "
        "(196, 400 and 784 photons)",
        "the largest change " + ", ".join(f"{cs[k]['box_change_largest']:.3f} at {cs[k]['photons']} photons (exact: "
                                          f"{cs[k]['box_change']['exact']:.3f})" for k in order))
    add("qed_expansion_routes", "routes_at_h3_h5_in_the_480_box", r["routes_at_h3_h5"], r["h3_h5_largest"],
        "in the box of 480 a.u. every route (P, W16, Q16) within 5 % of the exact solution at H3 and H5 (196, 400 and 784 photons)",
        "the largest deviation " + ", ".join(f"{cs[k]['h3_h5_largest']:.3f} at {cs[k]['photons']} photons" for k in order))
    add("qed_expansion_routes", "a_route_at_h7_h9_in_the_480_box", r["a_route_at_h7_h9"], r["h7_h9_best_largest"],
        "in the box of 480 a.u. the best of P, W16 and Q16 within 10 % of the exact solution at H7 and H9 (196, 400 and 784 photons)",
        "the best route misses by " + ", ".join(f"{cs[k]['h7_h9_best']:.3f} at {cs[k]['photons']} photons" for k in order))
    t = d["f5_1"]
    at = t["atoms"]
    add("tddft_lines", "six_lines_ran_and_read_back", t["lines_ran"], float(t["ran"]),
        "the six TDDFT lines (Octopus: Ne and Ar, kick and pulse; SALMON: Ne and Ar, kick) run from the runner's inputs and "
        "their dipoles are read back",
        f"{t['ran']} of {len(t['lines'])} ran (Octopus {t['octopus']}, SALMON {t['salmon']}), with three settings supplied by the "
        "environment of the run: " + "; ".join(t["environment_settings"]) + " (the runner writes the first two and the reader accepts the third)")
    ac = t["acceptance"]

    def _salmon(k):
        a = ac[k]
        g, e = a["salmon_ground_state"], a["salmon_energy"]
        return (f"{k}: SALMON's outer p level {g['p']:.4f} hartree (Octopus {a['octopus_ground_state']['p']:.4f}; split by "
                f"{g['p_splitting']:.1e}), its energy drifts by {e['relative_drift']:.2g} of what the kick gave, and the two "
                f"dipoles agree to {100 * a['early_dipole_rel_rms']:.1f} % over the first two atomic units of time")
    add("tddft_lines", "octopus_and_salmon_within_10pct", t["codes_agree"] and t["octopus_accepted"] and t["salmon_accepted"],
        max(v["octopus_vs_salmon_rel_rms"] for v in at.values()),
        "the kick cross-sections of Octopus and SALMON within 10 % relative rms at 27-82 eV (neon and argon), with the runs "
        "accepted: the ground state's outer p shell degenerate within 1e-4 hartree, the two codes' p levels within 5e-3 "
        "hartree, the energy conserved after the kick within 1 % of what the kick gave "
        "(benchmarks.independent.runners.compare_kicks)",
        "SALMON's runs are not accepted (Octopus's are): " + "; ".join(_salmon(k) for k in sorted(ac, reverse=True))
        + ". The cross-sections of these runs differ by a relative rms of "
        + " and ".join(f"{v['octopus_vs_salmon_rel_rms']:.0f} ({k})" for k, v in sorted(at.items(), reverse=True))
        + ", which compares a ground state that is not the pseudopotential's and a propagation that gains energy with "
          "Octopus: the ground states are repeated at four grid spacings "
          "(tddft_lines/octopus_and_salmon_p_levels_within_5_millihartree, the ladder and ground-state runs of 2026-12-13). "
          "Octopus against TDCIS: "
        + " and ".join(f"{v['octopus_vs_tdcis_rms_db']:.2f} dB ({k})" for k, v in sorted(at.items(), reverse=True))
        + ", documented as the difference of the exchange-correlation treatment")
    L = d["f6_1"]
    n = L["counts"]
    add("reproduction_at_scale", "level_2_reproduces_on_the_cluster_with_3_1_3", L["reproduces"], float(n.get("differs", 0)),
        "level 2 of the reproduction with ultrafastq 3.1.3 on one node: every rule reproduced (the skipped JAX rules aside)",
        f"{L['rules']} rules: {n.get('reproduced', 0)} reproduced, {n.get('differs', 0)} differ, {n.get('skipped (needs jax)', 0)} "
        f"skipped (JAX), none failed ({L['seconds'] / 3600:.1f} h with {L['jobs']} jobs on one node); the rules that differ by the "
        "kind of their differences: " + "; ".join(f"{c} ({', '.join(ns)})" for c, ns in L["by_cause"].items())
        + _on_the_release_machine(L.get("release_machine")))
    return out


def _on_the_release_machine(rm) -> str:
    """The rules that differed on the cluster, run again on the release machine (analysis.py, f6_1, by cause)."""
    if not rm:
        return ""
    c = rm["by_cause"]
    what = (("older", "because their stored outputs were older than the code (the rerun here gives the cluster's values; this "
                      "release stores the regenerated outputs)"),
            ("corrected", "because a fault of the library made them depend on the machine (the eigendecomposition response of "
                          "TDCIS, the characters of degenerate states; corrected)"),
            ("texts", "because of texts and package versions that the rules now write or ignore"),
            ("round_off", "because the round-off of the machine moves quantities that amplify it, or ends at thresholds, "
                          "beyond the rule's tolerance"),
            ("suite", "because it reads the others' outputs (the stored suite)"))
    parts = [f"{len(c[k])} {text} ({', '.join(c[k])})" for k, text in what if c.get(k)]
    return f". Run again on the release machine (ultrafastq {rm['library']}): " + "; ".join(parts)


def _m(kind, source):
    return dict(kind=kind, parameter_source=source)


META = {
    ("tdse3d_clamp_factor", "strong_node_at_2p5e15_certified_in_l_max_and_the_step"): _m("signature", _STATED + "0.1 order (the certificate policy's tolerance; " + RUNS + ")"),
    ("photoelectron_plateau_3d", "end_at_1p4_isat_converged_in_the_surface"): _m("signature", _STATED + "0.1 decade and 3 % (" + RUNS + ")"),
    ("photoelectron_plateau_3d", "median_converged_in_the_field_free_time"): _m("signature", _STATED + "0.1 decade (" + RUNS + ")"),
    ("photoelectron_plateau_3d", "end_at_2p8_isat_on_the_grid_of_the_largest_surfaces"): _m("signature", _STATED + "an end on the grid (" + RUNS + ")"),
    ("photoelectron_plateau_3d", "single_shot_growth_within_the_model_term_at_the_partners"): _m("signature", "the model term of the photoelectron predictions' budget: 6 % (" + RUNS + ")"),
    ("tdse3d_against_qprop", "codes_within_1db_at_half_the_radial_step"): _m("reference", "external reference: Qprop 3.2 at half the radial step, run on the cluster; " + _STATED + "1 dB"),
    ("clamp_factor_estimators", "stratified_and_qmc_importance_reach_half_an_order_at_128"): _m("signature", _STATED + "0.5 order at 128 waveforms (" + RUNS + ")"),
    ("reproduction_at_scale", "gpu_batch_matches_the_compiled_batch"): _m("reproduction", _STATED + "1e-12 and 1e-11 (one GPU of the cluster)"),
    ("reproduction_at_scale", "velocity_kernels_bit_identical_on_a_node"): _m("reproduction", _STATED + "bit for bit (an exclusive node of the cluster)"),
    ("tdcis_xenon_hhg", "e_cut_partners_within_1db"): _m("signature", _STATED + "1 dB (" + RUNS + ")"),
    ("tdcis_xenon_hhg", "runs_at_2p2_um_below_saturation"): _m("signature", _STATED + "at least half the ground state (" + RUNS + ")"),
    ("tdcis_xenon_hhg", "enhancement_within_half_a_decade_at_the_cutoff_30"): _m("reference", "half a decade of the published order of magnitude (Pabst and Santra, Phys. Rev. Lett. 111, 233005 (2013)), the criterion of the earlier runs at the converged cutoff (" + RUNS + ")"),
    ("tdcis_xenon_hhg", "rmt_and_tdcis_within_3db_with_converged_partners"): _m("reference", "external reference: RMT with partners in its time step and outer radial spacing, run on the cluster; " + _STATED + "3 dB with partners within 1 dB"),
    ("records_at_scale", "krypton_coherence_converged_in_the_energy_cutoff"): _m("signature", _STATED + "0.01 and 5 % (" + RUNS + ")"),
    ("records_at_scale", "krypton_coherence_converged_in_l_max"): _m("signature", _STATED + "0.01 and 5 % (" + RUNS + ")"),
    ("records_at_scale", "argon_bell_value_converged_in_l_max"): _m("signature", _STATED + "0.05 and 10 % (" + RUNS + ")"),
    ("molecular_channels_against_trecx", "he_converged_in_l_max_20_24"): _m("signature", _STATED + "2 % and 0.1 dB (" + RUNS + ")"),
    ("tdcasscf_ladder", "norm_at_most_1_with_the_norm_balance"): _m("analytic", _STATED + "1 + 1e-12: unitarity with an absorber (" + RUNS + ")"),
    ("tdcasscf_ladder", "cas_2_5_converged_in_the_step"): _m("signature", _STATED + "1e-3 (" + RUNS + ")"),
    ("tdcasscf_ladder", "ladder_converged_1db_with_cas_2_9"): _m("signature", _STATED + "1 dB; the acceptance of a run (1e-3) is the bound of TDCASSCF.propagate, introduced after the runs (" + RUNS + ")"),
    ("silane_vibronic_coherence", "beat_in_the_measured_bracket_at_aug_cc_pvqz"): _m("reference", "Matselyukh et al., Nat. Phys. 18, 1206 (2022): 1.31-1.39 fs; EOM-CCSD (PySCF) on the cluster"),
    ("silane_vibronic_coherence", "degenerate_modes_converged_at_bond_64"): _m("signature", _STATED + "2e-2 (" + RUNS + ")"),
    ("records_at_scale", "chain_matches_the_star_at_cutoff_6"): _m("analytic", _STATED + "1e-4 at the cutoff 6: the chain is a unitary change of the modes (" + RUNS + ")"),
    ("records_at_scale", "squeezed_driver_plateau_converged_in_the_step"): _m("signature", _STATED + "0.1 decade (" + RUNS + ")"),
    ("records_at_scale", "phase_squeezing_lowers_the_plateau"): _m("reference", _STATED + "a ratio below 0.9; de la Pena et al. (2025), at the reference's settings; the assignment of the reference's s (its Eq. (9), not its text) was chosen after the runs"),
    ("uppe_against_luna", "envelope_cell_against_luna_at_rtol_1e11"): _m("reference", "external reference: Luna.jl at relative tolerances of 1e-11 and 1e-12, run on the cluster; " + _STATED + "2e-4, 2e-5 and 0.2 dB"),
    ("qed_expansion_routes", "box_converged_between_240_and_480"): _m("signature", _STATED + "2 % (" + RUNS + ")"),
    ("qed_expansion_routes", "routes_at_h3_h5_in_the_480_box"): _m("signature", _STATED + "5 % (" + RUNS + ")"),
    ("qed_expansion_routes", "a_route_at_h7_h9_in_the_480_box"): _m("signature", _STATED + "10 % (" + RUNS + ")"),
    ("tddft_lines", "six_lines_ran_and_read_back"): _m("reproduction", _STATED + "every line runs; Octopus 15.1 and SALMON 2.2.2 on the cluster"),
    ("tddft_lines", "octopus_and_salmon_within_10pct"): _m("reference", "external references: Octopus 15.1 and SALMON 2.2.2, run on the cluster; " + _STATED + "10 %; the acceptance of a run (1e-4 and 5e-3 hartree, 1 %) was stated after the runs"),
    ("reproduction_at_scale", "level_2_reproduces_on_the_cluster_with_3_1_3"): _m("reproduction", "level 2 of the reproduction on the cluster (" + RUNS + ")"),
}
