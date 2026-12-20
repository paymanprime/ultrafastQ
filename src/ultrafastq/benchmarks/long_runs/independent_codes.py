# SPDX-License-Identifier: MIT
"""The checks of the long runs returned on 2026-11-03 (ultrafastq 2.25.0): tRecX, Octopus and SALMON, the
photon-momentum share, TDCASSCF, the emulators, the matrix-product source, Maxwell-Bloch gain, silane's excited states.

They read the packaged analysis ``benchmarks/data/long_runs/2026-11-03_independent_codes.json``, which
``docs/long_runs/2026-11-03_independent_codes/analysis.py`` computes from the returned data; the specification is
``docs/long_runs/2026-11-03_independent_codes/specification.md``. The checks go to the topic records
``emulators_at_scale``, ``maxwell_bloch_gain``, ``molecular_channels_against_trecx``, ``mps_bond_dimension``,
``photon_momentum_share``, ``silane_vibronic_coherence``, ``tdcasscf_ladder``, ``tdcis_xenon_hhg``, ``tddft_lines``."""
from __future__ import annotations

from ..validation import ValidationResult
from ._common import analysis
from ._common import fmt as _f

__all__ = ["checks", "META"]

PC = "the library's own runs (ultrafastq 2.25.0, the independent-code runs)"
_TRECX = ("external reference: tRecX (github.com/tRecX-project/tRecX, fd6da40) run by the operator on its one-dimensional "
          "tutorial system with the library's haCC pulse (the pulse check), its Laser file read by "
          "external_outputs.trecx_laser_field, stored outputs, no library computation of the dynamics")
_STATED = "stated before the runs: "


def checks() -> list:
    out = []
    d = analysis("2026-11-03_independent_codes")
    if not d:
        return out

    def add(record, name, passed, value, criterion, detail):
        out.append(ValidationResult(record, name, bool(passed), float(value), criterion, detail=detail))

    # ------------------------------------------------------------------------------------------------------
    a = d["pc1"]
    sy = a["systems"]
    norms = [r["norm_max"] for s in sy.values() for r in s["runs"].values()]
    add("molecular_channels_against_trecx", "library_runs_sound", a["checks"]["library_norms_at_most_1"], max(norms) - 1.0,
        "the eight runs of the library's molecular channels keep the norm at most 1 (round-off allowed: 1e-12)",
        "He at l_max 4 and 8, N2 and CO at 12, 16 and 20: the largest norm 1 " + _f(max(norms) - 1.0, "%+.1e"))
    cv = {s: sy[s]["convergence"] for s in sy}
    add("molecular_channels_against_trecx", "n2_co_converged_in_l_max", a["checks"]["n2_co_converged"], max(cv[s]["yield_rel"] for s in ("N2", "CO")),
        "N2 and CO from l_max 16 to 20: the yield within 2 % and the harmonics H3-H9 within 0.1 dB rms (chosen with the re-analysis, "
        "the specification states the convergence without a tolerance)",
        "; ".join(f"{s}: yield {100 * cv[s]['yield_rel']:.2f} %, H3-H9 {cv[s]['hhg_rms_db']:.3f} dB" for s in ("N2", "CO")))
    add("molecular_channels_against_trecx", "he_converged_in_l_max", a["checks"]["he_converged"], cv["He"]["yield_rel"],
        "helium from l_max 4 to 8: the yield within 2 % and the harmonics H3-H13 within 0.1 dB rms (the same rule)",
        f"yield {100 * cv['He']['yield_rel']:.0f} %, H3-H13 {cv['He']['hhg_rms_db']:.1f} dB: helium at the l_max 4 and 8 is not "
        "converged, so C16's helium needs larger l_max on the library's side too")
    rb = a["trecx"]["laser_read_back"]
    add("molecular_channels_against_trecx", "trecx_field_read_back", rb["E_rel_max_dev"] <= 1e-6, rb["E_rel_max_dev"],
        "tRecX's field read from its Laser file (external_outputs.trecx_laser_field: E = -Field[0]) within 1e-6 of the library's "
        "E = -dA/dt of the haCC pulse (chosen with the re-analysis)",
        f"A within {rb['A_rel_max_dev']:.1e} and E within {rb['E_rel_max_dev']:.1e} of the library's pulse over {rb['rows']} rows; "
        f"the raw Field[0] column against the library's E: {rb['raw_field_column_rel_max_dev']:.4f} (tRecX writes +dA/dt, and to "
        "Laser, not expec: the bundle's reader would have failed check_fields_agree by a factor 2)")
    add("molecular_channels_against_trecx", "channels_against_trecx", False, 0.0,
        "Helium's yield within 10 % and its harmonics H3-H13 within 3 dB rms of tRecX's haCC in the same pulse (the fields "
        "within 1 %), N2 and CO documented",
        "tRecX (fd6da40, built on the cluster) did not run: haCC's ionic and neutral states come from COLUMBUS data that are not "
        "public for He, N2 and CO and are requested from the developers (DATA_REQUEST.md), whose host the cluster cannot reach; "
        "the comparison is listed as unavailable")
    # ------------------------------------------------------------------------------------------------------
    b = d["pc2"]
    td = b["tddft"]
    add("tddft_lines", "tddft_lines_ran", b["checks"]["tddft_lines_ran"], float(td["ran"]),
        "The six TDDFT lines (Octopus: Ne and Ar, kick and pulse; SALMON: Ne and Ar, kick) ran with the library's inputs",
        f"{td['ran']} of {len(td['lines'])} ran: Octopus 15.1 stopped on the obsolete 'Units' variable; SALMON 2.2.2 on a box of "
        "2 x 20 bohr that is no whole number of 0.3-bohr steps, and its nelec was Z for pseudopotentials of eight valence electrons "
        "(the runners as they ran); the lines ran in the convergence-partner runs (six_lines_ran_and_read_back)")
    n27 = td["release_2_27_inputs"]
    add("tddft_lines", "runner_inputs_valid", b["checks"]["inputs_corrected"], float(n27["salmon_nelec"]),
        "the runners' inputs for the same cases hold none of the three settings the codes rejected",
        f"Octopus without 'Units'; SALMON al = {n27['salmon_al']:.1f} bohr = {n27['salmon_n']} x 0.3 and nelec = {n27['salmon_nelec']} "
        "(the pseudopotential's zion); the inputs that ran held 'Units = atomic', al = 40 and nelec = 10")
    # ------------------------------------------------------------------------------------------------------
    c = d["pc3"]
    rows = c["rows"]

    def row(I, lam, L, M=1):
        return next(r for r in rows if abs(r["intensity"] / I - 1) < 1e-6 and r["wavelength"] == lam and r["l_max"] == L and r["m_max"] == M)
    r80 = row(1e14, 800, 80)
    add("photon_momentum_share", "momentum_balance_1pct", c["checks"]["momentum_balance_1pct"], abs(r80["momentum_defect"]),
        "<p_x>_free + P_atom = W/c within 1 % at l_max 80 (hydrogen, 800 nm, 1e14 W/cm^2, the photoelectrons kept on the box of "
        "1,000 a.u.)", f"defect {100 * r80['momentum_defect']:+.2f} % (l_max 40: {100 * row(1e14, 800, 40)['momentum_defect']:+.1f} %, "
        f"60: {100 * row(1e14, 800, 60)['momentum_defect']:+.1f} %), norm {r80['norm']:.6f}")
    for I, tag in ((1e14, "1e14"), (2e14, "2e14")):
        ch = c["l_max_change"][f"{I:.0e}"]
        add("photon_momentum_share", f"l_max_converged_{tag}", c["checks"][f"l_max_converged_{I:.0e}"], ch,
            f"the extrapolated share at l_max 60 and 80 within 0.02 ({I:.0e} W/cm^2, 800 nm)",
            f"{row(I, 800, 60)['share_extrapolated']:.4f} and {row(I, 800, 80)['share_extrapolated']:.4f} (a change of {ch:.4f})")
    add("photon_momentum_share", "m_max_converged", c["checks"]["m_max_converged"], c["m_max_change"],
        "|m| <= 2 against |m| <= 1 within 0.01 in the extrapolated share (l_max 60, 1e14 W/cm^2)",
        f"{row(1e14, 800, 60, 2)['share_extrapolated']:.4f} against {row(1e14, 800, 60, 1)['share_extrapolated']:.4f}")
    ce = c["cell"]
    add("photon_momentum_share", "share_against_the_sfa", all(c["checks"].values()), ce["difference"],
        "documented (cell nondipole-3d-longitudinal): the converged 3D share against the nondipole SFA's of the same pulse, once "
        "the momentum balance and the l_max and |m| partners hold",
        f"3D {ce['share_3d']:.4f} against the SFA's {ce['share_sfa']:.3f} at 800 nm and 1e14 W/cm^2; "
        + "; ".join(f"{x['wavelength']:g} nm {x['intensity']:.1e} l_max {x['l_max']}: {x['share_3d']:.3f} (SFA {x['share_sfa']:.3f})"
                    for x in ce["by_case"] if x["l_max"] == max(y["l_max"] for y in ce["by_case"] if y["wavelength"] == x["wavelength"]
                                                                and y["intensity"] == x["intensity"]))
        + "; Chelkowski et al. (2014) 0.3, Klaiber et al. (2013) 1/3")
    # ------------------------------------------------------------------------------------------------------
    e = d["pc4"]
    ru = e["runs"]
    over = max(r["norm_max"] for r in ru.values()) - 1.0
    add("tdcasscf_ladder", "norm_at_most_1_plus_1e-5", e["checks"]["norm_at_most_1_plus_1e-5"], over,
        "the norm of every TD-CASSCF run at most 1 + 1e-5 (helium in haCC's pulse; the smoke runs of CAS(2,5) reached 1 + 2e-6)",
        "; ".join(f"{k[7:]}: 1 {r['norm_max'] - 1:+.2e}" for k, r in sorted(ru.items()))
        + ": at ten steps per 0.5 a.u. the norm rises above 1 with an absorber, so 1 - norm is no ionization yield (CAS(2,5): "
          f"{ru['casscf_n5_s10']['yield_from_norm']:+.2e} at ten steps, {ru['casscf_n5_s20']['yield_from_norm']:+.2e} at twenty)")
    add("tdcasscf_ladder", "step_converged_1e-3", e["checks"]["step_converged_1e-3"], e["dt_rel_dev"],
        "CAS(2,5)'s dipole at twenty steps within 1e-3 of its largest value at ten",
        f"{e['dt_rel_dev']:.1e}; the harmonics H3-H13 within {e['hhg_rms_db_s10_vs_s20']:.4f} dB")
    add("tdcasscf_ladder", "ladder_converged_1db", False, 0.0,
        "CAS(2,5) against CAS(2,9) within 1 dB rms at H3-H13",
        "not evaluated: CAS(2,9) ran out of time twice on one core (72 h, then the cluster's 6-day limit) and the worker had no "
        f"checkpoint; CAS(2,2) lies {e['hhg_rms_db_n2_vs_n5']:.1f} dB and CAS(2,1) (TDHF) {e['hhg_rms_db_n1_vs_n5']:.1f} dB from CAS(2,5)")
    en = [ru[k]["energy"] for k in ("casscf_n1_s10", "casscf_n2_s10", "casscf_n5_s10")]
    add("tdcasscf_ladder", "energies_descend_the_ladder", en[0] > en[1] > en[2] > e["exact_energy"], en[2] - e["exact_energy"],
        "the ground-state energies of CAS(2,1), (2,2) and (2,5) decrease along the ladder and stay above helium's exact energy "
        "(the variational principle)",
        ", ".join(f"{x:.6f}" for x in en) + f" hartree against {e['exact_energy']:.6f}")
    # ------------------------------------------------------------------------------------------------------
    f = d["pc5"]
    g = f["design64"]
    add("emulators_at_scale", "emulated_within_2sigma_64", f["checks"]["emulated_within_2sigma_64"], max(g[k]["gp_sigmas"] for k in ("ionization", "h15_25")),
        "the Gaussian-process and polynomial-chaos averages of the 64-node design within two of their standard deviations of the "
        "direct quadrature (384 nodes), for the ionization and the H15-H25 yield (the emulators' criterion)",
        "; ".join(f"{k}: GP {g[k]['gp_sigmas']:.2f} sigma ({100 * g[k]['gp_rel']:+.2f} %), PCE {g[k]['pce_sigmas']:.2f} sigma "
                  f"({100 * g[k]['pce_rel']:+.2f} %)" for k in ("ionization", "h15_25"))
        + ": the GP's H15-H25 average misses by 2.2 % while its standard deviation is 1.0 %")
    add("emulators_at_scale", "pce_within_2sigma_64", f["checks"]["pce_within_2sigma_64"], max(g[k]["pce_sigmas"] for k in ("ionization", "h15_25")),
        "the polynomial-chaos averages of the 64-node design within two standard deviations of the direct quadrature",
        ", ".join(f"{k} {g[k]['pce_sigmas']:.2f} sigma" for k in ("ionization", "h15_25")))
    add("emulators_at_scale", "designs_16_32_within_2sigma", f["checks"]["designs_16_32_within_2sigma"],
        max(f[f"design{n}"][k][f"{m}_sigmas"] for n in (16, 32) for k in ("ionization", "h15_25") for m in ("gp", "pce")),
        "documented: the 16- and 32-node designs (both emulators, both observables) within two standard deviations",
        "the largest deviation in standard deviations over the eight averages")
    lg = {n: f[f"design{n}"] for n in (16, 32, 64)}
    add("emulators_at_scale", "log_gp_within_2sigma_all", f["checks"]["log_gp_within_2sigma_all"],
        max(lg[n][k]["gp_log_sigmas"] for n in lg for k in ("ionization", "h15_25")),
        "set after the runs: the Gaussian process of the logarithm of the yields (``uq.GaussianProcess(transform="
        "'log')``, lognormal quadrature in closed form) within two of its standard deviations of the direct quadrature for "
        "all three designs and both observables (its coverage is validated on the ADK yield of the record ``emulators``)",
        f"64 nodes: H15-H25 {100 * lg[64]['h15_25']['gp_log_rel']:+.2f} % at {lg[64]['h15_25']['gp_log_sigmas']:.2f} sigma, "
        f"ionization {100 * lg[64]['ionization']['gp_log_rel']:+.2f} % at {lg[64]['ionization']['gp_log_sigmas']:.2f} sigma; the "
        f"linear GP's leave-one-out inflation is only {lg[64]['h15_25']['gp_loo_scale']:.2f} for H15-H25 (calibrated: "
        f"{lg[64]['h15_25']['gp_calibrated_sigmas']:.2f} sigma), so its 2.2 % miss is a bias of the linear model, not of its "
        "variance: the yield, positive and varying 25-fold over the inputs, is emulated in its logarithm")
    ck = f["design16"]["cokriging_ionization"]
    add("emulators_at_scale", "cokriging_within_2sigma", ck["within_2sigma"], ck["sigmas"],
        "documented: co-kriging of the 16 3D runs on 24 ADK yields within two standard deviations of the direct ionization",
        f"{ck['value'][0]:.4e} +- {ck['value'][1]:.1e} against {f['direct']['ionization']:.4e}")
    # ------------------------------------------------------------------------------------------------------
    h = d["pc6"]
    add("mps_bond_dimension", "bond_converged_1e-3", h["checks"]["bond_converged_1e-3"], h["bond_rel_dev"]["64"],
        "the total signal photons on 64 bins within 1e-3 between bond dimensions 32 and 64 (two-site TDVP to t = 0.6)",
        f"{h['bond_rel_dev']['64']:.1e} (16 bins {h['bond_rel_dev']['16']:.1e}, 32 bins {h['bond_rel_dev']['32']:.1e}); "
        + ", ".join(f"{k} bins {v:.4f} photons per bin" for k, v in sorted(h["photons_per_bin"].items(), key=lambda kv: int(kv[0]))))
    # ------------------------------------------------------------------------------------------------------
    m = d["pc7"]
    cas = m["cascade"]
    herm = {k: v for k, v in cas.items() if k.endswith("_hermitian")}
    add("maxwell_bloch_gain", "hermitian_within_4sigma", m["checks"]["hermitian_within_4sigma"], max(v["z_max"] for v in herm.values()),
        "the Hermitian noise's output flux within four standard errors of the exact cascade at every delay, 4-7 emitters "
        "(256,000 trajectories)",
        "; ".join(f"n = {v['n']}: |z| at most {v['z_max']:.0f}, photons x {v['photons_ratio']:.3f}" for _, v in sorted(herm.items(), key=lambda kv: kv[1]["n"]))
        + f"; the phenomenological noise x {1 + m['photons_overshoot']['phenomenological'][0]:.2f}-{1 + m['photons_overshoot']['phenomenological'][1]:.2f}"
        ": the stochastic equations overestimate the cascade's photons by 5-8 % from four emitters on")
    gn = m["gain"]
    bad = sorted(k for k, v in gn.items() if not v["finite"])
    add("maxwell_bloch_gain", "gain_scan_finite", m["checks"]["gain_scan_finite"], float(len(bad)),
        "the gain scan (C12's medium at 1, 4, 16 and 64 times its coupling, both noises) finite at every delay",
        "; ".join(f"{k}: depletion {v['depletion_end']:.3f}, g2 {v['g2_end']:.2f}" for k, v in sorted(gn.items()) if v["finite"])
        + "; " + ", ".join(f"{k}: NaN from tau = {gn[k]['first_nan_tau']:g}" for k in bad))
    L = m["linker"]
    pr = m["predictions"]
    for v in ("hermitian", "phenomenological"):
        add("maxwell_bloch_gain", f"gain_narrowing_{v}", pr[f"gain_narrowing_{v}"], L[f"linker_g10_{v}"]["spectrum_fwhm"],
            "prediction stated before the runs: the averaged spectrum at small-signal gain 10 narrower than the natural line "
            "(FWHM 1 in units of the core-hole decay rate)",
            f"FWHM {L[f'linker_g10_{v}']['spectrum_fwhm']:.2f} at gain 10 (5: {L[f'linker_g5_{v}']['spectrum_fwhm']:.2f}; the half "
            "maximum above the noise floor, interpolated; the merge's grid count gave "
            f"{L[f'linker_g10_{v}']['spectrum_fwhm_grid']:.2f} on a grid of {L[f'linker_g10_{v}']['frequency_step']:.2f}); the output "
            f"lasts {L[f'linker_g10_{v}']['flux_fwhm']:.2f}, so the spectrum is set by the pulse, not narrowed")
        add("maxwell_bloch_gain", f"saturation_broadening_{v}", pr[f"saturation_broadening_{v}"], L[f"linker_g40_{v}"]["spectrum_fwhm"] - L[f"linker_g20_{v}"]["spectrum_fwhm"],
            "prediction stated before the runs: the averaged spectrum at gain 40 broader than at gain 20",
            f"FWHM {L[f'linker_g20_{v}']['spectrum_fwhm']:.2f} and {L[f'linker_g40_{v}']['spectrum_fwhm']:.2f} (the merge's grid count: "
            f"{L[f'linker_g20_{v}']['spectrum_fwhm_grid']:.2f} and {L[f'linker_g40_{v}']['spectrum_fwhm_grid']:.2f}); the output "
            f"shortens from {L[f'linker_g20_{v}']['flux_fwhm']:.2f} to {L[f'linker_g40_{v}']['flux_fwhm']:.2f} (time-bandwidth "
            f"{L[f'linker_g20_{v}']['time_bandwidth']:.1f} and {L[f'linker_g40_{v}']['time_bandwidth']:.1f}): broadening beyond the "
            "pulse's own")
        add("maxwell_bloch_gain", f"output_shorter_than_pump_{v}", pr[f"output_shorter_than_pump_{v}"], L[f"linker_g40_{v}"]["flux_fwhm"],
            "prediction stated before the runs: the output at gain 40 shorter than the pump (FWHM 2)",
            f"output FWHM {L[f'linker_g40_{v}']['flux_fwhm']:.2f} at gain 40 ({L[f'linker_g40_{v}']['photons_mean']:.1f} photons per "
            "trajectory)")
    # ------------------------------------------------------------------------------------------------------
    add("tdcis_xenon_hhg", "rmt_semi_relativistic_runs", False, 0.0,
        "RMT's channel amplitudes of argon in Ruberti et al.'s circularly polarized pulse returned (at most 2,000 core-h and about "
        "six hours of set-up)",
        "not run (0 core-h): RMT's semi-relativistic inner region needs R-matrix I, whose distribution needs a password from its "
        "authors (HTTP 401; no public mirror; RMatrixII couples in LS only); the pulse's EField.inp was written")
    # ------------------------------------------------------------------------------------------------------
    s = d["pc9"]
    eo = s["eom"]
    add("silane_vibronic_coherence", "beat_in_the_measured_bracket", s["checks"]["beat_in_bracket_avdz"] or s["checks"]["beat_in_bracket_avtz"],
        eo["aug-cc-pvtz"]["beat_fs"],
        "the B-C gap of SiH4 at the equilibrium (EOM-CCSD, aug-cc-pVDZ and aug-cc-pVTZ) gives a beat within the measured "
        "1.31-1.39 fs (Matselyukh et al. 2022)",
        "; ".join(f"{bs}: B {r['B_ev']:.3f} eV, C {r['C_ev']:.3f} eV, gap {r['gap_ev']:.3f} eV, beat {r['beat_fs']:.4f} fs"
                  for bs, r in sorted(eo.items()))
        + ": the triple-zeta basis lowers C by 0.22 eV and lengthens the beat by 0.15 fs, so the basis is not converged for the "
          "Rydberg-like C state")
    add("silane_vibronic_coherence", "the_bases_bracket_the_measurement", s["checks"]["bracket_between_the_bases"],
        eo["aug-cc-pvtz"]["beat_fs"] - eo["aug-cc-pvdz"]["beat_fs"],
        "documented: the measured 1.31-1.39 fs lies between the beats of the two bases",
        f"{eo['aug-cc-pvdz']['beat_fs']:.4f} and {eo['aug-cc-pvtz']['beat_fs']:.4f} fs")
    add("silane_vibronic_coherence", "no_imaginary_frequency", s["checks"]["no_imaginary_frequency"], min(1e9, s["modes"]["t2_bend"]["freq_cm"]),
        "the RHF/aug-cc-pVDZ Hessian at the experimental geometry has no imaginary frequency",
        ", ".join(f"{k} {v['freq_cm']:.1f} cm^-1" for k, v in sorted(s["modes"].items(), key=lambda kv: kv[1]["freq_cm"])))
    add("silane_vibronic_coherence", "modes_by_symmetry", s["checks"]["modes_by_symmetry"], float(s["modes"]["a1_stretch"]["index"]),
        "each scanned mode is a component of the vibration it is named for (nuclear_motion.xy4_modes: degeneracies and order)",
        "the a1 stretch is mode 8 (2341.3 cm^-1, above the t2 stretch at 2333.2 x 3); the bundle's task list took mode 5, a "
        "t2-stretch component, and the four lines ran again with mode 8 (the authors' decision of 2026-10-29); "
        + ", ".join(f"{k}: run {v['index_run']} in {v['indices']}" for k, v in sorted(s["modes"].items())))
    mm = s["multimode"]
    add("silane_vibronic_coherence", "multimode_beat_in_bracket", s["checks"]["multimode_beat_in_bracket"], mm["beat_fs"],
        "documented: the beat of the multimode harmonic model of B and C (four modes) within the measured 1.31-1.39 fs",
        f"{mm['beat_fs']:.3f} fs")
    add("silane_vibronic_coherence", "decoherence_within_15fs", s["checks"]["decoherence_within_15fs"], mm["decoherence_fs"],
        "prediction stated before the runs: the multimode harmonic model's B-C coherence decoheres (|D| < 1/e) within 15 fs",
        f"{mm['decoherence_fs']:.1f} fs (the smallest |D| over 80 fs {mm['min_overlap']:.3f})")
    add("silane_vibronic_coherence", "revival_in_40_55fs", s["checks"]["revival_in_40_55fs"], -1.0 if mm["revival_fs"] is None else mm["revival_fs"],
        "prediction stated before the runs: a revival of the B-C coherence at 40-55 fs",
        "no revival within 80 fs" if mm["revival_fs"] is None else f"revival at {mm['revival_fs']:.1f} fs")
    return out


#: the metadata of the checks
META = {
    ("molecular_channels_against_trecx", "library_runs_sound"): dict(kind="analytic", parameter_source="probability conservation with an absorber (" + PC + ")"),
    ("molecular_channels_against_trecx", "n2_co_converged_in_l_max"): dict(kind="signature", parameter_source="chosen with the re-analysis: 2 % and 0.1 dB (" + PC + ")"),
    ("molecular_channels_against_trecx", "he_converged_in_l_max"): dict(kind="signature", parameter_source="chosen with the re-analysis: 2 % and 0.1 dB (" + PC + ")"),
    ("molecular_channels_against_trecx", "trecx_field_read_back"): dict(kind="reference", parameter_source=_TRECX),
    ("molecular_channels_against_trecx", "channels_against_trecx"): dict(kind="signature", parameter_source=_STATED + "10 % and 3 dB (docs/long_runs/2026-11-03_independent_codes/specification.md; tRecX's haCC did not run)"),
    ("tddft_lines", "tddft_lines_ran"): dict(kind="reproduction", parameter_source="the six TDDFT lines of the independent-code runs (Octopus 15.1, SALMON 2.2.2) with the runners of ultrafastq 2.25.0"),
    ("tddft_lines", "runner_inputs_valid"): dict(kind="reproduction", parameter_source="the settings Octopus 15.1 and SALMON 2.2.2 rejected on the cluster, against the runners' inputs"),
    ("photon_momentum_share", "momentum_balance_1pct"): dict(kind="analytic", parameter_source=_STATED + "1 % (docs/long_runs/2026-11-03_independent_codes/specification.md; " + PC + ")"),
    ("photon_momentum_share", "l_max_converged_1e14"): dict(kind="signature", parameter_source=_STATED + "0.02 (" + PC + ")"),
    ("photon_momentum_share", "l_max_converged_2e14"): dict(kind="signature", parameter_source=_STATED + "0.02 (" + PC + ")"),
    ("photon_momentum_share", "m_max_converged"): dict(kind="signature", parameter_source=_STATED + "0.01 (" + PC + ")"),
    ("photon_momentum_share", "share_against_the_sfa"): dict(kind="signature", parameter_source="documented, no tolerance: the 3D TDSE against the nondipole SFA (" + PC + ")"),
    ("tdcasscf_ladder", "norm_at_most_1_plus_1e-5"): dict(kind="analytic", parameter_source=_STATED + "1e-5 (docs/long_runs/2026-11-03_independent_codes/specification.md; " + PC + ")"),
    ("tdcasscf_ladder", "step_converged_1e-3"): dict(kind="signature", parameter_source=_STATED + "1e-3 (" + PC + ")"),
    ("tdcasscf_ladder", "ladder_converged_1db"): dict(kind="signature", parameter_source=_STATED + "1 dB (CAS(2,9) did not finish)"),
    ("tdcasscf_ladder", "energies_descend_the_ladder"): dict(kind="analytic", parameter_source="the variational principle against helium's exact energy (" + PC + ")"),
    ("emulators_at_scale", "emulated_within_2sigma_64"): dict(kind="signature", parameter_source=_STATED + "two standard deviations (the emulators' criterion; " + PC + ")"),
    ("emulators_at_scale", "pce_within_2sigma_64"): dict(kind="signature", parameter_source=_STATED + "two standard deviations (" + PC + ")"),
    ("emulators_at_scale", "designs_16_32_within_2sigma"): dict(kind="signature", parameter_source="documented: two standard deviations (" + PC + ")"),
    ("emulators_at_scale", "cokriging_within_2sigma"): dict(kind="signature", parameter_source="documented: two standard deviations (" + PC + ")"),
    ("emulators_at_scale", "log_gp_within_2sigma_all"): dict(kind="signature", parameter_source="set after the runs: two standard deviations, the emulators' criterion, for the log-space emulator (" + PC + ")"),
    ("mps_bond_dimension", "bond_converged_1e-3"): dict(kind="signature", parameter_source=_STATED + "1e-3 (" + PC + ")"),
    ("maxwell_bloch_gain", "hermitian_within_4sigma"): dict(kind="signature", parameter_source=_STATED + "four standard errors against the exact cascaded master equation (" + PC + ")"),
    ("maxwell_bloch_gain", "gain_scan_finite"): dict(kind="signature", parameter_source="the gain scan (" + PC + ")"),
    ("maxwell_bloch_gain", "gain_narrowing_hermitian"): dict(kind="signature", parameter_source=_STATED + "a prediction (" + PC + ")"),
    ("maxwell_bloch_gain", "gain_narrowing_phenomenological"): dict(kind="signature", parameter_source=_STATED + "a prediction (" + PC + ")"),
    ("maxwell_bloch_gain", "saturation_broadening_hermitian"): dict(kind="signature", parameter_source=_STATED + "a prediction (" + PC + ")"),
    ("maxwell_bloch_gain", "saturation_broadening_phenomenological"): dict(kind="signature", parameter_source=_STATED + "a prediction (" + PC + ")"),
    ("maxwell_bloch_gain", "output_shorter_than_pump_hermitian"): dict(kind="signature", parameter_source=_STATED + "a prediction (" + PC + ")"),
    ("maxwell_bloch_gain", "output_shorter_than_pump_phenomenological"): dict(kind="signature", parameter_source=_STATED + "a prediction (" + PC + ")"),
    ("tdcis_xenon_hhg", "rmt_semi_relativistic_runs"): dict(kind="reproduction", parameter_source="the semi-relativistic RMT runs of the independent-code runs: not run"),
    ("silane_vibronic_coherence", "beat_in_the_measured_bracket"): dict(kind="reference", parameter_source="Matselyukh et al., Nat. Phys. 18, 1206 (2022): 1.31-1.39 fs; EOM-CCSD (PySCF) on the cluster"),
    ("silane_vibronic_coherence", "the_bases_bracket_the_measurement"): dict(kind="reference", parameter_source="Matselyukh et al., Nat. Phys. 18, 1206 (2022); EOM-CCSD (PySCF) in two bases on the cluster"),
    ("silane_vibronic_coherence", "no_imaginary_frequency"): dict(kind="analytic", parameter_source="a minimum of the RHF surface (" + PC + ")"),
    ("silane_vibronic_coherence", "modes_by_symmetry"): dict(kind="analytic", parameter_source="the degeneracies of the tetrahedral group's vibrations (a1 + e + 2 t2)"),
    ("silane_vibronic_coherence", "multimode_beat_in_bracket"): dict(kind="reference", parameter_source="Matselyukh et al., Nat. Phys. 18, 1206 (2022): 1.31-1.39 fs; the multimode harmonic model"),
    ("silane_vibronic_coherence", "decoherence_within_15fs"): dict(kind="signature", parameter_source=_STATED + "a prediction after Matselyukh et al. (2022): within 15 fs"),
    ("silane_vibronic_coherence", "revival_in_40_55fs"): dict(kind="signature", parameter_source=_STATED + "a prediction after Matselyukh et al. (2022): 40-55 fs"),
}
