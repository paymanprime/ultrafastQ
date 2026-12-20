# SPDX-License-Identifier: MIT
"""The checks of the long runs returned on 2026-10-14 (ultrafastq 2.20.0): the quantitative rescattering theory against
3D harmonics, argon's plateau with the Coulomb tail, SCID-TDSE, the engine harness on a GPU.

They read the packaged analysis ``benchmarks/data/long_runs/2026-10-14_qrs_scid_gpu.json``, which
``docs/long_runs/2026-10-14_qrs_scid_gpu/analysis.py`` computes from the returned data; the specification is
``docs/long_runs/2026-10-14_qrs_scid_gpu/specification.md``. The checks go to the topic records
``photoelectron_plateau_3d``, ``qrs_against_3d``, ``reproduction_at_scale``, ``tdse3d_against_qprop``,
``tdse3d_against_scid``."""
from __future__ import annotations

from ..validation import ValidationResult
from ._common import analysis
from ._common import fmt as _f

__all__ = ["checks", "META"]

R10S = "the library's own runs (ultrafastq 2.22.0, the converged-plateau runs)"
PA = "the library's own runs (ultrafastq 2.20.0, the QRS, SCID and GPU runs; the converged-plateau runs with 2.22.0)"
_QP = ("external reference: the native 3D TDSE (ultrafastq 2.20.0 on the cluster; the converged-plateau runs with 2.22.0) "
       "against Qprop 3.2 run on the cluster with the library's driver, stored outputs, no library computation")
_SCID = ("external reference: the native 3D TDSE (ultrafastq 2.20.0 on the cluster) against SCID-TDSE (commit 4efacf32) "
         "run on the cluster, stored outputs, no library computation")


def checks() -> list:
    out = []
    d = analysis("2026-10-22_converged_plateau").get("qrs_scid_gpu", {})
    if not d:
        return out
    p1 = d["pa1"]
    fa = p1["full_a100"]
    ok = fa["krylov_relative_difference"] <= p1["limits"]["krylov"] and fa["batch_relative_difference"] <= p1["limits"]["batch"]
    out.append(ValidationResult("reproduction_at_scale", "gpu_engines_agree_with_the_cpu", bool(ok and p1["mig"]["krylov_relative_difference"] <= 1e-10),
                                float(max(fa["krylov_relative_difference"], fa["batch_relative_difference"])),
                                "the fixed Krylov step within 1e-10 and the batched 3D dipoles within 1e-9 of the node's CPU",
                                detail=f"full A100: {fa['krylov_relative_difference']:.1e} and {fa['batch_relative_difference']:.1e}; MIG "
                                       f"slice: {p1['mig']['krylov_relative_difference']:.1e} and {p1['mig']['batch_relative_difference']:.1e}; "
                                       f"speed-ups at the largest sizes {fa['speedup']['krylov_fixed_jax']:.1f} and "
                                       f"{fa['speedup']['tdse3d_batch_jax']:.1f} (MIG {p1['mig']['speedup']['krylov_fixed_jax']:.1f} and "
                                       f"{p1['mig']['speedup']['tdse3d_batch_jax']:.1f})"))
    p2 = d["pa2"]
    rows = p2["rows"]
    out.append(ValidationResult("qrs_against_3d", "qrs_within_3db_of_3d_harmonics", bool(p2["worst_db"] <= 3.0), float(p2["worst_db"]),
                                "every usable configuration within 3 dB rms (odd-harmonic peaks above threshold to N_c, after the mean)",
                                detail=f"{p2['n_usable']} usable configurations: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(p2["usable"].items()))
                                       + " dB (plain SFA " + ", ".join(f"{rows[k]['rms_db_sfa']:.1f}" for k in sorted(p2["usable"]))
                                       + "); without the first two orders above threshold and the tilt across the plateau "
                                       + _f(min(v["rms_without_first_two_and_tilt"] for v in p2["diagnostics"].values()), "%.1f") + "-"
                                       + _f(max(v["rms_without_first_two_and_tilt"] for v in p2["diagnostics"].values()), "%.1f") + " dB"))
    qp = {k: v["qprop_rms_db"] for k, v in rows.items()}
    worst = max(qp, key=qp.get)
    out.append(ValidationResult("tdse3d_against_qprop", "native_and_qprop_harmonics_within_1db", bool(max(qp.values()) <= 1.0), float(max(qp.values())),
                                "native and Qprop 3.2 within 1 dB rms in every configuration (the usable rule)",
                                detail=", ".join(f"{k} {v:.2f}" for k, v in sorted(qp.items())) + f" dB; {worst}: the native partners agree "
                                       f"within {_f(rows[worst].get('partner_lmax_rms_db'), '%.2f')} dB (l_max) and "
                                       f"{_f(rows[worst].get('partner_dt_rms_db'), '%.2f')} dB (dt), Qprop moved "
                                       "0.09 dB from l_max 120 to 150: a code-to-code difference neither explains"))
    pc = {k: v.get("partner_lmax_rms_db") for k, v in rows.items() if v.get("partner_lmax_rms_db") is not None}
    pdt = {k: v.get("partner_dt_rms_db") for k, v in rows.items() if v.get("partner_dt_rms_db") is not None}
    allp = list(pc.values()) + list(pdt.values())
    out.append(ValidationResult("tdse3d_against_qprop", "native_partners_within_1db", bool(max(allp) <= 1.0), float(max(allp)),
                                "every native partner (l_max and dt) within 1 dB rms of its base",
                                detail="l_max: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(pc.items())) + "; dt: "
                                       + ", ".join(f"{k} {v:.2f}" for k, v in sorted(pdt.items()))
                                       + " dB (He 1600 nm at 3e14 W/cm^2: l_max 312 against 250 in the converged-plateau runs; 250 against 200 gave 1.21)"))
    p3 = d["pa3"]
    c3 = p3["cell"]
    r3 = p3["rows"]
    out.append(ValidationResult("photoelectron_plateau_3d", "coulomb_tail_plateau_within_a_factor_3", bool(c3["value_log10"] <= c3["tolerance_log10"]),
                                float(10 ** c3["value_log10"]), "3D (the tail cut at 20 a.u.) over SFA x QRS within a factor 3 at 0.35, 0.5 and 0.7 x 4.25e14 W/cm^2",
                                detail="on the converged grids (the absorber 2.5 quiver amplitudes beyond the surface): "
                                       + ", ".join(f"{x} {v['cut20_over_qrs']:.2f}" for x, v in sorted(r3.items()))
                                       + " (the first grid, the absorber inside the excursion: "
                                       + ", ".join(f"{v['qrs_scid_gpu_cut20_over_qrs']:.1f}" for _, v in sorted(r3.items()))
                                       + "); the full potential " + ", ".join(f"{v['full_over_qrs']:.2f}" for _, v in sorted(r3.items()))))
    cv = p3.get("convergence_R80") or {}
    out.append(ValidationResult("photoelectron_plateau_3d", "coulomb_tail_measure_decided_by_the_surface_partner", bool(cv and all(cv.values())), float(len(cv)),
                                "the R = 80 partners of the cut at 20 a.u. move the measure by at most 20 % at 0.5 and 0.7",
                                detail="decided: the partners move it by -0.05 % and -0.63 %"))
    c10 = [v["cut10_over_qrs"] for _, v in sorted(r3.items())]
    out.append(ValidationResult("photoelectron_plateau_3d", "coulomb_tail_factor_survives_the_cut_at_10_au", bool(min(c10) > 3.0), float(min(c10)),
                                "> 3 at every intensity: the factor is not carried by the potential beyond 10 a.u.",
                                detail="cut 10 over SFA x QRS " + ", ".join(f"{v:.1f}" for v in c10) + "; full over cut 10 "
                                       + ", ".join(f"{v['full_over_cut10']:.2f}" for _, v in sorted(r3.items()))
                                       + ": the gap lies in the SFA's returning electrons, not in their last collision (QRS factor "
                                       + ", ".join(f"{v['qrs_factor']:.2f}" for _, v in sorted(r3.items())) + ")"))
    p4 = d["pa4"]
    db = max(v["native_vs_scid_rms_db"] for v in p4.values())
    dp = max(v["ground_population_relative_difference"] for v in p4.values())
    out.append(ValidationResult("tdse3d_against_scid", "native_agrees_with_scid_tdse", bool(db <= 1.0 and dp <= 0.01), float(db),
                                "within 1 dB rms over H9-N_c and 1 % in the ground-state population at 1.0-2.5e14 W/cm^2",
                                detail=", ".join(f"{k} {v['native_vs_scid_rms_db']:.3f} dB, P_ground {v['ground_population_relative_difference']:.1e}"
                                                 for k, v in sorted(p4.items()))
                                       + "; SCID-TDSE (velocity gauge, uniform grid dr 0.2) against the stored Qprop spectra within "
                                       + f"{max(v['scid_vs_stored_qprop_rms_db'] for v in p4.values()):.3f} dB"))
    cc = d["pa4_convergence"]
    out.append(ValidationResult("tdse3d_against_scid", "scid_converged", bool(cc["dt_half"]["P_ground_rel"] <= 1e-4 and cc["l_max_150"]["P_ground_rel"] <= 1e-4),
                                float(max(cc["dt_half"]["acceleration_max_rel"], cc["l_max_150"]["acceleration_max_rel"])),
                                "dt/2 and l_max 150 move SCID-TDSE's ground population by at most 1e-4 at 2.5e14 W/cm^2",
                                detail=f"dt/2: acceleration {cc['dt_half']['acceleration_max_rel']:.1e}, P_ground {cc['dt_half']['P_ground_rel']:.1e}; "
                                       f"l_max 150: acceleration {cc['l_max_150']['acceleration_max_rel']:.1e}, dipole "
                                       f"{cc['l_max_150']['dipole_max_rel']:.1e}, P_ground {cc['l_max_150']['P_ground_rel']:.1e} (a distinct "
                                       f"run: {cc['l_max_150']['wall_s']:.0f} s against {cc['l_max_150']['base_wall_s']:.0f})"))
    return out


#: the metadata of the checks
META = {
    ("reproduction_at_scale", "gpu_engines_agree_with_the_cpu"): dict(kind="reproduction", parameter_source="stated before the runs: 1e-10 and 1e-9 (" + PA + ")"),
    ("qrs_against_3d", "qrs_within_3db_of_3d_harmonics"): dict(kind="signature", parameter_source="stated before the runs: 3 dB (" + PA + ")"),
    ("tdse3d_against_qprop", "native_and_qprop_harmonics_within_1db"): dict(kind="reference", parameter_source=_QP),
    ("tdse3d_against_qprop", "native_partners_within_1db"): dict(kind="signature", parameter_source="stated before the runs: 1 dB (" + PA + ")"),
    ("photoelectron_plateau_3d", "coulomb_tail_plateau_within_a_factor_3"): dict(kind="signature", parameter_source="stated before the runs: a factor 3 (" + PA + ")"),
    ("photoelectron_plateau_3d", "coulomb_tail_measure_decided_by_the_surface_partner"): dict(kind="signature", parameter_source="stated before the runs: 20 % (" + R10S + ", S8)"),
    ("photoelectron_plateau_3d", "coulomb_tail_factor_survives_the_cut_at_10_au"): dict(kind="signature", parameter_source="stated before the runs: the cut at 10 a.u. (" + R10S + ", S8)"),
    ("tdse3d_against_scid", "native_agrees_with_scid_tdse"): dict(kind="reference", parameter_source=_SCID),
    ("tdse3d_against_scid", "scid_converged"): dict(kind="signature", parameter_source="chosen: 1e-4 in the ground population (SCID-TDSE's partners)"),
}
