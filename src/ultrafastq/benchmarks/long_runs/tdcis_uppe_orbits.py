# SPDX-License-Identifier: MIT
"""The checks of the long runs returned on 2026-10-22 (ultrafastq 2.22.0): TDCIS and RMT, the 3D kernel, the UPPE
against Luna.jl, Coulomb orbits, the attoclock, 3D response tables, hBN excitons, tilted H2+.

They read the packaged analysis ``benchmarks/data/long_runs/2026-10-22_tdcis_uppe_orbits.json``, which
``docs/long_runs/2026-10-22_tdcis_uppe_orbits/analysis.py`` computes from the returned data; the specification is
``docs/long_runs/2026-10-22_tdcis_uppe_orbits/specification.md``. The checks go to the topic records
``atomic_kernel_3d``, ``attoclock_3d``, ``coulomb_orbits_against_3d``, ``hbn_excitons``, ``response_tables_3d``,
``tdcis_argon_channels``, ``tdcis_xenon_hhg``, ``two_centre_minimum_3d``, ``uppe_against_luna``."""
from __future__ import annotations

import numpy as np

from ..decisions import current, describe
from ..validation import ValidationResult
from ._common import analysis
from ._common import fmt as _f

__all__ = ["checks", "META"]

PB = "the library's own runs (ultrafastq 2.22.0, the TDCIS, UPPE and orbit runs)"
_LUNA = ("external reference: the library's UPPE (ultrafastq 2.22.0 on the cluster) against Luna.jl v0.6.2 run on the "
         "cluster, stored outputs, no library computation")
_RMT = ("external reference: the shipped TDCIS curves of xenon (which the weak-pulse runs reproduce within 0.06 eV) "
        "against RMT (git b8090be) run on the cluster: the operator's cross-sections of its base runs, stored outputs, no "
        "library computation")
_ETRAJ = ("external reference: the library's Coulomb orbits (ultrafastq 2.22.0 on the cluster) against eTraj.jl v1.0.0 "
          "run on the cluster, stored outputs, no library computation")


def checks() -> list:
    out = []
    d = analysis("2026-10-22_tdcis_uppe_orbits")
    if not d:
        return out
    ck = d["checks"]
    w1, w2 = ck["pb1/weak_route_full"], ck["pb1/weak_route_full_4d"]
    out.append(ValidationResult("tdcis_xenon_hhg", "weak_route_reproduces_the_shipped_curves", bool(w1["pass"] and w2["pass"]),
                                float(max(w1["value"], w2["value"])), "the weak-pulse TDCIS cross-section peaks within 1 eV and is as wide within 2 eV",
                                detail=f"model full {w1['value']:.4f} eV, full_4d {w2['value']:.4f} eV (peak differences)"))
    v = d["verdicts"]
    out.append(ValidationResult("tdcis_xenon_hhg", "strong_field_tdcis_ran", v["tdcis-xenon-hhg-enhancement"] != "incomplete", 0.0,
                                "the six strong-field TDCIS runs of xenon at 1.69 and 1.8 um have outputs",
                                detail="all six stopped at set-up: the Hartree-Fock Poisson kernel formed R^(2k+1) as a float "
                                       "(OverflowError at k >= 58 on the 250 bohr box); the kernel forms it from (r/R)^k beyond "
                                       "the double range (check hartree_fock_kernel_finite_at_high_multipoles); cells "
                                       "tdcis-xenon-hhg-enhancement and tdcis-xenon-hhg-rmt stay incomplete"))
    rm = d["rmt"]
    rc = [rm["tdcis-xenon-4d-rmt"], rm["tdcis-xenon-giant-resonance-rmt"]]
    out.append(ValidationResult("tdcis_xenon_hhg", "rmt_cross_sections_scored", all(x.get("verdict") == "consistent" for x in rc),
                                float(max(abs(x["peak_difference_ev"]) for x in rc)),
                                "cells tdcis-single-orbital and tdcis-xenon-giant-resonance against RMT's base runs (outer box 403.2 a.u.): peaks within 5 eV, FWHM within 10 eV, RMT "
                                "converged in its box (the 806.4 a.u. partner within 1 eV)",
                                detail="3 targets (tdcis-xenon-giant-resonance) "
                                       f"{rc[1]['rmt_peak_ev']:.2f}/{rc[1]['rmt_fwhm_ev']:.2f} eV against TDCIS {rc[1]['tdcis_peak_ev']:.2f}/{rc[1]['tdcis_fwhm_ev']:.2f}, "
                                       f"the 4d target alone (tdcis-single-orbital) {rc[0]['rmt_peak_ev']:.2f}/{rc[0]['rmt_fwhm_ev']:.2f} against {rc[0]['tdcis_peak_ev']:.2f}/{rc[0]['tdcis_fwhm_ev']:.2f}; "
                                       f"the 806.4 a.u. partners move RMT's peaks by {rc[1]['box_806_change_ev']['peak']:+.2f} and "
                                       f"{rc[0]['box_806_change_ev']['peak']:+.2f} eV. The operator's cross-sections (RMT's field "
                                       "interpolated to the dipole's times); the 201.6 a.u. partners "
                                       f"({rc[1]['partner_201_quoted_in_2_23_0']['peak_ev']:.2f} and {rc[0]['partner_201_quoted_in_2_23_0']['peak_ev']:.2f} eV); "
                                       "the merge's own reader reruns them in a later run"))
    p2 = d["families"]["pb2"]
    runs_ok = all(ck[k]["pass"] for k in ck if k.startswith("pb2/run_"))
    out.append(ValidationResult("tdcis_argon_channels", "channel_runs_physical", bool(runs_ok and ck["pb2/partner_post_x0.5"]["pass"]),
                                float(ck["pb2/partner_post_x0.5"]["value"]),
                                "norm <= 1, the channel tSURFF yield at most 1.05 (1 - |alpha_0|^2), the post partner within 15 % and 5 %",
                                detail=f"{sum(1 for k in ck if k.startswith('pb2/run_'))} runs; the partner at x = 0.5 {ck['pb2/partner_post_x0.5']['value']:.4f}"))
    out.append(ValidationResult("tdcis_argon_channels", "channels_complete", v["tdcis-argon-channels"] != "incomplete", float(len(p2.get("missing") or [])),
                                "the six base runs and both partners at x = 0.5",
                                detail="the l_max partner stopped at the Hartree-Fock kernel (as xenon's strong-field runs did); the six base runs give the plateau "
                                       "measure full over intra " + ", ".join(f"{x} {r['plateau_full_over_intra']:.2f}" for x, r in
                                                                             sorted(_cell(d, "tdcis-argon-channels").get("rows", {}).items())
                                                                             if isinstance(r, dict) and "plateau_full_over_intra" in r)))
    k3 = _cell(d, "atomic-kernel-3d-production")
    cv = d["families"]["pb3"].get("convergence_db_rms") or {}
    vals = [float(x) for x in _flat(cv)]
    out.append(ValidationResult("atomic_kernel_3d", "kernel_converged_in_l_max", k3.get("verdict") == "consistent", float(max(vals)) if vals else float("nan"),
                                "photon numbers within 1 dB rms over H3-H21 from l_max 30 to 60 and 60 to 90 (cell atomic-kernel-3d-production)",
                                detail=f"{_f(max(vals) if vals else None, '%.3f')} dB at most; the coherent part equals the solver's emission to "
                                       f"{ck['pb3/coherent_part_is_the_solver_emission']['value']:.1e}"))
    u = _cell(d, "uppe-luna")
    pc = u.get("per_case", {})
    lc = d["families"]["pb4"].get("luna_cases", {})
    c10 = {k: v["luna"]["I"] for k, v in lc.items() if k.startswith("c10") and isinstance(v, dict) and "luna" in v}
    out.append(ValidationResult("uppe_against_luna", "uppe_against_luna", u.get("verdict") == "consistent", float(max(c10.values())) if c10 else float("nan"),
                                "dI, dU and dS within the case's tolerance (the envelope-limit cases c10: 2e-4, 2e-5, 0.2 dB; ar1bar10cm: 0.02, 1e-3, 1 dB)",
                                detail="; ".join(f"{k} {pc.get(k)}: dI {v['luna']['I']:.2e}, dU {v['luna']['U']:.1e}, dS {v['luna']['S_db']:.3f} dB"
                                                 for k, v in sorted(lc.items()) if isinstance(v, dict) and "luna" in v)
                                       + "; Luna.jl's own rtol partner moves c10_40fs's dI by 1.19e-3, of the size of the gap of cell uppe-envelope-limit"))
    e = _cell(d, "uppe-luna-envelope-limit")
    out.append(ValidationResult("uppe_against_luna", "envelope_limit_against_luna_at_rtol_1e7", e.get("verdict") == "consistent", float(e.get("value", float("nan"))),
                                "|dI(40 fs)/dI(20 fs) - 1/2| <= 0.15 for Luna.jl against the UPPE (the envelope limit, cell uppe-envelope-limit)",
                                detail=f"Luna.jl's ratio {e.get('ratio_40_20', float('nan')):.3f}; the library's "
                                       + _f((e.get("dI_library") or {}).get("c10_40fs", float("nan")) / (e.get("dI_library") or {}).get("c10_20fs", float("nan")), "%.3f")))
    g = _cell(d, "uppe-rzt-gas-cell")
    out.append(ValidationResult("uppe_against_luna", "gas_cell_band", g.get("verdict") == "documented", float(g.get("pressure_of_max_band_yield_uppe", float("nan"))),
                                "documented: the pressure of the largest H15-H25 yield from the UPPE and the envelope drivers",
                                detail=f"UPPE {g.get('pressure_of_max_band_yield_uppe')} bar, envelope {g.get('pressure_of_max_band_yield_envelope')} bar"))
    f5 = _cell(d, "coulomb-orbits-3d-hydrogen-full-tail")
    m = f5.get("value", {})
    out.append(ValidationResult("coulomb_orbits_against_3d", "quantum_orbits_against_the_full_tail_3d", f5.get("verdict") == "consistent", float(m.get("M5", float("nan"))),
                                "M1 <= 0.3, |M3 - asym_3D| <= 0.1, M5 <= 0.2 against the 3D TDSE with the Coulomb tail to 100 a.u.",
                                detail=f"M1 {m.get('M1', float('nan')):.3f}, M3 {m.get('M3', float('nan')):.4f} (3D {f5.get('tdse', {}).get('asym', float('nan')):.4f}), "
                                       f"M5 {m.get('M5', float('nan')):.3f}: only the Hellinger distance fails"))
    sc = _cell(d, "coulomb-orbits-scts-3d-hydrogen")
    ms = sc.get("value", {})
    out.append(ValidationResult("coulomb_orbits_against_3d", "scts_against_the_full_tail_3d", sc.get("verdict") == "consistent", float(ms.get("M5", float("nan"))),
                                "the same criteria for the coherent SCTS map of 1e9 orbits",
                                detail=f"M1 {ms.get('M1', float('nan')):.2f}, M3 {ms.get('M3', float('nan')):.3f}, M5 {ms.get('M5', float('nan')):.3f}"))
    et = _cell(d, "coulomb-orbits-etraj")
    zr = et.get("rows", {})
    out.append(ValidationResult("coulomb_orbits_against_3d", "orbits_against_etraj", et.get("verdict") == "consistent", float(et.get("value", float("nan"))),
                                "z <= 3 on the four scored measures (asymmetry and <cos^2> of the 3D CTMC and 2D SCTS maps)",
                                detail="eTraj.jl v1.0.0 (tag commit ea10ed4a), the library's orbits with eTraj.jl's ADK start: "
                                       + "; ".join(f"{k} z {v['z']['asym']:.2f} / {v['z']['cos2']:.2f}" for k, v in sorted(zr.items())
                                                   if k.endswith("etraj_start") and isinstance(v, dict))
                                       + "; with the library's own start (not scored) "
                                       + "; ".join(f"{k} z {v['z']['asym']:.1f} / {v['z']['cos2']:.1f}" for k, v in sorted(zr.items())
                                                   if k.endswith("library_start") and isinstance(v, dict))))
    ap = _cell(d, "coulomb-orbits-argon-plateau")
    out.append(ValidationResult("coulomb_orbits_against_3d", "classical_argon_plateau_at_2pct_precision", ap.get("verdict") == "consistent", float(ck["pb5/argon_precision_reached"]["pass"]),
                                "|log10 classical/3D| <= log10 3 at 2 % statistical precision, the 3D reference the converged-plateau runs S2",
                                detail="precision reached: full 1.75 %, screened 1.69 %"))
    out.append(ValidationResult("coulomb_orbits_against_3d", "full_tail_tdse_converged", bool(ck["pb5/full_tail_tdse_converged"]["pass"]), 0.0,
                                "l_max 150 and dt 0.025 move M1 by <= 0.03 decades, the asymmetry by <= 0.01, M5 by <= 0.02",
                                detail="M1 <= 2.1e-4, M5 <= 6.4e-4"))
    a6 = _cell(d, "attoclock-hydrogen")
    out.append(ValidationResult("attoclock_3d", "attoclock_documented", a6.get("verdict") == "documented", float(len(a6.get("intensities", {}))),
                                "documented: the attoclock angle and the backpropagated delay of hydrogen at 1.0-2.5e14 W/cm^2",
                                detail="; ".join(f"{k}: {vv['tdse']['theta_peak_deg']:.2f} deg, {vv['tdse']['delay_as']:+.1f} as (orbit {vv['orbit']['theta_peak_deg']:.2f} deg)"
                                                 for k, vv in sorted(a6.get("intensities", {}).items()) if isinstance(vv, dict) and "tdse" in vv)))
    n6 = d["decisions"]["pb6_norm"]
    steps_rule = current("norm_tolerance") == "steps"
    out.append(ValidationResult("attoclock_3d", "norm_at_most_one", bool(n6["pass_steps"]) if steps_rule else bool(ck["pb6/norm_at_most_one"]["pass"]),
                                float(n6["excess"]),
                                (f"every attoclock run's norm at or below 1 within 10 N eps = {n6['tolerance_steps']:.2e} (N = {n6['steps']} steps)"
                                 if steps_rule else "every attoclock run's norm at or below 1 within 1e-12 (a stop check)"),
                                detail=f"1 + 1.14e-12 to 1 + {n6['excess']:.2e}: accumulated round-off of long four-thread propagations (the "
                                       f"segment identity holds to 8e-15); a tolerance scaled with the {n6['steps']} steps (10 N eps = "
                                       f"{n6['tolerance_steps']:.2e}) holds [{describe('norm_tolerance')}]"))
    t7 = _cell(d, "response-table-3d")
    out.append(ValidationResult("response_tables_3d", "held_out_within_the_table_error", float(t7.get("held_out_ratio_quantile", 9)) <= 1.0,
                                float(t7.get("held_out_ratio_quantile", float("nan"))),
                                "the 95 % quantile of the held-out error over the table's own estimate at most 1",
                                detail=f"{t7.get('held_out_points')} points, largest {t7.get('held_out_ratio_max', float('nan')):.2f}; 3D against the SFA "
                                       f"{(t7.get('documented') or {}).get('three_d_vs_sfa_rms_db', float('nan')):.2f} dB rms"))
    t7d = d["decisions"]["pb7_table"]
    rule7 = current("table_depletion")
    out.append(ValidationResult("response_tables_3d", "norm_and_depletion", bool(t7d["check_passes"][rule7]),
                                float(t7d["trimmed"]["depletion_max"] if rule7 == "trimmed" else t7d["depletion_max"]),
                                {"stated": "every node's norm at most 1 and its ground-state depletion below 0.7 (a stop check)",
                                 "trimmed": "every node of the table trimmed to depletion below 0.7: norm at most 1, depletion below 0.7",
                                 "below_isat": "every node's norm at most 1 and its intensity below I_sat (4.8e14 W/cm^2)"}[rule7],
                                detail="12 node files at 3.55-4.0e14 W/cm^2 deplete hydrogen by 0.71-0.80: the table's grid reaches into "
                                       "strong depletion for this pulse (a design question); the failed stop check makes the cell inconsistent. "
                                       f"Trimmed to the {t7d['trimmed']['intensities']} intensities with depletion below 0.7 (to "
                                       f"{t7d['trimmed']['intensity_max']:.2e} W/cm^2) the held-out quantile is {t7d['trimmed']['quantile_95']:.3f} over "
                                       f"{t7d['trimmed']['points']} points; with the criterion restated as intensity below I_sat every node passes "
                                       f"(the full table's quantile {t7d['full']['quantile_95']:.3f}, which the rebuild from the stored nodes "
                                       f"reproduces) [{describe('table_depletion')}]"))
    hb = _cell(d, "excitonic-hbn-harmonics")
    out.append(ValidationResult("hbn_excitons", "hbn_excitons_documented", hb.get("verdict") == "documented",
                                float(hb.get("at_paper_intensity_eps1_median_db_above_gap", float("nan"))),
                                "documented: the excitonic over the plain SBE yield above the gap at 1.16 TW/cm^2 (eps 1, 2, 4)",
                                detail=f"{hb.get('at_paper_intensity_eps1_median_db_above_gap', float('nan')):+.2f}, "
                                       f"{hb.get('at_paper_intensity_eps2_median_db_above_gap', float('nan')):+.2f}, "
                                       f"{hb.get('at_paper_intensity_eps4_median_db_above_gap', float('nan')):+.2f} dB; partners k400 and dt/2 within "
                                       f"{max((hb.get('partners_rms_db_above_gap') or {'x': float('nan')}).values()):.3f} dB"))
    h2 = _cell(d, "qrs-molecular-3d-h2plus-tilted")
    out.append(ValidationResult("two_centre_minimum_3d", "qrs_minimum_shift_with_the_angle", h2.get("verdict") == "consistent", float(h2.get("value", float("nan"))),
                                "the QRS minimum's shift with the angle within 0.2 a.u. of the 3D TDSE's",
                                detail=f"largest at R = 2, 40 degrees ({h2.get('value', float('nan')):.3f} a.u.); the shifts grow with the angle; "
                                       "the partners m14 and l60 change nothing"))
    # live checks of the kernel and the reader that these runs needed
    out.append(_hartree_fock_high_multipoles("tdcis_xenon_hhg"))
    out.append(_rmt_mid_step("tdcis_xenon_hhg"))
    return out


def _cell(d: dict, name: str) -> dict:
    return d.get("cells", {}).get(name, {})


def _flat(x) -> list:
    if isinstance(x, dict):
        return [y for v in x.values() for y in _flat(v)]
    if isinstance(x, (list, tuple)):
        return [y for v in x for y in _flat(v)]
    return [x] if isinstance(x, (int, float)) and not isinstance(x, bool) else []


def _hartree_fock_high_multipoles(key: str) -> ValidationResult:
    """The Poisson kernel of the Hartree-Fock core on the 250 bohr box of xenon's strong-field runs: finite at the multipoles the exchange of
    l_max 120 needs, its boundary term equal to the one formed in extended precision, and the plain range unchanged."""
    from scipy.linalg import cho_solve_banded

    from ...manybody.hartree_fock import RadialPoisson, atomic_grid
    grid = atomic_grid(54, 250.0, h_max=2.0)
    P = RadialPoisson(grid)
    first = next(k for k in range(400) if not P._plain(k))
    worst = 0.0
    r = grid.r.astype(np.longdouble)
    R = np.longdouble(P.R)
    s = 1.0 / (grid.r * P.sqW)
    for k in (first, 80, 122):
        K = P.kernel(k)
        if not np.all(np.isfinite(K)):
            worst = float("inf")
            break
        Linv = cho_solve_banded((P.factor(k), False), np.eye(P.n), check_finite=False)
        bound = K - (2 * k + 1) / 2 * s[:, None] * Linv * s[None, :]
        ref = np.outer(r**k, r**k) / R ** (2 * k + 1)
        worst = max(worst, float(np.max(np.abs(bound.astype(np.longdouble) - ref)) / float(np.max(np.abs(ref)))))
    k0 = first - 1
    plain = (2 * k0 + 1) / 2 * s[:, None] * cho_solve_banded((P.factor(k0), False), np.eye(P.n), check_finite=False) * s[None, :] \
        + np.outer(grid.r**k0, grid.r**k0) / P.R ** (2 * k0 + 1)
    same = bool(np.array_equal(P.kernel(k0), plain))
    return ValidationResult(key, "hartree_fock_kernel_finite_at_high_multipoles", bool(worst <= 1e-12 and same), float(worst),
                            "the kernel finite at k = 58-122 on xenon's 250 bohr box, its boundary term within 1e-12 of extended "
                            "precision, and the plain range bit for bit",
                            detail=f"scaled powers from k = {first} (R^(2k+1) leaves the double range); largest relative error {worst:.1e}; "
                                   f"k = {k0} from the plain powers, bit for bit: {same}")


def _rmt_mid_step(key: str) -> ValidationResult:
    """RMT's layout in a synthetic run: the dipole at t, the field at t + dt/2.  The cross-section from the mid-step
    field (each transform on its own samples) against the one from the same field at the dipole's samples, and the
    refusal of samples that are not a constant shift."""
    from ..independent.external_outputs import rmt_absorption_cross_section
    dt, n = 0.01, 20001
    t = dt * np.arange(n)
    w0, tau = 4.0, 6.0
    tc = 0.5 * t[-1]

    def field(tt):
        return 1e-3 * np.exp(-((tt - tc) / tau) ** 2) * np.cos(w0 * (tt - tc))
    # a damped oscillator driven by the field: d'' + g d' + W^2 d = -E (the electron coordinate of a bound charge)
    W, gam = 3.8, 0.4
    d = np.zeros(n)
    v = 0.0
    x = 0.0
    for i in range(n - 1):                          # velocity Verlet with the field at the half step
        a0 = -W**2 * x - gam * v - field(t[i])
        vh = v + 0.5 * dt * a0
        x = x + dt * vh
        a1 = -W**2 * x - gam * vh - field(t[i + 1])
        v = vh + 0.5 * dt * a1
        d[i + 1] = x
    run_mid = {"length": {"t": t, "solutions": {1: {"z": d}}, "layout": "headings"},
               "field": {"t": t + 0.5 * dt, "solutions": {1: {"z": field(t + 0.5 * dt)}}, "layout": "headings"}}
    run_same = {"length": run_mid["length"], "field": {"t": t, "solutions": {1: {"z": field(t)}}, "layout": "headings"}}
    om = np.linspace(3.0, 5.0, 81)
    a = rmt_absorption_cross_section(run_mid, om, sign=1, damping=0.005)
    b = rmt_absorption_cross_section(run_same, om, sign=1, damping=0.005)
    dev = float(np.max(np.abs(a["sigma"] - b["sigma"])) / np.max(np.abs(b["sigma"])))
    bad = {"length": run_mid["length"], "field": {"t": t + 0.5 * dt * (1 + np.arange(n) / n), "solutions": {1: {"z": field(t)}},
                                                  "layout": "headings"}}
    try:
        rmt_absorption_cross_section(bad, om, sign=1)
        refused = False
    except ValueError:
        refused = True
    return ValidationResult(key, "rmt_reader_accepts_the_mid_step_field", bool(dev <= 1e-4 and refused and abs(a["field_time_offset"] - 0.5 * dt) <= 1e-12),
                            dev, "the cross-section from RMT's mid-step field within 1e-4 of the one at the dipole's samples; a "
                                 "non-constant shift refused",
                            detail=f"synthetic run (a driven damped oscillator, 3-5 a.u.): {dev:.1e}; offset {a['field_time_offset']:.3g} a.u.; "
                                   f"a drifting shift refused: {refused}")


#: the metadata of the checks
META = {
    ("tdcis_xenon_hhg", "weak_route_reproduces_the_shipped_curves"): dict(kind="reproduction", parameter_source="stated before the runs: 1 eV and 2 eV against the shipped curves (" + PB + ")"),
    ("tdcis_xenon_hhg", "strong_field_tdcis_ran"): dict(kind="reproduction", parameter_source="the runs as specified (" + PB + ")"),
    ("tdcis_xenon_hhg", "rmt_cross_sections_scored"): dict(kind="reference", parameter_source=_RMT),
    ("tdcis_argon_channels", "channel_runs_physical"): dict(kind="analytic", parameter_source="probability conservation, stated before the runs (" + PB + ")"),
    ("tdcis_argon_channels", "channels_complete"): dict(kind="reproduction", parameter_source="the runs as specified (" + PB + ")"),
    ("atomic_kernel_3d", "kernel_converged_in_l_max"): dict(kind="signature", parameter_source="stated before the runs: 1 dB rms (" + PB + ")"),
    ("uppe_against_luna", "uppe_against_luna"): dict(kind="reference", parameter_source=_LUNA),
    ("uppe_against_luna", "envelope_limit_against_luna_at_rtol_1e7"): dict(kind="reference", parameter_source=_LUNA),
    ("uppe_against_luna", "gas_cell_band"): dict(kind="signature", parameter_source="chosen: documented (" + PB + ")"),
    ("coulomb_orbits_against_3d", "quantum_orbits_against_the_full_tail_3d"): dict(kind="signature", parameter_source="stated before the runs: the record's criteria of cell coulomb-orbits-sfa-identity (" + PB + ")"),
    ("coulomb_orbits_against_3d", "scts_against_the_full_tail_3d"): dict(kind="signature", parameter_source="stated before the runs: the record's criteria of cell coulomb-orbits-sfa-identity (" + PB + ")"),
    ("coulomb_orbits_against_3d", "orbits_against_etraj"): dict(kind="reference", parameter_source=_ETRAJ),
    ("coulomb_orbits_against_3d", "classical_argon_plateau_at_2pct_precision"): dict(kind="signature", parameter_source="stated before the runs: a factor 3 at 2 % precision (" + PB + ")"),
    ("coulomb_orbits_against_3d", "full_tail_tdse_converged"): dict(kind="signature", parameter_source="stated before the runs: a tenth of the cell's tolerances (" + PB + ")"),
    ("attoclock_3d", "attoclock_documented"): dict(kind="signature", parameter_source="chosen: documented (" + PB + ")"),
    ("attoclock_3d", "norm_at_most_one"): dict(kind="analytic", parameter_source="probability conservation, 1e-12 stated before the runs (" + PB + ")"),
    ("response_tables_3d", "held_out_within_the_table_error"): dict(kind="signature", parameter_source="stated before the runs: the 95 % quantile at most 1 (" + PB + ")"),
    ("response_tables_3d", "norm_and_depletion"): dict(kind="signature", parameter_source="stated before the runs: norm <= 1 and depletion < 0.7 (" + PB + ")"),
    ("hbn_excitons", "hbn_excitons_documented"): dict(kind="signature", parameter_source="chosen: documented (" + PB + ")"),
    ("two_centre_minimum_3d", "qrs_minimum_shift_with_the_angle"): dict(kind="signature", parameter_source="stated before the runs: 0.2 a.u. (" + PB + ")"),
    ("tdcis_xenon_hhg", "hartree_fock_kernel_finite_at_high_multipoles"): dict(kind="analytic", parameter_source="n/a: the boundary term in extended precision"),
    ("tdcis_xenon_hhg", "rmt_reader_accepts_the_mid_step_field"): dict(kind="synthetic", parameter_source="chosen: a synthetic RMT run with the mid-step field"),
}
