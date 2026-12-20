# SPDX-License-Identifier: MIT
"""The checks of the long runs returned on 2026-10-03 (Qprop 3.2 through ultrafastq 2.4.44): Qprop 3.2 ensembles of 3D
hydrogen and the Tong-Lin argon atom in 3D.

They read the packaged analysis ``benchmarks/data/long_runs/2026-10-03_qprop_noble_gases.json``, which
``docs/long_runs/2026-10-03_qprop_noble_gases/analysis.py`` computes from the returned data; the specification is
``docs/long_runs/2026-10-03_qprop_noble_gases/specification.md``. The checks go to the topic records
``tdse3d_clamp_factor``, ``tdse3d_saturation``."""
from __future__ import annotations

import numpy as np

from ..validation import ValidationResult
from ._common import analysis

__all__ = ["checks", "META"]


def checks() -> list:
    """Stored results of the Qprop noble-gas runs (Qprop) against the library: the 3D hydrogen clamp with
    importance-stratified nodes, and argon in 3D, with the native diagnostic of the velocity-gauge artefact that limits
    the argon data."""

    from ...tdse3d import TongLin
    from ...tdse3d.fedvr import FEDVRGrid, fedvr_bound_states, graded_elements
    out = []
    d = analysis("2026-10-03_qprop_noble_gases")
    h = d["hydrogen_importance"]
    # the replica certificates: the ensembles at 0.50 and 0.70 I_sat spread by 7-9 orders between replicas, and the two
    # replicas at 0.35 have identical ends (not independent), so these checks are unconverged (the headroom and replica runs repeat them)
    from ..certificate_policy import replica_certificate
    c, band = h["summary"]["c"], h["round3_midpoint_nodes"]["c"]
    out.append(ValidationResult("tdse3d_clamp_factor", "importance_stratified_c_lies_in_the_node_band", min(band) <= c <= max(band), float(c),
                                f"within the midpoint-node band {min(band):.3f}-{max(band):.3f} (16-48 nodes)",
                                detail=f"level {h['summary']['level']:.2f}; c at 0.35 and 0.5 I_sat {h['summary']['c_at_means']}; the certificate is "
                                       f"the replica spread at 0.50 I_sat (the replicas at 0.35 are identical)",
                                certificate=replica_certificate(h["means"], "0.50")))
    sp = h["means"]["0.35"]["replica_spread"]
    out.append(ValidationResult("tdse3d_clamp_factor", "importance_replicas_agree_at_035", sp <= 1.0, float(sp), "<= 1 order",
                                detail="replica spreads at 0.50 and 0.70 I_sat: " + ", ".join(f"{h['means'][x]['replica_spread']:.2f}" for x in ("0.50", "0.70"))
                                       + "; the two replicas at 0.35 have identical ends, so they are not independent samples",
                                certificate=replica_certificate(h["means"], "0.35")))
    ext = [h["summary"]["extension"][x] for x in ("0.35", "0.50", "0.70")]
    out.append(ValidationResult("tdse3d_clamp_factor", "the_3d_extension_is_largest_at_the_lowest_mean", bool(ext[0] > ext[1] > ext[2]), float(ext[0]),
                                "falls from 0.35 to 0.7 I_sat", detail=f"extension over coherent light {ext[0]:.1f}, {ext[1]:.1f}, {ext[2]:.1f} orders; "
                                                                       f"the certificate is the replica spread at 0.70 I_sat",
                                certificate=replica_certificate(h["means"], "0.70")))
    a = d["argon"]
    pot = TongLin("Ar")
    g = FEDVRGrid(graded_elements(60.0, inner=2.0, h_inner=0.2, h_outer=2.0), 10)
    e_nat = float(fedvr_bound_states(g, pot, 1, k=1, sigma=-pot.ionization_potential)[0][0])
    e_q = float(a["energies_3p"]["0.00625"])
    out.append(ValidationResult("tdse3d_saturation", "argon_energy_matches_the_native_fedvr", abs(e_q - e_nat) <= 5e-4, abs(e_q - e_nat), "<= 5e-4 a.u.",
                                detail=f"Qprop (dr 0.00625) {e_q:.6f}, native FE-DVR {e_nat:.6f} a.u."))
    # The converged levels of the Tong-Lin atoms against the measured ionization potentials, a limit of the model's
    # parameters (the solver converges to 1e-6 a.u. on these grids)
    from ...tdse3d.potentials import TONG_LIN_PARAMETERS
    levels, conv = {}, 0.0
    for atom in ("He", "Ne", "Ar", "Xe"):
        p_ = TongLin(atom)
        l_ = TONG_LIN_PARAMETERS[atom]["valence"][1]
        es = [float(fedvr_bound_states(FEDVRGrid(graded_elements(60.0, inner=2.0, h_inner=hi, h_outer=ho), o), p_, l_, k=1,
                                       sigma=-p_.ionization_potential)[0][0]) for hi, ho, o in ((0.1, 1.0, 12), (0.05, 0.5, 14))]
        conv = max(conv, abs(es[1] - es[0]))
        levels[atom] = (es[1], p_.ionization_potential)
    worst = max(abs(e + ip) for e, ip in levels.values())
    out.append(ValidationResult("tdse3d_saturation", "tong_lin_levels_against_the_measured_ionization_potentials", bool(worst <= 1.5e-3 and conv <= 1e-5), float(worst),
                                "<= 1.5e-3 a.u. (the parameters' limit; the solver converged to 1e-5)",
                                detail="converged FE-DVR levels against the measured ionization potentials (Tong and Lin 2005): "
                                       + "; ".join(f"{a} {e:.6f} against -{ip:.4f} ({1e3 * (e + ip):+.2f} mHa)" for a, (e, ip) in levels.items())
                                       + f"; the levels change by at most {conv:.1e} a.u. between the two finest grids. The SAE target of 1e-4 "
                                       "a.u. is a property of the model's parameters, not of the solver; in the cutoff it moves "
                                       "N_c by 1.32 dIp/omega, at most 0.02 order at 800 nm",
                                kind="reference", parameter_source="paper: measured ionization potentials as tabulated by Tong and Lin, "
                                                                   "J. Phys. B 38, 2593 (2005)"))
    from ...semiclassical.clamp_theory import saturation_intensity as _isat
    i_ppt, i_adk = (float(_isat(0.5792, 0.057, 8.0, m)) for m in ("ppt_p", "adk"))    # computed in the run
    ratio = i_ppt / a["saturation"]["I_sat_closed_shell"]
    out.append(ValidationResult("tdse3d_saturation", "argon_ppt_p_saturates_below_the_3d_atom", ratio < 1.0, float(ratio),
                                "< 1 (the Qprop noble-gas runs' I_sat, confirmed within 0.4 % by the native solver in the native 3D TDSE runs)",
                                detail=f"3D closed shell {a['saturation']['I_sat_closed_shell']:.3e} W/cm^2; the library's saturation intensity "
                                       f"(8-cycle sin^2 pulse at 800 nm, 90% depletion), computed in the run: ppt_p {i_ppt:.3e}, adk {i_adk:.3e} "
                                       f"(stored with the Qprop noble-gas runs, ultrafastq 2.4.44: {a['library_models']['ppt_p']['I_sat']:.3e} and "
                                       f"{a['library_models']['adk']['I_sat']:.3e}); the 3D curve carries the velocity-gauge artefact below "
                                       f"about 5e14 W/cm^2, and the native length-gauge curve of the native 3D TDSE runs (record tdse3d_saturation) "
                                       f"gives I_sat within 0.4 % of it"))
    I, ends = np.asarray(a["saturation"]["intensities"]), np.asarray(a["saturation"]["single_atom_ends"]["m0_dipole"])
    strong = I >= 6e14
    nc = (0.5792 + 3.17 * (I / 3.50944758e16) / (4 * 0.057**2)) / 0.057
    beyond = ends[strong] - nc[strong]
    out.append(ValidationResult("tdse3d_clamp_factor", "argon_ends_at_the_finest_step_lie_beyond_the_cutoff", bool(np.all((beyond > 0) & (beyond < 15))), float(np.max(beyond)),
                                "0-15 orders beyond N_c", detail="the four intensities run at dt 0.01: " + ", ".join(f"{x:.1f}" for x in beyond)))
    nv = d["native_velocity_gauge_diagnostic"]["runs"]
    rv = nv["velocity_dt0.05"]["depletion"] / nv["length_fedvr"]["depletion"]
    floor = nv["velocity_dt0.05"]["floor_db"][0]
    out.append(ValidationResult("tdse3d_saturation", "the_velocity_gauge_artefact_is_reproduced_natively", bool(rv > 10 and floor > -20 and nv["length_fedvr"]["floor_db"][0] < -80),
                                float(rv), "depletion ratio > 10 and a floor above -20 dB (length gauge below -80 dB)",
                                detail=f"native Tong-Lin argon, 1e14 W/cm^2: velocity gauge at dt 0.046 depletes {nv['velocity_dt0.05']['depletion']:.3e} with a floor at "
                                       f"{floor:.1f} dB; the length gauge {nv['length_fedvr']['depletion']:.3e} at {nv['length_fedvr']['floor_db'][0]:.1f} dB"))
    e1 = nv["velocity_dt0.05"]["depletion"] - nv["length_fedvr"]["depletion"]
    e2 = nv["velocity_dt0.025"]["depletion"] - nv["length_fedvr"]["depletion"]
    out.append(ValidationResult("tdse3d_saturation", "the_velocity_gauge_depletion_error_falls_with_the_step", e1 / e2 > 4, float(e1 / e2), "> 4 for half the step",
                                detail=f"depletion error {e1:.3e} at dt 0.046, {e2:.3e} at dt 0.023 (the spectral floor falls only by "
                                       f"{nv['velocity_dt0.05']['floor_db'][0] - nv['velocity_dt0.025']['floor_db'][0]:.1f} dB)"))
    return out


#: the metadata of the checks
META = {
    ("tdse3d_clamp_factor", "importance_stratified_c_lies_in_the_node_band"): dict(kind="reference", parameter_source="external reference: Qprop 3.2 stored outputs of the Qprop noble-gas runs, no library computation"),
    ("tdse3d_clamp_factor", "importance_replicas_agree_at_035"): dict(kind="reference", parameter_source="external reference: Qprop 3.2 stored outputs of the Qprop noble-gas runs, no library computation"),
    ("tdse3d_clamp_factor", "the_3d_extension_is_largest_at_the_lowest_mean"): dict(kind="reference", parameter_source="external reference: Qprop 3.2 stored outputs of the Qprop noble-gas runs, no library computation"),
    ("tdse3d_saturation", "argon_energy_matches_the_native_fedvr"): dict(kind="reference", parameter_source="independent code: 3D TDSE (Qprop 3.2), the Qprop noble-gas runs; Tong-Lin potential"),
    ("tdse3d_saturation", "tong_lin_levels_against_the_measured_ionization_potentials"): dict(kind="reference", parameter_source="paper: measured ionization potentials as tabulated by Tong and Lin, J. Phys. B 38, 2593 (2005)"),
    ("tdse3d_saturation", "argon_ppt_p_saturates_below_the_3d_atom"): dict(kind="reference", parameter_source="independent code: 3D TDSE (Qprop 3.2), the Qprop noble-gas runs (its I_sat confirmed by the native solver in the native 3D TDSE runs); the library's saturation intensity computed in the run"),
    ("tdse3d_clamp_factor", "argon_ends_at_the_finest_step_lie_beyond_the_cutoff"): dict(kind="reference", parameter_source="external reference: Qprop 3.2 stored outputs of the Qprop noble-gas runs, no library computation"),
    ("tdse3d_saturation", "the_velocity_gauge_artefact_is_reproduced_natively"): dict(kind="signature", parameter_source="chosen: the native solver at Qprop's grid and step"),
    ("tdse3d_saturation", "the_velocity_gauge_depletion_error_falls_with_the_step"): dict(kind="signature", parameter_source="chosen: the native solver at Qprop's grid and step"),
}
