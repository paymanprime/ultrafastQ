# SPDX-License-Identifier: MIT
"""Cross-level consistency: adjacent levels compared on shared observables at stated parameters.

Each :class:`Cell` holds the two levels, the observable, the parameters, the values, their difference, the tolerance
(where one is declared) and a status: ``consistent`` / ``inconsistent`` (against the tolerance), ``documented`` (a
known difference recorded without a tolerance, such as the over-ionization of the 1D atom), or ``pending`` (the
comparison needs a computation not yet run, listed with where it is scheduled).  Cells are built only from data shipped
with the library and from computations made on request (``compute=True``), never from numbers typed in.

Every cell is carried by a check of the validation suite (``Cell.check``, "record/check"): a consistent or documented
cell by a check that passes, an inconsistent one by a limit of validity or a failed check, a pending one by a failed
check or by a route that is unavailable (``benchmarks.limits``). Cells whose comparison is already a
check of another record (the calibration maps and the (r, z, t) level of the native 3D TDSE runs, the g2 of the
photoelectron and bunching runs' flagship, the electron clamp) name that check; the others are the checks of the record
``consistency_matrix`` (``benchmarks.records_survey``), which computes them. The computed cells (the SFA's ends against
the 3D TDSE, the thin jet in the (r, z) and (r, z, t) models, the PDC source against the Gamma law) and the orbit
model's re-test against the native 3D TDSE runs are shipped in ``benchmarks/data/consistency_cells.json``
(``docs/consistency_cells.py``), from which the matrix is built without ``compute``.

The cells come from four sources:

* the SFA-level engines (``benchmarks/data/engine_cells_sfa.json``, ``docs/engine_numbers_sfa.py``): the uniform orbit
  pair against the grid SFA through the cutoff (uniform-sfa-cutoff), quantitative rescattering against the SFA
  (qrs-sfa-identity, and hydrogen against the Coulomb-corrected SFA), the photoelectron plateau with the exact
  backscattering cross-section, the atomic kernel source against the exact two-mode QED wavefunction
  (atomic-source-qed-fock), the transient-absorption kernel with continuum and resonances against the bound kernel, the
  orbit cells with uniform tails, and the 3D level against Qprop 3.2;
* the atom and medium engines (``benchmarks/data/engines/<part>.json``, ``docs/engine_numbers_atoms_media.py``): the
  polarized core and TDCIS against the 3D SAE and xenon's giant resonance with and without interchannel coupling
  (sae-polarization-zero, tdcis-single-orbital, tdcis-xenon-giant-resonance), the uniform cusp of a two-colour driver
  (uniform-sfa-two-colour-cusp), quantitative rescattering for molecules, Coulomb orbits against the SFA and the 3D
  TDSE, the UPPE against the envelope driver of (r, z, t) (uppe-envelope-limit), thick crystals against the film
  (maxwell-thick-film-limit), dephasing and excitons in the SBE (sbe-dephasing-houston, excitonic-sbe-identity), the 3D
  atom as a kernel source, the drive's Gamma law, the response tables and ghost transient absorption;
* the molecular and uncertainty engines (``docs/engine_numbers_molecules_uq.py``): the supermodes of the Gaussian
  interaction frame against gaussian_multimode and the exact Fock core (supermodes-gaussian-limit,
  supermodes-fock-core), stochastic Maxwell-Bloch against the two-point closure (maxwell-bloch-linear-closure), the
  frozen-orbital singles of TD-CASSCF against TDCIS (tdcasscf-singles-tdcis), the atom identity of the molecular
  channels, the thin-target cells of the (r, z, t) level with its sources from response tables, and the photoelectron's
  share of the photon momentum in the 3D TDSE against the nondipole SFA (nondipole-3d-longitudinal);
* the long runs (``benchmarks/data/long_runs/<date>_<set>.json``, ``docs/long_runs.md``): quantitative rescattering
  against 3D harmonics of helium and argon, the native solver against Qprop 3.2 and SCID-TDSE, argon's photoelectron
  plateau on converged grids against the SFA, TDCIS against RMT (weak and strong fields), the UPPE against Luna.jl,
  Coulomb orbits against eTraj.jl and the full-Coulomb 3D TDSE, the (r, z, t) level against the peak-intensity model
  with the exact source reading, the few-mode ensemble against the exact electron-photon solution, and the comparisons
  with tRecX's haCC and with Octopus and SALMON (molecular-channels-trecx, tddft-tdcis). A comparison whose runs did
  not complete is ``pending``, carried by the unavailable route that names what is missing: tRecX's haCC, whose data
  are not public.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path as _Path
from typing import Optional

import numpy as np

__all__ = ["Cell", "consistency_matrix", "sfa_vs_3d_ends", "thin_jet_rz", "thin_target_propagation", "gamma_vs_pdc_moments",
           "computed_cells", "ORBIT_TARGET_RMS"]

#: the target for the orbit model of c: within 5 % rms of the strong-field values
ORBIT_TARGET_RMS = 0.05


@dataclass(frozen=True)
class Cell:
    id: str
    lower: str
    higher: str
    observable: str
    parameters: str
    difference: Optional[float]
    tolerance: Optional[float]
    status: str
    detail: str = ""
    values: dict = field(default_factory=dict)
    check: str = ""                        # the suite check that carries the cell, "record/check"


def _status(diff, tol):
    if diff is None or not np.isfinite(diff):
        return "pending"
    if tol is None:
        return "documented"
    return "consistent" if abs(diff) <= tol else "inconsistent"


def _data(name):
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "benchmarks", "data", name)
    return json.loads(_Path(path).read_text()) if os.path.exists(path) else None


def _tdse3d():
    return _data("tdse3d_hydrogen.json")


def _native_tdse3d_runs():
    """The results of the native 3D TDSE runs shipped with the library
    (docs/long_runs/2026-10-09_native_tdse3d/analysis.py)."""
    return _data("long_runs/2026-10-09_native_tdse3d.json")


def _bunching_photoelectrons_runs():
    """The results of the photoelectron and bunching runs shipped with the library
    (docs/long_runs/2026-10-10_bunching_photoelectrons/analysis.py)."""
    return _data("long_runs/2026-10-10_bunching_photoelectrons.json")


def _headroom_replicas_runs():
    """The results of the headroom and replica runs shipped with the library
    (docs/long_runs/2026-10-15_headroom_replicas/analysis.py)."""
    return _data("long_runs/2026-10-15_headroom_replicas.json")


def _bunching_400_samples_runs():
    """The results of the 400-sample bunching runs shipped with the library
    (docs/long_runs/2026-10-15_bunching_400_samples/analysis.py)."""
    return _data("long_runs/2026-10-15_bunching_400_samples.json")


def _converged_plateau_runs():
    """The converged-plateau runs with the QRS, SCID and GPU runs
    (docs/long_runs/2026-10-22_converged_plateau/analysis.py)."""
    return _data("long_runs/2026-10-22_converged_plateau.json")


def _tdcis_uppe_orbits_runs():
    """The atom and medium engines on the cluster (docs/long_runs/2026-10-22_tdcis_uppe_orbits/analysis.py, release
    2.23.0)."""
    return _data("long_runs/2026-10-22_tdcis_uppe_orbits.json")


def _xenon_rmt_absorbers_runs():
    """The xenon, RMT and absorber runs (docs/long_runs/2026-10-31_xenon_rmt_absorbers/analysis.py)."""
    return _data("long_runs/2026-10-31_xenon_rmt_absorbers.json")


def _independent_codes_runs():
    """The independent-code runs (docs/long_runs/2026-11-03_independent_codes/analysis.py)."""
    return _data("long_runs/2026-11-03_independent_codes.json")


def _convergence_partners_runs():
    """The convergence-partner runs (docs/long_runs/2026-11-29_convergence_partners/analysis.py)."""
    return _data("long_runs/2026-11-29_convergence_partners.json")


def sfa_vs_3d_ends(rate_model: str = "ppt_exact", pts_per_cycle: int = 220) -> dict:
    """The -25 dB ends of the SFA (8-cycle sin^2 pulse, omega = 0.057, the given rate model) at the intensities of the
    stored 3D comparison, read with the same measure (dense median against [H11, N_c]); returns both and the
    differences in orders."""
    from ..semiclassical.sfa import sfa_dipole_response, spectrum_cutoff
    rows = _tdse3d()["comparison"]
    out = []
    for r in rows:
        I = float(r["I_wcm2"])
        E0 = np.sqrt(I / 3.50944758e16)
        res = sfa_dipole_response(E0, 0.057, 0.5, n_cycles=8.0, pts_per_cycle=pts_per_cycle, depletion=True, rate_model=rate_model)
        e = float(spectrum_cutoff(np.asarray(res["harmonics"]), np.asarray(res["spectrum"]), plateau_band=(11.0, float(r["N_c"]))))
        out.append({"I": I, "end_sfa": e, "end_3d": float(r["end_3d"]), "difference": e - float(r["end_3d"])})
    return {"rows": out, "max_abs_difference": float(max(abs(x["difference"]) for x in out)), "rate_model": rate_model}


def thin_jet_rz(n_intensities: int = 60, focal_nodes: int = 384) -> dict:
    """Relative yields H15-H45 of the coherent (r, z) model of a thin argon jet (2e14 W/cm^2, w0 = 50 um, 20 um at
    1 mbar) against the incoherent focal integral of the thin-target model (``focal_nodes`` nodes), both from one
    single-atom grid of ``n_intensities`` intensities (ppt_p, 200 points per cycle): the rms and largest relative
    difference.  In the thin limit the two must agree; the grid interpolation sets the residual."""
    from ..propagation.harmonic_rz import macroscopic_hhg
    from ..propagation.macroscopic_bsv import macroscopic_spectrum, single_atom_grid
    grid = single_atom_grid(np.geomspace(1e13, 1e15, int(n_intensities)), Ip=0.5792, pts_per_cycle=200, rate_model="ppt_p")
    r = macroscopic_hhg(grid, I_peak_wcm2=2e14, w0=50e-6, jet_length=20e-6, pressure_bar=0.001, n_z=40, n_r=256)
    sel = (r["orders"] >= 15) & (r["orders"] <= 45)
    a = r["yield"][sel] / r["yield"][sel].sum()
    ref = macroscopic_spectrum(grid, 2e14, n_modes=0, focal=True, phase_matching=False, focal_nodes=int(focal_nodes), i_min_fraction=1e-4)
    h = ref["harmonics"]
    b = np.array([np.trapezoid(ref["spectrum"][(h >= q - 0.5) & (h < q + 0.5)], h[(h >= q - 0.5) & (h < q + 0.5)]) for q in r["orders"][sel]])
    rat = a / (b / b.sum())
    return {"rms": float(np.sqrt(np.mean((rat - 1) ** 2))), "max": float(np.max(np.abs(rat - 1))),
            "orders": [int(q) for q in r["orders"][sel]], "n_intensities": int(n_intensities), "focal_nodes": int(focal_nodes)}


def thin_target_propagation(n_r: int = 16, n_z: int = 4, n_t: int = 65, pts_per_cycle: int = 200) -> dict:
    """The (r, z, t) far-field yields of a thin argon jet (2e14 W/cm^2, w0 = 50 um, 20 um at 1 mbar, Gaussian driver)
    against the incoherent focal integral of its own time-resolved sources (Parseval in the thin limit), H11-H57."""
    from ..propagation.rzt import macroscopic_hhg_rzt
    orders = np.arange(11, 58, 2)
    r = macroscopic_hhg_rzt(I_peak_wcm2=2e14, w0=50e-6, jet_length=20e-6, pressure_bar=0.001, driver="gaussian", n_r=int(n_r),
                            n_z=int(n_z), n_t=int(n_t), pts_per_cycle=int(pts_per_cycle), orders=orders)
    d = np.abs(np.asarray(r["yield"]) / np.asarray(r["thin_limit"]) - 1)
    return {"max": float(d.max()), "order_of_max": int(orders[int(np.argmax(d))]), "settings": {"n_r": int(n_r), "n_z": int(n_z),
            "n_t": int(n_t), "pts_per_cycle": int(pts_per_cycle)}}


def gamma_vs_pdc_moments(g2: float = 2.97, gain: float = 10.0) -> dict:
    """g3 and g4 of the PDC source (``bsv_source.source.fit_source_to_g2``: the double-Gaussian source whose bright-limit
    g2 is ``g2`` at the given gain) against the Gamma intensity law with the same g2 (shape k = 1/(g2 - 1)).  The default
    g2 is Spasibko et al.'s measured 2.97 (record spasibko2017)."""
    from math import lgamma

    from ..bsv_source.source import fit_source_to_g2
    src = fit_source_to_g2(float(g2), float(gain))
    k = 1.0 / (float(g2) - 1.0)
    gam = {f"g{n}": float(np.exp(lgamma(k + n) - lgamma(k) - n * np.log(k))) for n in (3, 4)}
    pdc = {f"g{n}": float(src["g"][n]) for n in (3, 4)}
    rel = {key: pdc[key] / gam[key] - 1.0 for key in pdc}
    return {"g2": float(g2), "gain": float(gain), "pdc": pdc, "gamma": gam, "relative": rel,
            "schmidt_K": float(src["schmidt_K"]), "max_abs_relative": float(max(abs(v) for v in rel.values()))}


def computed_cells() -> dict:
    """The computed comparisons of the matrix, as ``docs/consistency_cells.py`` ships them (without the orbit model)."""
    return {"sfa_3d_ends": sfa_vs_3d_ends(), "thin_jet_rz": thin_jet_rz(), "thin_target_propagation": thin_target_propagation(),
            "gamma_pdc": gamma_vs_pdc_moments()}


def _orbit_cells(orbit: dict) -> list:
    """The orbit model of c against the native 3D TDSE runs' unbiased c (docs/clamp_theory.py), each read with the end
    measure of the SFA ensemble it is compared with."""
    s = orbit["summary"]
    n = {k: s[k]["all"]["n"] for k in s}
    rows = [("orbit-sfa-c-peak-envelope-16-32", "peak_envelope", "16_32_cycles", "peak-envelope end, hydrogen at 800 nm, 16 and 32 cycles"),
            ("orbit-sfa-c-peak-envelope-8", "peak_envelope", "8_cycles", "peak-envelope end, H, Ar, Xe at 800 nm and H at 1600 nm, 8 cycles"),
            ("orbit-sfa-c-dense-8", "comb_median", "8_cycles", "dense-spectrum (median) end on the synthesized comb, the 8-cycle points")]
    out = []
    for cid, meas, sub, par in rows:
        st = s[meas][sub]
        out.append(Cell(cid, "atoms/orbit-model", "atoms/sfa", "clamp factor c (rms of the ratio minus one)",
                        f"single-mode BSV, {par}; the native 3D TDSE runs' I_sat", float(st["rms"]), ORBIT_TARGET_RMS,
                        _status(float(st["rms"]), ORBIT_TARGET_RMS),
                        f"the orbit model against the native 3D TDSE runs' unbiased c on {st['n']} points: mean ratio {st['mean_ratio']:.3f}, relative "
                        f"spread {st['relative_spread']:.3f}, ratios {st['min_ratio']:.2f}-{st['max_ratio']:.2f}; over all {n[meas]} "
                        f"points with this measure rms {s[meas]['all']['rms']:.3f}. The 100-1000-cycle points wait for the headroom and replica runs"
                        + _orbit_rescore_text(meas, sub),
                        {"stats": st, "measure": meas, "uniform_tails": _orbit_rescore_stats(meas, sub)},
                        f"consistency_matrix/{cid.replace('-', '_')}"))
    return out


def _engine_cells_sfa_data():
    return _data("engine_cells_sfa.json") or {}


def _orbit_rescore_stats(meas, sub):
    r = _engine_cells_sfa_data().get("uniform", {}).get("orbit_rescore")
    return r["summary_uniform"][meas][sub] if r else None


def _orbit_rescore_text(meas, sub):
    st = _orbit_rescore_stats(meas, sub)
    if st is None:
        return ""
    return (f". With the uniform tails: rms {st['rms']:.3f}, mean ratio {st['mean_ratio']:.3f}; "
            "the cutoff shape does not explain the deficit (engines_uniform/orbit_cells_rescored_with_uniform_tails)")


def _engine_cells_sfa() -> list:
    """The cells of the SFA-level engines from the shipped engine_cells_sfa.json."""
    d = _engine_cells_sfa_data()
    out = []
    u = d.get("uniform")
    if u:
        rows = u["c4"]
        worst = max(rows, key=lambda r: r["uniform"]["window"]["rms"])
        tol = float(u["c4_tolerance"])
        out.append(Cell("uniform-sfa-cutoff", "atoms/uniform-orbits", "atoms/sfa",
                        "harmonic lines through the cutoff (rms complex deviation over the local amplitude)",
                        "periodic Lewenstein model, short and long orbits; Kr and H at 800-2000 nm, 1-2e14 W/cm^2, from 1.8 U_p to 30 dB "
                        "below the plateau", float(worst["uniform"]["window"]["rms"]), tol,
                        _status(float(worst["uniform"]["window"]["rms"]), tol),
                        "uniform pair " + ", ".join(f"{r['atom']} {r['wavelength_nm']} nm {r['intensity']:.0e}: {r['uniform']['window']['rms']:.3f}"
                                                    for r in rows)
                        + "; the stationary-phase pair diverges at the cutoff (beyond it up to "
                        + f"{max(r['spa']['cutoff']['max'] for r in rows):.0f} times the amplitude)",
                        {"rows": rows}, "engines_uniform/uniform_lines_follow_the_grid_through_the_cutoff"))
    q = d.get("qrs")
    if q:
        out.append(Cell("qrs-sfa-identity", "atoms/qrs", "atoms/sfa", "recombination factor C (max |C - 1|)",
                        "argon 3p, H11-H41 at 800 nm, the continuum of no interaction and the plane-wave dipole",
                        float(q["c5_identity_max"]), 1e-6, _status(float(q["c5_identity_max"]), 1e-6),
                        f"FE-DVR scattering states matched to Riccati-Bessel functions return the SFA within {q['c5_identity_max']:.1e}",
                        {}, "engines_continuum/qrs_identity_with_plane_waves"))
        out.append(Cell("qrs-coulomb-sfa", "atoms/qrs", "atoms/sfa", "recombination factor |C|^2 (relative)",
                        "hydrogen, H11-H41 at 800 nm, the SFA's hydrogenic dipole, against semiclassical.coulomb_sfa",
                        float(q["c5_hydrogen_max"]), 1e-6, _status(float(q["c5_hydrogen_max"]), 1e-6),
                        f"|C|^2 equals Stobbe over the plane-wave length form within {q['c5_hydrogen_max']:.1e}, the phase of C is the "
                        f"Coulomb phase of the p wave within {q['c5_hydrogen_phase_max']:.0e} rad: cell sfa-coulomb-3d-peaks re-scored "
                        "with QRS is unchanged", {}, "engines_continuum/qrs_hydrogen_equals_coulomb_sfa"))
        pl = q["plateau_rescore"]
        tol = float(q["plateau_tolerance_log10"])
        s2r = ((_converged_plateau_runs() or {}).get("s2") or {}).get("plateau_rescore")
        if s2r:
            # the 3D heights of the converged-plateau runs (the converged grids) in place of the photoelectron and
            # bunching runs'
            xs = sorted(s2r)
            worst = max(abs(np.log10(s2r[x]["ratio_3d_over_qrs"])) for x in xs)
            out.append(Cell("qrs-3d-photoelectron-plateau", "atoms/qrs", "atoms/3d-sae", "backscattering plateau height (|log10 3D/QRS|)",
                            "argon, closed 3p shell, 800 nm, 0.35-0.7 x 4.25e14 W/cm^2: the 3D TDSE of the converged-plateau runs (the "
                            "absorber at least 2.5 quiver amplitudes beyond the surface, l_max 150) against the first-Born SFA with the "
                            "Tong-Lin potential times the exact over the first-Born backscattering cross-section",
                            float(worst), tol, _status(float(worst), tol),
                            "QRS factors " + ", ".join(f"{s2r[x]['qrs_factor']:.2f}" for x in xs) + "; 3D over the corrected SFA "
                            + ", ".join(f"{s2r[x]['ratio_3d_over_qrs']:.1f}" for x in xs) + " on the converged grids (with the photoelectron and bunching runs' "
                            "3D heights " + ", ".join(f"{s2r[x]['photoelectron_runs_ratio_3d_over_qrs']:.1f}" for x in xs) + "; before QRS "
                            + ", ".join(f"{s2r[x]['ratio_3d_over_sfa_tonglin']:.1f}" for x in xs) + "): the re-score of cell "
                            "sfa-3d-photoelectron-plateau, whose gap the elastic step does not close; with the Coulomb tail cut at "
                            "20 a.u. see qrs-3d-photoelectron-plateau-coulomb",
                            {"rows": s2r, "rows_round8": pl}, "photoelectron_plateau_3d/plateau_height_against_qrs_on_converged_grids"))
        else:
            worst = max(abs(np.log10(v["ratio_3d_over_qrs"])) for v in pl.values())
            out.append(Cell("qrs-3d-photoelectron-plateau", "atoms/qrs", "atoms/3d-sae", "backscattering plateau height (|log10 3D/QRS|)",
                            "argon, closed 3p shell, 800 nm, 0.35-0.7 x 4.25e14 W/cm^2 (the photoelectron and bunching runs of 2026-10-10): the first-Born SFA with the "
                            "Tong-Lin potential times the exact over the first-Born backscattering cross-section",
                            float(worst), tol, _status(float(worst), tol),
                            "QRS factors " + ", ".join(f"{v['factor']:.2f}" for v in pl.values()) + "; 3D over the corrected SFA "
                            + ", ".join(f"{v['ratio_3d_over_qrs']:.1f}" for v in pl.values()) + " (with the first-Born cross-section: "
                            + ", ".join(f"{v['ratio_3d_over_sfa_tonglin']:.1f}" for v in pl.values()) + "): the re-score of cell "
                            "sfa-3d-photoelectron-plateau, whose gap the elastic step does not close", {"rows": pl},
                            "engines_continuum/qrs_photoelectron_plateau_within_a_factor_3_of_3d"))
    c7 = d.get("source")
    if c7:
        weak = min(c7["c7"], key=lambda r: r["coupling"])
        dev = max(abs(x - 1) for x in weak["ratio"])
        tol = float(c7["c7_tolerance"])
        strong = max(c7["c7"], key=lambda r: r["coupling"])
        out.append(Cell("atomic-source-qed-fock", "source/atomic-kernel", "fewmode/qed-fock", "harmonic photon numbers (relative)",
                        c7["setup"] + f"; cavity length {weak['cavity_length']:.0e} a.u. (cell atomic-source-qed-fock)", float(dev), tol, _status(float(dev), tol),
                        "kernel over exact: " + ", ".join(f"{x:.4f}" for x in weak["ratio"]) + f" (H3, H5); at cavity length "
                        f"{strong['cavity_length']:.0e} the second order fails ({', '.join(f'{x:.2f}' for x in strong['ratio'])}): the "
                        "continuum electron's large dipole makes the coupling non-perturbative there", {"rows": c7["c7"]},
                        "engines_source/weak_coupling_matches_exact_two_mode_qed"))
    fa = d.get("fano")
    if fa and "bound_identity_max" in fa:
        v = float(fa["bound_identity_max"])
        out.append(Cell("ata-fano-bound-identity", "atto/ata-fano", "atto/ata-bound", "dressed kernel (max |difference|)",
                        "helium to n = 4, H15 of 800 nm, delays 0 and 400 a.u.; the continuum, the background and the resonances "
                        "switched off", v, 0.0, _status(v, 0.0),
                        "bit for bit: the 2.19.0 kernel is the limit of the extended one; with them the absorption at sp2+ is the "
                        f"Fano line (q {fa['fano_fit']['q']:.3f}) and the two-electron wave packet beats with {fa['beat']['period_fs']:.3f} fs",
                        {}, "engines_fano/continuum_off_is_the_2190_kernel"))
    return out


def _engine_part(key):
    """The shipped results of a part of docs/engine_numbers_atoms_media.py (benchmarks/data/engines/<key>.json), {} if absent."""
    return _data(os.path.join("engines", f"{key}.json")) or {}


def _cells_pearcey(d: dict) -> list:
    c = d.get("c4b") if d else None
    if not c:
        return []
    tol = float(d["c4b_tolerance"])
    cu, ca, lo = c["cusp"], c["away"], d["c4b_low_field"]
    diff = float(cu["uniform"]["rms"])
    return [Cell("uniform-sfa-two-colour-cusp", "atoms/uniform-orbits", "atoms/sfa",
                 "harmonic lines through a cusp of three orbits (rms complex deviation over the local amplitude)",
                 f"omega + 2 omega, E2/E1 = 0.5, relative phase {c['phase']:.4f} rad (the classical cusp of the second half-cycle "
                 f"family), hydrogen with Lewenstein's Gaussian state, 2000 nm, 2e14 W/cm^2 (U_p/omega = {c['Up_over_omega']:.1f}), "
                 f"the lines q = {cu['uniform']['q_lo']}-{cu['uniform']['q_hi']} where the normal-form |Y| <= 2 (cell uniform-sfa-two-colour-cusp)",
                 diff, tol, _status(diff, tol),
                 f"uniform cluster rms {diff:.3f} (max {cu['uniform']['max']:.3f}); the plain saddle sum rms {cu['spa']['rms']:.3f} "
                 f"(max {cu['spa']['max']:.3f}); away from the cusp (Y < -2) both about {ca['uniform']['rms']:.3f} "
                 f"({ca['spa']['rms']:.3f} for the plain sum), the error of the stationary phase in the ionization time, which falls "
                 f"to {lo['away']['uniform']['rms']:.3f} at the same U_p/omega with E1 smaller by sqrt 2 (2520 nm, 1e14 W/cm^2); a "
                 f"fourth saddle joins from q = {c['four_saddles_from']}, beyond the three-saddle form",
                 {"cusp": cu, "away": ca, "above": c["above"], "low_field": {"cusp": lo["cusp"], "away": lo["away"]},
                  "four_saddles_from": c["four_saddles_from"], "y_zero_crossing": c["y_zero_crossing"]},
                 "engines_pearcey/uniform_cluster_follows_the_two_colour_grid")]


def _cells_qrs_molecular(d: dict) -> list:
    if not d:
        return []
    c5, at, h = d["c5_identity"], d["atomic_limit"], d["h2plus"]
    pv, pl, t = h["lcao_slater_1s"]["velocity"], h["lcao_slater_1s"]["length"], h["tdse"]
    ps = h.get("pyscf_aug_cc_pvtz")
    extra = ("" if not ps else f"; the sigma_g of PySCF (aug-cc-pVTZ) has its zeros at {ps['velocity']['omega_sfa']:.3f} (velocity) and "
             f"{ps['length']['omega_sfa']:.3f} a.u. (length) with the SFA's momentum")
    return [
        Cell("qrs-molecular-sfa-identity", "molecules/qrs", "atoms/sfa", "recombination factor C (max |C - 1|)",
             "a Gaussian sigma_g (R = 2, I_p = 0.6) and a Slater pi_u (R = 2.2, I_p = 0.8) channel, H11-H39 at 800 nm, 7 orientations, "
             "length and velocity forms, the plane-wave dipole as the exact one (cell qrs-sfa-identity for molecules)",
             float(c5["max"]), float(c5["tolerance"]), _status(float(c5["max"]), float(c5["tolerance"])),
             f"the multichannel QRS returns the SFA within {c5['max']:.1e} (response {c5['response_max']:.1e})", {"rows": c5["rows"]},
             "engines_qrs_molecular/molecular_qrs_identity_with_plane_waves"),
        Cell("qrs-molecular-atomic-limit", "molecules/qrs", "atoms/qrs", "recombination factor C (relative)",
             "one channel: the one-centre hydrogen 1s Dyson orbital with the exact Coulomb continuum, H11-H39 at 800 nm, three "
             "orientations, against qrs.qrs_factor with the SFA's hydrogenic dipole",
             float(at["max"]), float(at["tolerance"]), _status(float(at["max"]), float(at["tolerance"])),
             f"the molecular factor is the atomic one within {at['max']:.1e} at every orientation (response {at['response_max']:.1e})",
             {}, "engines_qrs_molecular/molecular_qrs_reduces_to_atomic_hydrogen"),
        Cell("qrs-molecular-3d-h2plus-minimum", "molecules/qrs", "molecules/3d-sae", "two-centre minimum (a.u. of photon energy)",
             "H2+ (R = 2) aligned with a 780 nm field of 2e14 W/cm^2, one short trajectory (dipole gated at 0.95 T; "
             "benchmarks/data/h2plus/h2plus_r2_gated.npz); LCAO sigma_g of hydrogen 1s functions, plane-wave dipole with the "
             "SFA's momentum k = sqrt(2 (w - I_p)), velocity form",
             float(h["difference"]), None, _status(float(h["difference"]), None),
             f"3D minimum {t['0.95']['minimum']:.3f} a.u. ({t['0.90']['minimum']:.3f} gated at 0.90 T); the plane-wave zeros with the "
             f"SFA's momentum at {pv['omega_sfa']:.3f} (velocity) and {pl['omega_sfa']:.3f} a.u. (length, beyond the classical cutoff "
             f"{h['classical_cutoff']:.2f}), with k = sqrt(2 w) at {pv['omega_k_sqrt2w']:.3f} and {pl['omega_k_sqrt2w']:.3f} a.u.{extra}; "
             "the exact two-centre continuum in the QRS factor is the open part",
             {"tdse": t, "lcao": h["lcao_slater_1s"], "pyscf": ps}, "engines_qrs_molecular/h2plus_minimum_documented"),
    ]


def _cells_irecs(d: dict) -> list:
    """No consistency cell for the shared irECS step: it changes no rung of the hierarchy (its results repeat bit for bit
    those of the private step)."""
    return []


def _cells_source3d(d: dict) -> list:
    i = d.get("identity") if d else None
    if not i:
        return []
    dev, tol = float(i["mean_max"]), 1e-12
    ff = d["field_free"]
    worst = max(ff, key=lambda c: c["deviation"] / c["bound"])
    return [Cell("atomic-kernel-3d", "source/atomic-kernel-3d", "atoms/3d-sae",
                 "mean dipole and acceleration of a kernel run (max relative deviation)", i["setup"], dev, tol, _status(dev, tol),
                 ("bit for bit" if i["mean_bit"] else f"{dev:.1e}") + "; the kernel itself: the field-free kernel equals the sum "
                 f"over the states of the same discretized Hamiltonian within {worst['deviation']:.1e} of its sum rule "
                 f"({worst['case']}, bound {worst['bound']:.1e}), the driven kernel with the absorber is positive semidefinite "
                 f"(smallest over largest eigenvalue {i['psd_dipole']:.1e}), and the accumulator route gives the same mode moments "
                 f"within {d['accumulator']['deviation']:.1e} of their Cauchy-Schwarz scale; the second-order truncation rests on "
                 "cell atomic-source-qed-fock (1D)",
                 {"stack_max": i["stack_max"], "mean_max": i["mean_max"], "psd_dipole": i["psd_dipole"],
                  "field_free": [{k: c[k] for k in ("case", "deviation", "bound")} for c in ff],
                  "accumulator": d["accumulator"]["deviation"]},
                 "engines_source3d/kernel_mean_is_the_solver_dipole")]


def _cells_manybody(d: dict) -> list:
    if not d or "c3" not in d:
        return []
    c1, c2, so, ts, x, c3 = d["c1"], d["c2"], d["so"], d["tsurff"], d["xenon"], d["c3"]
    m = x["models"]

    def txt(r):
        w = "open" if r["fwhm_ev"] is None else f"{r['fwhm_ev']:.0f} eV"
        return f"{r['peak_ev']:.0f} eV, FWHM {w}, {r['height_mb']:.0f} Mb"
    dev1, dev2, dev3 = float(c1["max_abs"]), float(c2["identity"]), float(c3["difference"])
    return [
        Cell("sae-polarization-zero", "atoms/sae-polarization", "atoms/3d-sae",
             "dipole, acceleration, norm and final state at alpha_c = 0 (largest absolute difference)", c1["setup"],
             dev1, 0.0, _status(dev1, 0.0),
             ("bit for bit" if c1["bitwise"] else f"{dev1:.1e}") + " against TDSE3DFEDVR; switched on, the static term shifts "
             f"the valence level by its first-order value (the remainder falls as alpha_c^2: ratio {c1['remainder_ratio']:.3f} "
             f"at alpha_c and alpha_c/2) and the screened coupling keeps the norm within {c1['norm_dev']:.0e} without "
             "absorber; no polarizability of Ar+ is built in",
             {"max_abs": dev1, "bitwise": bool(c1["bitwise"]), "remainder_ratio": c1["remainder_ratio"],
              "norm_dev": c1["norm_dev"]},
             "engines_manybody/zero_polarizability_is_the_sae_run_bit_for_bit"),
        Cell("tdcis-single-orbital", "atoms/tdcis", "atoms/3d-sae",
             "dipole of the one-electron TDCIS against the SAE TDSE in the same eigenbasis and propagator (largest "
             "absolute difference)", c2["setup"], dev2, 1e-11, _status(dev2, 1e-11),
             f"{dev2:.1e} on dipoles up to {c2['dipole_max']:.2f}; TDSE3DFEDVR (Crank-Nicolson) within its second-order "
             f"error ({c2['cn_errors'][0]:.1e} and {c2['cn_errors'][1]:.1e} at steps {c2['cn_steps'][0]:.3f} and "
             f"{c2['cn_steps'][1]:.3f}, ratio {c2['cn_ratio']:.3f} against {c2['cn_expected']:.3f}); the cross-section of the "
             f"CAP resolvent against the continuum states of tdse3d.continuum within {c2['sigma_length']:.1e} (length) and "
             f"{c2['sigma_velocity']:.1e} (velocity), the CAP flux its resonant part within {c2['sigma_flux']:.1e}; the "
             f"channel tSURFF against the SAE tSURFF within {c2['tsurff_vs_sae']:.1e} and against first-order theory within "
             f"{ts['tdcis_post_90_max']:.1e} (SAE: {ts['sae_post_90_max']:.1e}); the spin-orbital form with zero splitting "
             f"is the singlet form within {so['dipole']:.1e}",
             {"identity": dev2, "cn_errors": c2["cn_errors"], "cn_steps": c2["cn_steps"], "sigma_length": c2["sigma_length"],
              "sigma_velocity": c2["sigma_velocity"], "sigma_flux": c2["sigma_flux"], "tsurff_vs_sae": c2["tsurff_vs_sae"],
              "tsurff_first_order": ts["tdcis_post_90_max"], "spin_orbital": so["dipole"]},
             "engines_manybody/one_electron_tdcis_is_the_sae_tdse"),
        Cell("tdcis-xenon-giant-resonance", "atoms/tdcis-intrachannel", "atoms/tdcis",
             "peak of the xenon 4d giant resonance (eV)", x["setup"], dev3, None, _status(dev3, None),
             f"interchannel coupling (atoms/tdcis): {txt(m['full']['length'])} (velocity form {txt(m['full']['velocity'])}); "
             f"restricted to the active hole (atoms/tdcis-intrachannel): {txt(m['intra']['length'])}; without coupling: "
             f"{txt(m['none']['length'])}; measured: near {x['measured']['peak_ev']:.0f} eV, about "
             f"{x['measured']['fwhm_ev']:.0f} eV wide (Chen et al., Phys. Rev. A 91, 032503 (2015)); the criterion stated before the runs "
             f"(the maximum within {x['g2']['peak_tol_ev']:.0f} eV of {x['g2']['peak_ev']:.0f} eV, the FWHM within "
             f"{x['g2']['fwhm_tol_ev']:.0f} eV of {x['g2']['fwhm_ev']:.0f} eV) "
             + ("holds with interchannel coupling only" if c3["g2_full"] and not c3["g2_intra"] and not c3["g2_none"] else
                f"holds as follows: interchannel {c3['g2_full']}, intrachannel {c3['g2_intra']}, none {c3['g2_none']}")
             + "; the height depends on the gauge (CIS is not gauge invariant) and is not scored",
             {"peak_full": c3["peak_full"], "peak_intra": c3["peak_intra"], "peak_none": c3["peak_none"],
              "fwhm_full": c3["fwhm_full"], "fwhm_intra": c3["fwhm_intra"], "fwhm_none": c3["fwhm_none"],
              "height_full_mb": m["full"]["length"]["height_mb"], "height_full_velocity_mb": m["full"]["velocity"]["height_mb"],
              "height_intra_mb": m["intra"]["length"]["height_mb"], "measured_peak_ev": x["measured"]["peak_ev"],
              "measured_fwhm_ev": x["measured"]["fwhm_ev"], "g2_full": bool(c3["g2_full"]), "g2_intra": bool(c3["g2_intra"])},
             "engines_manybody/xenon_giant_resonance_needs_interchannel_coupling")]


def _cells_orbits(d: dict) -> list:
    if not d or "hydrogen" not in d:
        return []
    ch, h, a = d["checks"], d["hydrogen"], d["argon"]
    idn, zl, sp = ch["identity"], ch["z_limit"], ch["spa_numerical"]
    m = h["models"]
    cf, ct, sf = m["cqsfa_full"]["measures"], m["cqsfa_truncated"]["measures"], m["sfa"]["measures"]
    td = h["tdse"]
    crit = h["criteria"]
    rows = list(a["rows"].values())
    d1, d2, d3, d4 = float(idn["term_max_rel"]), float(sp["order1"]), float(cf["M5"]), float(a["max_abs_log10"])
    lo_e = min(r["cone20"]["enhancement"] for r in rows)
    hi_e = max(r["cone20"]["enhancement"] for r in rows)
    return [
        Cell("coulomb-orbits-sfa-identity", "atoms/coulomb-orbits", "atoms/sfa",
             "orbit amplitudes for Z = 0 (largest relative deviation of an orbit term from its saddle-point SFA term)",
             "hydrogen, 800 nm, 1e14 W/cm^2, two-cycle sin^2 pulse; three final momenta, forward grid 12 x 12 per "
             "half-cycle family", d1, float(idn["tolerance"]), _status(d1, float(idn["tolerance"])),
             f"{idn['n_orbits']} orbits for {idn['n_terms']} terms: terms {d1:.1e}, the sum {idn['M_max_rel']:.1e}, J - 1 "
             f"{idn['J3D_minus_1']:.1e}, types {idn['types']}, Maslov indices {idn['nu']}; as Z -> 0 the deviation falls as "
             f"Z ln(1/Z): " + ", ".join(f"{v:.3g}" for v in zl["deviation"]) + " at Z = 1e-2, 1e-3, 1e-4 (ratio "
             f"{zl['ratio']:.2f}, about 8 predicted)",
             {"identity": idn, "z_limit": zl},
             "engines_orbits/quantum_orbits_equal_the_saddle_point_sfa_for_zero_charge"),
        Cell("saddle-sfa-numerical-sfa", "atoms/coulomb-orbits", "atoms/sfa",
             "direct-electron amplitudes of the hydrogenic state (relative L2 deviation)",
             "hydrogen, 800 nm, 1e14 W/cm^2, three-cycle sin^2 pulse; 0.05-1.6 U_p, angles 0, 1 and pi rad; the numerical "
             "SFA of semiclassical.sfa_photoelectrons on 12001 time points",
             d2, float(sp["tol_order1"]), _status(d2, float(sp["tol_order1"])),
             f"with the first correction at the pole of the dipole {d2:.4f} (tolerance eps^2/2 = {sp['tol_order1']:.4f}); "
             f"order 0 {sp['order0']:.3f} (below eps = {sp['eps']:.3f}, the first-order error of the stationary phase at "
             "the pole)", dict(sp),
             "engines_orbits/saddle_point_sfa_within_second_order_of_the_numerical_sfa"),
        Cell("coulomb-orbits-3d-hydrogen", "atoms/coulomb-orbits", "atoms/3d-sae",
             "photoelectron (E, theta) density of the direct electrons (Hellinger distance)",
             h["setup"] + f"; {h['n_momenta']} final momenta; the 3D TDSE (length gauge, l_max 70, Coulomb tail cut at "
             "30-40 a.u., tSURFF at 40 a.u.)",
             d3, float(crit["M5"]), _status(d3, float(crit["M5"])),
             f"criteria stated before the comparison: envelope within {crit['M1']} decades rms, asymmetry within "
             f"{crit['M3']}, Hellinger at most {crit['M5']}. Full Coulomb potential: {cf['M1']:.2f} decades, asymmetry "
             f"{cf['M3']:.3f} against {td['asym']:.3f}, Hellinger {cf['M5']:.3f} (fails); with the TDSE's truncated "
             f"potential {ct['M1']:.2f}, {ct['M3']:.3f}, {ct['M5']:.3f}; the saddle-point SFA {sf['M1']:.2f}, {sf['M3']:.3f}, "
             f"{sf['M5']:.3f}; <cos^2 theta> {cf['M4']:.3f}, {ct['M4']:.3f} and {sf['M4']:.3f} against {td['cos2']:.3f}",
             {"cqsfa_full": cf, "cqsfa_truncated": ct, "sfa": sf, "tdse": {"asym": td["asym"], "cos2": td["cos2"]},
              "criteria": crit},
             "engines_orbits/quantum_orbits_against_the_3d_tdse_for_hydrogen"),
        Cell("coulomb-orbits-argon-plateau", "atoms/coulomb-orbits", "atoms/3d-sae",
             "back-rescattered plateau over direct electrons along the axis (|log10 classical/3D|)",
             a["setup"] + "; against the 3D TDSE of the photoelectron and bunching runs ",
             d4, float(a["tolerance_log10"]), _status(d4, float(a["tolerance_log10"])),
             "classical over 3D " + ", ".join(f"{r['cone20']['full_over_3d']:.2f}" for r in rows) + " (20 deg), "
             + ", ".join(f"{r['cone10']['full_over_3d']:.2f}" for r in rows) + " (10 deg) at x = "
             + ", ".join(f"{r['x']:g}" for r in rows) + "; with the Coulomb tail screened at 1 a.u. (the SFA's core) "
             + ", ".join(f"{r['cone20']['screened_over_3d']:.2f}" for r in rows) + " (20 deg); the first-Born SFA "
             + ", ".join(f"{r['sfa_tonglin'] / r['tdse3d']:.2f}" for r in rows) + f"; the Coulomb tail raises the measure "
             f"{lo_e:.2f}-{hi_e:.2f} times (20 deg) over the screened potential, against the gap " + ", ".join(
                 f"{r['gap_3d_over_qrs']:.1f}" for r in rows) + " of qrs-3d-photoelectron-plateau: classical Coulomb "
             "focusing explains part of that gap, and the classical ensembles with the full potential reach the 3D plateau "
             "within the factor 3",
             {"rows": a["rows"]},
             "engines_orbits/classical_argon_plateau_within_a_factor_3_of_3d")]


def _cells_nondipole(d: dict) -> list:
    c = d.get("checks", {}).get("dipole_limit") if d else None
    if not c:
        return []
    diff, tol = float(c["worst"]), float(c["tolerance"])
    r = d["checks"]["one_over_c"]["ratios"]
    return [Cell("nondipole-dipole-limit", "atoms/nondipole", "atoms/sfa",
                 "saddle times, actions, S'' and amplitudes of the direct electrons (max relative deviation)",
                 f"monochromatic circular field (F = {c['field']}, omega = {c['omega']}, zero-range s state with I_p = {c['Ip']}), "
                 "three momenta: c = inf and c = None against the closed forms of the dipole saddle-point SFA, c = 137 against "
                 "the closed forms with the 1/c terms",
                 diff, tol, _status(diff, tol),
                 f"worst relative deviation {c['worst_dipole']:.1e} for c -> inf and {c['worst_137']:.1e} at c = 137; the "
                 "amplitudes of 3-cycle sin^2 pulses (linear, elliptical, circular) converge to the dipole ones as 1/c (error "
                 "ratios " + ", ".join(f"{x:.4f}" for x in r) + " when c doubles from 1000)",
                 {"worst_dipole": c["worst_dipole"], "worst_137": c["worst_137"], "one_over_c_ratios": r},
                 "engines_nondipole/nondipole_dipole_limit_is_the_closed_form_sfa")]


def _cells_sampling(d: dict) -> list:
    c = d.get("cell") if d else None
    if not c:
        return []
    diff, tol = float(c["max_z"]), float(c["tolerance"])
    w = max(c["rows"], key=lambda r: abs(r["z"]))
    return [Cell("drive-gamma-law", "ensemble/trajectory", "source/gamma",
                 "shot-energy moments <E^p> of the temporal-mode drive (largest |deviation| / standard error)",
                 f"the temporal-mode BSVDriver(M) of drivers.sampling (relative pulse energies, log-strata, n = {c['n']} seeded "
                 "draws per M) against GammaIntensityLaw(1, M).moment(p) (shape k = M/2): p = 2, 3, 4; M = 1, 2, 4",
                 diff, tol, _status(diff, tol),
                 f"largest deviation {w['z']:+.2f} standard errors (M = {w['M']}, p = {w['p']:.0f}); relative standard errors up to "
                 f"{c['largest_relative_se']:.1e}",
                 {"rows": c["rows"], "n": c["n"]}, "engines_sampling/drive_gamma_law_cell")]


def _response_table_e(x) -> str:
    return f"{float(x):.0e}".replace("e+", "e")


def _cells_response_table(d: dict) -> list:
    tt, sd = (d.get("thin_target"), d.get("sfa_direct")) if d else (None, None)
    if not tt or not sd:
        return []
    out = []
    s = tt["settings"]
    lin, cub = tt["linear"], tt["cubic"]
    q = tt["orders"]
    i = int(np.argmax(lin["ratio"]))
    diff, tol = float(tt["difference"]), float(tt["tolerance"])
    out.append(Cell("response-table-thin-target", "atoms/response-table", "macro/thin-target",
                    "focal-averaged band yields H15-H45 (largest per-order |Y_table/Y_ref - 1| over the table's error estimate)",
                    f"argon (ppt_p), 800 nm, 8-cycle sin^2 pulses, {s['pts_per_cycle']} samples per cycle; the single-atom grid of "
                    f"{s['n_intensities']} intensities {_response_table_e(s['I_lo'])}-{_response_table_e(s['I_hi'])} W/cm^2 "
                    f"(consistency.thin_jet_rz); thin target at {_response_table_e(s['peak'])} W/cm^2, {s['focal_nodes']} "
                    f"shells down to {s['i_min_fraction']:g} of the peak; the "
                    "table ResponseTable.from_grid(value='band'), linear in ln I as the thin-target model",
                    diff, tol, _status(diff, tol),
                    f"largest ratio {diff:.3f} at H{q[i]:.0f}; |Y_table/Y_ref - 1| up to {max(abs(v) for v in lin['rel']):.3f} "
                    f"(H{q[int(np.argmax(np.abs(lin['rel'])))]:.0f}), the relative estimate {min(lin['estimate']):.2f}-"
                    f"{max(lin['estimate']):.2f}; with cubic interpolation in ln I the routes differ by up to "
                    f"{max(abs(v) for v in cub['rel']):.3f}, within the sum of the two estimates (largest share "
                    f"{tt['cubic_over_both_estimates']:.2f}): the thin-target model carries its own linear-interpolation error",
                    {"orders": q, "linear": {k: lin[k] for k in ("rel", "estimate", "ratio")},
                     "cubic": {k: cub[k] for k in ("rel", "estimate", "ratio")}},
                    "engines_response_table/thin_target_cell"))
    s = sd["settings"]
    diff, tol = float(sd["difference"]), float(sd["tolerance"])
    out.append(Cell("response-table-sfa-direct", "atoms/response-table", "atoms/sfa",
                    "focal averages of |D_q|^2, H11-H41 (largest |Y - Y_direct| over the stated bound)",
                    f"argon's short orbits (SFA, ppt_p depletion, orbit_partition), 800 nm, 8-cycle sin^2, {s['pts_per_cycle']} "
                    f"samples per cycle; the table on {s['n_intensities']} log-spaced intensities "
                    f"{_response_table_e(s['I_lo'])}-{_response_table_e(s['I_hi'])} W/cm^2; thin target, {s['focal_nodes']} "
                    f"shells from {s['i_min_fraction']:g} of the peak at peaks "
                    + ", ".join(_response_table_e(p) for p in s["peaks"]) + " W/cm^2",
                    diff, tol, _status(diff, tol),
                    f"largest ratio {diff:.3f}; |Y/Y_direct - 1| up to {sd['largest_relative']:.4f}; median relative "
                    f"leave-one-out error of the table {sd['median_relative_loo']:.4f}",
                    {"rows": [{k: r[k] for k in ("peak", "ratio", "rel")} for r in sd["rows"]]},
                    "engines_response_table/sfa_direct_cell"))
    return out


def _cells_sources_protocol(d: dict) -> list:
    """No consistency cell: the route agreement on the atom uses the setting of cell atomic-source-qed-fock
    (atomic-source-qed-fock) and does not duplicate it; the checks of record engines_sources_protocol carry the rest."""
    return []


def _cells_uppe(d: dict) -> list:
    c = d.get("c10") if d else None
    if not c:
        return []
    s = c["cases"]
    diff, tol = float(c["difference"]), float(c["tolerance"])
    r0 = c["rows"][0]
    return [Cell("uppe-envelope-limit", "macro/rzt", "propagation/uppe",
                 "on-axis peak intensity along z: dI = max_z |I_uppe/I_rzt - 1| at 20 and 40 fs with rho_nt T fixed, "
                 "difference |dI(40 fs)/dI(20 fs) - 1/2| (the envelope limit is first order in 1/(omega0 T))",
                 f"argon (I_p 0.5792, ADK), 800 nm, {r0['I0'] / 1e4:.1e} W/cm^2 at the focus of a w0 = 100 um beam in the "
                 "middle of a 2 cm jet; Kerr n2 = 1e-24 m^2/W, k'' = 2e-30 s^2/m, plasma and ionization losses in both models; "
                 "rho_nt = 5e24, 2.5e24 and 1.25e24 m^-3 at 20, 40 and 80 fs FWHM; propagate_driver "
                 f"({r0['nz']} steps) against propagate_uppe in the driver band 0.25-1.75 omega0 with the envelope model's "
                 f"dispersion (dispersion='gvd'); {r0['n_r']} radial points, 16 samples per cycle; peaks at the first radial "
                 "point",
                 diff, tol, _status(diff, tol),
                 "dI = " + ", ".join(f"{x['dI']:.2e} ({x['fwhm_fs']:.0f} fs, omega0 T0 = {x['wT']:.0f})" for x in s)
                 + f": ratios {c['ratio']:.3f} and {c['ratio_80_40']:.3f}, the first order; a-priori bounds "
                 "(phi_pl + phi_K)/(omega0 T0) " + ", ".join(f"{x['bound']:.1e}" for x in s) + "; the energy differences "
                 + ", ".join(f"{x['energy_difference']:.2e}" for x in s) + " of U0 are the UPPE's free-electron (drift) "
                 "work, which the envelope model omits, within " + ", ".join(f"{x['energy_residual']:.1e}" for x in s)
                 + f"; defocusing lowers the focal intensity by {-100 * s[1]['focus_vs_vacuum']:.1f} % at 40 fs",
                 {"cases": s, "ratio": c["ratio"], "ratio_80_40": c["ratio_80_40"]},
                 "engines_uppe/envelope_limit_cell")]


def _cells_thick(d: dict) -> list:
    c = d.get("c11") if d else None
    if not c:
        return []
    diff, tol = float(c["fields"]), float(c["tolerance"])
    ratio = c["pml_difference"] / c["mur_error"]
    return [Cell("maxwell-thick-film-limit", "solids/maxwell-thick", "solids/sbe-multiband",
                 "transmitted and reflected fields of a one-node SBE film: max |thick - film| (a.u.), the thick solver "
                 "(BatchedSBEMedium, maxwell_film's grid and Mur ends) against maxwell_film.propagate_film (SBEMedium)",
                 f"Rice-Mele chain (solids.tight_binding.rice_mele), {c['n_k']:.0f} k points, T2 = {c['T2']:.0f} a.u., "
                 f"{c['cell_density']:.0e} cells per bohr^3; one node of {c['dz']:.0f} bohr (L/lambda = "
                 f"{c['thickness_over_wavelength']:.1e}); pulse {c['incident']:.3f} a.u. at omega = {c['omega']:.3f} a.u. "
                 f"(tau {c['tau']:.0f} a.u.); S = 1/2",
                 diff, tol, _status(diff, tol),
                 f"fields {diff:.1e} a.u. against an incident {c['incident']:.0e}; layer currents within {c['currents']:.1e} "
                 f"(relative); the film's Lorentz medium {c['lorentz']:.1e}; with the thick solver's CPML ends the transmitted "
                 f"field differs by {c['pml_difference']:.3e}, the film's Mur error ({c['mur_error']:.3e} on the vacuum runs; "
                 f"ratio {ratio:.3f}); the film radiates {c['radiated']:.1e}",
                 {"fields": diff, "lorentz": c["lorentz"], "currents": c["currents"], "pml_difference": c["pml_difference"],
                  "mur_error": c["mur_error"], "pml_over_mur": ratio, "radiated": c["radiated"]},
                 "engines_thick_crystals/thick_equals_film")]


def _dephasing_excitonic_cells(d: dict) -> list:
    c13, c14 = (d.get("c13"), d.get("c14")) if d else (None, None)
    if not (c13 and c14):
        return []
    diff13, tol13 = float(c13["difference"]), float(c13["tolerance"])
    diff14 = float(c14["max_difference"])
    return [Cell("sbe-dephasing-houston", "solids/dephasing", "solids/sbe-bands",
                 "current along the field: max |Wannier - Houston| / max |j| at 300 steps per cycle",
                 f"Rice-Mele chain (t1 = 0.05, t2 = 0.03, delta = 0.06 hartree, a = 8 bohr) on the band solver's {c13['n_k']} k "
                 f"points, a {c13['n_cycles']}-cycle sin^2 pulse of {c13['E0']} a.u. at {c13['omega']} a.u., T2 = {c13['T2']:.0f} "
                 f"a.u.; the smooth operator ({c13['width_mev']:.0f} meV) of solids.dephasing against solids.sbe_bands (bands "
                 f"tabulated at {c13['n_tab']} points); tolerance: the sum of both solvers' step-halving errors (cell sbe-dephasing-houston)",
                 diff13, tol13, _status(diff13, tol13),
                 f"difference {diff13:.2e} against the step-halving errors {c13['error_wannier']:.2e} (Wannier) + "
                 f"{c13['error_houston']:.2e} (Houston); {c13['difference_coarse']:.2e} at 150 steps per cycle (ratio "
                 f"{c13['ratio']:.2f}: second order)",
                 {"difference": diff13, "difference_coarse": float(c13["difference_coarse"]), "ratio": float(c13["ratio"]),
                  "error_wannier": float(c13["error_wannier"]), "error_houston": float(c13["error_houston"])},
                 "engines_dephasing/wannier_dephasing_agrees_with_the_houston_gauge"),
            Cell("excitonic-sbe-identity", "solids/excitonic", "solids/sbe-multiband",
                 "current and conduction population: max |excitonic SBE without interaction - SBE|",
                 "the soft-Coulomb kernel (s = 0.3, a = 8 bohr, lambda = 100 bohr) scaled by zero through the full "
                 "predictor-corrector of solids.excitonic: Rice-Mele with B displaced by 2 bohr, 8 k points, coherent, with "
                 "T2 = 200 and T1 = 1000 a.u., and with the smooth operator; the parabolic two-band model in the mixed gauge on "
                 "a 1D box grid",
                 diff14, 0.0, _status(diff14, 0.0),
                 (f"bit for bit in all {c14['n_cases']} cases" if c14["identical"] else f"largest difference {diff14:.1e}"),
                 {"max_difference": diff14, "identical": bool(c14["identical"])},
                 "engines_excitonic/excitonic_without_interaction_is_the_sbe")]


def _cells_stochastic(d: dict) -> list:
    c = d.get("cells") if d else None
    if not c:
        return []
    lo, dr, tol = c["local"], c["dressed"], float(c["tolerance"])
    scan = [s["deviation"][1] for s in d.get("helium_scan", [])]
    obs = ("transmission in the window: ||T_ghost - [x_p + Res_lam (T_direct - x_p)]|| / ||x_p + Res_lam (T_direct - x_p)|| "
           "over the lit channels, T_ghost from the transmitted energy of every shot, T_direct = <I>/<|E_in|^2> resolved")
    par = (f"helium n <= 5, l <= 2, linewidth 0.05 eV; {c['n_modes']} BSV sub-teeth of a 10 fs XUV around H14.5 of 800 nm "
           f"(independent squeezed-vacuum amplitudes, incident rank {c['rank']}); NL = 0.2; {c['n_shots']} shots, noise-free "
           f"buckets of {c['window_ev'][0]:.2f}-{c['window_ev'][1]:.2f} eV; IR 2e12 W/cm^2, 10 fs")
    chk = "engines_stochastic/ata_ghost_matches_the_resolved_transmission"
    vals = {k: c[k] for k in ("rank", "n_modes", "n_shots", "tolerance", "window_ev")}
    return [Cell("ata-ghost-local", "atto/ata-ghost", "atto/ata-bound", obs, par + ", 48 fs before the XUV",
                 float(lo["deviation"]), tol, _status(float(lo["deviation"]), tol),
                 f"the response is local to {lo['nonlocality']:.1e} (the kernel's discretization); T_ghost - "
                 f"[x_p + Res (T_direct - x_p)] = X_lam dy within {lo['identity']:.1e} (bound {lo['identity_bound']:.1e}); "
                 f"largest |dOD| {lo['max_abs_dOD']:.1e}", {**vals, "local": lo}, chk),
            Cell("ata-ghost-dressed", "atto/ata-ghost", "atto/ata-bound", obs, par + ", overlapping the XUV (delay 0)",
                 float(dr["deviation"]), None, _status(float(dr["deviation"]), None),
                 f"the dressing mixes frequencies (||dI|| / ||I|| = {dr['nonlocality']:.2e}): the bucket regression and the "
                 f"ratio of the mean spectra are different estimators of a non-local response; the difference stays at "
                 f"{min(scan):.2e}-{max(scan):.2e} from {d['helium_scan'][0]['N']} to {d['helium_scan'][-1]['N']} shots; "
                 f"largest |dOD| {dr['max_abs_dOD']:.2f}", {**vals, "dressed": dr, "scan_deviation": scan}, chk)]


def _cells_adapters(d: dict) -> list:
    return []


def _engine_atoms_media_cells() -> list:
    """The cells of the atom and medium engines, from the shipped benchmarks/data/engines/*.json."""
    out = []
    out.extend(_cells_pearcey(_engine_part("pearcey")))
    out.extend(_cells_qrs_molecular(_engine_part("qrs_molecular")))
    out.extend(_cells_irecs(_engine_part("irecs")))
    out.extend(_cells_source3d(_engine_part("source3d")))
    out.extend(_cells_manybody(_engine_part("manybody")))
    out.extend(_cells_orbits(_engine_part("orbits")))
    out.extend(_cells_nondipole(_engine_part("nondipole")))
    out.extend(_cells_sampling(_engine_part("sampling")))
    out.extend(_cells_response_table(_engine_part("response_table")))
    out.extend(_cells_sources_protocol(_engine_part("sources_protocol")))
    out.extend(_cells_uppe(_engine_part("uppe")))
    out.extend(_cells_thick(_engine_part("thick")))
    out.extend(_dephasing_excitonic_cells(_engine_part("dephasing_excitonic")))
    out.extend(_cells_stochastic(_engine_part("stochastic")))
    out.extend(_cells_adapters(_engine_part("adapters")))
    return out


def _qprop_cells() -> list:
    """The 3D level against Qprop 3.2, an independent code (the 3D hydrogen ensemble runs, Qprop noble-gas runs and
    native 3D TDSE runs, stored comparisons)."""
    r7 = _native_tdse3d_runs()
    if r7 is None or "r7_10" not in r7:
        return []
    r10, ar = r7["r7_10"], r7["r7_11"]["Ar"]
    s = r10["saturation"]
    rel = s["I_sat_native"] / s["I_sat_qprop"] - 1.0
    out = [Cell("3d-qprop-saturation", "atoms/3d-sae", "external/qprop-3d", "saturation intensity (relative)",
                "hydrogen, 800 nm, 8-cycle sin^2 pulse, 90 % depletion", float(rel), 0.01, _status(float(rel), 0.01),
                f"native {s['I_sat_native']:.4e} against Qprop's curve {s['I_sat_qprop']:.4e} W/cm^2 ({s['points']} intensities)", {},
                "tdse3d_against_qprop/native_saturation_matches_qprop")]
    ok_rows = [r for r in r10["rows"] if r["end_status"] == "ok"]
    de = max(abs(r["end"] - r["qprop"]["end"]) for r in ok_rows)
    dd = max(abs(r["depletion"] / r["qprop"]["depletion"] - 1.0) for r in r10["rows"])
    dp = max(abs(r["plateau_db"] - r["qprop"]["plateau_db"]) for r in ok_rows)
    out.append(Cell("3d-qprop-rows", "atoms/3d-sae", "external/qprop-3d", "-25 dB end (orders)",
                    "hydrogen, 800 nm, 8 cycles, the stored rows (length and velocity gauge)", float(de), 0.1, _status(float(de), 0.1),
                    f"ends within {de:.3f} order, depletion within {100 * dd:.2f} %, plateaus within {dp:.2f} dB", {},
                    "tdse3d_against_qprop/native_rows_match_qprop_at_220_samples"))
    a = r10["ati"]
    ry = a["yield_0p005_2au"] / a["stored_yield"] - 1.0
    out.append(Cell("3d-qprop-photoelectrons", "atoms/3d-sae", "external/qprop-3d", "photoelectron yield over 0.005-2 a.u. (relative)",
                    "hydrogen, 800 nm, 1e14 W/cm^2: native tSURFF against Qprop's i-SURFV", float(ry), 0.05, _status(float(ry), 0.05),
                    f"yield {a['yield_0p005_2au']:.4f} against {a['stored_yield']:.4f}; ATI spacing {a['peak_spacing_au']:.4f} a.u.", {},
                    "tdse3d_against_qprop/native_photoelectrons_match_qprop"))
    out.append(Cell("3d-qprop-argon", "atoms/3d-sae", "external/qprop-3d", "saturation intensity of argon (relative)",
                    "argon (Tong-Lin), closed 3p shell, 800 nm, 8 cycles", float(ar["isat_against_qprop_noble_gas_runs"]), 0.02,
                    _status(float(ar["isat_against_qprop_noble_gas_runs"]), 0.02),
                    f"native length gauge against the Qprop noble-gas runs' velocity gauge; P(m = 1) within {ar['max_abs_P_m1_difference']:.4f}", {},
                    "tdse3d_saturation/argon_length_gauge_saturation_confirms_the_velocity_gauge"))
    r9 = _headroom_replicas_runs()
    if r9 is not None:
        q = r9["r9_1"]
        out.append(Cell("3d-qprop-velocity-rows", "atoms/3d-sae", "external/qprop-3d", "-25 dB end (orders)",
                        "hydrogen, 800 nm, 8 cycles, velocity gauge, the output by the headroom (the headroom and replica runs of 2026-10-15)",
                        float(q["max_abs_row_difference"]), 0.1, _status(float(q["max_abs_row_difference"]), 0.1),
                        "ends within %.3f order of Qprop's, depletion within %.2f %%" % (q["max_abs_row_difference"],
                                                                                       100 * q["max_rel_row_depletion_difference"]),
                        {}, "tdse3d_against_qprop/velocity_rows_with_the_output_by_the_headroom_match_qprop"))
        out.append(Cell("3d-qprop-node-ensembles", "atoms/3d-sae", "external/qprop-3d", "-25 dB ensemble end (orders)",
                        "hydrogen, single-mode BSV at 2.0 and 2.5e14 W/cm^2, 16 nodes, the output by the headroom",
                        float(q["max_abs_ensemble_difference"]), 0.2, _status(float(q["max_abs_ensemble_difference"]), 0.2),
                        "; ".join("%.1e W/cm^2 H%.3f against H%.3f" % (e["mean_I"], e["end"], e["end_qprop"]) for e in q["ensembles"]),
                        {}, "tdse3d_against_qprop/ensembles_with_the_output_by_the_headroom_match_qprop"))
        m = r9["r9_6"]
        tr = m["transfer"]["calibrated:ar_800nm_8c_ppt_p_3d"]
        out.append(Cell("rates-ar-1600-transfer", "atoms/sfa", "atoms/3d-sae", "saturation intensity (relative)",
                        "argon, closed 3p shell, 1600 nm, 13 cycles: the 800 nm calibration without refitting (the headroom and replica runs of 2026-10-15)",
                        float(tr["I_sat_rel_error"]), 0.02, _status(float(tr["I_sat_rel_error"]), 0.02),
                        "%.4e against the 3D %.4e W/cm^2; depletion within %.1f %% over 0.5-2 I_sat (the plain ppt_p rate %+.1f %%)" % (
                            tr["I_sat"], m["I_sat_3d"], 100 * tr["max_rel_depletion_error_0p5_2_Isat"], 100 * m["transfer"]["ppt_p"]["I_sat_rel_error"]),
                        {}, "tdse3d_saturation/the_800_nm_map_transfers_to_1600_nm"))
    return out


def _fmt(x, fmt="%.3g") -> str:
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else fmt % x


def _qrs_scid_cells(r10s: dict) -> list:
    """The cells of the QRS, SCID and GPU runs, with the harmonics of helium and argon completed and argon's plateau
    repeated on a converged grid by the converged-plateau runs (benchmarks/data/long_runs/2026-10-22_converged_plateau.json,
    ``qrs_scid_gpu``)."""
    pa = (r10s or {}).get("qrs_scid_gpu")
    if not pa:
        return []
    out = []
    p2 = pa["pa2"]
    rows, us, diag = p2["rows"], p2["usable"], p2["diagnostics"]
    w, tol = float(p2["worst_db"]), float(p2["tolerance_db"])
    out.append(Cell("qrs-3d-harmonics", "atoms/qrs", "atoms/3d-sae", "odd-harmonic peak heights above threshold to N_c (rms dB after the mean)",
                    f"helium and argon at 800 and 1600 nm, 8-cycle sin^2 pulses, the {p2['n_usable']} configurations whose native 3D runs "
                    "are converged and agree with Qprop 3.2 within 1 dB (the QRS, SCID and GPU runs and the converged-plateau "
                    "runs)", w, tol, _status(w, tol),
                    "QRS-corrected SFA against the native 3D TDSE: " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(us.items()))
                    + " dB (the plain SFA " + ", ".join(f"{rows[k]['rms_db_sfa']:.1f}" for k in sorted(us)) + " dB); without the "
                    "first two orders above threshold and the tilt across the plateau "
                    f"{min(diag[k]['rms_without_first_two_and_tilt'] for k in us):.1f}-{max(diag[k]['rms_without_first_two_and_tilt'] for k in us):.1f} "
                    "dB: QRS corrects the recombination step, not the SFA's returning wave packet",
                    {"rows": {k: {kk: v.get(kk) for kk in ("rms_db_qrs", "rms_db_sfa", "phase_rms_qrs", "usable", "decided_in")}
                              for k, v in rows.items()}, "diagnostics": diag},
                    "qrs_against_3d/qrs_within_3db_of_3d_harmonics"))
    qp = {k: float(v["qprop_rms_db"]) for k, v in rows.items()}
    wq = max(qp, key=qp.get)
    out.append(Cell("3d-qprop-harmonics", "atoms/3d-sae", "external/qprop-3d", "harmonic spectra over the plateau (rms dB)",
                    f"helium and argon at 800 and 1600 nm, 8-cycle sin^2 pulses, the {len(qp)} configurations of the QRS, SCID and GPU "
                    "runs and the converged-plateau runs: the native solver against Qprop 3.2 on the same pulses", qp[wq], 1.0, _status(qp[wq], 1.0),
                    ", ".join(f"{k} {v:.2f}" for k, v in sorted(qp.items())) + f" dB; {wq}: the native partners within "
                    + _fmt(rows[wq].get("partner_lmax_rms_db"), "%.2f") + " dB (l_max) and " + _fmt(rows[wq].get("partner_dt_rms_db"), "%.2f")
                    + " dB (dt), Qprop moved 0.09 dB from l_max 120 to 150: a code-to-code difference that neither explains; the "
                    "configuration does not enter qrs-3d-harmonics", {"rms_db": qp},
                    "tdse3d_against_qprop/native_and_qprop_harmonics_within_1db"))
    p3 = pa["pa3"]
    c3, r3 = p3["cell"], p3["rows"]
    v3, t3 = float(c3["value_log10"]), float(c3["tolerance_log10"])
    xs = sorted(r3)
    out.append(Cell("qrs-3d-photoelectron-plateau-coulomb", "atoms/qrs", "atoms/3d-sae",
                    "backscattering plateau height with the Coulomb tail cut at 20 a.u. (|log10 3D/QRS|)",
                    "argon, closed 3p shell, 800 nm, 0.35-0.7 x 4.25e14 W/cm^2: the 3D TDSE with the Tong-Lin potential cut at 20 a.u. "
                    "on the converged grids (the converged-plateau runs of 2026-10-22, with the absorber beyond the electron's "
                    "excursion) against the first-Born SFA times the QRS factor", v3, t3, _status(v3, t3),
                    "3D over SFA x QRS " + ", ".join(f"{r3[x]['cut20_over_qrs']:.2f}" for x in xs) + " (the QRS, SCID and GPU runs' grid, the absorber inside the excursion: "
                    + ", ".join(f"{r3[x]['qrs_scid_gpu_cut20_over_qrs']:.1f}" for x in xs) + "); cut at 10 a.u. "
                    + ", ".join(f"{r3[x]['cut10_over_qrs']:.1f}" for x in xs) + ", the full potential "
                    + ", ".join(f"{r3[x]['full_over_qrs']:.2f}" for x in xs) + ": the factor survives the cut at 10 a.u., so the "
                    "potential's tail does not carry it; the R = 80 partners move the measure by less than 1 %",
                    {"rows": r3}, "photoelectron_plateau_3d/coulomb_tail_plateau_within_a_factor_3"))
    p4, cc = pa["pa4"], pa["pa4_convergence"]
    db = max(float(v["native_vs_scid_rms_db"]) for v in p4.values())
    dp = max(float(v["ground_population_relative_difference"]) for v in p4.values())
    out.append(Cell("scid-3d-live", "atoms/3d-sae", "external/scid-tdse", "harmonic spectra H9-N_c (rms dB) and the ground-state population",
                    "hydrogen, 800 nm, 8-cycle sin^2 pulses, 1.0-2.5e14 W/cm^2: the native FE-DVR solver against SCID-TDSE (velocity "
                    "gauge, uniform grid dr 0.2) run on the cluster", db, 1.0, _status(db, 1.0),
                    ", ".join(f"{k} {v['native_vs_scid_rms_db']:.3f} dB" for k, v in sorted(p4.items()))
                    + f"; ground populations within {dp:.1e} (tolerance 1 %); SCID-TDSE against the stored Qprop spectra within "
                    f"{max(v['scid_vs_stored_qprop_rms_db'] for v in p4.values()):.3f} dB; its dt/2 and l_max 150 partners move its "
                    f"ground population by {cc['dt_half']['P_ground_rel']:.0e} and {cc['l_max_150']['P_ground_rel']:.0e}",
                    {"rows": p4, "convergence": cc}, "tdse3d_against_scid/native_agrees_with_scid_tdse"))
    return out


def _converged_plateau_cells(r10s: dict) -> list:
    """The converged-plateau runs: argon's photoelectron plateau end on converged 3D grids against the SFA. Their plateau
    heights decide sfa-3d-photoelectron-plateau and qrs-3d-photoelectron-plateau, and their few-mode run
    fewmode-ensemble."""
    s2 = (r10s or {}).get("s2")
    if not s2:
        return []
    rows = s2["rows"]
    ws = float(max((v["deviation_from_sfa"] for v in rows.values()), key=abs))
    tol = float(s2["tolerance"])
    return [Cell("sfa-3d-photoelectron-plateau-end", "atoms/sfa", "atoms/3d-sae",
                 "back-rescattered plateau end along the polarization (relative)",
                 "argon, closed 3p shell, 800 nm, 8-cycle sin^2 pulses, 0.35-0.8 x 4.25e14 W/cm^2: the break point of the 3D TDSE "
                 "on converged grids (the converged-plateau runs of 2026-10-22) against the SFA of the same pulses with the p-shell depletion",
                 ws, tol, _status(ws, tol),
                 "3D against SFA " + ", ".join(f"{x} {100 * v['deviation_from_sfa']:+.1f} %" for x, v in sorted(rows.items()))
                 + "; against 10.007 Up + 0.538 Ip " + ", ".join(f"{100 * v['deviation_from_law']:+.1f} %" for _, v in sorted(rows.items()))
                 + "; the l_max 200 and R = 80 partners move the end by at most "
                 + f"{100 * max(v['partner_end_change_max'] for v in rows.values()):.1f} %: above 0.5 x 4.25e14 W/cm^2 the 3D end lies "
                 "7 % below the SFA's", {"rows": rows}, "photoelectron_plateau_3d/plateau_end_within_6pct_of_the_sfa_on_converged_grids")]


#: the levels compared by each cell that the runs of 2026-10-22 decide, and the check that carries it
_PB_CELLS = {
    "tdcis-xenon-giant-resonance-rmt": ("atoms/tdcis", "external/rmt", "tdcis_xenon_hhg/rmt_cross_sections_scored"),
    "tdcis-xenon-4d-rmt": ("atoms/tdcis", "external/rmt", "tdcis_xenon_hhg/rmt_cross_sections_scored"),
    "tdcis-xenon-hhg-enhancement": ("atoms/tdcis-intrachannel", "atoms/tdcis", "tdcis_xenon_hhg/strong_field_tdcis_ran"),
    "tdcis-xenon-hhg-rmt": ("atoms/tdcis", "external/rmt", "tdcis_xenon_hhg/strong_field_tdcis_ran"),
    "tdcis-argon-channels": ("atoms/tdcis-intrachannel", "atoms/tdcis", "tdcis_argon_channels/channels_complete"),
    "tdcis-argon-sae-plateau": ("atoms/3d-sae", "atoms/tdcis", "tdcis_argon_channels/channel_runs_physical"),
    "atomic-kernel-3d-production": ("source/atomic-kernel-3d", "atoms/3d-sae", "atomic_kernel_3d/kernel_converged_in_l_max"),
    "uppe-luna": ("propagation/uppe", "external/luna", "uppe_against_luna/uppe_against_luna"),
    "uppe-luna-envelope-limit": ("macro/rzt", "external/luna", "uppe_against_luna/envelope_limit_against_luna_at_rtol_1e7"),
    "uppe-rzt-gas-cell": ("macro/rzt", "propagation/uppe", "uppe_against_luna/gas_cell_band"),
    "coulomb-orbits-3d-hydrogen-full-tail": ("atoms/coulomb-orbits", "atoms/3d-sae", "coulomb_orbits_against_3d/quantum_orbits_against_the_full_tail_3d"),
    "coulomb-orbits-scts-3d-hydrogen": ("atoms/coulomb-orbits", "atoms/3d-sae", "coulomb_orbits_against_3d/scts_against_the_full_tail_3d"),
    "coulomb-orbits-etraj": ("atoms/coulomb-orbits", "external/etraj", "coulomb_orbits_against_3d/orbits_against_etraj"),
    "coulomb-orbits-argon-plateau": ("atoms/coulomb-orbits", "atoms/3d-sae", "coulomb_orbits_against_3d/classical_argon_plateau_at_2pct_precision"),
    "attoclock-hydrogen": ("atoms/nondipole", "atoms/3d-sae", "attoclock_3d/attoclock_documented"),
    "response-table-3d": ("atoms/response-table", "atoms/3d-sae", "response_tables_3d/norm_and_depletion"),
    "qrs-molecular-3d-h2plus-tilted": ("molecules/qrs", "molecules/3d-sae", "two_centre_minimum_3d/qrs_minimum_shift_with_the_angle"),
    "excitonic-hbn-harmonics": ("solids/sbe-multiband", "solids/excitonic", "hbn_excitons/hbn_excitons_documented"),
}


def _tdcis_uppe_orbits_cells(pb: dict, existing: dict) -> list:
    """The cells of the TDCIS, UPPE and orbit runs (benchmarks/data/long_runs/2026-10-22_tdcis_uppe_orbits.json) with the
    merge's verdicts: ``incomplete`` is ``pending``, the comparison waiting for runs named in the detail. The
    cluster-scale coulomb-orbits-argon-plateau is the cell; the local estimate is kept in its values."""
    C = (pb or {}).get("cells") or {}
    if not C:
        return []
    rmt = pb.get("rmt", {})
    out = []

    def add(cid, observable, parameters, diff, tol, detail, values):
        if cid not in C:
            return
        lo, hi, chk = _PB_CELLS[cid]
        v = C[cid]["verdict"]
        out.append(Cell(cid, lo, hi, observable, parameters, None if diff is None else float(diff), tol,
                        "pending" if v == "incomplete" else v, detail, values, chk))

    for cid, form in (("tdcis-xenon-giant-resonance-rmt", "the three ionic targets 4d^-1, 5s^-1 and 5p^-1"),
                      ("tdcis-xenon-4d-rmt", "the 4d^-1 target alone")):
        r = rmt.get(cid, {})
        if cid not in C:
            continue
        lo, hi, chk = _PB_CELLS[cid]
        obs = "peak of the photoabsorption cross-section over 60-200 eV (eV; the FWHM within 10 eV)"
        par = (f"xenon, weak pulse: RMT (R-matrix with time dependence, {form}, L_max 1, outer box 403.2 a.u.) against the shipped "
               f"TDCIS curve '{r.get('tdcis_curve', '?')}' (length form)")
        if r.get("verdict") in ("consistent", "inconsistent"):         # the base runs' cross-sections
            out.append(Cell(cid, lo, hi, obs, par, abs(float(r["peak_difference_ev"])), 5.0, r["verdict"],
                            f"RMT's base run: peak {r['rmt_peak_ev']:.2f} eV, FWHM {r['rmt_fwhm_ev']:.2f} eV against TDCIS's "
                            f"{r['tdcis_peak_ev']:.2f} and {r['tdcis_fwhm_ev']:.2f} eV ({r['peak_difference_ev']:+.2f} and "
                            f"{r['fwhm_difference_ev']:+.2f} eV; tolerances 5 and 10 eV); the 806.4 a.u. box moves RMT's peak by "
                            f"{r['box_806_change_ev']['peak']:+.2f} eV and its FWHM by {r['box_806_change_ev']['fwhm']:+.2f} eV (RMT's "
                            "rule: below 1 eV). The cross-sections are the operator's (the library's absorption_cross_section with "
                            "RMT's field interpolated to the dipole's times; with the library's pulse instead the peak moves by "
                            f"{r['library_pulse_peak_change_ev']:.3f} eV); the merge's own reader reruns them in the next cluster "
                            "round", {"rmt": r, "criterion": C[cid].get("criterion")}, chk))
            continue
        add(cid, obs, par, None, 5.0,
            "pending: RMT's weak-pulse runs are on the cluster, but the merge's reader required the field on the "
            "dipole's samples and RMT writes it at t + dt/2; the reader takes the mid-step field, and the merge runs again with it",
            {"diagnostic": r, "criterion": C[cid].get("criterion")})
    add("tdcis-xenon-hhg-enhancement", "harmonic yield with over without interchannel coupling, 60-125 eV (largest 5 eV bin ratio)",
        "xenon at 1.69 um and 1.7e14 W/cm^2, velocity form (Pabst and Santra's pulse, Phys. Rev. Lett. 111, 233005 (2013))", None, 0.5,
        "pending: the six strong-field TDCIS runs stopped at set-up on the Hartree-Fock kernel's overflow at multipoles "
        "k >= 58 (manybody.hartree_fock handles them); stated before the runs: the largest bin ratio within a factor "
        "3.16 of the published order of magnitude (|log10(ratio/10)| <= 0.5) and the 90-110 eV ratio above 1",
        {"criterion": C["tdcis-xenon-hhg-enhancement"].get("criterion"), "published": C["tdcis-xenon-hhg-enhancement"].get("published")})
    add("tdcis-xenon-hhg-rmt", "harmonic yields over 30-150 eV (rms dB over 5 eV bins after the mean)",
        "xenon at 1.69 um and 1.7e14 W/cm^2, length form: RMT against TDCIS with interchannel coupling on the same pulse", None, 3.0,
        "pending: waits for the strong-field TDCIS runs (the kernel overflow) and for RMT's strong-field runs, whose two 256-rank "
        "calibrations gave no step output (not diagnosed)", {"criterion": C["tdcis-xenon-hhg-rmt"].get("criterion")})
    if "tdcis-argon-channels" in C:
        rw = C["tdcis-argon-channels"]["rows"]
        xs = sorted(rw)
        add("tdcis-argon-channels", "the 3s share of the photoelectron yield and the plateau with over without interchannel coupling",
            "argon, 800 nm, 0.35, 0.5 and 0.7 x 4.25e14 W/cm^2: channel-resolved TDCIS (3p m = 0, 3p m = 1, 3s) with and without "
            "interchannel coupling", None, None,
            "pending: the l_max partner at x = 0.5 stopped at the same Hartree-Fock kernel overflow; from the six base runs the 3s "
            "share is " + ", ".join(f"{rw[x]['share_3s_full']:.1e}" for x in xs) + " with coupling ("
            + ", ".join(f"{rw[x]['share_3s_intra']:.0e}" for x in xs) + " without) and the plateau with over without coupling "
            + ", ".join(f"{rw[x]['plateau_full_over_intra']:.2f}" for x in xs) + "; documented once the partner is in (no published "
            "reference is scored)", {"rows": rw})
    if "tdcis-argon-sae-plateau" in C:
        c = C["tdcis-argon-sae-plateau"]
        rw, ro = c["rows"], c.get("rows_other_source") or {}
        xs = sorted(rw)
        dmax = max(abs(np.log10(rw[x]["tdcis_3p_over_sae"])) for x in xs)
        add("tdcis-argon-sae-plateau", "back-rescattered plateau of the 3p channels over the SAE's (|log10 TDCIS/SAE|)",
            "argon, 800 nm, 0.35, 0.5 and 0.7 x 4.25e14 W/cm^2: the plateau measure of TDCIS with interchannel coupling against the "
            "3D SAE with the tail cut at 40 a.u. on the converged grids (the converged-plateau runs of 2026-10-22)", dmax, None,
            "TDCIS over SAE " + ", ".join(f"{rw[x]['tdcis_3p_over_sae']:.2f}" for x in xs)
            + ("" if not ro else " (with the SAE run on the grid with the absorber inside the excursion: "
               + ", ".join(f"{ro[x]['tdcis_3p_over_sae']:.2f}" for x in sorted(ro)) + ")")
            + ": the coupling between the holes moves the plateau by at most 25 % from the SAE's, so interchannel coupling does not "
            "explain the gap of qrs-3d-photoelectron-plateau", {"rows": rw, "rows_phase_a_grid": ro})
    if "atomic-kernel-3d-production" in C:
        c = C["atomic-kernel-3d-production"]
        a, b = float(c["value_30_60_db"]), float(c["value_60_90_db"])
        add("atomic-kernel-3d-production", "photon numbers, coherent and connected parts of H3-H21 (rms dB between l_max partners)",
            "hydrogen, 800 nm, 1e14 W/cm^2, two and eight cycles: the 3D kernel source in production (the accumulator route with a "
            "source time at every step) at l_max 30, 60 and 90", max(a, b), float(c["tolerance_db"]),
            f"l_max 30 to 60: {a:.2f} dB, 60 to 90: {b:.2f} dB rms (tolerance 1 dB, stated before the runs): the production kernel is "
            "converged at l_max 60", {"value_30_60_db": a, "value_60_90_db": b})
    if "uppe-luna" in C:
        lc = (pb.get("families", {}).get("pb4") or {}).get("luna_cases", {})
        c10 = {k: v["luna"]["I"] for k, v in lc.items() if k.startswith("c10")}
        ar = lc.get("ar1bar10cm", {}).get("luna", {})
        add("uppe-luna", "on-axis peak intensity along z (largest relative difference)",
            "the library's UPPE against Luna.jl v0.6.2 (radial, field-resolved): cell uppe-envelope-limit's three cases (argon, 800 nm, 20, 40 and 80 fs, "
            "21 positions) and a 1-bar, 10-cm argon cell", max(c10.values()) if c10 else None, 2e-4,
            "the three cases: dI " + ", ".join(f"{v:.2e} ({k[4:]})" for k, v in sorted(c10.items())) + " against 2e-4 (energies within "
            + _fmt(max((v["luna"]["U"] for k, v in lc.items() if k.startswith("c10")), default=None), "%.1e") + ", spectra within "
            + _fmt(max((v["luna"]["S_db"] for k, v in lc.items() if k.startswith("c10")), default=None), "%.3f") + " dB); Luna.jl's own "
            "rtol partner moves c10_40fs by 1.19e-3, the size of the gap (that case is incomplete by the merge's rule); the argon "
            f"cell consistent (dI {_fmt(ar.get('I'), '%.1e')} against 0.02, energy {_fmt(ar.get('U'), '%.1e')} against 1e-3)",
            {"per_case": C["uppe-luna"].get("per_case"), "luna_cases": lc})
    if "uppe-luna-envelope-limit" in C:
        c = C["uppe-luna-envelope-limit"]
        dl, dk = c["dI_luna"], c["dI_library"]
        add("uppe-luna-envelope-limit", "dI = max_z |I_uppe/I_envelope - 1| at 20 and 40 fs, difference |dI(40)/dI(20) - 1/2|",
            "cell uppe-envelope-limit's measure with Luna.jl's UPPE in place of the library's (argon, 800 nm, rho_nt T fixed, 21 positions)",
            float(c["value"]), float(c["tolerance"]),
            "Luna.jl " + ", ".join(f"{dl[k]:.2e}" for k in sorted(dl)) + " at 20, 40 and 80 fs (ratios "
            f"{c['ratio_40_20']:.2f}, {c['ratio_80_40']:.2f}) against the library's " + ", ".join(f"{dk[k]:.2e}" for k in sorted(dk))
            + " (ratio 0.53): Luna.jl's floor at rtol 1e-7 masks the first-order envelope limit",
            {"dI_luna": dl, "dI_library": dk})
    if "uppe-rzt-gas-cell" in C:
        c = C["uppe-rzt-gas-cell"]
        br = c["band_ratio_db"]
        add("uppe-rzt-gas-cell", "far-field yields of H15-H25 with the UPPE driver over the envelope driver (dB)",
            "a 1-cm argon cell, 20 fs, 1.2e14 W/cm^2 at the vacuum focus (in the middle), 0.01-0.6 bar: macro/rzt's sources driven by "
            "propagation/uppe against its envelope driver", max(abs(float(v)) for v in br.values()), None,
            "UPPE over envelope " + ", ".join(f"{float(v):+.2f} dB at {p}".replace("-0.00", "+0.00")
                                              for p, v in sorted(br.items(), key=lambda kv: float(kv[0])))
            + f" bar; both drivers give the largest band yield at {c['pressure_of_max_band_yield_uppe']:g} bar: the envelope driver "
            "holds to 0.15 bar and falls behind by 0.6 dB at 0.6 bar", {"band_ratio_db": br})
    for cid, name in (("coulomb-orbits-3d-hydrogen-full-tail", "the shipped quantum orbits with the full Coulomb potential"),
                      ("coulomb-orbits-scts-3d-hydrogen", "the coherent SCTS map of 1e9 orbits (quasi-static ADK start)")):
        if cid not in C:
            continue
        c = C[cid]
        m, cr = c["value"], c["criteria"]
        asym = c.get("tdse", {}).get("asym", m.get("tdse_asym")) if isinstance(c.get("tdse"), dict) else m.get("tdse_asym")
        extra = ""
        if cid.endswith("full-tail"):
            dc = c.get("documented", {})
            at = dc.get("asymmetry_against_the_tail_radius", {})
            extra = ("; the truncated orbits Hellinger " + _fmt(dc.get("truncated_orbits", {}).get("M5"), "%.3f") + ", the SFA "
                     + _fmt(dc.get("sfa", {}).get("M5"), "%.3f") + "; the 3D asymmetry against the radius of the tail "
                     + ", ".join(f"{k.split('_')[0][1:]} a.u. {v:.3f}" for k, v in sorted(at.items(), key=lambda kv: int(kv[0].split("_")[0][1:])))
                     + " (40 a.u.: the length-gauge run): the full tail narrows the photoelectron and bunching runs' gap (0.26) "
                     "without closing it")
            ca = _data("engines/caustics.json")
            if ca:                       # the uniform sum at folds and the hard-recollision cut
                v = ca["variants"]
                low = [v[k] for k in ("cut0.5", "cut0.25") if k in v]
                extra += ("; the uniform (Airy) sum at the folds of the final-momentum map leaves the "
                          f"shipped map unchanged ({v['cut1']['n_pairs']} fold pairs, the smallest |J| {v['cut1']['min_abs_J']:.2f})")
                if low:
                    extra += ("; with the hard-recollision cut lowered to " + " and ".join(f"{w['r_min_cut']:g}" for w in low)
                              + " a.u. (" + " and ".join(str(w["n_orbits"]) for w in low) + " orbits, "
                              + " and ".join(str(w["n_pairs"]) for w in low) + " fold pairs) the Hellinger distance falls to "
                              + " and ".join(f"{w['full_tail_uniform']['M5']:.3f}" for w in low) + "; the uniform sum moves it by at most "
                              + f"{max(abs(w['full_tail_uniform']['M5'] - w['full_tail_spa']['M5']) for w in v.values()):.0e}")
        else:
            jk = c.get("jackknife_errors", {})
            extra = (f"; jackknife errors at most {max(jk.values()):.0e}" if jk else "") + "; the incoherent map Hellinger " + \
                _fmt(c.get("incoherent_map", {}).get("M5"), "%.3f")
        add(cid, "photoelectron (E, theta) density of the direct electrons (Hellinger distance)",
            "hydrogen, 800 nm, 1e14 W/cm^2 (the Coulomb-orbit pulse): " + name + " against the 3D TDSE with the Coulomb tail kept to 100 a.u. "
            "(iSURF on irECS, velocity gauge, l_max 100; converged in l_max and dt), 0.02 a.u. <= E <= 2 U_p",
            float(m["M5"]), float(cr["M5"]),
            f"envelope M1 {m['M1']:.2f} ({cr['M1']}), asymmetry {m['M3']:.3f} against the 3D's {_fmt(asym, '%.3f')} (within "
            f"{cr['M3']}), Hellinger {m['M5']:.3f} ({cr['M5']}), <cos^2 theta> {m['M4']:.3f}" + extra,
            {"measures": m, "criteria": cr})
    if "coulomb-orbits-etraj" in C:
        c = C["coulomb-orbits-etraj"]
        rw = c["rows"]
        add("coulomb-orbits-etraj", "forward-backward asymmetry and <cos^2 theta> of the direct electrons (largest |difference| over "
            "3 standard errors)", "hydrogen, 800 nm, 1e14 W/cm^2: the library's 3D CTMC and 2D SCTS orbits with eTraj.jl's ADK start, "
            "binned on its grids with its rule and phase convention, against eTraj.jl v1.0.0's own runs", float(c["value"]), 1.0,
            "; ".join(f"{k}: asymmetry {v['z']['asym']:.2f}, cos^2 {v['z']['cos2']:.2f}" for k, v in sorted(rw.items()) if "etraj_start" in k)
            + " (in units of 3 sqrt(se_lib^2 + d_eTraj^2)); with the library's own start the maps differ ("
            + "; ".join(f"{k}: {v['z']['asym']:.1f}, {v['z']['cos2']:.1f}" for k, v in sorted(rw.items()) if "library_start" in k)
            + "): the start distributions, not the propagation", {"rows": rw})
    if "coulomb-orbits-argon-plateau" in C:
        c = C["coulomb-orbits-argon-plateau"]
        rw = c["rows"]
        xs = sorted(rw)
        loc = existing.get("coulomb-orbits-argon-plateau")
        add("coulomb-orbits-argon-plateau", "back-rescattered plateau over direct electrons along the axis (|log10 classical/3D|)",
            "argon, 800 nm, 0.35, 0.5 and 0.7 x 4.25e14 W/cm^2: classical ensembles in the full Tong-Lin potential at 2 % statistical "
            "precision (the TDCIS, UPPE and orbit runs) against the converged 3D TDSE of the converged-plateau runs",
            float(c["value"]), float(c["tolerance"]),
            "classical over 3D " + ", ".join(f"{rw[x]['cone20']['full_over_3d']:.2f}" for x in xs) + " (20 deg), "
            + ", ".join(f"{rw[x]['cone10']['full_over_3d']:.2f}" for x in xs) + " (10 deg); with the tail screened at 1 a.u. "
            + ", ".join(f"{rw[x]['cone20']['screened_over_3d']:.2f}" for x in xs) + " (20 deg); the Coulomb tail raises the measure "
            + ", ".join(f"{rw[x]['cone20']['enhancement']:.2f}" for x in xs) + " times (20 deg) over the screened potential; the "
            "local ensembles against the 3D of the photoelectron and bunching runs: " + ("-" if loc is None else _fmt(loc.difference, "%.3f"))
            + " in log10", {"rows": rw, "local_2_21_0": None if loc is None else {"difference": loc.difference, "values": loc.values}})
    if "attoclock-hydrogen" in C:
        c = C["attoclock-hydrogen"]
        it = c["intensities"]
        Is = sorted(it, key=float)
        dmax = max(abs(float(it[i]["tdse_minus_orbit"]["angle_deg"])) for i in Is)
        add("attoclock-hydrogen", "attoclock angle: the 3D TDSE against the zero-delay classical Coulomb orbits (deg)",
            "hydrogen, two-cycle circular 800 nm pulses at 1.0-2.5e14 W/cm^2: the peak of the Kepler-momentum angle distribution of "
            "the backpropagated 3D wave packet against classical Coulomb orbits from the quasi-static exit and the saddle-point SFA",
            dmax, None,
            "TDSE minus orbits " + ", ".join(f"{float(it[i]['tdse_minus_orbit']['angle_deg']):+.2f} deg ({float(it[i]['tdse_minus_orbit']['as_equivalent']):+.0f} as)"
                                             for i in Is) + " at " + ", ".join(f"{float(i) / 1e14:.1f}" for i in Is) + "e14 W/cm^2; the "
            "backpropagated delays " + ", ".join(f"{float(it[i]['tdse']['delay_as']):+.0f}" for i in Is) + " as; no comparison with "
            "Sainadh et al. (their 6 fs, 770 nm, ellipticity 0.84 pulses are not run)", {"intensities": it})
    if "response-table-3d" in C:
        from ..benchmarks.decisions import current, describe
        c = C["response-table-3d"]
        q, mx = float(c["held_out_ratio_quantile"]), float(c["held_out_ratio_max"])
        dc = c.get("documented", {})
        t7 = (pb.get("decisions") or {}).get("pb7_table")
        rule = current("table_depletion")
        alt = ""
        if t7:
            alt = (f"; trimmed to depletion below 0.7 ({t7['trimmed']['intensities']} intensities, to "
                   f"{t7['trimmed']['intensity_max']:.2e} W/cm^2) the quantile is {t7['trimmed']['quantile_95']:.2f}, and with the criterion "
                   "restated as intensity below I_sat every node passes: consistent under either reading [" + describe("table_depletion") + "]")
        if t7 and rule != "stated":
            lo, hi, chk = _PB_CELLS["response-table-3d"]
            qa = float(t7["quantile_used"][rule])
            out.append(Cell("response-table-3d", lo, hi,
                            "held-out amplitudes: the prediction's error over the table's own estimate (95 % quantile)",
                            "hydrogen, the 3D TDSE tabulated at 24 intensity nodes: the table of the even nodes predicts the odd ones "
                            "inside it (leave-one-out error estimate, plateau entries)", qa, 1.0, t7["verdict"][rule],
                            f"95 % quantile {q:.2f}, largest {mx:.2f} over {c['held_out_points']} points on the full grid" + alt
                            + f"; against the SFA table {_fmt(dc.get('three_d_vs_sfa_rms_db'), '%.1f')} dB and "
                            f"{_fmt(dc.get('three_d_vs_sfa_phase_rms_rad'), '%.2f')} rad rms (documented)",
                            {"documented": dc, "decision": t7}, chk))
        else:
            add("response-table-3d", "held-out amplitudes: the prediction's error over the table's own estimate (95 % quantile)",
                "hydrogen, the 3D TDSE tabulated at 24 intensity nodes: the table of the 12 even nodes predicts the 11 odd ones inside it "
                "(leave-one-out error estimate, plateau entries)", q, 1.0,
                f"95 % quantile {q:.2f}, largest {mx:.2f} over {c['held_out_points']} points: the held-out test passes, but 12 node files at "
                "3.55-4.0e14 W/cm^2 deplete hydrogen by 0.71-0.80, above the 0.7 stated for 'below saturation', and the cell is "
                f"inconsistent by its rule" + alt + f"; against the SFA table {_fmt(dc.get('three_d_vs_sfa_rms_db'), '%.1f')} dB and "
                f"{_fmt(dc.get('three_d_vs_sfa_phase_rms_rad'), '%.2f')} rad rms (documented)", {"documented": dc, "decision": t7})
    if "qrs-molecular-3d-h2plus-tilted" in C:
        c = C["qrs-molecular-3d-h2plus-tilted"]
        de = c["deltas"]
        add("qrs-molecular-3d-h2plus-tilted", "shift of the two-centre minimum with the alignment angle, 3D minus QRS (a.u.)",
            "H2+ at R = 1.6-2.4 bohr tilted by 10-40 degrees (gated single trajectory, the molecule over the same-I_p atom) against the "
            "molecular QRS zero (plane-wave sigma_g dipole, velocity form, k^2/2 = omega)", float(c["value"]), float(c["tolerance"]),
            "the QRS shift follows the 3D TDSE's within " + f"{max(abs(v) for k, v in de.items() if k.endswith('th10')):.2f} a.u. at 10 "
            "degrees and drifts with the angle: " + ", ".join(f"{max(abs(v) for k, v in de.items() if k.endswith(f'th{a}')):.2f}"
                                                               for a in (20, 30, 40)) + " a.u. at 20, 30 and 40 degrees (the largest "
            "over R); the m14 and l60 partners change nothing: the plane-wave dipole misses the two-centre continuum",
            {"deltas": de})
    if "excitonic-hbn-harmonics" in C:
        c = C["excitonic-hbn-harmonics"]
        e1, e2, e4 = (float(c[f"at_paper_intensity_eps{e}_median_db_above_gap"]) for e in (1, 2, 4))
        wn = c.get("wannier", {}).get("1", {})
        add("excitonic-hbn-harmonics", "harmonic yield with over without the electron-hole interaction above the gap (median dB)",
            "hBN (Molinero et al.'s p_z model, Rytova-Keldysh r0 = 10 A), 3 um, 20 cycles, 0.29-6.6 TW/cm^2, environments eps = 1, 2 "
            "and 4: the excitonic SBE against the plain SBE", e1, None,
            f"at the paper's 1.16 TW/cm^2: {e1:+.2f}, {e2:+.2f} and {e4:+.2f} dB at eps = 1, 2, 4 (median over H11-H41); the 1s binding "
            + _fmt((wn.get("binding_ev") or [None])[0], "%.2f") + " eV free-standing (Molinero et al. quote about 2.0 eV); the dt/2 and "
            "k400 partners within 0.07 dB; their figures were not read, so no number of theirs is compared",
            {"eps1_db": e1, "eps2_db": e2, "eps4_db": e4})
    return out


def _cluster_cells(r10s: dict, pb: dict, existing: dict) -> list:
    return _qrs_scid_cells(r10s) + _converged_plateau_cells(r10s) + _tdcis_uppe_orbits_cells(pb, existing)


def _expansion_routes_note() -> str:
    """The routes at all orders against the exact solution's amplitudes."""
    r = _data("engines/expansion_routes.json")
    if not r:
        return ""
    cs = sorted(r["cases"].values(), key=lambda c: c["alpha0"])
    lo = max(max(c[k][i] for k in ("P_rel_dev", "W16_rel_dev", "Q16_rel_dev")) for c in cs for i in (0, 1))
    h9 = [min(c[k][3] for k in ("P_rel_dev", "W16_rel_dev", "Q16_rel_dev")) for c in cs]
    return (f"; the P route and the Wigner and Husimi averages at all orders: H3-H5 within {100 * lo:.1f} %, the best "
            "of them off H9 by " + ", ".join(f"{100 * x:.0f}" for x in h9) + " % at " + ", ".join(f"{c['photons']:.0f}" for c in cs)
            + " photons (expansion_routes_fixed_field/a_route_meets_the_exact_at_h7_h9 fails)")


def _xenon_rmt_absorbers_cells(r11: dict, existing: dict) -> list:
    """The cells the xenon, RMT and absorber runs decide (benchmarks/data/long_runs/2026-10-31_xenon_rmt_absorbers.json):
    the strong-field TDCIS cells, argon's channels, the cases of cell uppe-envelope-limit against Luna.jl, the (r, z, t)
    level with the exact source reading, the few-mode ensemble in a box twice as large, and the note on the native
    solver against Qprop at 1600 nm."""
    from dataclasses import replace
    if not r11:
        return []
    out = []
    a, b = r11["r11_1"], r11["r11_2"]
    e = a["enhancement_cell"]
    gs = [c["value"] for c in a["checks"].values()]
    pe = a["partners"]["ecut"]
    lo, hi, _ = _PB_CELLS["tdcis-xenon-hhg-enhancement"]
    out.append(Cell("tdcis-xenon-hhg-enhancement", lo, hi, "harmonic yield with over without interchannel coupling, 60-125 eV (largest 5 eV bin ratio)",
                    "xenon at 1.69 um and 1.7e14 W/cm^2, velocity form (Pabst and Santra's pulse, Phys. Rev. Lett. 111, 233005 (2013)): "
                    "the six strong-field TDCIS runs (the xenon, RMT and absorber runs of 2026-10-31)", float(abs(np.log10(e["max_bin_ratio"] / 10.0))), 0.5,
                    "documented",
                    f"largest bin ratio {e['max_bin_ratio']:.2f} at {e['max_bin_ev']:g} eV, 90-110 eV ratio {e['window_ratio']:.2f} (length form "
                    f"{e['length_form']['max_bin_ratio']:.2f} and {e['length_form']['window_ratio']:.2f}; 1.8 um {e['at_1800nm']['max_bin_ratio']:.2f} "
                    f"and {e['at_1800nm']['window_ratio']:.2f}): within half a decade of the published order of magnitude, yet documented by the "
                    f"cell's rule: the runs end with the ground state at {min(gs):.2f}-{max(gs):.2f} (Pabst and Santra's pulse saturates xenon; "
                    f"the run check asks 0.5) and the e_cut partner moves the 90-110 eV yield by {pe['window_db']:+.2f} dB and the 60-125 eV "
                    f"yield by {pe['ps_range_db']:+.2f} dB (1 dB stated)",
                    {"enhancement": a["enhancement"], "partners": a["partners"], "ground_final": gs},
                    "tdcis_xenon_hhg/enhancement_within_half_a_decade"))
    c, L = b["cell"], b["forms"]["length"]
    g = b["ground_population"]
    lo, hi, _ = _PB_CELLS["tdcis-xenon-hhg-rmt"]
    out.append(Cell("tdcis-xenon-hhg-rmt", lo, hi, "harmonic yields over 30-150 eV (rms dB over 5 eV bins after the mean)",
                    "xenon at 1.69 um and 1.7e14 W/cm^2, length form: RMT (git b8090be, L_max 120, model cis_equivalent; the xenon, RMT and absorber runs) "
                    "against TDCIS with interchannel coupling on the same pulse", float(c["rms_db"]), 3.0,
                    _status(float(c["rms_db"]), 3.0),
                    f"{c['rms_db']:.2f} dB rms after a mean of {c['mean_db']:+.2f} dB (velocity form {c['velocity_rms_db']:.2f} dB after "
                    f"{c['velocity_mean_db']:+.2f}); the ground state at the end {g['rmt']:.5f} in RMT and {g['tdcis']:.5f} in TDCIS; RMT holds "
                    f"{L['rmt_window_over_30_50']:.2f} times its 30-50 eV yield in 90-110 eV, TDCIS {L['tdcis_window_over_30_50']:.2f} times: "
                    "the codes deplete xenon alike and differ in the spectrum near the giant resonance, where TDCIS's e_cut partner moves "
                    "its yields by 1.5-2.6 dB and RMT's run has no partner",
                    {"forms": b["forms"], "ground_population": g, "rmt": b["rmt"]}, "tdcis_xenon_hhg/rmt_and_tdcis_harmonics_within_3db"))
    ch = (a.get("pb2_cells") or {}).get("tdcis-argon-channels")
    q = a["pb2_checks"]["pb2/partner_lmax_x0.5"]
    if ch:
        rw = ch["rows"]
        xs = sorted(rw)
        lo, hi, _ = _PB_CELLS["tdcis-argon-channels"]
        out.append(Cell("tdcis-argon-channels", lo, hi, "the 3s share of the photoelectron yield and the plateau with over without interchannel coupling",
                        "argon, 800 nm, 0.35, 0.5 and 0.7 x 4.25e14 W/cm^2: channel-resolved TDCIS (3p m = 0, 3p m = 1, 3s) with and without "
                        "interchannel coupling (the l_max partner in the xenon, RMT and absorber runs)", None, None, "documented",
                        "the 3s share " + ", ".join(f"{rw[x]['share_3s_full']:.1e}" for x in xs) + " with coupling ("
                        + ", ".join(f"{rw[x]['share_3s_intra']:.0e}" for x in xs) + " without) and the plateau with over without coupling "
                        + ", ".join(f"{rw[x]['plateau_full_over_intra']:.2f}" for x in xs) + f"; the l_max partner at x = 0.5 moves the plateau by "
                        f"{100 * q['value']:+.2f} % and the yield by {100 * q['yield_change']:+.4f} % (15 % stated): no published reference is "
                        "scored", {"rows": rw}, "tdcis_argon_channels/l_max_partner_within_tolerance"))
    r3 = r11["r11_3"]
    cs = r3["cases"]
    old = existing.get("uppe-luna")
    ar = ((old.values.get("luna_cases") or {}).get("ar1bar10cm") or {}).get("luna", {}) if old is not None else {}
    i9 = max(v["luna_rtol1e-9"]["I"] for v in cs.values())
    lo, hi, _ = _PB_CELLS["uppe-luna"]
    out.append(Cell("uppe-luna", lo, hi, "on-axis peak intensity along z (largest relative difference)",
                    "the library's UPPE against Luna.jl v0.6.2 (radial, field-resolved) at rtol 1e-9 (the xenon, RMT and absorber runs of 2026-10-31): cell uppe-envelope-limit's "
                    "three cases (argon, 800 nm, 20, 40 and 80 fs, 21 positions); a 1-bar, 10-cm argon cell (rtol 1e-7)", float(i9), 2e-4,
                    "pending" if r3["cells"]["uppe-luna-c10"]["verdict"] == "incomplete" else r3["cells"]["uppe-luna-c10"]["verdict"],
                    "dI at rtol 1e-8, 1e-9 and 1e-10: " + "; ".join(
                        f"{k[4:]} {v['luna_rtol1e-8']['I']:.1e}, {v['luna_rtol1e-9']['I']:.1e}, {v['luna_rtol1e-10']['I']:.1e}" for k, v in sorted(cs.items()))
                    + " against 2e-4; Luna.jl's 1e-10 run moves the 1e-9 difference by up to "
                    + f"{max(v['luna_partner_1e-10_vs_1e-9']['I'] for v in cs.values()):.1e}, more than the quarter of the tolerance the cell's rule "
                      "allows: pending until Luna.jl's own convergence at rtol 1e-10 is shown (a 1e-11 partner); at 1e-10 every case lies within "
                      "the tolerance, energies within " + _fmt(max(v["luna_rtol1e-10"]["U"] for v in cs.values()), "%.1e") + " and spectra within "
                    + _fmt(max(v["luna_rtol1e-10"]["S_db"] for v in cs.values()), "%.1e") + " dB; the argon cell consistent (dI "
                    + _fmt(ar.get("I"), "%.1e") + " against 0.02)", {"cases": cs, "luna_cases_phase_b": (old.values if old is not None else {})},
                    "uppe_against_luna/envelope_cell_decided_at_rtol_1e9"))
    el = r3["cells"]["uppe-luna-envelope-limit"]
    oe = existing.get("uppe-luna-envelope-limit")
    dk = (oe.values.get("dI_library") if oe is not None else None) or {}
    lo, hi, _ = _PB_CELLS["uppe-luna-envelope-limit"]
    out.append(Cell("uppe-luna-envelope-limit", lo, hi, "dI = max_z |I_uppe/I_envelope - 1| at 20 and 40 fs, difference |dI(40)/dI(20) - 1/2|",
                    "cell uppe-envelope-limit's measure with Luna.jl's UPPE at rtol 1e-9 in place of the library's (argon, 800 nm, rho_nt T fixed, 21 "
                    "positions; the xenon, RMT and absorber runs)", float(el["value"]), 0.15, _status(float(el["value"]), 0.15),
                    "Luna.jl " + ", ".join(f"{v['luna_1e-9']:.2e}" for _, v in sorted(el["dI"].items())) + " at 20, 40 and 80 fs (ratios "
                    f"{el['ratio_40_20']:.3f}, {el['ratio_80_40']:.3f}; at rtol 1e-10 " + ", ".join(f"{v['luna_1e-10']:.2e}" for _, v in sorted(el["dI"].items()))
                    + ")" + ("" if not dk else " against the library's " + ", ".join(f"{dk[k]:.2e}" for k in sorted(dk)))
                    + ": with its tolerance tightened Luna.jl shows the first-order envelope limit that its floor at rtol 1e-7 masked",
                    {"dI_luna": el["dI"], "dI_library": dk}, "uppe_against_luna/envelope_limit_against_luna_at_rtol_1e9"))
    r8 = r11["r11_8"]
    bs = r8["bsv"]
    out.append(Cell("peak-model-rzt-bsv", "macro/harmonic-rz", "macro/rzt", "-25 dB end (orders)",
                    f"argon, single-mode BSV at 0.5 I_sat, 10 mbar, +1 z_R ({bs['shots']} shots, the sources by the headroom, the exact "
                    "source reading)", float(bs["difference"]), 4.0, _status(float(bs["difference"]), 4.0),
                    f"the xenon, RMT and absorber runs: H{bs['end']:.0f} [{bs['end_16_84'][0]:.0f}, {bs['end_16_84'][1]:.0f}] against "
                    f"H{bs['peak_model_end']:.0f} (the headroom and replica runs with the interpolated reading: H{bs['round9']['end']:.0f}; the native 3D TDSE runs: 14 orders "
                    "above); six tasks with the interpolated reading reproduce the headroom and replica runs' yields exactly: the exact reading raises the BSV end by four "
                    "orders and widens the difference", {"bsv": bs}, "macroscopic_rzt/rzt_bsv_end_with_the_exact_reading"))
    co = r8["coherent"]
    dmax = r8["coherent_max_abs_difference_decided"]
    out.append(Cell("peak-model-rzt-coherent", "macro/harmonic-rz", "macro/rzt", "-25 dB end (orders)",
                    "argon, coherent drivers at 0.5-2 I_sat, 1 and 10 mbar, -1, 0 and +1 z_R (the 24 configurations of the headroom and replica runs, the output by the "
                    "headroom, the exact source reading)", None if dmax is None else float(dmax), 4.0,
                    _status(None if dmax is None else float(dmax), 4.0),
                    f"the xenon, RMT and absorber runs: {r8['coherent_within_4']} of the {r8['coherent_decided']} configurations with an end in the range "
                    "within 4 orders; at 2 I_sat at the focus both pressures end at H65 against the model's H77; "
                    f"{len(r8['coherent_capped'])} configurations before the focus end at the top order H99 (no end in the range); the native 3D TDSE runs' 24 "
                    "configurations at 160 points per cycle, with the interpolated reading, agreed within 4",
                    {"coherent": co}, "macroscopic_rzt/rzt_coherent_ends_with_the_exact_reading"))
    r10 = r11["r11_10"]
    cz = sorted(r10["cases"].values(), key=lambda v: v["photons"])
    big = cz[-1]
    w16 = big["deviation_box240"]["W16"]
    ex = r10["exact_box_change_h7_h9"]
    out.append(Cell("fewmode-ensemble", "fewmode/qed-singlemode", "atoms/1d-softcore", "harmonic amplitudes (relative deviation)",
                    "the field of alpha_0 = 14 with 196, 400 and 784 driver photons, H3-H9, the routes P, W16 and Q16 against "
                    "the exact electron-photon solution in a box of 240 a.u. with an absorber 40 a.u. wide (the xenon, RMT and absorber runs of 2026-10-31)",
                    float(max(w16[:2])), None, "pending",
                    f"pending: the exact solution's box of 120 a.u. shapes the amplitudes: twice the box moves the exact ones by up to "
                    f"{100 * r10['exact_box_change_h3_h5']:.0f} % at H3-H5 and {100 * ex[0]:.0f}-{100 * ex[1]:.0f} % at H7-H9 (2 % stated); in the "
                    "doubled box the routes deviate at H3-H5 by up to " + ", ".join(f"{v['worst_h3_h5_box240']:.2f}" for v in cz)
                    + " and the best of them at H7 and H9 by " + "; ".join(f"{v['best_h7_h9_box240'][0]:.2f} and {v['best_h7_h9_box240'][1]:.2f}" for v in cz)
                    + " (" + ", ".join(f"{v['photons']:.0f}" for v in cz) + " photons), the W16 route at "
                    f"{big['photons']:.0f} photons " + ", ".join(f"{x:.3f}" for x in w16) + f"; a quarter of the step moves the exact amplitudes by "
                    f"at most {max(r10['a28_dt_quarter_change']):.1e}: the comparison waits for a box that converges",
                    {"deviation_box240": {f"{v['photons']:.0f}": v["deviation_box240"] for v in cz},
                     "exact_box_change": {f"{v['photons']:.0f}": v["exact_box_change"] for v in cz}},
                    "qed_expansion_routes/the_box_does_not_shape_the_comparison"))
    q7 = existing.get("3d-qprop-harmonics")
    r7 = r11["r11_7"]
    if q7 is not None:
        out.append(replace(q7, detail=q7.detail + f"; with the absorber twice as wide in both codes (the xenon, RMT and absorber runs of 2026-10-31) argon at "
                                                  f"1600 nm differs by {r7['rms_native_vs_qprop_db']:.2f} dB, each code moving by less than "
                                                  f"{max(r7['native_change_from_width_100_db'], r7['qprop_change_from_phase_a_db']):.0e} dB: "
                                                  "nor does the absorber explain it"))
    return out


def _orbits_sources_cells() -> list:
    """The thin-target cells of the (r, z, t) level with its sources read from response tables against the
    time-resolved sources, and the 3D response table of the atom and medium engines in a thin target (documented)."""
    r = _data("engines/rzt_table.json")
    if not r:
        return []
    q = r["orders"]
    t32 = r["tables"].get("I65_c32", r["tables"]["I65"])         # 32 phases
    nc = int(t32.get("ceps", 16))
    rel = np.abs(np.asarray(t32["relative"], float))
    rel16 = np.abs(np.asarray(r["tables"]["I65"]["relative"], float))
    cells = [Cell("rzt-table-sources-thin-target", "atoms/response-table", "macro/rzt", f"far-field yields of H{q[0]}-H{q[-1]} (relative)",
                  "argon, a 50-um jet at 1 mbar, 2e14 W/cm^2, w0 30 um (the analytic Gaussian focus): the sources read from a table of "
                  f"65 intensities x {nc} phases of the jet's own driver against the time-resolved sources at every point",
                  float(rel.max()), float(r["tolerance"]), _status(float(rel.max()), float(r["tolerance"])),
                  f"within {100 * rel.max():.2f} % at every order with {nc} phases; with 16 phases "
                  f"{100 * rel16[0]:.1f} and {100 * rel16[1]:.1f} % at H{q[0]} and H{q[1]} near the threshold (the interpolation in "
                  "the phase; doubling the intensities does not move those orders); the interpolated reading puts the yields at "
                  f"{min(r['interp_over_exact']):.3f}-{max(r['interp_over_exact']):.3f} of the exact reading's on the same jet",
                  {"relative": t32["relative"], "orders": q}, "harmonic_sources_from_tables/table_sources_meet_the_direct_sources")]
    pb = r["pb7_thin_target"]["rows"]
    worst = max(v["rms_db_after_mean"] for v in pb.values())
    cells.append(Cell("response-table-3d-thin-target", "atoms/response-table", "atoms/3d-sae",
                      "focal-averaged yields of H11-H51 over a thin target (rms dB after the mean)",
                      "hydrogen, 800 nm, 8 cycles, CEP 0, peaks 2-4e14 W/cm^2: the 3D response table against the SFA table "
                      "of the same nodes (hydrogenic dipole, ADK depletion)", float(worst), None, "documented",
                      "; ".join(f"{k} W/cm^2: {v['rms_db_after_mean']:.2f} dB" for k, v in pb.items())
                      + " (node by node: 8.1 dB): the thin target's average narrows the 3D-SFA difference",
                      {"rows": {k: {kk: v[kk] for kk in ("rms_db_after_mean", "mean_offset_db", "below_fraction")} for k, v in pb.items()}},
                      "harmonic_sources_from_tables/table_in_a_thin_target_documented"))
    return cells


def _independent_codes_cells(pc: dict, existing: dict) -> list:
    """The cells the independent-code runs decide (benchmarks/data/long_runs/2026-11-03_independent_codes.json): the
    nondipole share of the 3D TDSE converged in l_max and |m|, and molecular-channels-trecx and tddft-tdcis, pending
    without their independent codes' runs."""
    from dataclasses import replace
    if not pc:
        return []
    out = []
    c = pc["pc3"]
    ce = c["cell"]
    rows = c["rows"]
    old = existing.get("nondipole-3d-longitudinal")
    if old is not None:
        best = {}
        for r in rows:
            k = (r["wavelength"], r["intensity"])
            if r["m_max"] == 1 and (k not in best or r["l_max"] > best[k]["l_max"]):
                best[k] = r
        note = ("3D (from the atom's momentum, extrapolated in 1/t; the independent-code runs: boxes of 1,000 a.u. that keep "
                f"the photoelectrons, 450 a.u. after the pulse) {ce['share_3d']:.4f} at l_max 80 against the SFA's {ce['share_sfa']:.3f} "
                f"at 800 nm and 1e14 W/cm^2; l_max 60 to 80 changes it by {c['l_max_change']['1e+14']:.4f} (2e14 W/cm^2: "
                f"{c['l_max_change']['2e+14']:.4f}; 0.02 stated), |m| <= 2 by {c['m_max_change']:.4f} (0.01), and the momentum balance "
                f"holds within {100 * abs(next(r['momentum_defect'] for r in rows if r['l_max'] == 80 and r['intensity'] == 1e14)):.2f} % "
                "(1 % stated); " + ", ".join(f"{lam:g} nm {I:.1e} W/cm^2: {r['share_extrapolated']:.3f} (l_max {r['l_max']}; SFA "
                                             f"{c['sfa_share'][f'{lam:g}nm_{I:.2e}']:.3f})" for (lam, I), r in sorted(best.items()))
                + f": at 800 nm the 3D share rises with the intensity from {min(v['share_extrapolated'] for k, v in best.items() if k[0] == 800):.2f} "
                f"to {max(v['share_extrapolated'] for k, v in best.items() if k[0] == 800):.2f}, below the SFA's "
                f"{min(c['sfa_share'].values()):.2f}-{max(c['sfa_share'].values()):.2f}, and is "
                f"{max(v['share_extrapolated'] for k, v in best.items() if k[0] == 1600):.2f} at 1600 nm; "
                "Chelkowski et al. (2014) report 0.3 from their TDSE, Klaiber et al. (2013) 1/3 at the tunnelling peak")
        out.append(replace(old, parameters="hydrogen, 800 nm, 1e14 W/cm^2, four-cycle sin^2 pulse, the Coulomb force followed 450 a.u. "
                                        "after the pulse: the 3D TDSE with the first-order nondipole terms (l_max 80, the independent-code "
                                        "runs) against the nondipole SFA of the direct electrons",
                           difference=float(ce["difference"]), status="documented", detail=note,
                           values={"rows": rows, "sfa_share": c["sfa_share"], "checks": c["checks"]},
                           check="photon_momentum_share/share_against_the_sfa"))
    a = pc["pc1"]
    old = existing.get("molecular-channels-trecx")
    if old is not None:
        cv = {s: a["systems"][s]["convergence"] for s in a["systems"]}
        out.append(replace(old, status="pending",
                           detail="tRecX's haCC did not run in the independent-code runs: its COLUMBUS data are not public for "
                                  "He, N2 and CO; the library's channels ran (He at l_max 4 and 8: yield "
                                  f"{100 * cv['He']['yield_rel']:.0f} % and H3-H13 {cv['He']['hhg_rms_db']:.1f} dB apart, not converged; N2 and "
                                  f"CO from l_max 16 to 20 within {100 * max(cv['N2']['yield_rel'], cv['CO']['yield_rel']):.1f} % and "
                                  f"{max(cv['N2']['hhg_rms_db'], cv['CO']['hhg_rms_db']):.3f} dB), and tRecX's field is read from its Laser "
                                  f"file with the library's sign (the pulse check within "
                                  f"{a['trecx']['laser_read_back']['E_rel_max_dev']:.0e})",
                           values={**old.values, "phase_c_cluster": {"convergence": cv, "laser_read_back": a["trecx"]["laser_read_back"]}},
                           check="molecular_channels_against_trecx/channels_against_trecx"))
    b = pc["pc2"]
    old = existing.get("tddft-tdcis")
    if old is not None:
        at = b["atoms"]
        out.append(replace(old, status="pending",
                           detail="none of the six TDDFT lines of the independent-code runs ran: Octopus 15.1 and SALMON 2.2.2 "
                                  "rejected three settings of the runners, corrected; the library's side ran (TDCIS "
                                  "against the 3D SAE at 27-82 eV: " + ", ".join(f"{k} {v['tdcis_vs_sae_rms_db']:.1f} dB" for k, v in sorted(at.items()))
                                  + "; TDCIS's length against velocity form: " + ", ".join(f"{k} {v['tdcis_length_vs_velocity_rms_db']:.1f} dB"
                                                                                           for k, v in sorted(at.items())) + ")",
                           values={**old.values, "phase_c_cluster": {"atoms": at, "tddft": b["tddft"]}},
                           check="tddft_lines/tddft_lines_ran"))
    return out


def _convergence_partners_cells(cp: dict, existing: dict) -> list:
    """The cells the convergence-partner runs decide (benchmarks/data/long_runs/2026-11-29_convergence_partners.json):
    uppe-luna with Luna.jl at relative tolerances of 1e-11 and 1e-12, tddft-tdcis with Octopus, and, at their partner
    settings, 3d-qprop-harmonics, tdcis-xenon-hhg-rmt, tdcis-xenon-hhg-enhancement and fewmode-ensemble;
    molecular-channels-trecx keeps its status with helium's converged channels."""
    from dataclasses import replace
    if not cp:
        return []
    out = []
    runs = "the convergence-partner runs of 2026-11-29"
    u = cp["f3_1"]
    old = existing.get("uppe-luna")
    if old is not None:
        big, tol = u["largest"], u["tolerance"]
        out.append(replace(old, parameters="the library's UPPE against Luna.jl (radial, field-resolved) at the relative tolerances 1e-11 "
                                           f"and 1e-12 ({runs}): the three cases of the envelope cell at 20, 40 and 80 fs",
                           difference=float(big["I"]), tolerance=float(tol["I"]), status="consistent" if u["consistent"] else "inconsistent",
                           detail=f"at 1e-11 the peak intensity within {big['I']:.1e} ({tol['I']:g} stated), the energy within {big['U']:.1e} "
                                  f"({tol['U']:g}) and the exit spectrum within {big['S_db']:.1e} dB ({tol['S_db']:g}); Luna.jl's 1e-12 runs move "
                                  "each measure by less than a quarter of its tolerance; at looser tolerances the difference fell with the "
                                  "tolerance (" + ", ".join(f"{k}: {v[0]:.1e}-{v[1]:.1e}" for k, v in u["looser_tolerances_luna_minus_library_I"].items()) + ")",
                           values={**old.values, "convergence_partners": {"largest": big, "tolerance": tol}},
                           check="uppe_against_luna/envelope_cell_against_luna_at_rtol_1e11"))
    t = cp["f5_1"]
    old = existing.get("tddft-tdcis")
    if old is not None and t["lines_ran"]:
        at = t["atoms"]
        worst = max(v["octopus_vs_tdcis_rms_db"] for v in at.values())
        out.append(replace(old, difference=float(worst), tolerance=None, status="documented",
                           detail=f"Octopus {t['octopus']} against TDCIS at 27-82 eV ({runs}): "
                                  + ", ".join(f"{k} {v['octopus_vs_tdcis_rms_db']:.2f} dB" for k, v in sorted(at.items(), reverse=True))
                                  + f", the difference of the exchange-correlation treatment; SALMON {t['salmon']}'s runs fail "
                                    "their acceptance (the ground state and the energy after the kick): its ground states lie "
                                    "1.0e-2 (neon) and 4.3e-2 hartree (argon) above Octopus's at every grid spacing, a limit of "
                                    "validity (tddft_lines/octopus_and_salmon_p_levels_within_5_millihartree), while Octopus's lie "
                                    "at the pseudopotentials' own levels",
                           values={**old.values, "convergence_partners": {"atoms": at}},
                           check="tddft_lines/six_lines_ran_and_read_back"))
    q = cp["f1_3"]
    old = existing.get("3d-qprop-harmonics")
    if old is not None:
        out.append(replace(old, difference=float(q["rms_db"]), status=_status(float(q["rms_db"]), old.tolerance),
                           detail=old.detail + f"; argon at 1600 nm and 0.8e14 W/cm^2 with Qprop at half the radial step ({runs}): "
                                               f"{q['rms_db']:.3f} dB, Qprop's own change {q['qprop_change_db']:.3f} dB",
                           values={**old.values, "convergence_partners": {k: q[k] for k in ("rms_db", "rms_db_at_dr_0p0125", "qprop_change_db")}},
                           check="tdse3d_against_qprop/codes_within_1db_at_half_the_radial_step"))
    y = cp["f2_2"]
    old = existing.get("tdcis-xenon-hhg-rmt")
    if old is not None:
        out.append(replace(old, difference=float(y["rms_db"]), tolerance=float(y["tolerance_db"]), status=_status(float(y["rms_db"]), y["tolerance_db"]),
                           detail=f"{y['rms_db']:.2f} dB rms after a mean of {y['mean_db']:+.2f} dB with TDCIS at the energy cutoff 30 hartree "
                                  f"({runs}); RMT's partners move its bins by {y['rmt_partners_db']['dt_half']:.3f} dB (half the time step) and "
                                  f"{y['rmt_partners_db']['dr_half']:.3f} dB (half the outer radial spacing), TDCIS's cutoff partner by "
                                  f"{y['tdcis_partner_db']:.2f} dB; at the cutoff 15 the difference was " + _fmt(old.difference, "%.2f") + " dB",
                           values={**old.values, "convergence_partners": {k: y[k] for k in ("rms_db", "mean_db", "rmt_partners_db", "tdcis_partner_db")}},
                           check="tdcis_xenon_hhg/rmt_and_tdcis_within_3db_with_converged_partners"))
    x = cp["f2_1"]
    old = existing.get("tdcis-xenon-hhg-enhancement")
    if old is not None:
        e30, e15, e22 = (x["enhancement"][k] for k in ("xe1690_ecut30", "xe1690_ecut15", "xe2200_ecut30"))
        diff = float(e30["decades_from_the_published_order"])
        out.append(replace(old, difference=diff, tolerance=0.5, status=_status(diff, 0.5),
                           detail=f"at the energy cutoff 30 hartree ({runs}; the cutoff 25 within {abs(x['partner_window_db']):.2f} dB): largest "
                                  f"bin ratio {e30['max_bin_ratio']:.2f} at {e30['max_bin_ev']:g} eV, 60-125 eV ratio {e30['window_ratio']:.2f}; at "
                                  f"the cutoff 15: {e15['max_bin_ratio']:.2f} and {e15['window_ratio']:.2f}; below saturation at 2.2 um: "
                                  f"{e22['max_bin_ratio']:.2f} and {e22['window_ratio']:.2f}: the enhancement falls as the cutoff converges and "
                                  "lies below the published order of magnitude (10)",
                           values={**old.values, "convergence_partners": {"enhancement": x["enhancement"]}},
                           check="tdcis_xenon_hhg/enhancement_within_half_a_decade_at_the_cutoff_30"))
    r = cp["f4_1"]
    old = existing.get("fewmode-ensemble")
    if old is not None:
        cs = sorted(r["cases"].values(), key=lambda v: v["photons"])
        tol = float(r["tolerances"]["h3_h5"])
        diff = float(r["h3_h5_largest"])
        out.append(replace(old, parameters="the field of alpha_0 = 14, 20 and 28 (196, 400 and 784 driver photons), H3-H9, the routes P, W16 and "
                                           f"Q16 against the exact electron-photon solution in boxes of 240 and 480 a.u. ({runs})",
                           difference=diff, tolerance=tol, status=_status(diff, tol),
                           detail="in the box of 480 a.u. the routes deviate at H3-H5 by up to " + ", ".join(f"{v['h3_h5_largest']:.2f}" for v in cs)
                                  + " and the best of them at H7-H9 by " + ", ".join(f"{v['h7_h9_best']:.2f}" for v in cs) + " ("
                                  + ", ".join(f"{v['photons']}" for v in cs) + f" photons; {tol:g} and {r['tolerances']['h7_h9']:g} stated); from 240 "
                                  "to 480 a.u. the exact amplitudes move by up to " + ", ".join(f"{100 * v['box_change']['exact']:.0f} %" for v in cs)
                                  + f" and the routes by up to {100 * r['box_change_largest']:.0f} % ({100 * r['tolerances']['box']:.0f} % stated): the "
                                    "routes miss the exact solution in every box computed, and the box itself is not converged",
                           values={**old.values, "convergence_partners": {str(v["photons"]): {k: v[k] for k in ("box_change", "h3_h5_largest", "h7_h9_best")} for v in cs}},
                           check="qed_expansion_routes/routes_at_h3_h5_in_the_480_box"))
    h = cp["f2_5"]
    old = existing.get("molecular-channels-trecx")
    if old is not None:
        out.append(replace(old, detail=old.detail + f"; helium's channels between l_max {h['l_max'][0]} and {h['l_max'][1]} agree within "
                                                    f"{100 * h['yield_rel']:.1f} % in the yield and {h['hhg_rms_db']:.3f} dB at H3-H13 ({runs})",
                           values={**old.values, "convergence_partners": {"helium": {k: h[k] for k in ("l_max", "yield_rel", "hhg_rms_db")}}}))
    return out


def _engine_molecules_uq_cells() -> list:
    """The molecular and uncertainty engines: cells supermodes-gaussian-limit and supermodes-fock-core,
    maxwell-bloch-linear-closure, tdcasscf-singles-tdcis, the atom identity of the molecular channels,
    molecular-channels-trecx, tddft-tdcis (the TDDFT adapters) and nondipole-3d-longitudinal, from
    ``benchmarks/data/engines/<part>.json`` (docs/engine_numbers_molecules_uq.py). molecular-channels-trecx and
    tddft-tdcis are pending: their independent codes run on the cluster, and each is carried by the failed check, or the
    unavailable route, that names the runs."""
    cells = []
    p10 = _data("engines/supermodes.json")
    if p10:
        rows = p10["c8"]
        dev = [max(v["bogoliubov"], v["symplectic"], v["moments_vs_gaussian_multimode"], v["bloch_messiah_residual"]) for v in rows]
        cells.append(Cell("supermodes-gaussian-limit", "fewmode/supermodes", "fewmode/gaussian-multimode",
                          "Bogoliubov matrices, symplectic form, Gaussian moments and Bloch-Messiah residual (largest absolute "
                          "deviation)", "random quadratic Hamiltonians of 3, 5 and 8 modes at t = 0.7: the supermode route's "
                          "Gaussian limit (C = 0) against the symplectic exponential and gaussian_multimode's state",
                          float(max(dev)), 1e-11, _status(float(max(dev)), 1e-11),
                          ", ".join(f"{v['modes']} modes {d:.1e}" for v, d in zip(rows, dev)) + " (round-off)",
                          {"rows": rows}, "supermodes/gaussian_limit_is_gaussian_multimode"))
        c9 = p10["c9"]
        two = sorted([x for x in c9["runs"] if x["supermodes"] == 2], key=lambda x: x["n_max"])
        one = [x for x in c9["runs"] if x["supermodes"] == 1]
        b = two[-1]
        err = max(b["n_signal_rel"], b["n_pump_rel"], b["n2_signal_rel"])
        ok = err <= 1e-4 and b["edge_weight"] <= 1e-7
        cells.append(Cell("supermodes-fock-core", "fewmode/supermodes", "fewmode/fock-exact",
                          "signal and pump photon numbers and the signal's <n^2> (largest relative deviation)",
                          f"the degenerate OPA with a coherent quantized pump (amplitude {c9['pump_amplitude']:g}) at t = {c9['t']:g}: "
                          "the Gaussian interaction frame with both supermodes against the exact evolution on "
                          f"{c9['fock_space'][0]} x {c9['fock_space'][1]} Fock states (cell supermodes-fock-core; tolerance 1e-4 with the frame's "
                          "edge weight below 1e-7)", float(err), 1e-4, "consistent" if ok else "inconsistent",
                          "both supermodes at frame cutoffs " + ", ".join(
                              f"{x['n_max']}: {max(x['n_signal_rel'], x['n_pump_rel'], x['n2_signal_rel']):.1e} (edge {x['edge_weight']:.0e})"
                              for x in two) + (f"; one supermode {max(one[0]['n_signal_rel'], one[0]['n2_signal_rel']):.1e} "
                                               "(the principal supermode alone: an approximation)" if one else ""),
                          {"runs": c9["runs"]}, "supermodes/supermodes_meet_the_fock_core"))
    p11 = _data("engines/maxwell_bloch.json")
    if p11:
        c12 = p11["c12"]
        zmax = max(v["z_max"] for v in c12.values())
        md = max(abs(v["mean_ratio"] - 1) for v in c12.values())
        cells.append(Cell("maxwell-bloch-linear-closure", "macro/maxwell-bloch", "macro/maxwell-bloch-closure",
                          "output flux at 11 delays (largest |deviation| / standard error)",
                          "40 slices of 200 inverted emitters (coupling 1e-3, decay rates 1 and 5 of the upper and lower levels), "
                          "tau = 0-2, 16000 trajectories per noise variant: the stochastic Maxwell-Bloch equations against the "
                          "two-point closure (cell maxwell-bloch-linear-closure; |z| < 3.5 at every delay and the mean ratio within 3 %, stated before "
                          "the runs)", float(zmax), 3.5, "consistent" if (zmax < 3.5 and md < 0.03) else "inconsistent",
                          "; ".join(f"{k}: |z| at most {v['z_max']:.2f}, mean ratio {v['mean_ratio']:.4f}, g2 - 2 within "
                                    f"{v['g2_dev_over_err']:.2f} sigma" for k, v in c12.items())
                          + "; the cumulant ladder stops at its second rung (a Gaussian field)",
                          {k: {kk: v[kk] for kk in ("z_max", "mean_ratio", "g2_dev_over_err", "depletion")} for k, v in c12.items()},
                          "maxwell_bloch/linear_regime_against_the_two_point_closure"))
    c15 = _data("engines/tdcasscf.json")
    if c15:
        s = c15["c15_singles"]
        ok = s["offdiag_over_fock_norm"] <= 1e-16 and s["diag_rayleigh"] <= 1e-9 and s["z_blocks"] <= 1e-12 and s["dynamics"] <= 1e-7
        oo = c15["one_orbital_is_tdhf"]["rows"]
        cells.append(Cell("tdcasscf-singles-tdcis", "atoms/tdcasscf", "atoms/tdcis",
                          "singles matrix, dipole blocks and dipole dynamics (relative deviation of the dynamics)",
                          f"helium on the TDCIS grid (r_max 20, l <= 2, {s['dim']} singles): the frozen-orbital singles of "
                          "TD-CASSCF's two-electron Hamiltonian against TDCIS on the same virtual basis (cell tdcasscf-singles-tdcis, as corrected: "
                          "one determinant evolving freely is TDHF, the frozen determinant with its singles TDCIS)",
                          float(s["dynamics"]), 1e-7, "consistent" if ok else "inconsistent",
                          f"off-diagonal {s['offdiag_over_fock_norm']:.1e} ||F||, diagonal {s['diag_rayleigh']:.1e} hartree "
                          f"(Rayleigh quotients), dipole blocks {s['z_blocks']:.1e}, dynamics {s['dynamics']:.1e}; one orbital "
                          "against TDHF: " + ", ".join(f"{x['cas_minus_tdhf']:.1e}" for x in oo) + " at "
                          + ", ".join(str(x["steps"]) for x in oo) + " steps per interval (both fourth order)",
                          {"singles": s, "one_orbital": oo}, "tdcasscf/frozen_orbital_singles_are_tdcis"))
    c16 = _data("engines/molecular_channels.json")
    if c16:
        h = c16["helium_identity"]
        ok = h["polarizability_max_dev"] <= 1e-7 and abs(h["energy_vs_hf"]) <= 1e-9
        cells.append(Cell("molecular-channels-atom-identity", "molecules/channels", "atoms/tdcis",
                          "dynamic polarizability (largest absolute deviation, a.u.)",
                          "helium on the single-centre grid with one nucleus at the origin (l <= 2): the molecular channels "
                          "against TDCIS (the same Galerkin problem)", float(h["polarizability_max_dev"]), 1e-7,
                          "consistent" if ok else "inconsistent",
                          f"Hartree-Fock energy {h['energy_vs_hf']:.1e} from the atomic solver's, the 1s energy {h['eps_vs_hf']:.1e}, "
                          "the polarizability at omega = " + ", ".join(f"{w:g}" for w in h["omega"])
                          + f" within {h['polarizability_max_dev']:.1e}", {"helium": h},
                          "molecular_channels/atom_single_centre_channels_are_tdcis"))
        cells.append(Cell("molecular-channels-trecx", "molecules/channels", "external/trecx",
                          "photoionization cross-sections and photoelectron spectra (tolerance stated before the comparison)",
                          "helium, N2 and CO: the library's single-centre channels against tRecX's haCC", None, None,
                          "pending", "tRecX runs on the cluster; the library's side: N2's "
                          "single-centre Hartree-Fock against PySCF " + ", ".join(
                              f"l <= {x['l_max']}: {x['difference']:+.3f} hartree" for x in c16["n2"]["rows"]),
                          {"n2": c16["n2"]["rows"]}, "molecular_channels/single_centre_channels_against_trecx_hacc"))
    c17 = _data("engines/tddft_adapters.json")
    if c17:
        cells.append(Cell("tddft-tdcis", "atoms/tdcis", "external/tddft",
                          "dipole response to a kick and to the library's pulse (documented: the exchange-correlation difference)",
                          "neon and argon: TDCIS and the 3D SAE against Octopus or SALMON", None, None, "pending",
                          "the TDDFT codes run on the cluster; the readers round-trip the codes' formats "
                          f"to {max(c17['format_checks']['octopus_round_trip'], c17['format_checks']['salmon_round_trip']):.0e} "
                          f"and the runners write the {len(c17['inputs'])} input sets", {"inputs": sorted(c17["inputs"])},
                          "tddft_adapters/tddft_against_octopus_or_salmon"))
    nd = _data("engines/nondipole_3d.json")
    if nd and nd.get("share_3d") and nd.get("share_sfa"):
        s3 = sorted(nd["share_3d"]["rows"], key=lambda x: x["l_max"])
        sf = sorted(nd["share_sfa"], key=lambda x: x["n"])
        bx = sorted((_data("engines/nondipole_3d_box.json") or {}).get("rows", []), key=lambda x: x["l_max"])

        def r_inf(x):
            return x.get("share_extrapolated", x["share"])

        def defect(x):                                   # at the end of the pulse (the series' first entry), else at the end
            return (x["series"][0] if x.get("series") else x).get("momentum_defect")
        diff = float(r_inf(s3[-1]) - sf[-1]["share"])
        note = ("3D (from the atom's momentum, extrapolated in 1/t) " + ", ".join(f"l_max {x['l_max']}: {r_inf(x):.3f}" for x in s3)
                + "; SFA " + ", ".join(f"n {x['n']}: {x['share']:.3f}" for x in sf)
                + "; the momentum balance <p_x>_free + P_atom = W/c at the end of the pulse "
                + ", ".join(f"l_max {x['l_max']}: {100 * defect(x):+.1f} %" for x in s3 if defect(x) is not None)
                + " (the absorber of the 220-a.u. box takes the fastest electrons before the pulse ends"
                + ("; on a box of 600 a.u. that keeps them " + ", ".join(f"l_max {x['l_max']}: {100 * defect(x):+.1f} %" for x in bx
                                                                       if defect(x) is not None) if bx else "") + ")"
                + ": not met at these l_max, so the 3D share is not determined here (the independent-code runs reach l_max 40-100); "
                "Chelkowski et al. (2014) report 0.3 from their TDSE, Klaiber et al. (2013) 1/3 at the tunnelling peak")
        cells.append(Cell("nondipole-3d-longitudinal", "atoms/nondipole", "atoms/3d-nondipole",
                          "the photoelectron's share of I_p/c beyond its kinetic share (3D minus SFA)",
                          "hydrogen, 800 nm, 1e14 W/cm^2, four-cycle sin^2 pulse, the Coulomb force followed 300 a.u. after the "
                          "pulse: the 3D TDSE with the first-order nondipole terms against the nondipole SFA of the direct "
                          "electrons", diff, None, "documented", note,
                          {"share_3d": [{k: v for k, v in x.items() if k != "series"} for x in s3], "share_sfa": sf,
                           "box_600": [{k: v for k, v in x.items() if k != "series"} for x in bx]},
                          "nondipole_3d/photoelectron_share_3d_against_the_sfa"))
    return cells


def consistency_matrix(compute: bool = False) -> list:
    """The cells of the consistency matrix (see the module docstring).  With ``compute`` the computed cells are
    computed in the call (about 30 s) instead of read from ``benchmarks/data/consistency_cells.json``."""
    cells = []
    r10s = _converged_plateau_runs()
    d = _tdse3d()
    rows = d["comparison"]
    shipped = _data("consistency_cells.json") or {}
    comp = computed_cells() if compute else shipped.get("computed", {})
    # calibrated rates against 3D (the calibration map's own metrics, in and out of sample)
    from ..strong_field.calibration import load_rate_calibration
    try:
        cal = load_rate_calibration("hydrogen_800nm_8c_ppt_exact")
        m = cal.metrics
        cells.append(Cell("rates-h-depletion", "atoms/sfa", "atoms/3d-sae", "depletion over 0.5-2 I_sat",
                          "H, 800 nm, 8 cycles; calibrated:hydrogen_800nm_8c_ppt_exact", m["max_rel_depletion_error_0p5_2_Isat"],
                          0.05, _status(m["max_rel_depletion_error_0p5_2_Isat"], 0.05),
                          "largest relative depletion error of the calibrated rate (fitted points)",
                          {"cv": m.get("cv_max_rel_depletion_error_0p5_2_Isat")}, "tdse3d_saturation/calibrated_maps_reproduce_their_3d_curves"))
        cells.append(Cell("rates-h-isat", "atoms/sfa", "atoms/3d-sae", "saturation intensity (90 % depletion)",
                          "H, 800 nm, 8 cycles; calibrated", m["I_sat_rel_error"], 0.02, _status(m["I_sat_rel_error"], 0.02),
                          f"{m['I_sat_model']:.4e} against {m['I_sat_parent']:.4e} W/cm^2", {},
                          "tdse3d_saturation/calibrated_maps_reproduce_their_3d_curves"))
        cells.append(Cell("rates-h-isat-uncalibrated", "atoms/sfa", "atoms/3d-sae", "saturation intensity (90 % depletion)",
                          "H, 800 nm, 8 cycles; ppt_exact without calibration", m["I_sat_base_rel_error"], None,
                          _status(m["I_sat_base_rel_error"], None), f"{m['I_sat_base']:.4e} W/cm^2", {},
                          "tdse3d_hydrogen/ppt_saturation_intensity_matches_3d"))
    except KeyError:
        cells.append(Cell("rates-h-depletion", "atoms/sfa", "atoms/3d-sae", "depletion", "", None, 0.05, "pending",
                          "no calibration map"))
    r7 = _native_tdse3d_runs()
    if r7 is not None:
        # the native 3D TDSE runs: the 8-cycle map of hydrogen at other pulses, and argon and xenon in 3D
        r1 = r7["r7_1"]
        cells.append(Cell("rates-h-transfer", "atoms/sfa", "atoms/3d-sae", "saturation intensity (90 % depletion)",
                          "H; the 800 nm, 8-cycle map at 4, 16 and 32 cycles and at 1600 nm", r1["map_800nm_8c_worst_I_sat_error"], 0.02,
                          _status(r1["map_800nm_8c_worst_I_sat_error"], 0.02),
                          f"largest I_sat error of the map at the other pulses; depletion within "
                          f"{100 * r1['map_800nm_8c_worst_depletion_error']:.1f} % over 0.5-2 I_sat (uncalibrated ppt_exact: "
                          f"{100 * r1['ppt_exact_worst_I_sat_error']:.1f} % in I_sat)",
                          {"depletion": r1["map_800nm_8c_worst_depletion_error"]}, "tdse3d_saturation/the_8_cycle_map_predicts_other_pulses"))
        for atom in ("Ar", "Xe"):
            a = r7["r7_11"][atom]
            m = a["calibration"]["metrics"]
            name = atom.lower()
            cells.append(Cell(f"rates-{name}-isat-uncalibrated", "atoms/sfa", "atoms/3d-sae", "saturation intensity (90 % depletion)",
                              f"{atom}, 800 nm, 8 cycles, closed p shell; ppt_p without calibration", a["I_sat_ppt_p"] / a["I_sat_3d"] - 1.0,
                              None, "documented", f"ppt_p {a['I_sat_ppt_p']:.3e} against the 3D {a['I_sat_3d']:.3e} W/cm^2 (the native 3D TDSE runs of 2026-10-09)",
                              {}, "tdse3d_saturation/ppt_p_saturates_below_the_3d_noble_gases"))
            cells.append(Cell(f"rates-{name}-depletion", "atoms/sfa", "atoms/3d-sae", "depletion over 0.5-2 I_sat",
                              f"{atom}, 800 nm, 8 cycles; calibrated:{a['calibration']['map']}", m["max_rel_depletion_error_0p5_2_Isat"], 0.05,
                              _status(m["max_rel_depletion_error_0p5_2_Isat"], 0.05),
                              "largest relative depletion error of the calibrated rate (fitted points)",
                              {"cv": m.get("cv_max_rel_depletion_error_0p5_2_Isat"), "I_sat_rel_error": m.get("I_sat_rel_error")},
                              "tdse3d_saturation/calibrated_maps_reproduce_their_3d_curves"))
    # 1D soft-core against 3D
    ratio = [r["tdse1d_ionization"] / r["ionization_r20_3d"] for r in rows]
    cells.append(Cell("1d-3d-ionization", "atoms/1d-softcore", "atoms/3d-sae", "ionization (factor)",
                      "H, 800 nm, 8 cycles, 1-2.5e14 W/cm^2", float(max(ratio)), None, "documented",
                      "1D over 3D ionization: " + ", ".join(f"{x:.1f}" for x in ratio), {"ratios": ratio},
                      "tdse3d_hydrogen/the_1d_atom_overionizes"))
    end_diff = [r["tdse1d_end"] - r["end_3d"] for r in rows]
    cells.append(Cell("1d-3d-ends", "atoms/1d-softcore", "atoms/3d-sae", "-25 dB end (orders)",
                      "H, 800 nm, 8 cycles, 1-2.5e14 W/cm^2", float(max(end_diff, key=abs)), 1.0,
                      _status(float(max(end_diff, key=abs)), 1.0), "1D minus 3D: " + ", ".join(f"{x:+.2f}" for x in end_diff),
                      {"differences": end_diff}, "consistency_matrix/1d_3d_ends"))
    for lvl, key in (("atoms/1d-softcore", "tdse1d"), ("atoms/sfa", "sfa_ppt_exact")):
        db = [r["peak_rms_db_vs_3d"][key] for r in rows]
        cells.append(Cell(f"{key}-3d-peaks", lvl, "atoms/3d-sae", "harmonic peak heights (rms dB)",
                          "H, 800 nm, 8 cycles, 1-2.5e14 W/cm^2", float(max(db)), None, "documented",
                          "rms over the plateau peaks: " + ", ".join(f"{x:.1f}" for x in db), {"rms_db": db},
                          f"consistency_matrix/{key}_3d_peaks"))
    # the Coulomb-corrected SFA: above-threshold peaks, the absolute level removed
    cc = _data("coulomb_sfa.json")
    if cc is not None:
        v_cc = cc["summary"]["coulomb_corrected_H9"]["values_db"]
        v_pw = cc["summary"]["plane_wave_H9"]["values_db"]
        cells.append(Cell("sfa-coulomb-3d-peaks", "atoms/sfa", "atoms/3d-sae", "harmonic peak heights above threshold (rms dB)",
                          "H, 800 nm, 8 cycles, 1-2.5e14 W/cm^2; Coulomb-corrected SFA (exact recombination, Coulomb factor of "
                          "ionization), H9 to the cutoff, mean offset removed", float(max(v_cc)), float(cc["target_db"]),
                          _status(float(max(v_cc)), float(cc["target_db"])),
                          "Coulomb-corrected " + ", ".join(f"{x:.2f}" for x in v_cc) + " dB against the plane-wave SFA's "
                          + ", ".join(f"{x:.2f}" for x in v_pw) + " dB on the same measure; the target is 3 dB",
                          {"coulomb_corrected_db": v_cc, "plane_wave_db": v_pw}, "quantum_orbits/coulomb_corrected_sfa_within_3_db_of_3d"))
    # the cylindrical (rho, z) electron: ionization and plateau peaks against 3D hydrogen
    b7 = _data("cylindrical_electron.json")
    if b7 is not None:
        rows_c = b7["electron_h0.25"]
        ion_c = [r["ionization_ratio"] for r in rows_c]
        dev_c = float(max(abs(x - 1) for x in ion_c))
        cells.append(Cell("cylindrical-3d-ionization", "atoms/cylindrical", "atoms/3d-sae", "ionization beyond r = 20 (relative)",
                          "H, 800 nm, 8 cycles, 1-2.5e14 W/cm^2; grid spacing 0.25", dev_c, 0.2, _status(dev_c, 0.2),
                          "cylindrical over 3D: " + ", ".join(f"{x:.3f}" for x in ion_c) + "; the 1D atom over 3D: "
                          + ", ".join(f"{r['ionization_1d_ratio']:.1f}" for r in rows_c), {"ratios": ion_c},
                          "cylindrical_qed/cylindrical_electron_reproduces_3d_ionization"))
        db_c = [r["peaks_rms_db_H3"] for r in rows_c]
        cells.append(Cell("cylindrical-3d-peaks", "atoms/cylindrical", "atoms/3d-sae", "harmonic peak heights (rms dB)",
                          "H, 800 nm, 8 cycles, 1-2.5e14 W/cm^2; H3 to the cutoff, mean offset removed", float(max(db_c)), 3.0,
                          _status(float(max(db_c)), 3.0),
                          "cylindrical " + ", ".join(f"{x:.2f}" for x in db_c) + " dB; the 1D atom (stored) "
                          + ", ".join(f"{r['peaks_rms_db_1d_stored']:.1f}" for r in rows_c) + " dB", {"rms_db": db_c},
                          "cylindrical_qed/cylindrical_electron_reproduces_3d_plateau_peaks"))
    s = comp.get("sfa_3d_ends")
    if s is not None:
        cells.append(Cell("sfa-3d-ends", "atoms/sfa", "atoms/3d-sae", "-25 dB end (orders)",
                          "H, 800 nm, 8 cycles, 1-2.5e14 W/cm^2, ppt_exact", s["max_abs_difference"], 0.4,
                          _status(s["max_abs_difference"], 0.4),
                          "SFA minus 3D: " + ", ".join(f"{x['difference']:+.2f}" for x in s["rows"]), s, "consistency_matrix/sfa_3d_ends"))
    else:
        cells.append(Cell("sfa-3d-ends", "atoms/sfa", "atoms/3d-sae", "-25 dB end (orders)", "", None, 0.4, "pending",
                          "computed with consistency_matrix(compute=True)", {}, "consistency_matrix/sfa_3d_ends"))
    r9 = _headroom_replicas_runs()
    s5 = (r10s or {}).get("s5")
    if s5:
        # the converged-plateau runs at the field of alpha_0 = 14 with 400 and 784 driver photons
        big = max(s5["states"], key=lambda s: s["n_bar"])
        mid = min(s5["states"], key=lambda s: s["n_bar"])
        dev = [float(x) for x in s5["deviation_784"]]
        cells.append(Cell("fewmode-ensemble", "fewmode/qed-singlemode", "atoms/1d-softcore", "harmonic amplitudes (relative deviation)",
                          f"the field of alpha_0 = 14 with {big['n_bar']:.0f} driver photons (alpha_0 = {big['alpha0']:g}, the coupling "
                          "per photon lowered), H3-H9, the Wigner route to second order, four seeds", float(max(dev[:2])), None, "documented",
                          "the expansion route against the exact few-photon solution (the converged-plateau runs of 2026-10-22): "
                          + ", ".join(f"H{o} {v:.3f}" for o, v in zip(s5["orders"], dev)) + f" at {big['n_bar']:.0f} photons, "
                          + ", ".join(f"{v:.3f}" for v in mid["W"]["relative_deviation"]) + f" at {mid['n_bar']:.0f} and "
                          + ", ".join(f"{v:.3f}" for v in s5["deviation_196"]) + " at 196 (the headroom and replica runs); statistical errors "
                          + ", ".join(f"{v:.3f}" for v in s5["stat_error_784"]) + f" at {big['n_bar']:.0f}: H3-H5 converge with "
                          "the photon number, H7-H9 do not (qed_expansion_routes/expansion_not_worse_with_784_photons fails)"
                          + _expansion_routes_note(),
                          {"deviation": dev, "deviation_196": s5["deviation_196"], "stat_error": s5["stat_error_784"]},
                          "qed_expansion_routes/h3_h5_within_10pct_with_784_photons"))
    elif r9 is not None:
        s14 = next(s for s in r9["r9_5"]["states"] if s["alpha0"] == 14 and s["squeezing"] == 0)
        dev = s14["W"]["last"]
        cells.append(Cell("fewmode-ensemble", "fewmode/qed-singlemode", "atoms/1d-softcore", "harmonic amplitudes (relative deviation)",
                          f"alpha_0 = 14 ({s14['n_bar']:.0f} driver photons), H3-H9, the Wigner route to second order", float(max(dev[:2])),
                          None, "documented",
                          "the expansion route against the exact few-photon solution (the headroom and replica runs of 2026-10-15): "
                          + ", ".join(f"H{o} {v:.3f}" for o, v in zip(s14["orders"], dev))
                          + "; at 109 photons (the native 3D TDSE runs) H7 0.20 and H9 0.88; at 400 photons, with the coupling per photon fixed, the "
                          "intensity doubles, 2 % of the electron ionizes and H3 deviates by 0.30",
                          {"deviation": dev}, "qed_expansion_routes/expansion_converges_at_low_orders_with_196_photons"))
    elif r7 is not None:
        big = r7["r7_13"]["at_largest_alpha0"]
        dev = big["order0_wigner_deviation"]
        cells.append(Cell("fewmode-ensemble", "fewmode/qed-singlemode", "atoms/1d-softcore", "harmonic amplitudes (relative deviation)",
                          f"alpha_0 = {big['alpha0']:g} ({big['n_bar']:.0f} driver photons), H3-H9, order-0 Wigner route", float(max(dev[:2])),
                          None, "documented",
                          "the expansion route against the exact few-photon solution (the native 3D TDSE runs of 2026-10-09): "
                          + ", ".join(f"H{o} {v:.3f}" for o, v in zip(big["orders"], dev))
                          + "; the median deviation falls from 1.3 at 36 photons to 0.12 at 109, while the driver's photon number "
                          f"changes by less than {r7['r7_13']['max_abs_driver_relative_change']:.0e}",
                          {"deviation": dev, "stat_error": big["relative_stat_error"]},
                          "qed_expansion_routes/expansion_converges_at_low_orders_with_109_photons"))
    else:
        cells.append(Cell("fewmode-ensemble", "fewmode/qed-singlemode", "atoms/1d-softcore", "harmonic amplitudes",
                          "few-photon drivers", None, None, "pending", "the normal-order correction runs of 2026-10-04"))
    # thin jet: the coherent (r, z) yields against the incoherent focal integral (Parseval in the thin limit)
    t = comp.get("thin_jet_rz")
    cells.append(Cell("thin-jet-rz", "macro/thin-target", "macro/harmonic-rz", "relative yields H15-H45 (rms)",
                      "Ar, 2e14 W/cm^2, 20 um jet, 1 mbar; 384 focal nodes, 60 single-atom intensities",
                      None if t is None else t["rms"], 0.05, "pending" if t is None else _status(t["rms"], 0.05),
                      "" if t is None else
                      f"rms {100 * t['rms']:.1f} %, largest {100 * t['max']:.1f} % (grid interpolation, both models); the default 24 "
                      "focal nodes underweight the cutoff region of coherent light (tests/test_harmonic_propagation_rz.py), BSV ensemble "
                      "ends are unchanged", t or {}, "consistency_matrix/thin_jet_rz"))
    p = comp.get("thin_target_propagation")
    cells.append(Cell("thin-target-propagation", "macro/thin-target", "macro/rzt", "thin-jet yields (Parseval)", "thin jet, analytic focus",
                      None if p is None else p["max"], 0.01, "pending" if p is None else _status(p["max"], 0.01),
                      "" if p is None else
                      f"the (r, z, t) far-field yields equal the incoherent focal integral of the time-resolved sources within "
                      f"{100 * p['max']:.1f} % (largest at H{p['order_of_max']}; H11-H57, 2e14 W/cm^2, 20 um jet); the thick-jet "
                      "recorded ends against the peak-intensity model are cell peak-model-rzt-bsv's", p or {}, "consistency_matrix/thin_target_propagation"))
    if r7 is not None:
        r12 = r7["r7_12"]
        cells.append(Cell("peak-model-rzt-coherent", "macro/harmonic-rz", "macro/rzt", "-25 dB end (orders)",
                          "argon, coherent drivers at 0.5-2 I_sat, 1 and 10 mbar, -1, 0 and +1 z_R", r12["coherent_max_abs_end_difference"], 4.0,
                          _status(r12["coherent_max_abs_end_difference"], 4.0),
                          f"the native 3D TDSE runs: within one harmonic in {r12['coherent_within_one_harmonic']} of {r12['coherent_configurations']} "
                          "(the interpolated reading of the sources; the xenon, RMT and absorber runs rerun them with the exact reading)",
                          {}, "macroscopic_rzt/rzt_reproduces_the_peak_model_for_coherent_drivers"))
        b = r12["bsv"]
        if r9 is not None:
            b9 = r9["r9_3"]["bsv"]
            cells.append(Cell("peak-model-rzt-bsv", "macro/harmonic-rz", "macro/rzt", "-25 dB end (orders)",
                              f"argon, single-mode BSV at 0.5 I_sat, 10 mbar, +1 z_R ({b9['shots']} shots, the sources by the headroom)",
                              b9["difference_to_the_peak_model"], 4.0, _status(b9["difference_to_the_peak_model"], 4.0),
                              f"the headroom and replica runs: H{b9['end']:.0f} [{b9['end_16_84'][0]:.0f}, {b9['end_16_84'][1]:.0f}] against "
                              f"H{b9['peak_model_end']:.0f} (the native 3D TDSE runs: H{b['end_rzt']:.0f}); with the headroom and the zero-yield shots the "
                              "difference shrinks from 14 to 8 orders and survives; both sets read the sources by interpolation, which "
                              "loses amplitude order by order (the xenon, RMT and absorber runs repeat them with the exact reading)",
                              {}, "macroscopic_rzt/rzt_bsv_end_with_the_output_by_the_headroom"))
        else:
            cells.append(Cell("peak-model-rzt-bsv", "macro/harmonic-rz", "macro/rzt", "-25 dB end (orders)",
                              "argon, single-mode BSV at 0.5 I_sat, 10 mbar, +1 z_R (58 shots)", r12["bsv_end_difference"], 4.0,
                              _status(r12["bsv_end_difference"], 4.0),
                              f"the native 3D TDSE runs: H{b['end_rzt']:.0f} against H{b['end_peak_model']:.0f}", {},
                              "macroscopic_rzt/rzt_bsv_end_with_the_output_at_220_samples"))
    # the photoelectron and bunching runs: the harmonic g2 under BSV in 3D and argon's photoelectron plateau
    r8, r10 = _bunching_photoelectrons_runs(), _bunching_400_samples_runs()
    if r10 is not None:
        f1 = r10["r10_1"]
        tol = float(f1["tolerance"])
        for lvl, key, name in (("atoms/1d-softcore", "log10_1d_minus_3d", "tdse1d"), ("atoms/sfa", "log10_sfa_minus_3d", "sfa")):
            dlog = [float(x) for x in f1[key]]
            worst = max(dlog, key=abs)
            cells.append(Cell(f"{'1d' if name == 'tdse1d' else 'sfa'}-3d-g2", lvl, "atoms/3d-sae", "harmonic g2 (|log10 ratio|)",
                              f"argon under single-mode BSV at {f1['mean_intensity']:.3e} W/cm^2, H3-H25, the same {f1['n_samples']} driver "
                              "samples, the 3D output at the headroom (the 400-sample bunching runs of 2026-10-15)", abs(worst), tol, _status(abs(worst), tol),
                              "log10 ratio to the 3D TDSE: " + ", ".join(f"H{o} {x:+.2f}" for o, x in zip(f1["orders"], dlog))
                              + "; the tolerance (the local SFA-1D spread) was stated before the runs",
                              {"log10_ratio": dlog}, f"quantum_driver_bunching/{name}_g2_within_0p62_of_3d_at_400_samples"))
    if r8 is not None and r10 is None:
        f1 = r8["r8_1"]
        tol = float(f1["local_model_spread"]["tolerance"])
        for lvl, key, name in (("atoms/1d-softcore", "log10_1d_minus_3d", "tdse1d"), ("atoms/sfa", "log10_sfa_minus_3d", "sfa")):
            dlog = [float(x) for x in f1[key]]
            worst = max(dlog, key=abs)
            cells.append(Cell(f"{'1d' if name == 'tdse1d' else 'sfa'}-3d-g2", lvl, "atoms/3d-sae", "harmonic g2 (|log10 ratio|)",
                              f"argon under single-mode BSV at {f1['mean_intensity']:.3e} W/cm^2, H3-H25, the same {f1['n_samples']} driver "
                              "samples (the photoelectron and bunching runs of 2026-10-10)", abs(worst), tol, _status(abs(worst), tol),
                              "log10 ratio to the 3D TDSE: " + ", ".join(f"H{o} {x:+.2f}" for o, x in zip(f1["orders"], dlog))
                              + "; the tolerance is the local SFA-1D spread, set after the results returned (the 400-sample bunching runs' states it before)",
                              {"log10_ratio": dlog}, f"quantum_driver_bunching/{name}_g2_within_the_model_spread_at_120_samples"))
    s2r = ((r10s or {}).get("s2") or {}).get("plateau_rescore")
    if r8 is not None and s2r:
        # the photoelectron and bunching runs' measure with the converged 3D heights of the converged-plateau runs
        xs = sorted(s2r)
        hy = {x: s2r[x]["ratio_3d_over_sfa_yukawa"] for x in xs}
        ht = {x: s2r[x]["ratio_3d_over_sfa_tonglin"] for x in xs}
        worst = max(hy.values(), key=lambda v: abs(np.log10(v)))
        cells.append(Cell("sfa-3d-photoelectron-plateau", "atoms/sfa", "atoms/3d-sae", "backscattering plateau height (|log10 3D/SFA|)",
                          "argon, closed 3p shell, 800 nm, 0.35-0.7 x 4.25e14 W/cm^2, length gauge: the 3D TDSE of the converged-plateau "
                          "runs (the absorber at least 2.5 quiver amplitudes beyond the surface, l_max 150; the l_max 200 "
                          "and R = 80 partners within 7 % in the height) against the first-Born SFA of the photoelectron and bunching runs",
                          float(abs(np.log10(worst))), float(np.log10(3.0)), _status(float(abs(np.log10(worst))), float(np.log10(3.0))),
                          "the yield at 4-8 Up over the yield below 2 Up, 3D over the first-Born SFA: "
                          + ", ".join(f"{v:.0f}" for v in hy.values()) + " with the Yukawa core, "
                          + ", ".join(f"{v:.1f}" for v in ht.values()) + " with the 3D TDSE's Tong-Lin potential (no Coulomb in the "
                          "continuum); the photoelectron and bunching runs' grids gave " + ", ".join(f"{s2r[x]['photoelectron_runs_ratio_3d_over_sfa_yukawa']:.0f}" for x in xs)
                          + " and " + ", ".join(f"{s2r[x]['photoelectron_runs_ratio_3d_over_sfa_tonglin']:.1f}" for x in xs) + " (3D heights "
                          + ", ".join(f"{1 / s2r[x]['s2_over_photoelectron_runs']:.2f}" for x in xs) + " times the converged ones): the converged "
                          "grids lower the 3D plateau at 0.35 and 0.7 and leave the first-Born gap",
                          {"yukawa": hy, "tong_lin": ht, "photoelectron_runs": {"yukawa": r8["r8_2"]["plateau_height_3d_over_sfa_yukawa"],
                                                                     "tong_lin": r8["r8_2"]["plateau_height_3d_over_sfa_tonglin"]}},
                          "photoelectron_plateau_3d/plateau_height_against_the_first_born_sfa_on_converged_grids"))
    elif r8 is not None:
        f2 = r8["r8_2"]
        hy = f2["plateau_height_3d_over_sfa_yukawa"]
        ht = f2["plateau_height_3d_over_sfa_tonglin"]
        worst = max(hy.values(), key=lambda v: abs(np.log10(v)))
        cells.append(Cell("sfa-3d-photoelectron-plateau", "atoms/sfa", "atoms/3d-sae", "backscattering plateau height (|log10 3D/SFA|)",
                          "argon, closed 3p shell, 800 nm, 0.35-0.7 x 4.25e14 W/cm^2, length gauge (the photoelectron and bunching runs of 2026-10-10)",
                          float(abs(np.log10(worst))), float(np.log10(3.0)), _status(float(abs(np.log10(worst))), float(np.log10(3.0))),
                          "the yield at 4-8 Up over the yield below 2 Up, 3D over the first-Born SFA: "
                          + ", ".join(f"{v:.0f}" for v in hy.values()) + " with the Yukawa core, "
                          + ", ".join(f"{v:.1f}" for v in ht.values()) + " with the 3D TDSE's Tong-Lin potential (no Coulomb in the continuum)"
                          + "; the 400-sample bunching runs found the 3D plateau height not converged at 0.7 x 4.25e14 W/cm^2 on these grids (the "
                          "surface at 80 a.u. raises it 2.4 times, l_max x 1.5 lowers it by 40 %; the absorber lay within the electron's "
                          "excursion of the surface): the converged-plateau runs converges it",
                          {"yukawa": hy, "tong_lin": ht}, "photoelectron_plateau_3d/plateau_height_against_the_first_born_sfa_on_a_12_up_grid"))
    # the electron clamp: the SFA's c_e against the orbit model on the same nodes and single shots
    ce = {}
    for name, fn in (("four-mode BSV, hydrogen, ADK", "sfa_M4_refined.json"), ("single-mode BSV, hydrogen, exact rates", "sfa_H_M1_refined.json"),
                     ("single-mode BSV, argon, ppt_p", "sfa_Ar_M1_refined.json")):
        rf = _data(os.path.join("electron_clamp", fn))
        if rf is not None:
            ce[name] = rf["level"]["refined"] / rf["orbit_level_same_quadrature"]["refined"] - 1.0
    if ce:
        worst = max(ce.values(), key=abs)
        cells.append(Cell("orbit-sfa-electron-clamp", "atoms/orbit-model", "atoms/sfa", "electron clamp level (relative)",
                          "800 nm, 8 cycles, the configurations of the photoelectron predictions, the same nodes and single shots", float(abs(worst)), 0.06,
                          _status(float(abs(worst)), 0.06),
                          "SFA over orbit model minus one: " + "; ".join(f"{k} {100 * v:+.1f} %" for k, v in ce.items())
                          + "; the tolerance is the model term of the photoelectron predictions' budget", {"relative": ce},
                          "photoelectrons/sfa_electron_clamp_against_the_orbit_model"))
    # the orbit model of c against the native 3D TDSE runs' unbiased c
    if shipped.get("orbit_model"):
        cells.extend(_orbit_cells(shipped["orbit_model"]))
    # The SFA-level engines and the independent-code cells of the 3D level
    cells.extend(_engine_cells_sfa())
    cells.extend(_qprop_cells())
    # The atom and medium engines
    cells.extend(_engine_atoms_media_cells())
    # the QRS, SCID and GPU runs, the TDCIS, UPPE and orbit runs and the converged-plateau runs: their cells, and the
    # cluster-scale version of a cell in place of the local one
    ids = {c.id: i for i, c in enumerate(cells)}
    for c in _cluster_cells(r10s, _tdcis_uppe_orbits_runs(), {c.id: c for c in cells}):
        if c.id in ids:
            cells[ids[c.id]] = c
        else:
            ids[c.id] = len(cells)
            cells.append(c)
    # the thin-target cells of the (r, z, t) level and the 3D response table
    cells.extend(_orbits_sources_cells())
    # the molecular and uncertainty engines
    cells.extend(_engine_molecules_uq_cells())
    # the xenon, RMT and absorber runs: a cell they decide takes the place of the cell of the same id above
    ids = {c.id: i for i, c in enumerate(cells)}
    for c in _xenon_rmt_absorbers_cells(_xenon_rmt_absorbers_runs(), {c.id: c for c in cells}):
        if c.id in ids:
            cells[ids[c.id]] = c
        else:
            ids[c.id] = len(cells)
            cells.append(c)
    # the independent-code runs: a cell they decide takes the place of the cell of the same id above
    ids = {c.id: i for i, c in enumerate(cells)}
    for c in _independent_codes_cells(_independent_codes_runs(), {c.id: c for c in cells}):
        if c.id in ids:
            cells[ids[c.id]] = c
        else:
            ids[c.id] = len(cells)
            cells.append(c)
    for c in _convergence_partners_cells(_convergence_partners_runs(), {c.id: c for c in cells}):
        if c.id in ids:
            cells[ids[c.id]] = c
        else:
            ids[c.id] = len(cells)
            cells.append(c)
    # the PDC source against the Gamma intensity law at the same g2
    g = comp.get("gamma_pdc")
    if g is not None:
        g3, g4 = g["relative"]["g3"], g["relative"]["g4"]
        cells.append(Cell("gamma-pdc-moments", "source/gamma", "source/pdc", "g3 and g4 at the same g2 (relative)",
                          f"bright limit, g2 = {g['g2']:g} (Spasibko et al. 2017), PDC gain {g['gain']:g}", float(g["max_abs_relative"]), 0.04,
                          _status(float(g["max_abs_relative"]), 0.04),
                          f"PDC (Schmidt number {g['schmidt_K']:.2f}) against the Gamma law: g3 {100 * g3:+.2f} %, g4 {100 * g4:+.2f} %; the "
                          "tolerance is the relative uncertainty of the measured g3 (14.8 +- 0.6)", g, "consistency_matrix/gamma_pdc_moments"))
    return cells
