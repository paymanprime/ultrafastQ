# SPDX-License-Identifier: MIT
"""Records of the molecular and uncertainty engines.

* ``field_objects`` -- the field object: round trips with the drivers, phase-space and multimode Gaussian
  states, spectra, SI units and temporal modes; propagation along exact and tangent maps, the UPPE on it.
* ``emulators`` -- polynomial chaos against the Ishigami function's Sobol indices, emulated CEP and
  intensity averages against dense quadratures within their stated errors, co-kriging of the 1D TDSE on its ADK yield.
* ``retrieval`` -- synthetic RABBITT, streaking and ATA data recovered within their posterior widths; the
  stochastic spectroscopy as the linear-Gaussian case; the amortized posterior's coverage.
* ``supermodes`` -- cells supermodes-gaussian-limit and supermodes-fock-core: the Gaussian limit to round-off, the Gaussian interaction frame against
  the Fock core, phase-space methods at short times, TDVP, the frame's compression at pump amplitude 100.
* ``maxwell_bloch`` -- cell maxwell-bloch-linear-closure: stochastic Maxwell-Bloch in its linear regime against the two-point closure,
  g2 = 2, one and three emitters against the exact cascade.
* ``tdcasscf`` -- cell tdcasscf-singles-tdcis: frozen-orbital singles equal TDCIS, one orbital equals TDHF, the helium
  ladder against the exact energy and polarizability.
* ``molecular_channels`` -- the single-centre channels of an atom equal TDCIS; N2's single-centre
  Hartree-Fock against PySCF; cell molecular-channels-trecx against tRecX's haCC is unavailable (haCC needs COLUMBUS
  data that are not public).
* ``nuclear_motion_sih4`` -- the decoherence layer on SiH4's B state from TDA surfaces along the stretch
  against the published beat, decoherence and revival (documented).
* ``tddft_adapters`` -- the Octopus and SALMON readers and the runners' inputs; cell tddft-tdcis is scored by the
  long runs (Octopus against TDCIS).
* ``nondipole_3d`` -- cell ``nondipole-3d-longitudinal``: the photon-momentum identity of the 3D TDSE with the
  first-order nondipole terms, its partial-wave convergence, and the photoelectron's share of I_p/c against the SFA.
* ``scts_qi_hydrogen`` -- SCTS-QI from the 3D TDSE's surface record against its tSURFF spectrum.
* ``quantum_light_orbit_weights`` -- the orbit maps averaged over the driver's amplitude distribution.
* ``xuv_tdcis_and_sbe_methods`` -- the Henke index, capillary modes, TDCIS in the velocity gauge and with irECS, the
  supercell SBE with per-site jitter, the SBE's Hartree term, ADMM; the independent codes' runners.
* ``argon_kraken`` -- the photoelectron purity of argon measured by KRAKEN (Laurell et al., Nat. Photon. 2025) against the
  spin-orbit TDCIS branching and the two-channel model.

The numbers come from docs/engine_numbers_molecules_uq.py (``benchmarks/data/engines/<part>.json``); some checks recompute a piece
live.  Registered with the method records (``benchmarks.records_methods`` calls :func:`register`).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from .datasets import BenchmarkDataset, _register
from .validation import ValidationResult

__all__ = ["register", "ENGINES_MOLECULES_UQ_META"]

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
_PART = "docs/engine_numbers_molecules_uq.py (part {})"
_COMMON = dict(year=2026, doi="", library_record=True)
_ANALYTIC, _NA = "analytic", "n/a"
_CHOSEN = "chosen: the parameters stated in the check"


def _json(part: str) -> dict:
    path = os.path.join(_DATA, "engines", f"{part}.json")
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _vr(key: str, check: str, passed: bool, value: float, expected: str, detail: str = "") -> ValidationResult:
    return ValidationResult(key, check, bool(passed), float(value), expected, detail=detail)


# -----------------------------------------------------------------------------------------------------
_register(BenchmarkDataset(
    key="field_objects", paper="ultrafastq: the field object -- a carrier, its Gaussian "
          "fluctuations and a non-Gaussian part on one time grid", reference="fields.core; " + _PART.format("field_object"),
    platform="round trips of the library's own representations and propagators", quantities={}, **_COMMON))


def _field_objects_checks() -> list:
    key, r = "field_objects", _json("field_object")
    if not r:
        return []
    drv = max(max(v["state"], v["field"]) for v in r["drivers"].values())
    mm = r["multimode"]
    su = r["spectra_units_modes"]
    pr, up = r["propagation"], r["uppe"]
    return [
        _vr(key, "driver_round_trips_to_round_off", drv <= 1e-12, drv, "<= 1e-12 (state moments and sampled fields)",
            "coherent, thermal and three-mode BSV drivers through the field object and back: " +
            ", ".join(f"{k} {max(v['state'], v['field']):.1e}" for k, v in r["drivers"].items())),
        _vr(key, "multimode_gaussian_and_vacuum_share", max(mm["state"], mm["vacuum_share"]) <= 1e-10, max(mm["state"], mm["vacuum_share"]),
            "<= 1e-10", f"the multimode Gaussian state's moments {mm['state']:.1e}; W minus P variance is the vacuum share "
                        f"sum eps_k^2 u_k^2 to {mm['vacuum_share']:.1e}"),
        _vr(key, "spectra_units_and_modes_round_trip", max(su.values()) <= 1e-13, max(su.values()), "<= 1e-13",
            f"spectrum {su['spectrum']:.1e}, SI units {su['si']:.1e}, temporal mode spec {su['mode_spec']:.1e}"),
        _vr(key, "tangent_map_equals_the_exact_linear_map", max(pr["tangent_vs_linear"], up["tangent_vs_linear"]) <= 1e-9,
            max(pr["tangent_vs_linear"], up["tangent_vs_linear"]), "<= 1e-9",
            f"a quadratic spectral phase: tangent against linear {pr['tangent_vs_linear']:.1e}, covariance D C D^T {pr['covariance']:.1e}; "
            f"the UPPE in argon (1 mm, linear): {up['tangent_vs_linear']:.1e}, energy {up['energy']:.1e} (the band below omega0/4)"),
    ]


# -----------------------------------------------------------------------------------------------------
_register(BenchmarkDataset(
    key="emulators", paper="ultrafastq: polynomial chaos and Gaussian-process emulators, "
          "multi-fidelity co-kriging", reference="uq.emulators; Sobol, Math. Comput. Simul. 55, 271 (2001); Kennedy and O'Hagan, "
          "Biometrika 87, 1 (2000); Ishigami and Homma (1990); " + _PART.format("emulators"),
    platform="emulators against closed forms, dense quadratures and the 1D TDSE", quantities={}, **_COMMON))


def _emulators_checks() -> list:
    key, r = "emulators", _json("emulators")
    if not r:
        return []
    ish = r["ishigami"]
    dev = max(np.max(np.abs(np.subtract(ish["first"], ish["first_exact"]))), np.max(np.abs(np.subtract(ish["total"], ish["total_exact"]))))
    out = [_vr(key, "pce_gives_the_ishigami_sobol_indices", dev <= 1e-4, dev, "<= 1e-4 (closed form)",
               f"degree {ish['degree']}, {ish['designs']} Latin hypercube points: first-order indices {np.round(ish['first'], 5).tolist()} "
               f"against {np.round(ish['first_exact'], 5).tolist()}; mean {ish['mean']:.6f} ({ish['mean_exact']:.6f}), variance "
               f"{ish['variance']:.5f} ({ish['variance_exact']:.5f}); Saltelli's estimator (2e4 samples) {np.round(ish['saltelli_first'], 3).tolist()}")]
    ci = r["cep_intensity"]
    worst, txt = 0.0, []
    for m, v in ci["methods"].items():
        d = abs(v["value"] - ci["direct"])
        worst = max(worst, d / v["error"])
        txt.append(f"{m}: {v['value']:.6g} +- {v['error']:.2g} (|difference| {d:.2g})")
    out.append(_vr(key, "emulated_cep_intensity_average_within_its_error", worst <= 1.0, worst, "|emulated - direct| <= the stated error (2 sigma)",
                   f"ADK yield of a two-cycle 800-nm pulse averaged over the CEP and a lognormal intensity (10 %) about 1e14 W/cm^2: "
                   f"direct {ci['direct']:.6g} ({ci['nodes_direct']} nodes); " + "; ".join(txt) + " (designs of 16, 32, 64)"))
    ck = r["cokriging"]
    dck = abs(ck["value"] - ck["direct"])
    dhi = abs(ck["hi_only"] - ck["direct"])
    zck, zhi = dck / max(ck["error"], 1e-300), dhi / max(ck["hi_only_error"], 1e-300)
    txt = (f"the 1D TDSE's ionization averaged over a uniform peak intensity 0.5-1.5e14 W/cm^2 (800 nm, four cycles), whose "
           f"channel closings make a staircase of period ~0.25e14: co-kriging on {ck['n_lo']} ADK and {ck['n_hi']} TDSE points "
           f"{ck['value']:.5g} +- {ck['error']:.2g} (one sigma; rho {ck['rho']:.1f}, the maximum of the profile likelihood), "
           f"{zck:.2f} sigma from the direct {ck['direct']:.5g} ({ck['nodes_direct']} Gauss-Legendre TDSE runs; Simpson on "
           f"{ck.get('nodes_dense', 41)} equispaced runs {ck.get('direct_dense', float('nan')):.5g}); the six TDSE points alone "
           f"{ck['hi_only']:.5g} +- {ck['hi_only_error']:.2g}, {zhi:.1f} sigma off")
    if zck > 2.0:                                                       # a limit of validity
        txt += ("; the error takes rho and delta's kernel as known, and six points do not resolve the staircase, which the "
                "ADK trend (a tunnelling yield, Keldysh parameter 0.9-1.5) lacks: it is too small (over 40 other designs of "
                "six points the two-sigma interval covers the direct average in 60 %, over 20 of twelve in 90 %)")
    out.append(_vr(key, "cokriging_average_within_two_sigma", zck <= 2.0, zck,
                   "|co-kriged - direct| <= 2 sigma (the library's emulator error, as emulated_average states it)", txt))
    out.append(_vr(key, "cokriging_corrects_the_high_fidelity_gp", dck < dhi, dck / max(dhi, 1e-300),
                   "|co-kriged - direct| < |GP of the TDSE points alone - direct|",
                   f"the ADK trend carries the exponential growth the six points cannot: {dck:.2g} against {dhi:.2g}; the GP alone "
                   f"is overconfident ({zhi:.1f} sigma) on the staircase"))
    out.append(_emulators_log_gp_coverage(key))
    return out


def _emulators_log_gp_coverage(key: str):
    """"""
    import math

    from ..strong_field.ionization_rates import adk_rate
    from ..uq.emulators import GaussianProcess, Input, _tensor_quadrature, latin_hypercube
    ins = [Input("normal", 0.0, 0.1, "ln I/I0"), Input("periodic", 0.0, 2 * math.pi, "cep")]
    tt = np.linspace(0.0, 2 * math.pi * 2.0 / 0.057, 2001)
    env = np.sin(math.pi * tt / tt[-1]) ** 2

    def y(lnI: float, cep: float) -> float:
        E0 = math.sqrt(1e14 * math.exp(lnI) / 3.50944758e16)
        F = np.abs(E0 * env * np.cos(0.057 * tt + cep))
        return 1 - math.exp(-float(np.trapezoid(adk_rate(np.maximum(F, 1e-6), 0.5), tt)))
    nodes, weights = _tensor_quadrature(ins, [16, 24])
    truth = float(np.array([y(a, c) for a, c in nodes]) @ weights)
    z = {None: [], "log": []}
    for seed in range(20):
        X = latin_hypercube(ins, 16, np.random.default_rng(seed))
        Y = np.array([y(a, c) for a, c in X])
        for tr in z:
            v, e = GaussianProcess(ins, seed=0, transform=tr).fit(X, Y).integral(nodes, weights)
            z[tr].append(abs(v - truth) / e)
    cov = {tr: float(np.mean(np.asarray(v) <= 2.0)) for tr, v in z.items()}
    return _vr(key, "log_gp_covers_the_adk_average", cov["log"] >= 0.9, cov["log"],
               ">= 0.9 of the designs within two standard deviations",
               f"20 Latin hypercube designs of 16 points: the GP of the logarithm covers the direct average {truth:.5g} in "
               f"{100 * cov['log']:.0f} % (median {np.median(z['log']):.2f} sigma), the GP of the yield in {100 * cov[None]:.0f} % "
               f"(median {np.median(z[None]):.2f} sigma, overconfident)")


# -----------------------------------------------------------------------------------------------------
_register(BenchmarkDataset(
    key="retrieval", paper="ultrafastq: gradient-based and amortized inversion of "
          "attosecond measurements", reference="analysis.retrieval; " + _PART.format("retrieval"),
    platform="synthetic RABBITT, streaking (JAX forward model) and ATA data with known truths", quantities={}, **_COMMON))


def _retrieval_checks() -> list:
    key, r = "retrieval", _json("retrieval")
    if not r:
        return []
    zmax = max(max(r[k]["z"]) for k in ("rabbitt", "streaking", "ata"))
    out = [_vr(key, "synthetic_data_recovered_within_their_posterior_widths", zmax <= 3.0, zmax, "|MAP - truth| / sigma <= 3 for every parameter",
               "; ".join(f"{k}: z_max {max(r[k]['z']):.2f}, chi2/dof {r[k]['chi2_dof']:.2f}" for k in ("rabbitt", "streaking", "ata")))]
    out.append(_vr(key, "retrieval_is_the_linear_gaussian_posterior", r["p13_identity"] <= 1e-9, r["p13_identity"], "<= 1e-9 (relative)",
                   "Tikhonov's solution is the posterior mean of the linear-Gaussian model (the stochastic spectroscopy)"))
    cov = min(r["amortized"]["coverage_2sigma"])
    out.append(_vr(key, "amortized_posterior_covers_the_truth", cov >= 0.85, cov, ">= 0.85 of held-out truths within 2 sigma, per parameter",
                   f"{r['amortized']['n_train']} simulated pairs, {r['amortized']['n_test']} held out: coverage "
                   f"{np.round(r['amortized']['coverage_2sigma'], 3).tolist()}"))
    return out


# ----------------------------------------------------------------------------------------------------------- supermodes
_register(BenchmarkDataset(
    key="supermodes", paper="ultrafastq: non-Gaussian supermodes in the Gaussian "
          "interaction frame (Yanagimoto et al., Optica 9, 379 (2022)); cells supermodes-gaussian-limit and supermodes-fock-core",
    reference="qhhg.supermodes, tensornet; " + _PART.format("supermodes"),
    platform="the degenerate OPA (signal and pump) against the exact Fock evolution, gaussian_multimode, TDVP on time bins",
    quantities={}, **_COMMON))


def _supermodes_checks() -> list:
    key, r = "supermodes", _json("supermodes")
    if not r:
        return []
    c8 = max(max(v["bogoliubov"], v["symplectic"], v["moments_vs_gaussian_multimode"], v["bloch_messiah_residual"]) for v in r["c8"])
    out = [_vr(key, "gaussian_limit_is_gaussian_multimode", c8 <= 1e-11, c8, "<= 1e-11 (the Gaussian limit to round-off)",
               "; ".join(f"{v['modes']} modes: Bogoliubov {v['bogoliubov']:.1e}, symplectic {v['symplectic']:.1e}, moments "
                         f"{v['moments_vs_gaussian_multimode']:.1e}, Bloch-Messiah {v['bloch_messiah_residual']:.1e}" for v in r["c8"]))]
    c9 = r["c9"]
    two = sorted([x for x in c9["runs"] if x["supermodes"] == 2], key=lambda x: x["n_max"])
    best = two[-1]
    one = [x for x in c9["runs"] if x["supermodes"] == 1][0]
    err = max(best["n_signal_rel"], best["n_pump_rel"], best["n2_signal_rel"])
    out.append(_vr(key, "supermodes_meet_the_fock_core", err <= 1e-4 and best["edge_weight"] <= 1e-7, err,
                   "<= 1e-4 with the frame's edge weight <= 1e-7 (within the core's truncation)",
                   f"pump amplitude {c9['pump_amplitude']}, t {c9['t']}, Fock core {c9['fock_space']}: both supermodes at n_max "
                   + ", ".join(f"{x['n_max']} ({max(x['n_signal_rel'], x['n_pump_rel'], x['n2_signal_rel']):.1e}, edge {x['edge_weight']:.0e})" for x in two)
                   + f"; one supermode {one['n_signal_rel']:.1e} (an approximation)"))
    ps = r["phase_space"]
    zpp = abs(ps["positive_p"] - ps["exact"]) / ps["positive_p_err"]
    tw = abs(ps["truncated_wigner"] / ps["exact"] - 1)
    out.append(_vr(key, "phase_space_methods_at_short_times", zpp <= 4 and tw <= 0.1, zpp, "positive P within 4 sigma, truncated Wigner within 10 %",
                   f"signal photons at t = 0.4: exact {ps['exact']:.5g}, positive P {ps['positive_p']:.5g} +- {ps['positive_p_err']:.2g} "
                   f"(finite {ps['positive_p_finite']:.2f}), truncated Wigner {ps['truncated_wigner']:.5g} ({100 * tw:.1f} %)"))
    td = r["tdvp"]
    out.append(_vr(key, "tdvp_without_truncation_is_exact", td["fidelity_defect"] <= 1e-10 and td["n_signal_max_dev"] <= 1e-10, td["fidelity_defect"],
                   "<= 1e-10", f"{td['bins']} time bins: fidelity defect {td['fidelity_defect']:.1e}, photon numbers {td['n_signal_max_dev']:.1e}; "
                               f"bond 3: discarded weight {td['truncated_discarded']:.1e} (booked)"))
    c100 = [c for c in r["compression"] if c["pump_amplitude"] == 100.0][0]
    out.append(_vr(key, "frame_compression_at_pump_amplitude_100", c100["converged"] and c100["compression"] < 1e-3, c100["compression"],
                   "< 1e-3 at an edge weight below 1e-6", "; ".join(f"pump {c['pump_amplitude']:.0f}: frame {c['frame_dim']} against lab "
                                                                    f"{c['lab_dim']} ({c['compression']:.1e})" for c in r["compression"])))
    return out


# -------------------------------------------------------------------------------------------------------- Maxwell-Bloch
_register(BenchmarkDataset(
    key="maxwell_bloch", paper="ultrafastq: stochastic Maxwell-Bloch equations of "
          "superfluorescence and amplified spontaneous emission (Chuchurka et al., Phys. Rev. A 109, 033725 (2024)); cell maxwell-bloch-linear-closure",
    reference="propagation.maxwell_bloch; " + _PART.format("maxwell_bloch"),
    platform="the stochastic equations against the two-point closure of the linear regime and the exact cascaded master equation",
    quantities={}, **_COMMON))


def _maxwell_bloch_checks() -> list:
    key, r = "maxwell_bloch", _json("maxwell_bloch")
    if not r:
        return []
    c12 = r["c12"]
    zmax = max(v["z_max"] for v in c12.values())
    mr = max(abs(v["mean_ratio"] - 1) for v in c12.values())
    out = [_vr(key, "linear_regime_against_the_two_point_closure", zmax < 3.5 and mr < 0.03, zmax,
               "|z| < 3.5 at every delay and the mean flux ratio within 3 % (stated before the runs)",
               "; ".join(f"{k}: z_max {v['z_max']:.2f}, mean ratio {v['mean_ratio']:.4f}, depletion {v['depletion']:.1e} ({v['trajectories']} "
                         "trajectories)" for k, v in c12.items()))]
    g2 = max(v["g2_dev_over_err"] for v in c12.values())
    out.append(_vr(key, "g2_is_two", g2 <= 3.0, g2, "|g2 - 2| within 3 sigma (a Gaussian field: the cumulant ladder stops at its second rung)",
                   "; ".join(f"{k}: g2 {np.round(v['g2'][1:], 3).tolist()}" for k, v in c12.items())))
    o1, o3 = r["one_emitter"], r["three_emitters"]
    out.append(_vr(key, "emitters_against_the_exact_cascade", o1["hermitian_z_max"] <= 4 and abs(o3["photons_ratio"] - 1) <= 0.08,
                   o1["hermitian_z_max"], "one emitter within 4 sigma (Hermitian variant); three emitters' photons within 8 %",
                   f"one emitter: Hermitian z_max {o1['hermitian_z_max']:.2f}, the phenomenological variant at tau = 1 is "
                   f"{o1['phenomenological_over_exact_at_1']:.2f} times the exact flux; three emitters: photons ratio {o3['photons_ratio']:.4f}"))
    return out


# ------------------------------------------------------------------------------------------------------------ TD-CASSCF
_register(BenchmarkDataset(
    key="tdcasscf", paper="ultrafastq: TD-CASSCF of an active pair (Sato and "
          "Ishikawa, Phys. Rev. A 88, 023402 (2013)); cell tdcasscf-singles-tdcis",
    reference="manybody.tdcasscf; Pachucki and Sapirstein, Phys. Rev. A 63, 012504 (2000); Lach, Jeziorski and Szalewicz, Phys. Rev. Lett. 92, 233001 (2004); " + _PART.format("tdcasscf"),
    platform="helium on the TDCIS grid: frozen-orbital singles against TDCIS, one orbital against TDHF, the CAS ladder against exact values",
    quantities={"helium_alpha_exact": {"value": 1.383192174455, "unit": "a0^3", "confidence": "headline",
                                       "note": "nonrelativistic, infinite nuclear mass (Lach, Jeziorski and Szalewicz 2004, in agreement with Pachucki and "
                                               "Sapirstein 2000); the value of 4He with its finite nuclear mass is 1.383809986408"}}, **_COMMON))


def _tdcasscf_checks() -> list:
    key, r = "tdcasscf", _json("tdcasscf")
    if not r:
        return []
    s = r["c15_singles"]
    ok = s["offdiag_over_fock_norm"] <= 1e-16 and s["diag_rayleigh"] <= 1e-9 and s["z_blocks"] <= 1e-12 and s["dynamics"] <= 1e-7
    out = [_vr(key, "frozen_orbital_singles_are_tdcis", ok, s["offdiag_over_fock_norm"],
               "off-diagonal <= 1e-16 ||F||, diagonal <= 1e-9 (Rayleigh quotients), dipole blocks <= 1e-12, dynamics <= 1e-7",
               f"{s['dim']} singles of helium (l <= 2): off-diagonal {s['offdiag_over_fock_norm']:.1e} ||F|| (||F|| = {s['fock_norm']:.2e}), "
               f"diagonal raw {s['diag_raw']:.1e} (LAPACK's eigenvalues), with Rayleigh quotients {s['diag_rayleigh']:.1e}, Brillouin "
               f"{s['brillouin']:.1e}, dipole blocks {s['z_blocks']:.1e}, reference energy {s['energy_vs_hf']:.1e}, dipole dynamics {s['dynamics']:.1e}")]
    oo = r["one_orbital_is_tdhf"]["rows"]
    ratio = oo[0]["cas_minus_tdhf"] / max(oo[-1]["cas_minus_tdhf"], 1e-300)
    out.append(_vr(key, "one_orbital_is_tdhf", oo[-1]["cas_minus_tdhf"] <= 1e-4 * r["one_orbital_is_tdhf"]["dipole_max"] and ratio > 100, ratio,
                   "the difference falls with the step (both fourth order) below 1e-4 of the dipole",
                   "; ".join(f"{x['steps']} steps: TD-CASSCF error {x['cas_error']:.1e}, TDHF error {x['tdhf_error']:.1e}, difference "
                             f"{x['cas_minus_tdhf']:.1e}" for x in oo)))
    lad = r["ladder"]
    rows = lad["rows"]
    var = all(x["energy"] > lad["exact_energy"] for x in rows) and all(rows[i + 1]["energy"] <= rows[i]["energy"] + 1e-9 for i in range(len(rows) - 1))
    last = rows[-1]
    out.append(_vr(key, "casscf_ladder_against_the_exact_helium", var, abs(last["alpha_energy"] / lad["exact_alpha"] - 1),
                   "documented: energies variational and decreasing along the ladder; the polarizability against the exact",
                   "; ".join(f"CAS(2,{x['orbitals']}): E {x['energy']:.6f}, alpha {x['alpha_energy']:.4f}" for x in rows)
                   + f"; TDCIS alpha {lad['tdcis_alpha']:.4f}; exact E {lad['exact_energy']:.6f}, alpha {lad['exact_alpha']:.4f} "
                     f"(l <= {lad['l_max']}, r_max {lad['r_max']:.0f}, field {lad['field']})"))
    return out


# --------------------------------------------------------------------------------------------------- molecular channels
_register(BenchmarkDataset(
    key="molecular_channels", paper="ultrafastq: molecular channels in the haCC "
          "style (Majety, Zielinski and Scrinzi, New J. Phys. 17, 063002 (2015); Chundayil, Majety and Scrinzi, Comput. Phys. "
          "Commun. 303, 109279 (2024)); cell molecular-channels-trecx", reference="manybody.molecular_channels; " + _PART.format("molecular_channels"),
    platform="the single-centre FE-DVR electron with Hartree-Fock channels, PySCF frozen cores", quantities={},
    missing_for_quantitative=["tRecX's haCC runs of He, N2 and CO on the cluster"], **_COMMON))


def _molecular_channels_checks() -> list:
    key, r = "molecular_channels", _json("molecular_channels")
    if not r:
        return []
    h = r["helium_identity"]
    out = [_vr(key, "atom_single_centre_channels_are_tdcis", h["polarizability_max_dev"] <= 1e-7 and abs(h["energy_vs_hf"]) <= 1e-9,
               h["polarizability_max_dev"], "<= 1e-7 (the same Galerkin problem)",
               f"helium: Hartree-Fock energy {h['energy_vs_hf']:.1e} from the atomic solver's, 1s energy {h['eps_vs_hf']:.1e}, "
               f"polarizability at omega {h['omega']} within {h['polarizability_max_dev']:.1e}")]
    rows = r["n2"]["rows"]
    out.append(_vr(key, "n2_single_centre_hartree_fock_documented", abs(rows[-1]["difference"]) <= 0.01, rows[-1]["difference"],
                   "the single-centre Hartree-Fock energy of N2 at the largest l_max within 0.01 hartree of PySCF's (cc-pVTZ, "
                   "frozen 1s core), the order of the reference's own basis-set error",
                   "; ".join(f"l <= {x['l_max']}, e_cut {x['e_cut']:.0f}: E {x['energy']:.5f} ({x['difference']:+.3f} hartree from PySCF's "
                             f"{x['pyscf_energy']:.5f}), sigma {np.round(x['eps_sigma'], 3).tolist()}, pi {np.round(x['eps_pi'], 3).tolist()}"
                             for x in rows) + f"; PySCF's valence {np.round(r['n2']['pyscf_mo_energy'][2:7], 3).tolist()}"))
    out.append(_vr(key, "single_centre_channels_against_trecx_hacc", False, 0.0,
                   "the cross-sections of He, N2 and CO within the tolerance stated before the comparison",
                   "pending: tRecX's haCC runs of helium, N2 and CO are among the independent-code runs "
                   "(docs/long_runs/2026-11-03_independent_codes/specification.md); the library's side is above"))
    return out


# ------------------------------------------------------------------------------------------------------- nuclear motion
_register(BenchmarkDataset(
    key="nuclear_motion_sih4", paper="Matselyukh, Despré, Golubev, Kuleff and Wörner, 'Decoherence and revival in "
          "attosecond charge migration driven by non-adiabatic dynamics', Nat. Phys. 18, 1206 (2022)",
    year=2022, reference="Nat. Phys. 18, 1206", doi="10.1038/s41567-022-01690-0",
    platform="the library's decoherence layer on harmonic TDA surfaces of neutral SiH4 (PySCF, aug-cc-pVDZ) along the stretch",
    quantities={"beat_fs": {"value": 1.35, "unit": "fs", "confidence": "headline", "note": "the B-C beat, 1.31-1.39 fs"},
                "decoherence_fs": {"value": 15.0, "unit": "fs", "confidence": "headline", "note": "at most 15 fs"},
                "revival_fs": {"value": 47.5, "unit": "fs", "confidence": "headline", "note": "40-55 fs"}},
    missing_for_quantitative=["the B and C surfaces of every active mode with their non-adiabatic couplings (EOM-CCSD or ADC(2), "
                              "the cluster)"]))


def _nm() -> list:
    key, r = "nuclear_motion_sih4", _json("nuclear_motion")
    out = []
    from ..manybody.nuclear_motion import displaced_overlap, mode_overlap
    t = np.linspace(0.0, 200.0, 101)
    w, d1, d2 = 0.01, 3.0, -2.0
    cf = displaced_overlap(t, w, d1, d2)
    num = mode_overlap(t, w, w, d1, w, d2)
    dev = float(np.max(np.abs(cf - num)))
    out.append(_vr(key, "displaced_oscillators_closed_form", dev <= 1e-10, dev, "<= 1e-10",
                   "the overlap of two displaced oscillators of one frequency in closed form against the basis evaluation"))
    if r:
        far = [p for p in r["pairs"] if p["gap_ev"] > 2.0]
        best = min(far, key=lambda p: abs(p["beat_fs"] - 1.35)) if far else None
        dec = [p for p in r["pairs"] if p["decoherence_fs"] is not None]
        rev = [p for p in r["pairs"] if p["revival_fs"] is not None]
        ex = r["excitation_ev_at_0"]
        txt = (f"neutral SiH4, {len(ex)} TDA states from {ex[0]:.3f} eV (the B manifold, T2) to {ex[-1]:.2f} eV; the stretch's "
               f"period {r['stretch_period_fs']:.1f} fs. ")
        if best:
            txt += (f"The coherence of B with the highest computed manifold ({best['gap_ev']:.2f} eV above) beats at "
                    f"{best['beat_fs']:.2f} fs (measured 1.31-1.39 fs: the C state lies above the states computed) and its nuclear "
                    f"overlap stays above {best['min_overlap']:.2f}. ")
        txt += (f"Decoherence below 1/e for {len(dec)} of {len(r['pairs'])} pairs, the shortest "
                f"{min(p['decoherence_fs'] for p in dec) if dec else float('nan'):.0f} fs (measured at most 15 fs)"
                + (f"; a revival at {rev[0]['revival_fs']:.0f} fs (height {rev[0]['revival_height']:.2f}; measured 40-55 fs)" if rev else "")
                + ": the totally symmetric stretch alone does not decohere the B-C pair on the measured scale; the bending modes and "
                  "the Jahn-Teller dynamics of the T2 manifolds need the cluster's surfaces")
        met = bool(best and 1.31 <= best["beat_fs"] <= 1.39 and dec and min(p["decoherence_fs"] for p in dec) <= 15.0
                   and rev and 40.0 <= rev[0]["revival_fs"] <= 55.0)
        out.append(_vr(key, "one_mode_model_against_the_measurement", met, best["beat_fs"] if best else float("nan"),
                       "the totally symmetric stretch alone gives the published beat (1.31-1.39 fs), decoherence (within 15 fs) "
                       "and revival (40-55 fs)", txt))
    return out


# ------------------------------------------------------------------------------------------------------- TDDFT adapters
_register(BenchmarkDataset(
    key="tddft_adapters", paper="ultrafastq: TDDFT through adapters -- Octopus "
          "(Tancogne-Dejean et al., J. Chem. Phys. 152, 124119 (2020)) and SALMON (Noda et al., Comput. Phys. Commun. 235, 356 "
          "(2019)); cell tddft-tdcis", reference="benchmarks.independent.tddft_outputs, benchmarks.independent.runners; "
          + _PART.format("tddft_adapters"), platform="files in the codes' formats and the runners' inputs", quantities={},
    missing_for_quantitative=["Octopus or SALMON runs of neon and argon (a kick and the library's pulse) on the cluster"],
    **_COMMON))


def _tddft_adapters_checks() -> list:
    key, r = "tddft_adapters", _json("tddft_adapters")
    if not r:
        return []
    f = r["format_checks"]
    rt = max(f["octopus_round_trip"], f["salmon_round_trip"], f["salmon_dm_is_minus_ddm_e"])
    out = [_vr(key, "octopus_and_salmon_files_round_trip", rt <= 1e-12, rt, "<= 1e-12",
               f"Octopus td.general/multipoles (eV, angstrom) {f['octopus_round_trip']:.1e}; SALMON _rt.data (A_eV_fs) "
               f"{f['salmon_round_trip']:.1e}; dm = -ddm_e {f['salmon_dm_is_minus_ddm_e']:.1e}")]
    q = f["kick_cross_section_closed_form"]
    out.append(_vr(key, "kick_cross_section_meets_the_closed_form", q <= 5 * f["kick_cross_section_quadrature_order"], q,
                   "<= 5 (omega dt)^2/12, the trapezoid's order", f"the kicked damped oscillator: {q:.1e} (order {f['kick_cross_section_quadrature_order']:.1e})"))
    out.append(_vr(key, "runners_write_the_cell_cases", len(r["inputs"]) == 8, len(r["inputs"]), "8 input sets",
                   "neon and argon, a kick and the library's pulse, for Octopus (gs, td) and SALMON (dft, tddft): " + ", ".join(sorted(r["inputs"]))))
    out.append(_vr(key, "tddft_against_octopus_or_salmon", False, 0.0,
                   "documented: TDDFT's dipole response against TDCIS and the 3D SAE of the same atom",
                   "the Octopus and SALMON runs of neon and argon, from the inputs the runners write, are among the long "
                   "runs: tddft_lines/six_lines_ran_and_read_back (docs/long_runs/2026-11-29_convergence_partners) and the two "
                   "codes' ground states, tddft_lines/octopus_and_salmon_p_levels_within_5_millihartree "
                   "(docs/long_runs/2026-12-13_ladder_and_tddft_ground_states)"))
    return out


# --------------------------------------------------------------------------------------------------------- nondipole 3D
_register(BenchmarkDataset(
    key="nondipole_3d", paper="ultrafastq: the first-order nondipole terms in the 3D TDSE; "
          "cell nondipole-3d-longitudinal", reference="tdse3d.nondipole3d, strong_field.nondipole; Chelkowski, Bandrauk and Corkum, "
          "Phys. Rev. Lett. 113, 263005 (2014); Klaiber, Yakaboylu, Bauke, Hatsagortsyan and Keitel, Phys. Rev. Lett. 110, 153004 (2013); "
          + _PART.format("nondipole_3d"), platform="hydrogen in the 3D TDSE with the magnetic dipole and electric quadrupole terms",
    quantities={}, **_COMMON))


def _nd() -> list:
    key, r = "nondipole_3d", _json("nondipole_3d")
    if not r:
        return []
    ids = r["identity"]
    mag = [x for x in ids if x["terms"] == ["magnetic"]][0]
    quad = sorted([x for x in ids if x["terms"] == ["quadrupole"]], key=lambda x: x["l_max"])
    both = sorted([x for x in ids if x["terms"] == ["magnetic", "quadrupole"]], key=lambda x: x["l_max"])
    out = [_vr(key, "magnetic_half_of_the_photon_momentum", abs(mag["ratio"] - 1) <= 0.01, abs(mag["ratio"] - 1),
               "|(P_e + P_ion) / (W/2c) - 1| <= 1 % (L_y commutes with the partial-wave truncation; the absorber takes the rest)",
               f"hydrogen, 400 nm, 0.05 a.u., two cycles, l_max {mag['l_max']}: {mag['ratio']:.5f} (norm {mag['norm']:.6f})")]
    d = [abs(x["ratio"] - 1) for x in both]
    out.append(_vr(key, "photon_momentum_identity_converges_with_the_partial_waves", d[-1] <= 0.01 and d[-1] < d[0], d[-1],
                   "both terms: |(P_e + P_ion) / (W/c) - 1| <= 1 % at the largest l_max, decreasing",
                   "both terms: " + ", ".join(f"l_max {x['l_max']} {x['ratio']:.4f}" for x in both) + "; the quadrupole half: "
                   + ", ".join(f"{x['l_max']} {x['ratio']:.4f}" for x in quad) + " (r^2 couples the outer, high-l part of the wave)"))
    out.append(_vr(key, "m_pm1_populations_follow_one_over_c_squared", abs(r["one_over_c2"] / 4 - 1) <= 0.01, r["one_over_c2"],
                   "4 within 1 % when c doubles", f"population ratio {r['one_over_c2']:.4f}"))
    s3 = sorted(r["share_3d"]["rows"], key=lambda x: x["l_max"])
    sf = sorted(r["share_sfa"], key=lambda x: x["n"])
    bx = _json("nondipole_3d_box")
    bxr = sorted(bx.get("rows", []), key=lambda x: x["l_max"])

    def end_of_pulse(x):                                  # the first entry of the series: the end of the pulse, nothing absorbed yet
        return x["series"][0] if x.get("series") else {}
    def rows(xs):
        d = [(x["l_max"], end_of_pulse(x).get("momentum_defect"), end_of_pulse(x).get("norm")) for x in xs]
        return sorted((y for y in d if y[1] is not None), key=lambda y: y[0])
    defects, box_defects = rows(s3), rows(bxr)

    def falls(d):
        return len(d) >= 2 and all(abs(d[i + 1][1]) < abs(d[i][1]) for i in range(len(d) - 1))
    shrinking = falls(defects) and (not box_defects or falls(box_defects))
    out.append(_vr(key, "momentum_balance_at_800nm_against_the_partial_waves", bool(shrinking), abs(defects[-1][1]) if defects else float("nan"),
                   "the defect of <p_x>_free + P_atom = W/c at the end of the 800-nm pulse falls with l_max on each box",
                   "hydrogen, 800 nm, 1e14 W/cm^2, four cycles, at the end of the pulse: box of 220 a.u. (its absorber takes the "
                   "fastest electrons before the pulse ends) " + ", ".join(f"l_max {L} {100 * d:+.1f} % (norm {n:.5f})" for L, d, n in defects)
                   + ("; box of 600 a.u. (nothing absorbed) " + ", ".join(f"l_max {L} {100 * d:+.1f} % (norm {n:.5f})" for L, d, n in box_defects)
                      if box_defects else "")
                   + (" -- falling with l_max" if shrinking else "") + "; the quadrupole term couples the high partial waves the quiver "
                   "motion reaches (at 400 nm and 0.05 a.u. both terms meet the identity within 0.6 % at l_max 20): at these l_max the "
                   "share below is not determined, and the independent-code runs take l_max 40-100 on boxes that keep the photoelectrons"))
    below = bool(s3 and sf and max(max(x["share"], x.get("share_extrapolated", x["share"])) for x in s3 + bxr) < min(x["share"] for x in sf))
    out.append(_vr(key, "photoelectron_share_3d_against_the_sfa", below, s3[-1].get("share_extrapolated", s3[-1]["share"]),
                   "the share of I_p/c beyond the kinetic share from the atom's momentum in the 3D TDSE lies below the nondipole "
                   "SFA's at every l_max and on both boxes (cell nondipole-3d-longitudinal)",
                   "hydrogen, 800 nm, 1e14 W/cm^2, four cycles, 300 a.u. after the pulse on a box of 220 a.u.: from the atom's "
                   "momentum " + ", ".join(f"l_max {x['l_max']} {x['share']:.3f} (extrapolated in 1/t {x.get('share_extrapolated', float('nan')):.3f})"
                                          for x in s3)
                   + ("; with the photoelectrons kept on a box of 600 a.u. (150 a.u. after the pulse): from the atom's momentum "
                      + ", ".join(f"l_max {x['l_max']} {x['share']:.3f}" for x in bxr) + ", from the photoelectrons' own "
                      + ", ".join(f"{x['share_direct']:.3f}" for x in bxr) if bxr else "")
                   + "; the nondipole SFA of the direct electrons " + ", ".join(f"n {x['n']} {x['share']:.3f}" for x in sf)
                   + "; Chelkowski et al.'s TDSE mean 0.3, Klaiber et al.'s peak 1/3 (the share needs the momentum balance of the "
                   "check above)"))
    return out


# -------------------------------------------------------------------------------------------------------------- SCTS-QI
_register(BenchmarkDataset(
    key="scts_qi_hydrogen", paper="ultrafastq: the semiclassical two-step model with quantum "
          "input (Shvetsov-Shilovski and Lein, Phys. Rev. A 100, 053411 (2019))", reference="strong_field.scts_qi; " + _PART.format("scts_qi"),
    platform="hydrogen: orbits started from the 3D TDSE's surface flux against the TDSE's own tSURFF spectrum", quantities={}, **_COMMON))


def _qi() -> list:
    key, r = "scts_qi_hydrogen", _json("scts_qi")
    if not r:
        return []
    book = abs(r["unbound"] + r["bound"] - r["kept_flux"]) / r["kept_flux"]
    out = [_vr(key, "flux_bookkeeping_of_the_starts", book <= 1e-6 and r["kept_flux"] / r["outgoing_flux"] > 1 - 1e-6, book,
               "unbound + bound = the kept flux (1e-6), the kept flux the outgoing flux through R",
               f"{r['orbits']} orbits: outgoing flux {r['outgoing_flux']:.4e} (tSURFF's yield {r['tsurff_yield']:.4e}), unbound "
               f"{r['unbound']:.4e}, bound (Rydberg) {r['bound']:.4e}")]
    out.append(_vr(key, "spectra_against_tsurff_documented", r["log10_rms_incoherent"] <= 0.3 and r["log10_rms_incoherent"] < r["log10_rms_coherent"],
                   r["log10_rms_incoherent"],
                   "the incoherent sum within 0.3 decades (3 dB) rms of the TDSE's tSURFF spectrum over 0.02-0.5 a.u., and closer to "
                   "it than the coherent sum, which carries no preexponential factor",
                   f"incoherent {r['log10_rms_incoherent']:.2f}, coherent {r['log10_rms_coherent']:.2f} decades (800 nm, 1e14 W/cm^2, two "
                   f"cycles, R = 25 a.u.; TDSE {r['seconds_tdse']:.0f} s, orbits {r['seconds_orbits']:.1f} s)"))
    return out


# -------------------------------------------------------------------------------------------------------- quantum light
_register(BenchmarkDataset(
    key="quantum_light_orbit_weights", paper="ultrafastq: the quantum-light weights of the "
          "orbits (Gorlach, Tzur, Birk, Krüger, Rivera, Cohen and Kaminer, Nat. Phys. 19, 1689 (2023))",
    reference="strong_field.scts_qi.quantum_light_orbit_map", platform="the library's orbit maps averaged over the "
    "driver's amplitude distribution", quantities={}, **_COMMON))


def _ql() -> list:
    from scipy.integrate import quad

    from ..strong_field.scts_qi import quantum_light_orbit_map
    key, out = "quantum_light_orbit_weights", []
    worst = 0.0
    for kind, mom in (("coherent", (1.0, 1.0, 1.0)), ("thermal", (1.0, 2.0, 6.0)), ("bsv", (1.0, 3.0, 15.0))):
        m = quantum_light_orbit_map(lambda s: np.array([s**2, s**4, s**6]), kind, n=24)["map"]
        worst = max(worst, float(np.max(np.abs(np.asarray(m) / np.asarray(mom) - 1))))
    out.append(_vr(key, "intensity_moments_of_the_drivers", worst <= 1e-12, worst, "<= 1e-12",
                   "<I^n> = 1 (coherent), n! (thermal), (2n - 1)!! (bright squeezed vacuum), n = 1, 2, 3, from the amplitude quadratures"))
    E0, Ip = 0.06, 0.5

    def rate(s):
        F = max(abs(s) * E0, 1e-12)
        return (4 * (2 * Ip) ** 1.5 / F) * math.exp(-2 * (2 * Ip) ** 1.5 / (3 * F))
    q = quantum_light_orbit_map(lambda s: np.array([rate(s)]), "bsv", n=48)["map"][0]
    direct = quad(lambda x: rate(x) * math.exp(-x * x / 2) / math.sqrt(2 * math.pi), -12, 12, limit=400, points=[0.0])[0]
    out.append(_vr(key, "bsv_average_of_the_tunnelling_yield", abs(q / direct - 1) <= 1e-5, abs(q / direct - 1), "<= 1e-5",
                   f"the quasi-static rate at 0.06 a.u. averaged over BSV: quadrature {q:.6e}, direct {direct:.6e} (a {q / rate(1.0):.0f}-fold "
                   "enhancement over the coherent driver of the same mean intensity)"))
    return out


# -----------------------------------------------------------------------------------------------------
_register(BenchmarkDataset(
    key="xuv_tdcis_and_sbe_methods", paper="ultrafastq: the Henke XUV index and capillary modes "
          "in the UPPE, TDCIS in the velocity gauge with irECS, the supercell SBE with per-site jitter, the SBE's Hartree term, "
          "ADMM, the independent codes' runners", reference="propagation.xuv_optics, manybody.tdcis, solids.supercell, "
          "solids.excitonic, expdata.stochastic_spectroscopy, benchmarks.independent.runners; Henke, Gullikson and Davis, At. Data "
          "Nucl. Data Tables 54, 181 (1993); Marcatili and Schmeltzer, Bell Syst. Tech. J. 43, 1783 (1964); " + _PART.format("xuv_tdcis_sbe"),
    platform="closed forms, independent methods inside the library and published tables", quantities={}, **_COMMON))


def _xuv_tdcis_sbe_checks() -> list:
    key, r = "xuv_tdcis_and_sbe_methods", _json("xuv_tdcis_sbe")
    if not r:
        return []
    out = []
    hk = r["henke"]
    light = max(hk["kramers_kronig_max_abs_f1"][e] for e in ("He", "N", "Ne", "Ar"))
    out.append(_vr(key, "henke_f1_from_f2_by_kramers_kronig", light <= 0.02, light, "<= 0.02 for He, N, Ne and Ar at 60-1000 eV",
                   "max |f1_KK - f1|: " + ", ".join(f"{k} {v:.3f}" for k, v in hk["kramers_kronig_max_abs_f1"].items())
                   + " (Kr and Xe: K edges beyond the tables' 30 keV); argon's XUV term at H21 is "
                   f"{100 * hk['ar_h21_xuv_over_ir']:.0f} % of the infrared n - 1 and raises the critical ionization from "
                   f"{100 * hk['critical_ionization_ar']:.1f} to {100 * hk['critical_ionization_ar_h21']:.1f} %"))
    from ..propagation.xuv_optics import fused_silica_index
    w0 = 2 * math.pi * 2.99792458e8 / 800e-9
    nu = float(fused_silica_index(w0))
    a11 = (2.404825557695773 / (2 * math.pi)) ** 2 * (800e-9) ** 2 * (nu**2 + 1) / (2 * (125e-6) ** 3 * math.sqrt(nu**2 - 1))
    cap = r["capillary"]
    dcap = abs(cap["alpha11_125um_800nm"] / a11 - 1)
    out.append(_vr(key, "capillary_eh11_loss_and_coupling", dcap <= 1e-3 and abs(cap["coupling_0p6435a"] - 0.981) <= 1e-3, dcap,
                   "alpha_11 within 0.1 % of Marcatili-Schmeltzer's closed form; the Gaussian of waist 0.6435 a couples 98.1 % (Abrams)",
                   f"alpha_11 = {cap['alpha11_125um_800nm']:.5f} /m (a = 125 um, 800 nm, fused silica n = {nu:.4f}); coupling "
                   f"{cap['coupling_0p6435a']:.5f}"))
    vg = r["velocity_gauge_one_electron"]
    l5 = [x for x in vg if x["l_max"] == 5][0]
    out.append(_vr(key, "velocity_gauge_tdcis_of_one_electron_is_the_length_gauge", l5["max_abs_dipole_difference"] <= 1e-7,
                   l5["max_abs_dipole_difference"], "<= 1e-7 at l_max 5 (the partial-wave truncation)",
                   "hydrogen, the full grid basis: " + ", ".join(f"l_max {x['l_max']}: {x['max_abs_dipole_difference']:.1e}" for x in vg)
                   + f" (dipole {vg[0]['dipole_max']:.3f})"))
    ecs = r["irecs_hydrogen_cross_section"]["rows"]
    e30 = [x for x in ecs if x["R0"] == 30.0][0]
    out.append(_vr(key, "irecs_tdcis_cross_sections_of_hydrogen", max(e30["length"], e30["velocity"]) <= 1e-7, max(e30["length"], e30["velocity"]),
                   "<= 1e-7 against Stobbe's cross-section for k = 0.32-1.73",
                   "; ".join(f"R0 {x['R0']:.0f}: length {x['length']:.1e}, velocity {x['velocity']:.1e}" for x in ecs)))
    nn = r["irecs_neon"]
    out.append(_vr(key, "irecs_tdcis_of_neon_against_the_cap", nn["ecs_vs_cap_length"] <= 1e-3 and nn["ecs_vs_cap_velocity"] <= 5e-3,
                   nn["ecs_vs_cap_length"], "length form within 1e-3, velocity form within 5e-3",
                   f"neon with interchannel coupling, 41-109 eV: length {nn['ecs_vs_cap_length']:.1e}, velocity {nn['ecs_vs_cap_velocity']:.1e}; "
                   "velocity over length - 1: " + ", ".join(f"{x:+.3f}" for x in nn["velocity_over_length_minus_1"])))
    kr = r["irecs_krylov"]
    out.append(_vr(key, "arnoldi_keeps_the_inner_norm_of_irecs", kr["arnoldi_max_norm_minus_1"] <= 1e-9, kr["arnoldi_max_norm_minus_1"],
                   "the inner norm never above 1 + 1e-9 with Arnoldi exponentials",
                   f"hydrogen on irECS (cut at Re e < 30): Arnoldi {kr['arnoldi_max_norm_minus_1']:.1e}, the complex-symmetric Lanczos "
                   f"{kr['lanczos_max_norm_minus_1']:.1e} (final norms {kr['norm_end_arnoldi']:.8f}, {kr['norm_end_lanczos']:.8f})"))
    sc = r["supercell"]
    idn = max(max(sc["identity"].values()), sc["global_jitter_identity"])
    out.append(_vr(key, "supercell_sbe_is_the_k_space_sbe", idn <= 1e-11, idn, "<= 1e-11 (relative current: round-off)",
                   "Rice-Mele, subspace dephasing: 5 cells (Gamma) " + f"{sc['identity']['5']:.1e}, 6 cells (twist pi) {sc['identity']['6']:.1e}; "
                   f"one shift for every site against the rigid shift {sc['global_jitter_identity']:.1e}; H3's coherent over incoherent "
                   f"power: per-site jitter {sc['coherent_over_incoherent_h3']['site']:.3f}, global {sc['coherent_over_incoherent_h3']['global']:.3f}"))
    hh = r["sbe_hartree"]["current_change"]
    out.append(_vr(key, "sbe_hartree_term", hh["0.0"] <= 1e-12 and hh["2.0"] > 1e-3, hh["2.0"],
                   "zero for orbitals at one site (1e-12), a change of the current for separated orbitals",
                   f"Rice-Mele with a screened soft Coulomb interaction: co-located orbitals {hh['0.0']:.1e}, orbitals 2 bohr apart {hh['2.0']:.2e}"))
    ad = r["admm"]
    out.append(_vr(key, "admm_nonnegative_and_sparse", ad["nnls_identity"] <= 1e-8 and ad["support"] == ad["true_support"]
                   and ad["error_admm"] < ad["error_tikhonov"], ad["nnls_identity"],
                   "lambda = 0 is NNLS (1e-8); the support recovered; the error below Tikhonov's",
                   f"NNLS {ad['nnls_identity']:.1e} ({ad['iterations']} iterations); support {ad['support']}; errors {ad['error_admm']:.3f} "
                   f"(ADMM, mu {ad['mu']:.2f} by the discrepancy principle) and {ad['error_tikhonov']:.3f} (Tikhonov)"))
    return out


# --------------------------------------------------------------------------------------------------------------- KRAKEN
_register(BenchmarkDataset(
    key="argon_kraken", paper="Laurell, Luo, Weissenbilder, Ammitzböll, Ahmed, Söderberg, Petersson, Poulain, Guo, Dittel, "
          "Finkelstein-Shapiro, Squibb, Feifel, Gisselbrecht, Arnold, Buchleitner, Lindroth, Frisk Kockum, L'Huillier and "
          "Busto, 'Measuring the quantum state of photoelectrons'", year=2025, reference="Nat. Photon. 19, 352 (2025); arXiv:2309.13945",
    doi="10.1038/s41566-024-01607-8", platform="KRAKEN photoelectron quantum-state tomography of helium and argon at 30 eV",
    quantities={"purity_argon": {"value": 0.65, "unit": "", "confidence": "headline", "note": "95 % interval +- 0.02"},
                "purity_argon_rrpae": {"value": 0.61, "unit": "", "confidence": "headline", "note": "RRPAE theory (XUV only)"},
                "purity_helium": {"value": 0.94, "unit": "", "confidence": "headline", "note": "+- 0.06; theory 1.00"},
                "concurrence_argon": {"value": 0.84, "unit": "", "confidence": "headline", "note": "+- 0.02; theory 0.88"},
                "spin_orbit_splitting_mev": {"value": 177.0, "unit": "meV", "confidence": "headline", "note": "Ar+ 2P3/2 - 2P1/2"}},
    missing_for_quantitative=["the XUV spectral width and the spectrometer response of the measurement (supplementary material)"]))


def _kraken() -> list:
    key, r = "argon_kraken", _json("kraken_argon")
    if not r:
        return []
    br = r["branching_32_over_12"]
    dev = abs(br[1] / 2.0 - 1)
    m = r["model"]
    return [
        _vr(key, "spin_orbit_branching_is_statistical", dev <= 0.05, br[1], "within 5 % of 2 (the paper's amplitudes sqrt(2/3), "
            "1/sqrt(3))", f"spin-orbit TDCIS of argon's 3p (Delta 0.1775 eV, interchannel coupling, {r['dim']} amplitudes): "
                          "sigma(3/2)/sigma(1/2) = " + ", ".join(f"{x:.3f}" for x in br) + " at "
                          + ", ".join(f"{w:.0f}" for w in r["omega_ev"]) + " eV"),
        _vr(key, "two_channel_purity_model_documented",
            m["incoherent_floor"] < 0.61 and 0.0 < m["fwhm_intensity_ev_for_rrpae"] < m["fwhm_intensity_ev_for_measured"] < float("inf"),
            m["fwhm_intensity_ev_for_measured"],
            "the incoherent floor lies below the RRPAE purity (0.61) and the measured one (0.65), so that an XUV width gives each, "
            "the larger purity the larger width",
            f"p_3/2 = {m['p32']:.4f}: floor {m['incoherent_floor']:.4f}; the measured 0.65 needs spectral amplitudes of intensity FWHM "
            f"{1000 * m['fwhm_intensity_ev_for_measured']:.0f} meV, RRPAE's 0.61 {1000 * m['fwhm_intensity_ev_for_rrpae']:.0f} meV (the "
            "paper names XUV-width fluctuations as the cause of the difference)"),
    ]


_VALIDATORS = {"field_objects": _field_objects_checks, "emulators": _emulators_checks, "retrieval": _retrieval_checks, "supermodes": _supermodes_checks,
               "maxwell_bloch": _maxwell_bloch_checks, "tdcasscf": _tdcasscf_checks, "molecular_channels": _molecular_channels_checks, "nuclear_motion_sih4": _nm,
               "tddft_adapters": _tddft_adapters_checks, "nondipole_3d": _nd, "scts_qi_hydrogen": _qi, "quantum_light_orbit_weights": _ql,
               "xuv_tdcis_and_sbe_methods": _xuv_tdcis_sbe_checks, "argon_kraken": _kraken}

_DOC = "chosen: documented"
_STATED = "stated before the runs: the criterion of the check"
ENGINES_MOLECULES_UQ_META = {
    ("field_objects", "driver_round_trips_to_round_off"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("field_objects", "multimode_gaussian_and_vacuum_share"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("field_objects", "spectra_units_and_modes_round_trip"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("field_objects", "tangent_map_equals_the_exact_linear_map"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("emulators", "pce_gives_the_ishigami_sobol_indices"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("emulators", "emulated_cep_intensity_average_within_its_error"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("emulators", "cokriging_average_within_two_sigma"): dict(kind="reference", parameter_source="independent method: the "
                                                                 "1D TDSE run at the quadrature's nodes (media.tdse1d)"),
    ("emulators", "cokriging_corrects_the_high_fidelity_gp"): dict(kind="signature", parameter_source=_CHOSEN),
    ("emulators", "log_gp_covers_the_adk_average"): dict(kind="signature", parameter_source="two standard deviations, the coverage criterion of the emulators"),
    ("retrieval", "synthetic_data_recovered_within_their_posterior_widths"): dict(kind="synthetic", parameter_source=_CHOSEN),
    ("retrieval", "retrieval_is_the_linear_gaussian_posterior"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("retrieval", "amortized_posterior_covers_the_truth"): dict(kind="synthetic", parameter_source=_CHOSEN),
    ("supermodes", "gaussian_limit_is_gaussian_multimode"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("supermodes", "supermodes_meet_the_fock_core"): dict(kind="reference", parameter_source="independent method: the exact "
                                                                 "Fock-space evolution of the same Hamiltonian (qhhg.supermodes.fock_evolve)"),
    ("supermodes", "phase_space_methods_at_short_times"): dict(kind="reference", parameter_source="independent method: the exact Fock evolution"),
    ("supermodes", "tdvp_without_truncation_is_exact"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("supermodes", "frame_compression_at_pump_amplitude_100"): dict(kind="signature", parameter_source=_STATED),
    ("maxwell_bloch", "linear_regime_against_the_two_point_closure"): dict(kind=_ANALYTIC, parameter_source=_STATED),
    ("maxwell_bloch", "g2_is_two"): dict(kind=_ANALYTIC, parameter_source=_STATED),
    ("maxwell_bloch", "emitters_against_the_exact_cascade"): dict(kind="reference", parameter_source="independent method: the exact "
                                                                       "cascaded master equation (propagation.maxwell_bloch.cascaded_exact)"),
    ("tdcasscf", "frozen_orbital_singles_are_tdcis"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("tdcasscf", "one_orbital_is_tdhf"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("tdcasscf", "casscf_ladder_against_the_exact_helium"): dict(kind="reference", parameter_source="published: Puchalski et al., Phys. "
                                                                     "Rev. A 101, 022505 (2020) (alpha); the nonrelativistic helium energy"),
    ("molecular_channels", "atom_single_centre_channels_are_tdcis"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("molecular_channels", "n2_single_centre_hartree_fock_documented"): dict(kind="reference", parameter_source="independent code: PySCF "
                                                                                 "(cc-pVTZ), run live"),
    ("molecular_channels", "single_centre_channels_against_trecx_hacc"): dict(kind="reference", parameter_source="independent code: "
                                                                              "tRecX (haCC), the independent-code runs"),
    ("nuclear_motion_sih4", "displaced_oscillators_closed_form"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("nuclear_motion_sih4", "one_mode_model_against_the_measurement"): dict(kind="signature", parameter_source=_DOC),
    ("tddft_adapters", "octopus_and_salmon_files_round_trip"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("tddft_adapters", "kick_cross_section_meets_the_closed_form"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("tddft_adapters", "runners_write_the_cell_cases"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("tddft_adapters", "tddft_against_octopus_or_salmon"): dict(kind="reference", parameter_source="independent "
                                                                                 "code: Octopus or SALMON, the independent-code runs"),
    ("nondipole_3d", "magnetic_half_of_the_photon_momentum"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("nondipole_3d", "photon_momentum_identity_converges_with_the_partial_waves"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("nondipole_3d", "m_pm1_populations_follow_one_over_c_squared"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("nondipole_3d", "momentum_balance_at_800nm_against_the_partial_waves"): dict(kind="signature", parameter_source=_DOC),
    ("nondipole_3d", "photoelectron_share_3d_against_the_sfa"): dict(kind="signature", parameter_source=_DOC),
    ("scts_qi_hydrogen", "flux_bookkeeping_of_the_starts"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("scts_qi_hydrogen", "spectra_against_tsurff_documented"): dict(kind="signature", parameter_source=_DOC),
    ("quantum_light_orbit_weights", "intensity_moments_of_the_drivers"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("quantum_light_orbit_weights", "bsv_average_of_the_tunnelling_yield"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("xuv_tdcis_and_sbe_methods", "henke_f1_from_f2_by_kramers_kronig"): dict(kind="reference", parameter_source="published: the Henke "
                                                                          "tables (CXRO), f1 and f2 as tabulated"),
    ("xuv_tdcis_and_sbe_methods", "capillary_eh11_loss_and_coupling"): dict(kind=_ANALYTIC, parameter_source="published: Marcatili and "
                                                                        "Schmeltzer (1964); Abrams (1972); Malitson (1965)"),
    ("xuv_tdcis_and_sbe_methods", "velocity_gauge_tdcis_of_one_electron_is_the_length_gauge"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("xuv_tdcis_and_sbe_methods", "irecs_tdcis_cross_sections_of_hydrogen"): dict(kind=_ANALYTIC, parameter_source=_NA),
    ("xuv_tdcis_and_sbe_methods", "irecs_tdcis_of_neon_against_the_cap"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("xuv_tdcis_and_sbe_methods", "arnoldi_keeps_the_inner_norm_of_irecs"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("xuv_tdcis_and_sbe_methods", "supercell_sbe_is_the_k_space_sbe"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("xuv_tdcis_and_sbe_methods", "sbe_hartree_term"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("xuv_tdcis_and_sbe_methods", "admm_nonnegative_and_sparse"): dict(kind=_ANALYTIC, parameter_source=_CHOSEN),
    ("argon_kraken", "spin_orbit_branching_is_statistical"): dict(kind="reference", measured=2.0, parameter_source="published: the "
                                                                  "paper's channel amplitudes sqrt(2/3) and 1/sqrt(3)"),
    ("argon_kraken", "two_channel_purity_model_documented"): dict(kind="signature", parameter_source=_DOC),
}


def register(validators: dict, meta: dict) -> None:
    """Add the records of the molecular and uncertainty engines."""
    validators.update(_VALIDATORS)
    meta.update(ENGINES_MOLECULES_UQ_META)
