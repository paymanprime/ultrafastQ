# SPDX-License-Identifier: MIT
"""Records of the Coulomb orbits, the expansion routes at fixed field and the harmonic sources from response tables.

* ``photoelectron_orbits_etraj`` -- an independent-code check of the photoelectrons' Coulomb orbits with a library
  computation in the run (not of the photoelectron direction's ensemble engine): the library's Coulomb orbits from
  eTraj.jl's ADK start (``strong_field.orbits.scts_ensemble(exit="etraj")``), binned on eTraj.jl's grid
  (``external_outputs.orbits_on_etraj_grid``), against eTraj.jl v1.0.0's own 3D CTMC map from the TDCIS, UPPE and
  orbit runs (``docs/long_runs/2026-10-22_tdcis_uppe_orbits/data/raw/etraj_maps.npz``).
* ``coulomb_orbits_caustics`` -- the uniform (Airy) sum at the folds of the quantum orbits' final-momentum map
  (``coulomb_quantum_orbits(caustics="uniform")``), the full-tail reference recomputed here (the l_max 60 partner of
  the full-Coulomb 3D TDSE), and cell coulomb-orbits-sfa-identity scored with both.
* ``expansion_routes_fixed_field`` -- the expansion routes at fixed field (the converged-plateau runs of 2026-10-22):
  the exact electron-photon amplitudes against the semiclassical response at the coherent amplitude (the normally
  ordered value, exact for a coherent driver: the P route) and its Wigner and Husimi averages, and the exact
  solution's partners at 784 photons.
* ``harmonic_sources_from_tables`` -- the thin target of the (r, z, t) level with its sources read from response
  tables of its own driver (``propagation.rzt``, ``sources="table"``) against the time-resolved sources at every point;
  the interpolated source reading against the exact one; the 3D response table of hydrogen in a thin target against
  the SFA table of the same nodes.

The numbers come from docs/engine_numbers_molecules_uq.py (``benchmarks/data/engines/*.json``) and
docs/long_runs/2026-10-22_tdcis_uppe_orbits/analysis.py (``benchmarks/data/long_runs/2026-10-22_tdcis_uppe_orbits.json``,
eTraj.jl's reference measures). Registered with the method records (``benchmarks.records_methods`` calls
:func:`register`).
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from .datasets import BenchmarkDataset, _register
from .validation import ValidationResult

__all__ = ["register", "ORBITS_SOURCES_META"]

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def _json(rel: str) -> dict:
    path = os.path.join(_DATA, rel)
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


_register(BenchmarkDataset(
    key="photoelectron_orbits_etraj", library_record=True,
    paper="Coulomb orbits computed in the run against eTraj.jl's stored 3D CTMC map of hydrogen",
    year=2026, reference="docs/long_runs/2026-10-22_tdcis_uppe_orbits/data/raw/etraj_maps.npz (docs/long_runs/2026-10-22_tdcis_uppe_orbits/extract.py); docs/long_runs/2026-10-22_tdcis_uppe_orbits/analysis.py; "
                         "docs/long_runs/2026-10-22_tdcis_uppe_orbits/specification.md", doi="",
    platform="the library's quasi-classical orbits with eTraj.jl's ADK start (computed in the run) against eTraj.jl v1.0.0 run "
             "on the cluster (an independent code)",
    quantities={"etraj_ctmc3d_asymmetry": {"value": 0.3595, "unit": "", "confidence": "headline",
                                           "note": "eTraj.jl's forward-backward asymmetry of the direct electrons (0.02 a.u. <= E <= "
                                                   "2 U_p), hydrogen, 800 nm, 1e14 W/cm^2, four-cycle cos^2 pulse"}}))

_register(BenchmarkDataset(
    key="coulomb_orbits_caustics", library_record=True,
    paper="Coulomb quantum orbits at caustics: the uniform Airy sum at folds of the final-momentum map, "
          "hydrogen's map against the full-tail 3D TDSE recomputed here",
    year=2026, reference="docs/engine_numbers_molecules_uq.py (parts full_tail_tdse, caustics)", doi="",
    platform="the library's quantum orbits against its own 3D TDSE with the Coulomb tail kept to 100 a.u. (iSURF on irECS), "
             "the Airy integral in closed form, and the cluster run of the same reference (the TDCIS, UPPE and orbit runs)",
    quantities={"orbits_full_tail_hellinger_uniform": {"value": 0.230, "unit": "", "confidence": "headline",
                                                       "note": "cell coulomb-orbits-sfa-identity's Hellinger distance with the uniform sum (tolerance 0.2)"}},
    missing_for_quantitative=["the orbits' map within the tolerances of the Coulomb-orbit cells (the Hellinger distance stays at 0.23)"]))

_register(BenchmarkDataset(
    key="expansion_routes_fixed_field", library_record=True,
    paper="The expansion routes at fixed field (the converged-plateau runs): exact electron-photon amplitudes against "
          "the semiclassical response at the coherent amplitude and its Wigner and Husimi averages",
    year=2026, reference="docs/engine_numbers_molecules_uq.py (parts expansion_routes, expansion_exact_partners); docs/long_runs/2026-10-22_converged_plateau/specification.md, S5", doi="",
    platform="the exact single-mode QED of qedhhg (the headroom and replica runs and the converged-plateau runs on the cluster; partners here) against "
             "the library's semiclassical response",
    quantities={}))


# ----------------------------------------------------------------------------------- photoelectron_orbits_etraj
#: the setting of the Coulomb-orbit runs (families/pb5.py of their bundle): hydrogen, 800 nm, 1e14 W/cm^2, eTraj.jl's four-cycle cos^2
#: pulse (vector-potential defined), eTraj.jl's grid 141^3 of +-1.4 a.u., the comparison cells of E and cos(theta)
_ETRAJ_N_CHUNKS, _ETRAJ_CHUNK, _ETRAJ_SEED = 8, 12_500, 20261023


def _etraj_measures_3d(spec: np.ndarray, p_max: float) -> dict:
    from .independent.external_outputs import etraj_to_tsurff_map
    from .records_engines_atoms import _orbits_measures
    n = spec.shape[0]
    ax = np.linspace(-p_max, p_max, n)
    ce, cc = np.linspace(0.0, 0.85, 86), np.linspace(-1.0, 1.0, 41)
    mp = etraj_to_tsurff_map({"dimension": 3, "axes": {"px": ax, "py": ax, "pz": ax}, "momentum_spec": spec}, ce, cc, field_axis="x")
    e0 = math.sqrt(1e14 / 3.50944758e16)
    up = e0**2 / (4 * 0.057**2)
    r = _orbits_measures(0.5 * (ce[1:] + ce[:-1]), 0.5 * (cc[1:] + cc[:-1]), np.diff(cc), mp["dPdE_dOmega"], 0.057, 0.02, 2 * up)
    return {"asym": r["asym"], "cos2": r["cos2"]}


def _etraj_live_validator() -> list:
    key, out = "photoelectron_orbits_etraj", []
    ref = _json("long_runs/2026-10-22_tdcis_uppe_orbits.json").get("etraj_reference")
    if not ref:
        return out
    from ..strong_field.orbits import Sin2Pulse, coulomb_potential, scts_ensemble
    from .independent.external_outputs import orbits_on_etraj_grid
    pm, n = ref["grids"]["ctmc3d"]
    pulse = Sin2Pulse(math.sqrt(1e14 / 3.50944758e16), 0.057, 4, definition="vector_potential")
    sums, sizes = [], []
    for c in range(_ETRAJ_N_CHUNKS):
        ens = scts_ensemble(pulse, 0.5, _ETRAJ_CHUNK, potential=coulomb_potential(1.0), exit="etraj",
                            rng=np.random.default_rng([_ETRAJ_SEED, c]))
        g = orbits_on_etraj_grid(ens, pm, int(n), dimension=3, mode="incoherent", rng=np.random.default_rng([_ETRAJ_SEED, c, 1]))
        sums.append(_ETRAJ_CHUNK * np.real(g["sums"]))
        sizes.append(_ETRAJ_CHUNK)

    def meas(drop=None):
        idx = [i for i in range(len(sums)) if i != drop]
        return _etraj_measures_3d(sum(sums[i] for i in idx) / sum(sizes[i] for i in idx), pm)
    full = meas()
    jk = [meas(k) for k in range(len(sums))]
    K = len(sums)
    z, parts = {}, []
    for m in ("asym", "cos2"):
        v = np.array([j[m] for j in jk])
        se = math.sqrt((K - 1) / K * float(np.sum((v - v.mean()) ** 2)))
        d = float(ref["ctmc3d"]["half_change"][m])
        z[m] = abs(full[m] - ref["ctmc3d"][m]) / math.hypot(se, d)
        parts.append(f"{m} {full[m]:.4f} +- {se:.4f} against eTraj.jl's {ref['ctmc3d'][m]:.4f} (half grid {d:.4f}): {z[m]:.2f} sigma")
    cl = ref["library_at_cluster_scale"]["ctmc3d"]
    out.append(ValidationResult(key, "ctmc_with_etraj_start_against_etraj", bool(max(z.values()) <= 3.0), float(max(z.values())),
                                "the asymmetry and <cos^2 theta> of the direct electrons within 3 sigma of eTraj.jl's (sigma: the "
                                "jackknife error over the chunks and eTraj.jl's change from its half-density grid)",
                                detail=f"{K * _ETRAJ_CHUNK} orbits in {K} chunks, binned on eTraj.jl's {int(n)}^3 grid: " + "; ".join(parts)
                                       + f"; the cluster's 4e8 orbits gave {cl['asym']:.4f} and {cl['cos2']:.4f}"))
    out.append(ValidationResult(key, "etraj_reference_reproduces_the_merge", bool(ref["reproduces_the_merge"]),
                                float(ref["largest_difference_from_the_merge"]),
                                "eTraj.jl's measures from the stored maps equal those of the runs' merge (1e-12)",
                                detail="ctmc3d/base " + ref["files"]["ctmc3d_base"]["sha256"][:12] + ", scts2d/base and /half; "
                                       f"scts2d (coherent, from the cluster) {ref['scts2d']['asym']:.4f} and {ref['scts2d']['cos2']:.4f}"))
    return out


# ----------------------------------------------------------------------------------- coulomb_orbits_caustics
def _airy_pair(zeta: float) -> dict:
    """Two saddles of the Airy normal form u^3/3 - zeta u (zeta > 0) as orbits of one target and family, with their
    stationary-phase prefactors; their uniform sum is int exp(i(u^3/3 - zeta u)) du = 2 pi Ai(-zeta) exactly."""
    x = (2.0 / 3.0) * zeta**1.5
    phi = np.array([-x, x], complex)
    g = math.sqrt(math.pi / math.sqrt(zeta)) * np.exp(np.array([0.25j, -0.25j]) * math.pi)
    return {"target": np.array([0, 0]), "family": np.array([0, 0]), "type": np.array([1, 1]), "J3D": np.array([1.0, -1.0]),
            "nu": np.array([0, 1]), "action": phi, "prefactor": g, "amplitude": g * np.exp(1j * phi),
            "t_s": np.array([10.0, 10.5]) + 0j, "p0": np.array([[0.10, 0.0], [0.12, 0.0]])}


def _caustics_validator() -> list:
    from scipy.special import airy

    from ..strong_field.orbits import uniform_caustic_sum
    key, out = "coulomb_orbits_caustics", []
    worst, far = 0.0, 0.0
    for z in (0.01, 0.3, 1.0, 3.0, 10.0, 40.0):
        u = uniform_caustic_sum(_airy_pair(z), 1, {0: (1.0, 0.1)})
        exact = 2 * math.pi * float(airy(-z)[0])
        worst = max(worst, abs(complex(u["M"][0]) - exact) / max(abs(exact), 1e-300))
        if z >= 40.0:
            far = abs(complex(_airy_pair(z)["amplitude"].sum()) - exact) / abs(exact)
    rev = _airy_pair(1.0)
    rev["nu"] = np.array([1, 0])
    ur = uniform_caustic_sum(rev, 1, {0: (1.0, 0.1)})
    kept = bool(not ur["pairs"][0]["maslov_order"] and abs(complex(ur["M"][0]) - complex(rev["amplitude"].sum())) == 0.0)
    out.append(ValidationResult(key, "uniform_sum_is_the_airy_integral", bool(worst <= 1e-10 and kept), float(worst),
                                "a fold pair of the Airy normal form summed to 2 pi Ai(-zeta) within 1e-10 for zeta 0.01-40; a pair "
                                "whose Maslov indices run the wrong way keeps its stationary-phase sum",
                                detail=f"largest relative error {worst:.1e}; the stationary-phase sum is off by {far:.1e} at zeta = 40 "
                                       "and diverges as zeta -> 0"))
    ft = _json("engines/full_tail_tdse.json")
    if ft:
        dv = ft["against_the_cluster"]
        out.append(ValidationResult(key, "full_tail_reference_reproduces_the_cluster",
                                    bool(dv["yield"] <= 1e-6 and dv["ground_population"] <= 1e-6 and dv["measures"] <= 1e-6),
                                    float(max(dv["yield"], dv["ground_population"], dv["measures"])),
                                    "the full-tail 3D TDSE (l_max 60) recomputed here: yield and ground population within 1e-6 "
                                    "(relative), cell coulomb-orbits-sfa-identity's measures of the shipped models within 1e-6 of the cluster's run",
                                    detail=f"yield {ft['yield']:.9f} against {ft['cluster']['yield']:.9f}, ground population "
                                           f"{ft['ground_population']:.9f}; on the cluster this partner lay within "
                                           f"{ft['cluster_base_l100']['M5']:.1e} (M5) of the l_max 100 base"))
    ca = _json("engines/caustics.json")
    if ca:
        v = ca["variants"]["cut1"]
        m = v["full_tail_uniform"]
        ok = bool(m["M1"] <= 0.3 and abs(m["M3"] - m["tdse_asym"]) <= 0.1 and m["M5"] <= 0.2)
        alt = "; ".join(f"cut {w['r_min_cut']:g} a.u.: M5 {w['full_tail_uniform']['M5']:.3f} ({w['n_pairs']} pairs, min |J| "
                        f"{w['min_abs_J']:.2f})" for k, w in sorted(ca["variants"].items()) if k != "cut1")
        out.append(ValidationResult(key, "quantum_orbits_against_the_full_tail_3d_uniform", ok, float(m["M5"]),
                                    "cell coulomb-orbits-sfa-identity (the criteria stated before the comparison): M1 <= 0.3, |M3 - asym_3D| <= 0.1, M5 <= 0.2, the orbits summed "
                                    "uniformly at folds, against the full-tail 3D TDSE recomputed here",
                                    detail=f"M1 {m['M1']:.3f}, asymmetry {m['M3']:.3f} against {m['tdse_asym']:.3f}, M5 {m['M5']:.3f}: "
                                           f"{v['n_pairs']} fold pairs among {v['n_orbits']} orbits (the smallest |J| {v['min_abs_J']:.2f}), "
                                           f"so the uniform sum changes the map by {v['uniform_change_max']:.1e}; the gap lies above 0.3 a.u. "
                                           f"({100 * m['hellinger2_share_above_0p3']:.0f} % of the squared Hellinger distance; the orbits put "
                                           f"{m['yield_above_0p3']['orbits']:.3f} of the yield there, the TDSE {m['yield_above_0p3']['tdse']:.3f}) "
                                           f"and along the axis ({100 * m['hellinger2_share_axis']:.0f} %); the hard-recollision cut: " + alt))
    return out


# ----------------------------------------------------------------------------------- expansion_routes_fixed_field
def _routes_validator() -> list:
    key, out = "expansion_routes_fixed_field", []
    r = _json("engines/expansion_routes.json")
    if not r:
        return out
    cases = r["cases"]
    keys = sorted(cases, key=lambda k: cases[k]["alpha0"])
    start = ("; the exact solution's amplitudes and these routes start from the engine's finite-difference ground state, "
             "which is not stationary under its propagator: the runs on a cluster recompute both from the stationary start "
             "(qed_expansion_routes/a_route_at_h7_h9_in_the_480_box)")
    low = max(max(cases[k][q][i] for q in ("P_rel_dev", "W16_rel_dev", "Q16_rel_dev")) for k in keys for i in (0, 1))
    out.append(ValidationResult(key, "routes_meet_the_exact_at_h3_h5", bool(low <= 0.05), float(low),
                                "the P route and the Wigner and Husimi averages within 5 % of the exact amplitudes at H3 and H5 "
                                "(196, 400, 784 photons)",
                                detail="; ".join(f"{cases[k]['photons']:.0f} photons: P {cases[k]['P_rel_dev'][0]:.3f}/{cases[k]['P_rel_dev'][1]:.3f}, "
                                                 f"W {cases[k]['W16_rel_dev'][0]:.3f}/{cases[k]['W16_rel_dev'][1]:.3f}" for k in keys) + start))
    hi = {k: [min(cases[k][q][i] for q in ("P_rel_dev", "W16_rel_dev", "Q16_rel_dev")) for i in (2, 3)] for k in keys}
    worst = max(max(v) for v in hi.values())
    out.append(ValidationResult(key, "a_route_meets_the_exact_at_h7_h9", bool(worst <= 0.10), float(worst),
                                "the best of the P route and the Wigner and Husimi averages within 10 % of the exact amplitudes at "
                                "H7 and H9 (196, 400, 784 photons)",
                                detail="; ".join(f"{cases[k]['photons']:.0f} photons: H7 P {cases[k]['P_rel_dev'][2]:.3f}, W "
                                                 f"{cases[k]['W16_rel_dev'][2]:.3f}, Q {cases[k]['Q16_rel_dev'][2]:.3f}; H9 P "
                                                 f"{cases[k]['P_rel_dev'][3]:.2f}, W {cases[k]['W16_rel_dev'][3]:.2f}, Q {cases[k]['Q16_rel_dev'][3]:.2f}"
                                                 for k in keys)
                                       + "; the quadrature changes by at most "
                                       + f"{max(max(max(v) for v in cases[k]['quadrature_change_12_16'].values()) for k in keys):.1e} from 12 to 16 nodes"
                                       + start))
    p = _json("engines/expansion_exact_partners.json")
    if p:
        ch = {k: v["rel_change_from_the_base"] for k, v in p["partners"].items()}
        fixed = ("a28_dt_half", "a14_dt_half", "a28_photon_points_double")
        big = max(max(ch[k]) for k in fixed)
        names = {"a28_dt_half": "784 photons, dt/2", "a14_dt_half": "196 photons, dt/2",
                 "a28_photon_points_double": "784 photons, twice the photon points",
                 "a28_dt_half_per_step_mask": "784 photons, dt/2 with the per-step mask",
                 "a14_dt_half_per_step_mask": "196 photons, dt/2 with the per-step mask"}

        def fmt(v):
            return ", ".join(f"H{q} {x:.4f}" for q, x in zip((3, 5, 7, 9), v))
        out.append(ValidationResult(key, "exact_solution_converged_in_the_step", bool(big <= 0.01), float(big),
                                    "with the absorber of fixed strength per unit time (qedhhg.ModelAtom.absorber_step), half the "
                                    "time step changes the exact amplitudes at H3-H9 by at most 1 % (196 and 784 photons), and twice "
                                    "the photon points by at most 1 % (784)",
                                    detail="; ".join(f"{names[k]}: {fmt(ch[k])}" for k in fixed) + start))
        pr = p["p_route_partners"]
        mask9 = [pr[k]["per_step_mask_rel_change_dt_factor_0.5"][3] for k in sorted(pr)]
        fixed_max = max(max(pr[k]["fixed_absorber_rel_change_dt_factor_0.5"]) for k in pr)
        mask_moves_more = (max(ch["a28_dt_half_per_step_mask"]) > max(ch["a28_dt_half"])
                           and max(ch["a14_dt_half_per_step_mask"]) > max(ch["a14_dt_half"]) and min(mask9) > fixed_max)
        out.append(ValidationResult(key, "per_step_mask_documented", bool(mask_moves_more), float(max(ch["a28_dt_half_per_step_mask"])),
                                    "S5's absorbing mask, applied once per time step, doubles the absorption at half the step: the "
                                    "partners with it move more than those with the absorber of fixed strength per unit time (the "
                                    "exact amplitudes at 196 and 784 photons, the P route's H9 at 196, 400 and 784)",
                                    detail=f"{names['a28_dt_half_per_step_mask']}: {fmt(ch['a28_dt_half_per_step_mask'])}; "
                                           f"{names['a14_dt_half_per_step_mask']}: {fmt(ch['a14_dt_half_per_step_mask'])}; the P route's H9 "
                                           f"moves by {100 * min(mask9):.0f}-{100 * max(mask9):.0f} % with the per-step mask and by at most "
                                           f"{100 * fixed_max:.2f} % (any order) with the fixed absorber at half the step (196, 400, 784 photons)"))
    return out


_register(BenchmarkDataset(
    key="harmonic_sources_from_tables", library_record=True,
    paper="Harmonic sources per (r, z) from response tables: the thin-target part of cell uppe-envelope-limit, the exact "
          "source reading of the (r, z, t) level, and the 3D response table in a thin target",
    year=2026, reference="docs/engine_numbers_molecules_uq.py (part rzt_table); docs/long_runs/2026-10-31_xenon_rmt_absorbers/specification.md", doi="",
    platform="the library's (r, z, t) level with table and time-resolved sources on the same argon jet; the 3D table of "
             "hydrogen (the native 3D TDSE on the cluster) and the SFA table of the same nodes",
    quantities={}, missing_for_quantitative=["an independent macroscopic code with table sources"]))


def _tables_validator() -> list:
    key, out = "harmonic_sources_from_tables", []
    r = _json("engines/rzt_table.json")
    if not r:
        return out
    q = r["orders"]
    t65, t33 = r["tables"]["I65"], r["tables"]["I33"]
    t32 = r["tables"].get("I65_c32", t65)
    nc = int(t32.get("ceps", 16))
    rel = np.abs(np.asarray(t32["relative"], float))
    rel16 = np.abs(np.asarray(t65["relative"], float))
    worst = int(np.argmax(rel))
    band = [i for i, o in enumerate(q) if o >= 15]
    out.append(ValidationResult(key, "table_sources_meet_the_direct_sources", bool(rel.max() <= r["tolerance"]), float(rel.max()),
                                f"the far-field yields of H{q[0]}-H{q[-1]} with the sources read from the 65 x {nc} table within "
                                f"{100 * r['tolerance']:.0f} % of those with the time-resolved sources at every point",
                                detail=f"argon jet of 50 um at 1 mbar, 2e14 W/cm^2, w0 30 um (the analytic Gaussian focus), "
                                       f"{r['direct']['points']} points: the table of 65 intensities x {nc} phases within "
                                       f"{100 * rel.max():.2f} % at every order (the largest at H{q[worst]}; {100 * rel[0]:.2f} and "
                                       f"{100 * rel[1]:.2f} % at H{q[0]} and H{q[1]}); with 16 phases "
                                       f"{100 * rel16[band].max():.2f} % at H15-H{q[-1]} but {100 * rel16[0]:.1f} and {100 * rel16[1]:.1f} % "
                                       f"at H{q[0]} and H{q[1]}, and the table of 33 x 16 within "
                                       f"{100 * float(np.max(np.abs(t33['relative']))):.1f} %: the near-threshold error was the "
                                       f"interpolation in the phase, not in the intensity (doubling the intensities moved those orders by "
                                       f"{100 * float(np.max(np.asarray(r['table_convergence'])[:2])):.2f} %); the {nc}-phase table's own "
                                       f"estimates {100 * float(min(t32['estimate'])):.1f}-{100 * float(max(t32['estimate'])):.0f} % (leave one out)"))
    ratio = np.asarray(r["interp_over_exact"], float)
    out.append(ValidationResult(key, "exact_source_reading_documented", bool(ratio.max() < 1.0), float(ratio.min()),
                                "the yields of the interpolated source reading (the FFT samples interpolated at the orders) lie "
                                "below those of the exact reading (the coefficient at q omega0) at every order, on the same jet",
                                detail=f"H{q[0]}-H{q[-1]}: " + ", ".join(f"H{o} {v:.3f}" for o, v in zip(q, ratio))
                                       + f"; the sources' amplitude ratio per point {r['source_amplitude_ratio_interp_over_exact'][0]:.2f}-"
                                       f"{r['source_amplitude_ratio_interp_over_exact'][1]:.2f}: the samples are referred to the window's "
                                       "start while the emission lies near its middle, so their phase turns by about pi between "
                                       "two samples (the native 3D TDSE runs and the headroom and replica runs ran that reading; the xenon, RMT and absorber runs rerun their shots with the exact one)"))
    pb = r["pb7_thin_target"]["rows"]
    nodes = _json("long_runs/2026-10-22_tdcis_uppe_orbits.json").get("cells", {}).get("response-table-3d", {}).get("documented", {})
    by_node = float(nodes.get("three_d_vs_sfa_rms_db", float("nan")))
    worst = float(max(v["rms_db_after_mean"] for v in pb.values()))
    out.append(ValidationResult(key, "table_in_a_thin_target_documented", bool(worst < by_node), worst,
                                "the focal average over a thin target narrows the difference of the 3D response table of hydrogen "
                                "from the SFA table of the same nodes: its rms over H11-H51, the mean offset removed, lies below the "
                                "rms node by node",
                                detail="; ".join(f"{k} W/cm^2: {v['rms_db_after_mean']:.2f} dB (offset {v['mean_offset_db']:.1f} dB; "
                                                 f"{100 * v['below_fraction']:.0f} % of the shells below the table)" for k, v in pb.items())
                                       + f" (node by node the two tables differ by {by_node:.1f} dB and "
                                         f"{float(nodes.get('three_d_vs_sfa_phase_rms_rad', float('nan'))):.2f} rad rms)"))
    return out


_VALIDATORS = {"photoelectron_orbits_etraj": _etraj_live_validator, "coulomb_orbits_caustics": _caustics_validator,
               "expansion_routes_fixed_field": _routes_validator, "harmonic_sources_from_tables": _tables_validator}

_ETRAJ = ("independent code: eTraj.jl v1.0.0 run on the cluster, its stored 3D CTMC map against the library's "
          "orbits computed in the run")
ORBITS_SOURCES_META = {
    ("photoelectron_orbits_etraj", "ctmc_with_etraj_start_against_etraj"): dict(kind="reference", parameter_source=_ETRAJ),
    ("photoelectron_orbits_etraj", "etraj_reference_reproduces_the_merge"): dict(
        kind="reproduction", parameter_source="the merge of eTraj.jl's runs (the TDCIS, UPPE and orbit runs, ultrafastq 2.22.0 on the cluster)"),
    ("coulomb_orbits_caustics", "uniform_sum_is_the_airy_integral"): dict(kind="analytic", parameter_source="n/a: the Airy integral"),
    ("coulomb_orbits_caustics", "full_tail_reference_reproduces_the_cluster"): dict(
        kind="reproduction", parameter_source="the run of the same settings (ultrafastq 2.22.0 on the cluster)"),
    ("coulomb_orbits_caustics", "quantum_orbits_against_the_full_tail_3d_uniform"): dict(
        kind="signature", parameter_source="stated before the runs: the record's criteria of cell coulomb-orbits-sfa-identity"),
    ("expansion_routes_fixed_field", "routes_meet_the_exact_at_h3_h5"): dict(
        kind="reference", parameter_source="independent method: the exact electron-photon solution (qedhhg.SingleModeQED)"),
    ("expansion_routes_fixed_field", "a_route_meets_the_exact_at_h7_h9"): dict(
        kind="reference", parameter_source="independent method: the exact electron-photon solution (qedhhg.SingleModeQED)"),
    ("expansion_routes_fixed_field", "exact_solution_converged_in_the_step"): dict(
        kind="signature", parameter_source="chosen: 1 %"),
    ("expansion_routes_fixed_field", "per_step_mask_documented"): dict(
        kind="signature", parameter_source="chosen: documented"),
    ("harmonic_sources_from_tables", "table_sources_meet_the_direct_sources"): dict(
        kind="analytic", parameter_source="internal route: the time-resolved sources of the same (r, z, t) level at every point (not an "
                                          "independent code); the tolerance chosen before the run (5 %)"),
    ("harmonic_sources_from_tables", "exact_source_reading_documented"): dict(
        kind="signature", parameter_source="chosen: documented"),
    ("harmonic_sources_from_tables", "table_in_a_thin_target_documented"): dict(
        kind="signature", parameter_source="chosen: documented (the table)"),
}


def register(validators: dict, meta: dict) -> None:
    """Add the records of this module."""
    validators.update(_VALIDATORS)
    meta.update(ORBITS_SOURCES_META)
