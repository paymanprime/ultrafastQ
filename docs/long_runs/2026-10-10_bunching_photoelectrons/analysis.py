"""The photoelectron and bunching runs (results returned 2026-10-10): the numbers the library and the papers take from
it.

Inputs (docs/long_runs/2026-10-10_bunching_photoelectrons/data/): the operator's merge ``summary_round8.json`` and
report, the raw extracts of ``raw/`` (docs/long_runs/2026-10-10_bunching_photoelectrons/extract.py) and the local
computations of ``local/`` (docs/long_runs/2026-10-10_bunching_photoelectrons/local.py); the local harmonic-statistics
runs (docs/data/harmonic_statistics) for R8-1's model spread.

Every family is re-analysed where the merge's measure or design was wrong:
* R8-1: g2 of the three models on the same driver samples, with a tolerance set after the runs (the specification left
  it unset);
* R8-2: the plateau end with the break-point measure (``sfa_photoelectrons.plateau_end``) along the polarization axis (the merge's scale-free end found
  the direct electrons' edge), against the cutoff law and the SFA of the same pulses (Yukawa and Tong-Lin cores), and the
  plateau's height against the direct electrons;
* R8-3a/b: the design limits (energy grids to 14 Up of the mean; SFA time steps that alias the strong shots' spectra);
* R8-4: the critical-density fields from the zone average converged in the transverse sampling
  (``solids.clamp.breakdown_field``; the runs' own bisection averaged the 25 lines of a closed 5 x 5 grid, which counts
  the zone edge twice, and is kept as ``F_bd_vpa_runs``), the shares with the interband spectra (the merge used the
  total spectra), the quadrature and the field grid, the interband end against the field (the merge took the argmax of
  all orders), and Ghimire et al.'s cutoff with the runs' average. The spectra are the runs': at each of their fixed
  peak fields, the average of the 25 lines of that grid;
* R8-5: the minimum against the plateau's extent, and smoothed over the interference fringes of the gated burst (the
  one-centre reference of docs/h2plus_hhg.py);
* R8-6: the even harmonics at the exact harmonic frequencies on the flat top, the 2 omega-induced part from the
  difference to the eps = 0 run.

Outputs: docs/long_runs/2026-10-10_bunching_photoelectrons/data/derived.json and its packaged copy src/ultrafastq/benchmarks/data/long_runs/2026-10-10_bunching_photoelectrons.json,
which the checks of these runs read (``benchmarks.long_runs``).
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(ROOT, "docs", "long_runs", "2026-10-10_bunching_photoelectrons", "data")
PACKAGED = os.path.join(ROOT, "src", "ultrafastq", "benchmarks", "data", "long_runs/2026-10-10_bunching_photoelectrons.json")
AU_I = 3.50944758e16
W800 = 0.057
IP_AR = 15.7596 / 27.211386
SOURCE = "the photoelectron and bunching runs (Princeton Della; ultrafastq 2.12.9; returned 2026-10-10)"
LAW = (10.007, 0.538)                                     # the cutoff law E = 10.007 Up + 0.538 Ip (Busuladzic et al. 2006)


def _round(x, n=6):
    if isinstance(x, dict):
        return {k: _round(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, n) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(f"{float(x):.{n}g}") if np.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _up(intensity, omega=W800):
    return float(intensity) / AU_I / (4 * omega**2)


def _sin2(intensity, omega=W800, cycles=8.0, ppc=300):
    T = 2 * np.pi / omega
    t = np.linspace(0, cycles * T, int(cycles * ppc) + 1)
    return t, np.sqrt(intensity / AU_I) * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(omega * t)


# -------------------------------------------------------------------------------------------------------------
def r8_1(S):
    """g2 of the 3D TDSE, the 1D TDSE and the SFA on the same 16 driver samples; the tolerance from the local SFA-1D
    comparison at one absolute intensity (docs/data/harmonic_statistics, 0.5 of the SFA's I_sat = 1.573e14 W/cm^2)."""
    s = S["r8_1"]
    orders = [int(o) for o in s["tdse3d"]["orders"]]
    g = {m: np.asarray(s[m]["g2"], float) for m in ("tdse3d", "tdse1d", "sfa")}
    lo, hi = np.asarray(s["tdse3d"]["g2_lo"], float), np.asarray(s["tdse3d"]["g2_hi"], float)
    fl = os.path.join(ROOT, "docs", "data", "harmonic_statistics")
    sfa_l = json.load(open(os.path.join(fl, "sfa_x0.50_dep.json")))
    one_l = json.load(open(os.path.join(fl, "tdse1d_x0.50_dep.json")))
    assert abs(sfa_l["mean_intensity_wcm2"] - one_l["mean_intensity_wcm2"]) < 1.0
    local = np.log10(np.asarray(sfa_l["g2"], float)) - np.log10(np.asarray(one_l["g2"], float))
    tol = float(np.max(np.abs(local)))
    d_sfa = np.log10(g["sfa"]) - np.log10(g["tdse3d"])
    d_1d = np.log10(g["tdse1d"]) - np.log10(g["tdse3d"])
    kappa = {m: np.asarray(s[m]["kappa_min"], float) for m in ("tdse3d", "tdse1d", "sfa")}
    undepleted = json.load(open(os.path.join(fl, "sfa_x0.50_nodep.json")))
    return {"mean_intensity": float(s["mean_intensity"]), "n_samples": int(s["n_samples"]), "orders": orders,
            "g2": {m: v.tolist() for m, v in g.items()}, "g2_3d_interval": [lo.tolist(), hi.tolist()],
            "kappa_min": {m: v.tolist() for m, v in kappa.items()},
            "local_model_spread": {"intensity": float(sfa_l["mean_intensity_wcm2"]), "log10_sfa_minus_1d": local.tolist(), "tolerance": tol,
                                   "median_abs": float(np.median(np.abs(local))), "note": "post hoc: the tolerance was not set before the results returned"},
            "log10_sfa_minus_3d": d_sfa.tolist(), "log10_1d_minus_3d": d_1d.tolist(),
            "sfa_within": int(np.sum(np.abs(d_sfa) <= tol)), "tdse1d_within": int(np.sum(np.abs(d_1d) <= tol)),
            "sfa_outside_orders": [o for o, d in zip(orders, d_sfa) if abs(d) > tol],
            "tdse1d_outside_orders": [o for o, d in zip(orders, d_1d) if abs(d) > tol],
            "squeezing_coefficient_positive": {m: bool(np.all(v > 0)) for m, v in kappa.items()},
            "high_orders_3d_g2_max": float(np.max(g["tdse3d"][np.asarray(orders) >= 9])),
            "undepleted_sfa_g2_min_local": float(np.min(undepleted["g2"])), "undepleted_sfa_intensity": float(undepleted["mean_intensity_wcm2"]),
            "output_sampling": "120 samples per cycle (Nyquist H60): R9-7 of the headroom and replica runs measures its effect; R10-1 of the 400-sample bunching runs reruns the 3D part at the headroom"}


# -------------------------------------------------------------------------------------------------------------
def r8_2(S):
    from ultrafastq.semiclassical.sfa_photoelectrons import classical_cutoffs, plateau_end
    from ultrafastq.strong_field.electron_clamp import end_half
    z = np.load(os.path.join(DATA, "raw", "r8_2.npz"))
    loc = np.load(os.path.join(DATA, "local", "r8_2_sfa.npz"))
    xg, wg = np.polynomial.legendre.leggauss(24)
    runs, sfa = {}, {}
    for x in (0.35, 0.5, 0.7):
        for gauge, dts in (("length", "1"), ("velocity", "1"), ("velocity", "0.5")):
            k0, k1 = f"r8_2_x{x:g}_m0_{gauge}_dt{dts}", f"r8_2_x{x:g}_m1_{gauge}_dt{dts}"
            if f"{k0}__energies" not in z.files or f"{k1}__energies" not in z.files:
                continue
            E = np.asarray(z[f"{k0}__energies"], float)
            I = float(z[f"{k0}__intensity"])
            Up = _up(I)
            t, F = _sin2(I)
            ce = classical_cutoffs(F, t, omega=W800)["rescattered_end"]
            win = (0.5 * ce, min(1.4 * ce, E[-1]))
            if gauge == "length":
                Sx = np.asarray(z[f"{k0}__dPdEdOmega"], float) + 2 * np.asarray(z[f"{k1}__dPdEdOmega"], float)
                ct = np.asarray(z[f"{k0}__cos_theta"], float)
                axis = Sx[:, int(np.argmax(ct))] + Sx[:, int(np.argmin(ct))]
                w = np.array([wg[np.argmin(abs(xg - c))] for c in ct])
                cones = {}
                for deg in (13, 21, 28):
                    sel = np.abs(ct) >= np.cos(np.radians(deg))
                    cones[str(deg)] = plateau_end(E, (Sx[:, sel] * w[sel]).sum(1), W800, win) / Up
            else:
                axis = np.asarray(z[f"{k0}__axis"], float) + 2 * np.asarray(z[f"{k1}__axis"], float)
                cones = {}
            dPdE = np.asarray(z[f"{k0}__dPdE"], float) + 2 * np.asarray(z[f"{k1}__dPdE"], float)
            lo, band = E <= 2 * Up, (E >= 4 * Up) & (E <= 8 * Up)
            y0, y1 = float(z[f"{k0}__yield_"]), float(z[f"{k1}__yield_"])
            runs[f"x{x:g}_{gauge}_dt{dts}"] = {
                "x": x, "gauge": gauge, "dt_scale": float(dts), "intensity": I, "Up": Up, "grid_top_Up": E[-1] / Up,
                "classical_end_Up": ce / Up, "law_Up": (LAW[0] * Up + LAW[1] * IP_AR) / Up,
                "plateau_end_axis_Up": plateau_end(E, axis, W800, win) / Up, "plateau_end_cone_Up": cones,
                "plateau_end_all_angles_Up": plateau_end(E, dPdE, W800, win) / Up, "end_half_axis_Up": end_half(E, axis) / Up,
                "plateau_over_direct_4_8": float(axis[band].sum() / axis[lo].sum()), "split_2Up": float(axis[E > 2 * Up].sum() / axis[lo].sum()),
                "yield": y0 + 2 * y1, "yield_m0": y0, "yield_m1": y1,
                "ionization_m0": float(z[f"{k0}__ionization"]), "ionization_m1": float(z[f"{k1}__ionization"]),
                "depletion_m0": float(z[f"{k0}__depletion"]), "core_hours": (float(z[f"{k0}__seconds"]) + float(z[f"{k1}__seconds"])) / 3600}
        E = np.asarray(loc[f"x{x:g}__energies"], float)
        I = float(loc[f"x{x:g}__intensity"])
        Up = _up(I)
        t, F = _sin2(I)
        ce = classical_cutoffs(F, t, omega=W800)["rescattered_end"]
        win = (0.5 * ce, min(1.4 * ce, E[-1]))
        lo, band = E <= 2 * Up, (E >= 4 * Up) & (E <= 8 * Up)
        for tag in ("yukawa_depl", "yukawa_nodepl", "tonglin_depl"):
            d = np.asarray(loc[f"x{x:g}_{tag}__density"], float)
            axis = d[:, 0] + d[:, 1]
            sfa[f"x{x:g}_{tag}"] = {"plateau_end_axis_Up": plateau_end(E, axis, W800, win) / Up,
                                    "plateau_over_direct_4_8": float(axis[band].sum() / axis[lo].sum()),
                                    "split_2Up": float(axis[E > 2 * Up].sum() / axis[lo].sum()),
                                    "alias_free_up_to_Up": float(loc[f"x{x:g}_{tag}__alias_free_up_to"]) / Up}
    L = {k: v for k, v in runs.items() if v["gauge"] == "length"}
    dev_law = {k: v["plateau_end_axis_Up"] / v["law_Up"] - 1 for k, v in L.items()}
    dev_sfa = {k: v["plateau_end_axis_Up"] / sfa[f"x{v['x']:g}_yukawa_depl"]["plateau_end_axis_Up"] - 1 for k, v in L.items()}
    sfa_law = {k: v["plateau_end_axis_Up"] / L[f"{k.split('_')[0]}_length_dt1"]["law_Up"] - 1 for k, v in sfa.items() if k.endswith("yukawa_depl")}
    ratio_y = {k: v["plateau_over_direct_4_8"] / sfa[f"x{v['x']:g}_yukawa_depl"]["plateau_over_direct_4_8"] for k, v in L.items()}
    ratio_t = {k: v["plateau_over_direct_4_8"] / sfa[f"x{v['x']:g}_tonglin_depl"]["plateau_over_direct_4_8"] for k, v in L.items()}
    vel = {k: v for k, v in runs.items() if v["gauge"] == "velocity"}
    return {"runs": runs, "sfa": sfa, "plateau_end_against_law": dev_law, "plateau_end_against_sfa": dev_sfa, "sfa_against_law": sfa_law,
            "plateau_height_3d_over_sfa_yukawa": ratio_y, "plateau_height_3d_over_sfa_tonglin": ratio_t,
            "tolerance_plateau_end": 0.06, "length_gauge_yields_at_most_one": bool(all(v["yield"] <= 1.0 for v in L.values())),
            "velocity_gauge_yield_dt_over_dt2": vel["x0.5_velocity_dt1"]["yield"] / vel["x0.5_velocity_dt0.5"]["yield"] if len(vel) == 2 else None,
            "merge_end_half_Up": {k: v["end_half_axis_Up"] for k, v in L.items()},
            "note": ("the 3D window ends at the grid's 12 Up (1.2 x the classical end; the photoelectron questions use 1.4); at x = 0.7 the axis spectrum "
                     "rises by about 0.5 decades at 6.5-8 Up, and the two-segment fit breaks there")}


# -------------------------------------------------------------------------------------------------------------
def _alias_onset(dt, A0, Ip):
    from ultrafastq.semiclassical.sfa_photoelectrons import alias_onset_energy
    return alias_onset_energy(dt, A0, Ip)


def r8_3(S):
    """The design limits of the photoelectron and bunching runs (SFA) and R8-3b (3D): the shots' energy grids, and the
    SFA's time steps."""
    za = np.load(os.path.join(DATA, "raw", "r8_3a.npz"))
    zb = np.load(os.path.join(DATA, "raw", "r8_3b.npz"))
    T = 2 * np.pi / W800
    out = {"r8_3a": {}, "r8_3b": {}}
    for target, Ip in (("H", 0.5), ("Ar", IP_AR)):
        for group in ("x0.35", "x0.5", "x0"):
            stems = sorted({k.split("__")[0] for k in za.files if k.startswith(f"r8_3a_{target}_{group}_")})
            rows = []
            for s in stems:
                g0, g1, n = (float(v) for v in za[f"{s}__grid"])
                I, wgt = float(za[f"{s}__intensity"]), float(za[f"{s}__weight"])
                ppc = int(np.clip(200 * np.sqrt(I / 1e14), 200, 500))
                A0 = np.sqrt(I / AU_I) / W800
                E = np.linspace(g0, g1, int(n))[::3]
                y = np.log10(np.maximum(np.asarray(za[f"{s}__axis"], float), 1e-300))
                rows.append({"intensity": I, "weight": wgt, "grid_top": g1, "end_10Up": 10 * _up(I) + 0.538 * Ip,
                             "alias_onset": _alias_onset(T / ppc, A0, Ip),
                             "top_over_half_decades": float(y[-1] - np.interp(0.5 * E[-1], E, y))})
            w = np.array([r["weight"] for r in rows])
            trunc = np.array([r["end_10Up"] > r["grid_top"] for r in rows])
            alias = np.array([r["alias_onset"] < r["grid_top"] for r in rows])
            out["r8_3a"][f"{target}_{group}"] = {
                "shots": len(rows), "grid_top": rows[0]["grid_top"], "truncated": int(trunc.sum()), "aliased": int(alias.sum()),
                "truncated_weight_share": float(w[trunc].sum() / w.sum()) if w.sum() > 0 else None,
                "rising_at_top": int(sum(r["top_over_half_decades"] > 0 for r in rows)), "rows": rows}
        stems = sorted({k.split("__")[0].rsplit("_m", 1)[0] for k in zb.files if k.startswith(f"r8_3b_{target}_")})
        rows = []
        for s in stems:
            ks = [k.split("__")[0] for k in zb.files if k.startswith(s + "_m") and k.endswith("__intensity")]
            k0 = sorted(ks)[0]
            g0, g1, n = (float(v) for v in zb[f"{k0}__grid"])
            I, wgt = float(zb[f"{k0}__intensity"]), float(zb[f"{k0}__weight"])
            rows.append({"shot": s, "intensity": I, "weight": wgt, "grid_top": g1, "end_10Up": 10 * _up(I) + 0.538 * Ip,
                         "channels": len(ks), "complete": (target == "H") or len(ks) == 2})
        ens = [r for r in rows if r["weight"] > 0]
        single = [r for r in rows if r["weight"] == 0]
        out["r8_3b"][target] = {"shots": len(rows), "ensemble_shots": len(ens), "single_shots": len(single),
                                "ensemble_grid_top": ens[0]["grid_top"] if ens else None,
                                "ensemble_truncated": int(sum(r["end_10Up"] > r["grid_top"] for r in ens)),
                                "single_intensities": [r["intensity"] for r in single], "rows": rows}
    out["merge"] = {"r8_3a_mixes_x": True, "r8_3a": S["r8_3a"], "r8_3b": S["r8_3b"]}
    out["note"] = ("R8-3a's ensemble shots ran on energies to 14 Up of the mean, its single shots to 14 Up of I_sat, with "
                   "200-500 time points per cycle: the strong shots' ends lie beyond their grids, and every hydrogen single "
                   "shot's grid reaches past its alias onset. R8-3b's tSURFF record is taken at every propagation step (the "
                   "operator's Nyquist limit of 220 samples per cycle does not apply); its ensemble grids end at 14 Up of the mean.")
    return out


# -------------------------------------------------------------------------------------------------------------
def r8_4(S):
    from ultrafastq.benchmarks.predictions import project_registry
    from ultrafastq.ensembles.estimators import GammaIntensityLaw, threshold_split_nodes
    from ultrafastq.solids.clamp import breakdown_field
    from ultrafastq.solids.materials import material
    from ultrafastq.solids.saturation import critical_fraction, population_estimate, solid_harmonic_end
    z = np.load(os.path.join(DATA, "raw", "r8_4.npz"))
    mids = json.load(open(os.path.join(DATA, "local", "r8_4_midfields.json")))
    VPA, W3250 = 0.0194469, 45.5634 / 3250.0

    def share(law, Fbd, F, H, orders, above, cells):
        Ish, w, beyond = threshold_split_nodes(law, 1.0, cells, cells, tail=1e-6, order=3)
        Fs = np.clip(Fbd * np.sqrt(Ish), F[0], F[-1])
        Sp = np.exp(np.array([[np.interp(np.log(f), np.log(F), np.log(np.maximum(H[:, j], 1e-300))) for j in range(orders.size)] for f in Fs]))
        return float((w[beyond, None] * Sp[beyond])[:, above].sum() / (w[:, None] * Sp)[:, above].sum()), int(Ish.size)
    out = {}
    for tag, mname in (("ZnO_GammaM", "ZnO:Gamma-M"), ("ZnO_GammaA", "ZnO:Gamma-A")):
        mat = material(mname)
        gmin, gmax = mat.band_model.gap_range()
        q_gap, q_max = gmin / W3250, gmax / W3250
        F = np.array([float(z[f"r8_4_{tag}_field{i:02d}__field_vpa"]) for i in range(40)])
        Ht = np.array([z[f"r8_4_{tag}_field{i:02d}__harmonic"] for i in range(40)], float)
        Ib = np.array([z[f"r8_4_{tag}_field{i:02d}__interband"] for i in range(40)], float)
        orders = np.asarray(z[f"r8_4_{tag}_field00__orders"])
        above = orders > q_gap
        # the critical-density fields: the zone-averaged, dephasing-free carrier density at n_c, 3 n_c and 10 n_c, with
        # the transverse average converged (256 gap-offset classes of 256 x 256 momenta). The runs' own bisection
        # averaged the 25 lines of a closed 5 x 5 grid (both zone edges, equal weights); its fields are kept beside
        Fbd_runs = {c: float(z[f"r8_4_{tag}_breakdown_x{c}__F_bd"]) / VPA for c in (1, 3, 10)}
        Fbd = {c: breakdown_field(mat, W3250, criterion=c) / VPA for c in (1, 3, 10)}
        fc = critical_fraction(mat, W3250)["fraction"]
        density = {"at_runs_field_over_nc": population_estimate(mat, W3250, Fbd_runs[1] * VPA) / fc,
                   "at_field_over_nc": population_estimate(mat, W3250, Fbd[1] * VPA) / fc,
                   "at_field_over_nc_512_lines": population_estimate(mat, W3250, Fbd[1] * VPA, n_points=512, n_lines=512) / fc,
                   "at_field_over_nc_128_lines": population_estimate(mat, W3250, Fbd[1] * VPA, n_points=128, n_lines=128) / fc}
        mid = mids[tag]
        Fm = np.array([float(k) for k in mid])
        F2 = np.concatenate([F, Fm])
        o = np.argsort(F2)
        F2 = F2[o]
        I2 = np.concatenate([Ib, [np.asarray(v["interband"], float) for v in mid.values()]])[o]
        H2 = np.concatenate([Ht, [np.asarray(v["harmonic"], float) for v in mid.values()]])[o]
        ens = {}
        for c in (1, 3, 10):
            for x in (0.05, 0.1, 0.2, 0.5):
                for M in (1, 4):
                    law = GammaIntensityLaw(x, float(M))
                    tot, n = share(law, Fbd[c], F, Ht, orders, above, 16)
                    inter, _ = share(law, Fbd[c], F, Ib, orders, above, 16)
                    inter_q = [share(law, Fbd[c], F, Ib, orders, above, cells)[0] for cells in (8, 32, 64, 128)]
                    inter_f, _ = share(law, Fbd[c], F2, I2, orders, above, 16)
                    tot_f, _ = share(law, Fbd[c], F2, H2, orders, above, 16)
                    ens[f"crit{c}_x{x:g}_M{M}"] = {"share_total": tot, "share_interband": inter, "nodes": n,
                                                   "interband_by_cells": dict(zip(("8", "32", "64", "128"), inter_q)),
                                                   "quadrature_change_interband": abs(inter_q[3] - inter), "share_interband_refined_fields": inter_f,
                                                   "share_total_refined_fields": tot_f, "field_grid_change_interband": inter_f - inter,
                                                   "merge_share": S["r8_4"][tag][f"crit{c}_x{x:g}_M{M}"]["share_beyond_breakdown"],
                                                   "merge_quadrature_change": S["r8_4"][tag][f"crit{c}_x{x:g}_M{M}"]["quadrature_change"]}
        fixed = {}                                         # one absolute mean intensity, 0.2 I_bd(n_c), under the three criteria
        for c in (1, 3, 10):
            x = 0.2 * (Fbd[1] / Fbd[c]) ** 2
            for M in (1, 4):
                law = GammaIntensityLaw(x, float(M))
                to20 = above & (orders <= 20)
                fixed[f"crit{c}_M{M}"] = {"x": x, "share_interband": share(law, Fbd[c], F, Ib, orders, above, 16)[0],
                                          "share_interband_refined_fields": share(law, Fbd[c], F2, I2, orders, above, 16)[0],
                                          "share_interband_to_H20": share(law, Fbd[c], F, Ib, orders, to20, 16)[0],
                                          "share_interband_to_H20_refined_fields": share(law, Fbd[c], F2, I2, orders, to20, 16)[0],
                                          "share_interband_to_H20_by_nodes": {str(n): v for n, v in
                                                                              (share(law, Fbd[c], F2, I2, orders, to20, cells)[::-1] for cells in (16, 64, 128))}}
        interp = {}
        for k, v in mid.items():
            f = float(k)
            hi = np.exp(np.array([np.interp(np.log(f), np.log(F), np.log(np.maximum(Ht[:, j], 1e-300))) for j in range(40)]))
            hc = np.asarray(v["harmonic"], float)
            interp[k] = {"above_gap_yield_interpolated_over_computed": float(hi[above].sum() / hc[above].sum()),
                         "per_order_range": [float(np.min(hi[above] / hc[above])), float(np.max(hi[above] / hc[above]))]}
        # the interband end against the field: below about 0.1 V/A every above-gap order lies within 2.5 decades of the
        # strongest (no end within H40); from 0.15 V/A on the end is measured up to the top of the field range where it
        # stays below H40
        ends = np.array([solid_harmonic_end(orders, Ib[i], q_gap) for i in range(40)])
        top = float(orders.max())
        meas = [i for i in range(40) if F[i] >= 0.15 and ends[i] < top - 1e-9]
        run = []
        for i in meas:                                     # the contiguous run of measured ends from 0.15 V/A
            if run and i != run[-1] + 1:
                break
            run.append(i)
        reach = [float(F[i]) for i in run if ends[i] >= q_max]
        # the ceiling: the fields of the measured run, from its first one, whose end lies within four orders above the
        # maximum-gap order, and the first field beyond them
        ceil = []
        for i in run:
            if not (q_max <= ends[i] <= q_max + 4.0):
                break
            ceil.append(i)
        after = run[len(ceil)] if len(ceil) < len(run) else None
        ceiling = {"fields_vpa": [float(F[ceil[0]]), float(F[ceil[-1]])], "ends": [float(ends[ceil].min()), float(ends[ceil].max())],
                   "n_fields": len(ceil), "first_field_beyond_vpa": None if after is None else float(F[after]),
                   "end_beyond": None if after is None else float(ends[after])} if ceil else None
        # the ends up to the field of each criterion, and over the field window of the registered ceiling prediction
        upto = {c: [i for i in run if F[i] <= Fbd[c] * (1 + 1e-9)] for c in (1, 3, 10)}
        window = next((e["registration"]["scenario"]["conditions"]["field_window_vpa"] for e in project_registry().entries()
                       if e["registration"]["question"] == "solid_harmonic_yield"
                       and e["registration"]["scenario"]["target"]["species"] == mname), None)
        inside = [i for i in run if window is not None and window[0] * (1 - 1e-6) <= F[i] <= window[1] * (1 + 1e-6)]
        # the ends at the midpoints of the field grid (the local spectra), which bracket where the end crosses an order
        ends_mid = [[float(k), solid_harmonic_end(orders, np.asarray(v["interband"], float), q_gap)] for k, v in mid.items()]
        # Ghimire et al. 2011 with the zone average: the end of the full spectrum (intraband + interband) at the field of
        # the grid nearest 0.6 V/A, against the criterion of the record solids (H21-H29, stated before that comparison)
        i6 = int(np.argmin(np.abs(F - 0.6)))
        lg = np.log10(np.maximum(Ht[i6], 1e-300))
        ghimire = {"field_vpa": float(F[i6]), "full_end": solid_harmonic_end(orders, Ht[i6], q_gap), "top_order": top,
                   "interband_end": float(ends[i6]),
                   "full_log10_H21_minus_H40": float(lg[orders == 21][0] - lg[orders == top][0])}
        out[tag] = {"q_gap": q_gap, "q_max_gap": q_max, "F_bd_vpa": {str(c): v for c, v in Fbd.items()},
                    "F_bd_vpa_runs": {str(c): v for c, v in Fbd_runs.items()}, "carrier_density": density, "ensembles": ens,
                    "fixed_mean_0p2_ibd_nc": fixed, "interpolation_at_midpoints": interp,
                    "interband_end_by_field": [[float(F[i]), float(ends[i])] for i in range(40)],
                    "interband_end_measured_range_vpa": [float(F[run[0]]), float(F[run[-1]])] if run else None,
                    "interband_end_at_midpoints": sorted(ends_mid), "interband_ceiling": ceiling,
                    "interband_end_to_field_of": {str(c): ([float(ends[u].min()), float(ends[u].max())] if u else None) for c, u in upto.items()},
                    "interband_end_fields_to_field_of": {str(c): ([float(F[u[0]]), float(F[u[-1]])] if u else None) for c, u in upto.items()},
                    "interband_end_registered_window": [float(ends[inside].min()), float(ends[inside].max())] if inside else None,
                    "registered_window_vpa": [float(F[inside[0]]), float(F[inside[-1]])] if inside else None,
                    "field_where_end_reaches_max_gap_order": min(reach) if reach else None, "ghimire_zone_average": ghimire,
                    "merge_interband_ceiling_order": S["r8_4"][tag]["interband_ceiling_order"]}
    return out


# -------------------------------------------------------------------------------------------------------------
def _gated_burst(t, d, w0, E0=float(np.sqrt(2e14 / AU_I))):
    """The single short trajectory of the photoelectron and bunching runs (the photoelectron and bunching runs' merge):
    the adiabatic polarization fitted before the first return and removed, the dipole ramped in over 0.40-0.50 T and out
    over 0.90-1.00 T; its padded spectrum."""
    T = 2 * np.pi / w0
    Ef = E0 * np.sin(w0 * t)
    s_in = np.clip((t - 0.40 * T) / (0.10 * T), 0, 1)
    s_out = np.clip((t - 0.90 * T) / (0.10 * T), 0, 1)
    G = np.sin(s_in * np.pi / 2) ** 2 * np.cos(s_out * np.pi / 2) ** 2
    early = (t > 0.05 * T) & (t < 0.45 * T)
    a_ = float(np.dot(d[early], Ef[early]) / np.dot(Ef[early], Ef[early]))
    pad = 8 * t.size
    return 2 * np.pi * np.fft.rfftfreq(pad, t[1] - t[0]), np.fft.rfft((d - a_ * Ef) * G, n=pad)


def r8_5(S):
    z = np.load(os.path.join(DATA, "raw", "r8_5.npz"))
    w0 = 45.5634 / 780.0
    out = {"runs": {}}
    Up = 2e14 / AU_I / (4 * w0**2)
    stems = sorted({k.split("__")[0] for k in z.files})
    for s in stems:
        t = np.asarray(z[f"{s}__t"], float)
        th = float(z[f"{s}__angle_deg"])
        Ip = -float(z[f"{s}__energy"])
        cutoff = Ip + 3.17 * Up
        merge = S["r8_5"][s]
        bracket = np.pi**2 / (8 * np.cos(np.radians(th)) ** 2)
        out["runs"][s] = {"angle_deg": th, "Ip": Ip, "cutoff": cutoff, "bracket": bracket, "bracket_inside_plateau": bool(bracket < 0.9 * cutoff),
                          "merge_minimum": merge["minimum_au"], "merge_depth": merge["depth"],
                          "perpendicular_over_parallel_at_minimum": merge["perpendicular_over_parallel_at_minimum"],
                          "norm_final": float(np.asarray(z[f"{s}__norm"], float)[-1]), "n_t": int(t.size)}
    # the merge smoothed the log ratio over 0.05 a.u., less than the interference fringes of the gated burst (about 2
    # omega apart): its minimum follows the fringes. Smoothed over 0.12-0.20 a.u., the minimum of every base run.
    ref = np.load(os.path.join(ROOT, "src", "ultrafastq", "benchmarks", "data", "h2plus", "h2plus_r2_gated.npz"))
    for s in stems:
        if not s.endswith("_l50_m10"):
            continue
        t = np.asarray(z[f"{s}__t"], float)
        om, Bm = _gated_burst(t, np.asarray(z[f"{s}__dipole_parallel"], float), w0)
        _, Ba = _gated_burst(t, np.asarray(ref["dipole_atom"], float), w0)
        lr = np.log(np.maximum(np.abs(Bm) ** 2, 1e-300) / np.maximum(np.abs(Ba) ** 2, 1e-300))
        band = (om >= 1.0) & (om <= 0.95 * out["runs"][s]["cutoff"])
        mins = {}
        for width in (0.12, 0.16, 0.20):
            k = max(1, int(width / (om[1] - om[0])))
            sm = np.convolve(lr, np.ones(k) / k, mode="same")
            mins[f"{width:.2f}"] = float(om[np.flatnonzero(band)[np.argmin(sm[band])]])
        out["runs"][s]["smoothed_minimum"] = mins
    r = out["runs"]
    sm_all = [v for k, v in r.items() if k.endswith("_l50_m10") and v["angle_deg"] <= 60 for v in v["smoothed_minimum"].values()]
    out["smoothed_minimum_0_to_60_deg"] = [float(min(sm_all)), float(max(sm_all))]
    out["theta0_minimum"] = r["r8_5_theta00_l50_m10"]["merge_minimum"]
    out["theta80_m_change"] = abs(r["r8_5_theta80_l50_m13"]["merge_minimum"] - r["r8_5_theta80_l50_m10"]["merge_minimum"])
    out["theta80_l_change"] = abs(r["r8_5_theta80_l60_m10"]["merge_minimum"] - r["r8_5_theta80_l50_m10"]["merge_minimum"])
    base = {k: v for k, v in r.items() if k.endswith("_l50_m10")}
    inside = [v for v in base.values() if v["bracket_inside_plateau"]]
    out["inside_plateau_angles"] = sorted(v["angle_deg"] for v in inside)
    out["inside_plateau_minima"] = {f"{v['angle_deg']:g}": [v["merge_minimum"], v["bracket"]] for v in inside}
    out["inside_plateau_largest_miss"] = max(abs(v["merge_minimum"] / v["bracket"] - 1) for v in inside)
    out["cutoff_au"] = r["r8_5_theta00_l50_m10"]["cutoff"]
    out["largest_angle_inside"] = float(np.degrees(np.arccos(np.sqrt(np.pi**2 / (8 * 0.9 * out["cutoff_au"])))))
    return out


# -------------------------------------------------------------------------------------------------------------
def r8_6(S):
    z = np.load(os.path.join(DATA, "raw", "r8_6.npz"))
    w0 = 45.5634 / 780.0
    T = 2 * np.pi / w0
    t = np.asarray(z["r8_6_phase0_eps0__t"], float)
    stems = sorted({k.split("__")[0] for k in z.files})
    q = np.arange(9, 42)

    def harm(d, lo, hi):
        m = (t >= lo * T) & (t <= hi * T)
        tt, dd = t[m], d[m] - d[m].mean()
        win = np.hanning(tt.size)
        return np.array([np.sum(win * dd * np.exp(-1j * qq * w0 * tt)) for qq in q])
    out = {"cycles": float(t[-1] / T), "flat_top_cycles": [2.0, 18.0], "windows": {}}
    for lo, hi in ((2.0, 18.0), (3.0, 17.0), (2.0, 20.0)):
        D0 = harm(np.asarray(z["r8_6_phase0_eps0__dipole"], float), lo, hi)
        S0 = q**4 * np.abs(D0) ** 2
        deltas = np.array([harm(np.asarray(z[f"{s}__dipole"], float), lo, hi) - D0 for s in stems if float(z[f"{s}__eps"]) > 0])
        Sd = q**4 * np.mean(np.abs(deltas) ** 2, axis=0)
        Sm = q**4 * np.abs(deltas.mean(axis=0)) ** 2
        per = q**4 * np.abs(deltas) ** 2
        rows = {}
        for o in range(20, 34, 2):
            i = int(np.searchsorted(q, o))
            ref = float(np.sqrt(S0[i - 1] * S0[i + 1]))
            rows[str(o)] = {"floor_eps0": float(S0[i] / ref), "induced": float(Sd[i] / ref), "common_part": float(Sm[i] / ref),
                            "induced_by_phase": [float(v / ref) for v in per[:, i]]}
        out["windows"][f"{lo:g}-{hi:g}"] = rows
    out["phases"] = len([s for s in stems if float(z[f"{s}__eps"]) > 0])
    out["eps"] = 0.01
    out["H30"] = out["windows"]["2-18"]["30"]["induced"]
    out["prediction_877f0f4a"] = {"value": 2.494e-3, "budget_high": 7.18e-4 + 1.0e-4}
    out["merge"] = S["r8_6"]
    out["norm_max"] = float(max(np.max(np.asarray(z[f"{s}__norm"], float)) for s in stems))
    return out


def main():
    S = json.load(open(os.path.join(DATA, "summary_round8.json")))
    d = {"source": SOURCE, "r8_1": r8_1(S), "r8_2": r8_2(S), "r8_3": r8_3(S), "r8_4": r8_4(S), "r8_5": r8_5(S), "r8_6": r8_6(S)}
    d = _round(d, 7)
    for p in (os.path.join(DATA, "derived.json"), PACKAGED):
        with open(p, "w") as f:
            json.dump(d, f, indent=1, sort_keys=True)
            f.write("\n")
    print("wrote", os.path.join(DATA, "derived.json"), "and", PACKAGED)


if __name__ == "__main__":
    main()
