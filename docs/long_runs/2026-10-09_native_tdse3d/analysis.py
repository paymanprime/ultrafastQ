"""The native 3D TDSE runs (results returned 2026-10-09): the numbers the library and the papers take from it.

Inputs (docs/long_runs/2026-10-09_native_tdse3d/data/): the operator's merge ``summary_round7.json`` and report, the calibration maps, the raw
extracts of ``raw/`` (docs/long_runs/2026-10-09_native_tdse3d/extract.py), ``windows_local.json`` (docs/long_runs/2026-10-09_native_tdse3d/windows.py) and ``rzt_pairing.json``
(docs/long_runs/2026-10-09_native_tdse3d/rzt_pairing.py).

Where the merge used the unflagged ``spectrum_cutoff`` (R7-5, R7-10, R7-11), the ends are re-merged here with
``measured_end``, whose ``capped`` status marks an end at the top of the computed range: the 3D workers stored the
dipole acceleration at 220 samples per cycle (Nyquist order H110), below the headroom of the bright shots, and R7-12's
sources ran at 160 (H80). A capped end is reported, never used. Saturation intensities of sampled curves come from
``strong_field.calibration.saturation_from_curve``; the merge's linear interpolation of the depletion lies 2-3 % above
it on the 14-18-point scans.

Outputs: docs/long_runs/2026-10-09_native_tdse3d/data/derived.json and its packaged copy
src/ultrafastq/benchmarks/data/long_runs/2026-10-09_native_tdse3d.json, which the checks of these runs
read (``benchmarks.long_runs``); their six calibration maps, refitted with the curves' own saturation
intensities, in src/ultrafastq/strong_field/data/rate_calibrations/; docs/data/clamp_cep1600_ensembles.json (the CEP
ensembles at 1600 nm, from the native 3D TDSE runs).
"""
import datetime
import hashlib
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(ROOT, "docs", "long_runs", "2026-10-09_native_tdse3d", "data")
PACKAGED = os.path.join(ROOT, "src", "ultrafastq", "benchmarks", "data", "long_runs/2026-10-09_native_tdse3d.json")
AU_I = 3.50944758e16
W800 = 0.057
SOURCE = "the native 3D TDSE runs (Princeton Della; ultrafastq 2.8.2; returned 2026-10-09)"


def _nc(intensity, ip, omega=W800):
    return (ip + 3.17 * (intensity / AU_I) / (4 * omega * omega)) / omega


def _isat_linear(intensity, depletion, level=0.9):
    """The merge's I_sat: D interpolated linearly in ln I between the two samples around the level."""
    I, D = np.asarray(intensity, float), np.asarray(depletion, float)
    k = int(np.argmax(D >= level))
    f = (level - D[k - 1]) / (D[k] - D[k - 1])
    return float(np.exp(np.log(I[k - 1]) + f * (np.log(I[k]) - np.log(I[k - 1]))))


def _isat(intensity, depletion, level=0.9):
    from ultrafastq.strong_field.calibration import saturation_from_curve
    return saturation_from_curve(intensity, depletion, level)


def _n_c_max(h, Sk, w, nc_k, top, end, share=0.01):
    """The cutoff that ``measured_end(n_c_max=)`` is given for an ensemble: the largest N_c of its members, unless the
    members whose plateau the range cuts (N_c above the top) carry less than ``share`` of the ensemble spectrum over the
    five orders below the end, which they then cannot have moved: the largest N_c of the others."""
    nc_k, w = np.asarray(nc_k, float), np.asarray(w, float)
    beyond = nc_k > top - 1.0
    if not beyond.any() or not np.isfinite(end):
        return float(nc_k.max())
    near = (h >= end - 5.0) & (h <= end)
    tot = w @ Sk
    part = w[beyond] @ Sk[beyond]
    s = float(np.mean(part[near] / np.maximum(tot[near], 1e-300))) if near.any() else 1.0
    return float(nc_k.max()) if s >= share or (~beyond).sum() == 0 else float(nc_k[~beyond].max())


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


def _curves(S):
    """The 3D depletion curves of the round: hydrogen at four pulses, argon and xenon closed shells."""
    out = {}
    for cfg, v in S["r7_1"].items():
        wl, cyc = cfg.split("_")
        out[v["calibration"]["map"].split("/")[-1][:-5]] = {
            "task": "R7-1", "I": np.asarray(v["I"], float), "D": np.asarray(v["depletion"], float), "ip": 0.5, "base": "ppt_exact",
            "omega": 0.0285 if wl == "1600nm" else W800, "n_cycles": float(cyc[:-1]), "config": cfg,
            "parent": "the native 3D TDSE (ultrafastq.tdse3d, FE-DVR, length gauge), hydrogen"}
    raw = np.load(os.path.join(DATA, "raw", "r7_11_runs.npz"))
    for atom, ip in (("Ar", 0.5792), ("Xe", 0.4458)):
        st1 = defaultdict(dict)
        for i in range(len(raw["atom"])):
            if str(raw["atom"][i]) == atom and int(raw["stage"][i]) == 1:
                st1[float(raw["intensity"][i])][int(raw["m"][i])] = i
        full = sorted(I for I, d in st1.items() if 0 in d and 1 in d)
        D = np.array([1 - raw["P_ground"][st1[I][0]] ** 2 * raw["P_ground"][st1[I][1]] ** 4 for I in full])
        out[S["r7_11"][atom]["calibration"]["map"].split("/")[-1][:-5]] = {
            "task": "R7-11", "I": np.asarray(full), "D": D, "ip": ip, "base": "ppt_p", "omega": W800, "n_cycles": 8.0, "config": atom,
            "parent": "the native 3D TDSE (ultrafastq.tdse3d, FE-DVR, length gauge), Tong-Lin potential, closed p shell from the m = 0 and m = 1 channels"}
    return out


def maps(S):
    """The six calibration maps refitted (the same fit as the merge's) with each curve's saturation intensity, so that
    their metrics hold against it; written into the package with their provenance."""
    import ultrafastq
    from ultrafastq.strong_field.calibration import CALIBRATION_DIR, calibrate_rates
    sha = hashlib.sha256(open(os.path.join(DATA, "summary_round7.json"), "rb").read()).hexdigest()
    out = {}
    for name, c in _curves(S).items():
        isat = _isat(c["I"], c["D"])
        cal = calibrate_rates(c["I"], c["D"], name=name, ionization_potential=c["ip"], omega=c["omega"], n_cycles=c["n_cycles"],
                              base_model=c["base"], I_sat_parent=isat,
                              provenance={"source": SOURCE, "parent": c["parent"],
                                          "parent_data": "docs/long_runs/2026-10-09_native_tdse3d/data/summary_round7.json", "sha256": sha,
                                          "fit": "strong_field.calibrate_rates (docs/long_runs/2026-10-09_native_tdse3d/analysis.py); I_sat of the parent curve from "
                                                 "strong_field.calibration.saturation_from_curve",
                                          "library": ultrafastq.__version__, "date": datetime.date.today().isoformat()})
        merged = json.load(open(os.path.join(DATA, "maps", f"{name}.json")))
        path = os.path.join(CALIBRATION_DIR, f"{name}.json")
        if not (os.path.exists(path) and np.array_equal(json.load(open(path))["log_k"], cal.log_k)):   # an unchanged fit keeps its file
            cal.to_json(path)
        out[name] = {"task": c["task"], "config": c["config"], "I_sat_parent": isat, "I_sat_parent_merge": _isat_linear(c["I"], c["D"]),
                     "metrics": cal.metrics, "points": int(len(c["I"])),
                     "same_fit_as_the_merge": bool(np.allclose(cal.log_k, merged["log_k"], rtol=1e-6, atol=1e-8))}
    return out


def r7_1(S, mp):
    """Native 3D hydrogen at four other pulses: the 8-cycle, 800 nm map predicts them without refitting."""
    from ultrafastq.strong_field.calibration import pulse_depletion
    out = {}
    for cfg, v in S["r7_1"].items():
        wl, cyc = cfg.split("_")
        omega, nc = (0.0285 if wl == "1600nm" else W800), float(cyc[:-1])
        I, Dn = np.asarray(v["I"], float), np.asarray(v["depletion"], float)
        fine = np.geomspace(I.min(), I.max(), 400)
        own = v["calibration"]["map"].split("/")[-1][:-5]
        isat_n = _isat(I, Dn)
        row = {"wavelength_nm": int(wl[:-2]), "cycles": nc, "intensities": len(I), "I_sat_native": isat_n, "I_sat_native_merge": v["I_sat"],
               "own_map_name": own, "own_map_metrics": mp[own]["metrics"]}
        for label, model in (("map_800nm_8c", "calibrated:hydrogen_800nm_8c_ppt_exact"), ("ppt_exact", "ppt_exact"), ("adk", "adk"),
                             ("own_map", "calibrated:" + own)):
            Dm, Df = pulse_depletion(I, 0.5, omega, nc, model), pulse_depletion(fine, 0.5, omega, nc, model)
            sel = (I >= 0.5 * isat_n) & (I <= 2.0 * isat_n)
            row[label] = {"I_sat": _isat(fine, Df), "I_sat_rel_error": _isat(fine, Df) / isat_n - 1.0,
                          "max_rel_depletion_error_0p5_2_Isat": float(np.max(np.abs(Dm[sel] - Dn[sel]) / Dn[sel])), "points": int(sel.sum())}
        out[cfg] = row
    worst = max(abs(r["map_800nm_8c"]["I_sat_rel_error"]) for r in out.values())
    worst_d = max(r["map_800nm_8c"]["max_rel_depletion_error_0p5_2_Isat"] for r in out.values())
    return {"pulses": out, "map_800nm_8c_worst_I_sat_error": worst, "map_800nm_8c_worst_depletion_error": worst_d,
            "ppt_exact_worst_I_sat_error": max(abs(r["ppt_exact"]["I_sat_rel_error"]) for r in out.values()),
            "ppt_exact_worst_depletion_error": max(r["ppt_exact"]["max_rel_depletion_error_0p5_2_Isat"] for r in out.values()),
            "targets": {"depletion": 0.05, "I_sat": 0.02}}


def r7_3(S):
    rows = []
    for r in S["r7_3"]:
        rows.append({**r, "c_change": r["c"] - r["stored_c"], "I_sat_rel_change": r["I_sat"] / r["stored_I_sat"] - 1.0})
    return {"points": rows, "max_abs_c_change": max(abs(r["c_change"]) for r in rows),
            "adk_unchanged": all(r["c_change"] == 0.0 for r in rows if r["key"].endswith("_adk"))}


def r7_4(S):
    """Bias against the 1e4-shot reference, in orders and in standard errors of the replica mean."""
    out = {}
    for case, v in S["r7_4"].items():
        est = {}
        for name, e in v["estimators"].items():
            se = e["spread"] / np.sqrt(e["replicas"]) if e.get("replicas") else np.nan
            est[name] = {**{k: e.get(k) for k in ("mean_end", "bias", "spread", "coverage_68", "replicas")}, "bias_over_se": e["bias"] / se}
        out[case] = {"reference_shots": v["reference_shots"], "reference_end": v["reference_end"], "estimators": est}
    summary = {}
    for level in ("intensity", "trajectory"):
        for n in ("128", "512"):
            rows = [(case, name, e) for case, c in out.items() if case.startswith(level) for name, e in c["estimators"].items()
                    if name.endswith("_n" + n)]
            summary[f"{level}_n{n}"] = {"worst_abs_bias": max(abs(e["bias"]) for _, _, e in rows),
                                        "worst_abs_bias_over_se": max(abs(e["bias_over_se"]) for _, _, e in rows),
                                        "max_spread": max(e["spread"] for _, _, e in rows)}
    by_method = {}
    for case, c in out.items():
        for name, e in c["estimators"].items():
            meth, n = name.split("_k")[0], name.split("_n")[-1]
            d = by_method.setdefault(f"{case.split('_')[0]}|{meth}|n{n}", {"worst_abs_bias": 0.0, "worst_abs_bias_over_se": 0.0,
                                                                          "min_coverage": 1.0, "max_spread": 0.0})
            d["worst_abs_bias"] = max(d["worst_abs_bias"], abs(e["bias"]))
            d["worst_abs_bias_over_se"] = max(d["worst_abs_bias_over_se"], abs(e["bias_over_se"]))
            d["min_coverage"] = min(d["min_coverage"], e["coverage_68"])
            d["max_spread"] = max(d["max_spread"], e["spread"])
    return {"cases": out, "summary": summary, "by_method": by_method}


def r7_5(S):
    """The cluster's dense-median ends, and the local runs with both measures (docs/long_runs/2026-10-09_native_tdse3d/windows.py).  A window is
    certified for a measure and pulse when it and every longer window give the full kernel's end within 0.1 order at
    every intensity."""
    loc = json.load(open(os.path.join(DATA, "windows_local.json")))
    full = {(r["cycles"], r["x"]): r for r in loc["runs"] if r["window"] == 0.0}
    rows, worst = [], defaultdict(float)
    for r in loc["runs"]:
        if r["window"] == 0.0:
            continue
        f = full[(r["cycles"], r["x"])]
        row = {"cycles": r["cycles"], "x": r["x"], "window": r["window"], "seconds": r["seconds"], "seconds_full": f["seconds"]}
        for m in ("median", "peak-envelope"):
            ok = r[m]["status"] == "ok" and f[m]["status"] == "ok"
            d = abs(r[m]["end"] - f[m]["end"]) if ok else None
            row[m] = {"end": r[m]["end"], "status": r[m]["status"], "full": f[m]["end"], "difference": d}
            worst[(m, r["cycles"], r["window"])] = max(worst[(m, r["cycles"], r["window"])], d if d is not None else np.inf)
        rows.append(row)
    cluster = {}
    for key, v in S["r7_5"].items():
        for w, e in v.items():
            cluster[f"{key}_{w}"] = e
    certified = {}
    for m in ("median", "peak-envelope"):
        for cyc in (100.0, 300.0):
            ws = sorted(w for (mm, c, w) in worst if mm == m and c == cyc)
            good = [w for w in ws if all(worst[(m, cyc, w2)] <= 0.1 for w2 in ws if w2 >= w)]
            certified[f"{m}_{int(cyc)}c"] = min(good) if good else None
    capped = sum(1 for r in rows if r["median"]["status"] == "capped")
    return {"runs": rows, "cluster_merge": cluster, "smallest_window_within_0p1_order": certified,
            "worst_difference": {f"{m}_{int(c)}c_W{w:g}": (d if np.isfinite(d) else None) for (m, c, w), d in sorted(worst.items())},
            "median_capped_runs": capped, "peak_envelope_capped_runs": sum(1 for r in rows if r["peak-envelope"]["status"] == "capped"),
            "seconds_full_300c": float(np.mean([f["seconds"] for (c, _), f in full.items() if c == 300.0])),
            "settings": loc["settings"]}


def r7_6(S):
    conv = json.load(open(os.path.join(ROOT, "docs", "data", "convergence.json")))
    out = {r["what"]: r for r in S["r7_6"]}
    g = out["grid"]["certificate"]
    f = out["fock"]["certificate"]
    hist = out["fock"]["result"]["history"]                 # (cutoff, tail weight, R) per Fock cutoff
    return {"grid": {k: g.get(k) for k in ("parameter", "schedule", "observable", "tolerance", "converged")},
            "grid_last_change": abs(g["observable"][-1] / g["observable"][-2] - 1.0),
            "fock": {k: f.get(k) for k in ("parameter", "schedule", "observable", "tolerance", "converged")},
            "fock_R_series": [h[2] for h in hist], "fock_R_last_change": abs(hist[-1][2] / hist[-2][2] - 1.0),
            "grid_observables_at_finest": out["grid"]["result"],
            "fock_observables_at_finest": out["fock"]["result"].get("observables"),
            "fock_end_equals_grid_start": abs(hist[-1][2] / g["observable"][0] - 1.0),
            "local_grid_limit": conv["qedhhg_fock_grid_limit"]["R"],
            "cluster_vs_local_limit": g["observable"][-1] / conv["qedhhg_fock_grid_limit"]["R"] - 1.0}


def r7_7(S):
    rows, single, multi = [], [], []
    for r in S["r7_7"]:
        md, pe = r["median"], r["peak-envelope"]
        row = {"key": r["key"], "stored_c": r["stored_c"], "median": md, "peak_envelope": pe, "change": md["c"] - r["stored_c"],
               "modes": int(r["key"].split("_M")[1].split("_")[0])}
        rows.append(row)
        (single if row["modes"] == 1 else multi).append(row)
    worst_single = max(single, key=lambda r: abs(r["change"]))
    worst_multi = max(multi, key=lambda r: abs(r["change"]))
    return {"points": rows, "single_mode_median": [min(r["median"]["c"] for r in single), max(r["median"]["c"] for r in single)],
            "single_mode_peak_envelope": [min(r["peak_envelope"]["c"] for r in single), max(r["peak_envelope"]["c"] for r in single)],
            "single_mode_max_abs_change": abs(worst_single["change"]), "single_mode_worst_key": worst_single["key"],
            "multimode_max_abs_change": abs(worst_multi["change"]), "multimode_worst_key": worst_multi["key"],
            "change_range": [min(r["change"] for r in rows), max(r["change"] for r in rows)],
            "peak_envelope_below_median_everywhere": all(r["peak_envelope"]["c"] <= r["median"]["c"] + 1e-9 for r in rows),
            "not_reestimated": ["TDSE1D_800_8c_M1 and TDSE3D_800_8c_M1 (the worker passed their rate-model labels to the SFA; "
                                "casestudies.medium_for_point re-estimates them)",
                                "the 100-1000-cycle points (after R7-5)", "the trajectory-level points"]}


def r7_9(S):
    from ultrafastq.propagation.macroscopic_bsv import plateau_ends
    by = defaultdict(dict)
    for r in S["r7_9"]:
        o, y = np.asarray(r["orders"], float), np.asarray(r["yield"], float)
        by[(r["x"], r["pressure"], r["position"])][r["driver"]] = (o, y, plateau_ends(o, y, r["x"] * 3.138e14, Ip=0.5792, omega=W800)[25.0])
    rows, worst_end, worst_y = [], 0.0, defaultdict(float)
    for (x, p, z), d in sorted(by.items()):
        (o, yg, eg), (_, yp, ep) = d["gaussian"], d["propagated"]
        sel = (o >= 11) & (o <= 61)
        f = float(np.exp(np.max(np.abs(np.log(yp[sel] / yg[sel])))))
        plateau = (o >= 11) & (o <= 31)
        fp = float(np.exp(np.max(np.abs(np.log(yp[plateau] / yg[plateau])))))
        rows.append({"x": x, "pressure_bar": p, "position_zR": z, "end_gaussian": eg, "end_propagated": ep, "max_yield_factor_H11_H61": f,
                     "max_yield_factor_H11_H31": fp})
        worst_end = max(worst_end, abs(ep - eg))
        worst_y[p] = max(worst_y[p], f)
    return {"configurations": rows, "max_abs_end_change": worst_end,
            "max_yield_factor_by_pressure": {str(k): v for k, v in sorted(worst_y.items())},
            "max_plateau_factor_by_pressure": {str(p): max(r["max_yield_factor_H11_H31"] for r in rows if r["pressure_bar"] == p)
                                              for p in sorted({r["pressure_bar"] for r in rows})},
            "end_changes": sorted({abs(r["end_propagated"] - r["end_gaussian"]) for r in rows})}


def r7_10(S):
    from ultrafastq.semiclassical.sfa import measured_end
    raw = np.load(os.path.join(DATA, "raw", "r7_10_runs.npz"))
    h, Sp = raw["harmonics"], raw["spectra"].astype(float)
    groups = defaultdict(list)
    for i in range(len(raw["mean"])):
        groups[(float(raw["mean"][i]), int(raw["n_nodes"][i]))].append(i)
    stored = {(round(e["mean_I"] / 1e12), e["n_nodes"]): e["end_stored"] for e in S["r7_10"]["ensembles"] if "n_nodes" in e}
    q4 = {round(e["mean_I"] / 1e12): (e["qprop_round4"], e.get("ess")) for e in S["r7_10"]["ensembles"] if "estimator" in e}
    ens, imp = [], []
    for (mean, n), idx in sorted(groups.items()):
        w = raw["weight"][idx]
        nmax = float(_nc(raw["intensity"][idx].max(), 0.5))
        e0 = measured_end(h, w @ Sp[idx] / w.sum(), plateau_band=(11.0, _nc(mean, 0.5)), nyquist_order=110.0).value
        ncm = _n_c_max(h, Sp[idx], w, _nc(raw["intensity"][idx], 0.5), 110.0, e0)
        e = measured_end(h, w @ Sp[idx] / w.sum(), plateau_band=(11.0, _nc(mean, 0.5)), nyquist_order=110.0, n_c_max=ncm)
        row = {"mean": mean, "shots": len(idx), "end": e.value, "status": e.status, "N_c_max": nmax,
               "headroom_order": 1.3 * (nmax + 30.0)}
        if n > 0:
            ens.append({**row, "nodes": n, "stored_end": stored.get((round(mean / 1e12), n))})
        else:
            qp, ess = q4.get(round(mean / 1e12), (None, None))
            imp.append({**row, "estimator": "importance (kappa 3)", "ess": ess, "qprop_round4": qp, "weight_share_beyond_nyquist":
                        float(w[_nc(raw["intensity"][idx], 0.5) > 110].sum() / w.sum())})
    ok = [e for e in ens if e["status"] == "ok"]
    ati = json.load(open(os.path.join(DATA, "raw", "r7_10_ati.json")))
    E, P = np.asarray(ati["energies"]), np.asarray(ati["dPdE"])
    sel = (E >= 0.005) & (E <= 2.0)
    lp = np.log10(np.maximum(P, 1e-300))
    pk = [i for i in range(1, len(E) - 1) if 0.05 < E[i] < 0.8 and lp[i] > lp[i - 1] and lp[i] >= lp[i + 1]]
    spacing = float(np.polyfit(np.arange(len(pk)), E[pk], 1)[0]) if len(pk) > 3 else None
    up = 1e14 / AU_I / (4 * W800 * W800)
    st = S["r7_10"]["ati"]["stored"]
    # the rows and pairs were stored without their spectra: an end at the Nyquist order (H110.0) is the fallback of
    # spectrum_cutoff, i.e. capped
    rows = [{**{k: r[k] for k in ("I", "gauge", "depletion", "end", "plateau_db")}, "qprop": r["qprop"],
             "end_status": "capped" if r["end"] >= 109.5 else "ok"} for r in S["r7_10"]["rows"]]
    pairs = [{**p, "end_status": "capped" if p["end"] >= 109.5 else "ok"} for p in S["r7_10"]["pairs"]]
    sat = S["r7_10"]["saturation"]
    return {"rows": rows, "pairs": pairs,
            "saturation": {"I_sat_native": sat["I_sat_native"], "I_sat_qprop": sat["I_sat_qprop"], "points": sat["n"], "stored": 4.79e14},
            "node_ensembles": ens, "importance_ensembles": imp,
            "node_ensembles_max_abs_difference": max(abs(e["end"] - e["stored_end"]) for e in ok),
            "ati": {"yield_0p005_2au": float(np.trapezoid(P[sel], E[sel])), "stored_yield": st["yield_0.005_2au"],
                    "peak_spacing_au": spacing, "stored_peak_spacing_au": st["peak_spacing_au"], "omega_au": W800,
                    "E_drop_1e-3_au": float(E[np.where(lp > lp.max() - 3)[0].max()]), "stored_E_drop_1e-3_au": st["E_drop_1e-3_au"],
                    "U_p_au": up},
            "nyquist_order": 110.0}


def r7_11(S, mp):
    from ultrafastq.numerics.spectra import spectrum_from_acceleration
    from ultrafastq.semiclassical.clamp_theory import saturation_intensity
    from ultrafastq.semiclassical.sfa import measured_end
    raw = np.load(os.path.join(DATA, "raw", "r7_11_runs.npz"))
    t = raw["t"]
    top = 0.5 * round(len(t) / 8.0)
    rng = np.random.default_rng(7)
    out = {}
    for atom, ip in (("Ar", 0.5792), ("Xe", 0.4458)):
        st1, st2 = defaultdict(dict), defaultdict(dict)
        for i in range(len(raw["atom"])):
            if str(raw["atom"][i]) != atom:
                continue
            (st1[float(raw["intensity"][i])] if int(raw["stage"][i]) == 1 else st2[(float(raw["mean"][i]), int(raw["node"][i]))])[int(raw["m"][i])] = i
        full = sorted(I for I, d in st1.items() if 0 in d and 1 in d)
        D = np.array([1 - raw["P_ground"][st1[I][0]] ** 2 * raw["P_ground"][st1[I][1]] ** 4 for I in full])
        isat, isat_merge = _isat(full, D), _isat_linear(full, D)

        def closed(i0, i1):
            sp = spectrum_from_acceleration(t, 2 * raw["acceleration"][i0].astype(float) + 4 * raw["acceleration"][i1].astype(float), W800)
            return np.asarray(sp["harmonics"]), np.asarray(sp["spectrum"])
        single = []
        for I in full:
            h, s = closed(st1[I][0], st1[I][1])
            e = measured_end(h, s, plateau_band=(11.0, _nc(I, ip)), nyquist_order=top, n_c_max=float(_nc(I, ip)))
            single.append({"I": I, "depletion": float(1 - raw["P_ground"][st1[I][0]] ** 2 * raw["P_ground"][st1[I][1]] ** 4),
                           "end": e.value, "status": e.status, "N_c": float(_nc(I, ip)), "merge_end": None})
        merge_single = dict(zip((round(x / 1e11) for x in S["r7_11"][atom]["I"]), S["r7_11"][atom]["single_atom_ends"]))
        for s_ in single:
            s_["merge_end"] = merge_single.get(round(s_["I"] / 1e11))
        ens = {}
        for x in sorted({k[0] for k in st2}):
            keys = [k for k in st2 if k[0] == x and 0 in st2[k] and 1 in st2[k]]
            spectra = [closed(st2[k][0], st2[k][1]) for k in keys]
            h0 = spectra[0][0]
            Sk = np.array([np.interp(h0, hh, ss, left=0.0, right=0.0) for hh, ss in spectra])
            w = np.array([raw["weight"][st2[k][0]] for k in keys], float)
            Ik = np.array([raw["intensity"][st2[k][0]] for k in keys], float)
            mean = x * isat_merge                          # the shots were drawn about the merge's I_sat
            e0 = measured_end(h0, w @ Sk / w.sum(), plateau_band=(11.0, _nc(mean, ip)), nyquist_order=top).value
            e = measured_end(h0, w @ Sk / w.sum(), plateau_band=(11.0, _nc(mean, ip)), nyquist_order=top,
                             n_c_max=_n_c_max(h0, Sk, w, _nc(Ik, ip), top, e0))
            reps = []
            for _ in range(400):
                j = rng.integers(0, len(keys), len(keys))
                reps.append(measured_end(h0, w[j] @ Sk[j] / w[j].sum(), plateau_band=(11.0, _nc(mean, ip)), nyquist_order=top).value)
            ens[str(x)] = {"shots": len(keys), "mean_I": mean, "mean_over_isat": mean / isat, "end": e.value, "status": e.status,
                           "interval_68": [float(np.percentile(reps, 16)), float(np.percentile(reps, 84))],
                           "ess": float(w.sum() ** 2 / (w ** 2).sum()), "N_c_max": float(_nc(Ik.max(), ip)),
                           "weight_share_beyond_nyquist": float(w[_nc(Ik, ip) > top].sum() / w.sum())}
        i_ppt = float(saturation_intensity(ip, W800, 8.0, "ppt_p"))
        name = S["r7_11"][atom]["calibration"]["map"].split("/")[-1][:-5]
        row = {"I_sat_3d": isat, "I_sat_3d_merge": isat_merge, "I_sat_ppt_p": i_ppt, "ratio_3d_over_ppt_p": isat / i_ppt,
               "single_atom": single, "ensembles": ens, "valence_energy": float(raw["valence_energy"][st1[full[0]][0]]),
               "calibration": {"map": name, **mp[name]}}
        if all(e["status"] == "ok" for e in ens.values()):
            ok = [s for s in single if s["status"] == "ok"]
            Iok, Eok = np.array([s["I"] for s in ok]), np.maximum.accumulate(np.array([s["end"] for s in ok]))
            level = float(np.mean([e["end"] for e in ens.values()]))
            lo = float(np.mean([e["interval_68"][0] for e in ens.values()]))
            hi = float(np.mean([e["interval_68"][1] for e in ens.values()]))
            inv = lambda v: float(np.exp(np.interp(v, Eok, np.log(Iok))) / isat)   # noqa: E731
            row.update(level=level, c=inv(level), c_interval=[inv(lo), inv(hi)],
                       c_note="provisional: the output was sampled at 220 per cycle (Nyquist H110); the ensemble ends are ok "
                              "and their shots beyond H110 carry less than 0.1 % of the weight")
        else:
            row.update(level=None, c=None, c_note="not determined: the ensemble ends are capped at the Nyquist order H110")
        if atom == "Ar":
            q = S["r7_11"]["Ar"]["qprop_round4"]
            row["qprop_round4"] = q
            row["isat_against_qprop_noble_gas_runs"] = isat / q["I_sat_closed_shell_qprop"] - 1.0
            row["max_abs_P_m1_difference"] = max(abs(p["P_m1_native"] - p["P_m1_qprop"]) for p in q["high_intensity_P_m1"])
        out[atom] = row
    out["merge_c_values"] = {a: S["r7_11"][a]["ensembles"].get("c") for a in ("Ar", "Xe")}
    out["nyquist_order"] = top
    return out


def r7_12(S):
    pair = json.load(open(os.path.join(DATA, "rzt_pairing.json")))
    runs = json.load(open(os.path.join(DATA, "raw", "r7_12_runs.json")))
    shots = [r for r in runs if r["node"] >= 0]
    d = [r["end_rzt"] - r["end_peak_model"] for r in pair["coherent"]]
    return {"coherent": pair["coherent"], "coherent_max_abs_end_difference": max(abs(x) for x in d),
            "coherent_within_one_harmonic": sum(1 for x in d if abs(x) <= 2.0), "coherent_configurations": len(d),
            "bsv": pair["bsv"], "bsv_end_difference": pair["bsv"]["end_rzt"] - pair["bsv"]["end_peak_model"],
            "failed_shots": {"count": 6, "weight_share": 0.174, "cause": "no point of the jet reaches I_min (5e12 W/cm^2)",
                             "zero_yield_factor": 1.0 - 0.174},
            "aliasing_single_atom": pair["aliasing_single_atom"], "envelope_single_atom": pair["envelope_single_atom"],
            "peak_model_grids": pair.get("peak_model_grids"),
            "n_sfa_runs": {"min": min(r["n_sfa_runs"] for r in shots), "median": float(np.median([r["n_sfa_runs"] for r in shots])),
                           "max": max(r["n_sfa_runs"] for r in shots)}, "pts_per_cycle": 160}


def r7_13(S):
    runs = json.load(open(os.path.join(DATA, "raw", "r7_13_runs.json")))
    rows = []
    for a0, r_ in sorted({(r["alpha0"], r["squeezing"]) for r in runs}):
        g = [r for r in runs if r["alpha0"] == a0 and r["squeezing"] == r_]
        ex = next(r for r in g if "exact" in r)
        E = np.asarray(ex["exact"]["re"]) + 1j * np.asarray(ex["exact"]["im"])
        n = len(ex["orders"])
        row = {"alpha0": a0, "squeezing": r_, "n_bar": a0 * a0, "seeds": len(g), "orders": ex["orders"], "abs_exact": np.abs(E).tolist(),
               "driver_relative_change": ex["driver"]["relative_change"]}
        for rep in ("W", "Q"):
            terms = [np.mean([np.asarray(rr[rep]["terms"][k][:n]) + 1j * np.asarray(rr[rep]["terms"][k][n:]) for rr in g], axis=0)
                     for k in range(len(g[0][rep]["terms"]))]
            cum = np.cumsum(terms, axis=0)
            se = np.sqrt(np.sum([np.square(np.hypot(np.asarray(rr[rep]["stat_error"][:n]), np.asarray(rr[rep]["stat_error"][n:]))) for rr in g], axis=0)) / len(g)
            row[rep] = {"relative_deviation_by_order": (np.abs(cum - E) / np.abs(E)).tolist(), "relative_stat_error": (se / np.abs(E)).tolist()}
        rows.append(row)
    trend = S["r7_13"]["trend"]
    big = [r for r in rows if r["alpha0"] == max(rr["alpha0"] for rr in rows) and r["squeezing"] == 0.0][0]
    dev0 = np.asarray(big["W"]["relative_deviation_by_order"][0])
    se0 = np.asarray(big["W"]["relative_stat_error"])
    return {"states": rows, "trend": trend,
            "at_largest_alpha0": {"alpha0": big["alpha0"], "n_bar": big["n_bar"], "orders": big["orders"],
                                  "order0_wigner_deviation": dev0.tolist(), "relative_stat_error": se0.tolist(),
                                  "deviation_over_stat_error": (dev0 / se0).tolist()},
            "max_abs_driver_relative_change": max(abs(r["driver_relative_change"]) for r in rows),
            "median_order0_deviation_by_alpha0": {f"{r['alpha0']:g}|{r['squeezing']:g}": float(np.median(r["W"]["relative_deviation_by_order"][0]))
                                                   for r in rows}}


def r7_14(S):
    """The CEP ensembles at 1600 nm with the exact saturation intensity (raw/r7_14_ensembles.json, recomputed from the
    returned grids by docs/long_runs/2026-10-09_native_tdse3d/extract.py); the merge's values (I_sat interpolated linearly, 2.3 % higher) for comparison."""
    v = S["r7_14"]
    ex = json.load(open(os.path.join(DATA, "raw", "r7_14_ensembles.json")))
    rows = []
    for cep, d in ex["cases"].items():
        for fam, e in d.items():
            m = v["cases"][cep][fam]
            rows.append({"cep": cep, "modes": fam, **e, "merge": {"c": m["c"], "R": m["R"], "level": m["level"]},
                         "round5_c3": v["round5_c3"].get(cep, {}).get(fam) if fam == "K1" else None})
    spread = {}
    for fam in ("K1", "K1.5244", "kern2026"):
        cs = [r["c"] for r in rows if r["modes"] == fam and r["cep"] != "uniform"]
        spread[fam] = max(cs) - min(cs)
    level_spread = {fam: max(r["level"] for r in rows if r["modes"] == fam and r["cep"] != "uniform")
                    - min(r["level"] for r in rows if r["modes"] == fam and r["cep"] != "uniform") for fam in ("K1", "K1.5244", "kern2026")}
    return {"I_sat_cep0": v["I_sat_cep0"], "I_sat_cep0_curve": ex["I_sat"], "I_sat_stored": v["I_sat_stored"], "cases": rows,
            "single_shots": ex.get("single_shots"),
            "c_spread_over_cep": spread, "level_spread_over_cep": level_spread,
            "c_range": [min(r["c"] for r in rows), max(r["c"] for r in rows)], "R_range": [min(r["R"] for r in rows), max(r["R"] for r in rows)]}


def cep1600_ensembles(r14):
    """docs/data/clamp_cep1600_ensembles.json from the native 3D TDSE runs: the experiment-facing CEP ensembles on the
    47-point grid with the current p-shell rates, replacing the experiment-facing clamp runs' on the 24-point grid (the
    SM's Table tab:cep1600ens)."""
    cep = {}
    for r in r14["cases"]:
        fam = {"K1": "K1", "K1.5244": "K1.52", "kern2026": "kern2026"}[r["modes"]]
        cep.setdefault(r["cep"], {})[fam] = {k: r[k] for k in ("ends", "level", "c", "R")}
    return {"source": "the native 3D TDSE runs (docs/long_runs/2026-10-09_native_tdse3d/data): argon, 1600 nm, 13 cycles, ppt_p with f(1, +-1) = 3, "
                      "1800 samples per cycle, the 47 intensities of argon_grid_1600nm.npz; the ensembles of docs/experiment_facing_clamp.py",
            "I_sat": r14["I_sat_cep0_curve"], "I_sat_merge": r14["I_sat_cep0"], "missing": {}, "cep": cep,
            "single_shots": r14.get("single_shots"),
            "replaces": "the experiment-facing clamp runs: the 24-point grid (top 6e14 W/cm^2) and p-shell rates with f(1, +-1) = 3/2"}


def costs():
    rows = [ln.rstrip("\n").split("\t") for ln in open(os.path.join(DATA, "task_costs_round7_measured.tsv"))]
    head, body = rows[0], rows[1:]
    col = {k: i for i, k in enumerate(head)}
    fam = defaultdict(lambda: {"tasks": 0, "est": 0.0, "measured": 0.0})
    r77 = []
    for r in body:
        f = r[col["command"]].split()[2]
        fam[f]["tasks"] += 1
        fam[f]["est"] += float(r[col["est_hours"]])
        fam[f]["measured"] += float(r[col["measured_hours"]])
        if f == "r7_7" and r[col["status"]] == "ok":
            key = r[col["command"]].split("--key ")[1].split()[0]
            r77.append({"key": key, "hours": float(r[col["measured_hours"]]), "estimate": float(r[col["est_hours"]])})
    return {"total_core_h_sacct": 1453, "tasks_measured": len(body), "by_family": dict(fam), "r7_7_runs": r77,
            "r7_7_runtime_note": "the SFA kernel costs (cycles x samples per cycle)^2, and the headroom sets the samples "
                                 "per cycle from N_c of the brightest shot: N_c grows as wavelength^3 at fixed intensity, so the "
                                 "1600 nm points cost about 30 times the 800 nm ones, not the (cycles/8)^2 of the estimate"}


def main():
    S = json.load(open(os.path.join(DATA, "summary_round7.json")))
    import ultrafastq
    mp = maps(S)
    curves = {name: {"I": c["I"].tolist(), "depletion": c["D"].tolist(), "ip": c["ip"], "omega": c["omega"], "n_cycles": c["n_cycles"],
                     "base_model": c["base"], "task": c["task"], "config": c["config"]} for name, c in _curves(S).items()}
    out = {"library": ultrafastq.__version__, "cluster_library": "2.8.2", "returned": "2026-10-09", "maps": mp, "curves": curves,
           "r7_1": r7_1(S, mp), "r7_3": r7_3(S), "r7_4": r7_4(S), "r7_5": r7_5(S), "r7_6": r7_6(S), "r7_7": r7_7(S), "r7_9": r7_9(S),
           "r7_10": r7_10(S), "r7_11": r7_11(S, mp), "r7_12": r7_12(S), "r7_13": r7_13(S), "r7_14": r7_14(S), "costs": costs()}
    out = _round(out)
    json.dump(_round(cep1600_ensembles(out["r7_14"])), open(os.path.join(ROOT, "docs", "data", "clamp_cep1600_ensembles.json"), "w"), indent=1)
    json.dump(out, open(os.path.join(DATA, "derived.json"), "w"), indent=1)
    os.makedirs(os.path.dirname(PACKAGED), exist_ok=True)
    json.dump(out, open(PACKAGED, "w"), separators=(",", ":"))
    print("written", os.path.join(DATA, "derived.json"), "and", PACKAGED)


if __name__ == "__main__":
    main()
