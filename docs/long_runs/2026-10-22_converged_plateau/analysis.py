"""The converged-plateau runs (returned 2026-10-22) with the QRS, SCID and GPU runs (returned 2026-10-14): the numbers
the library and the papers take from them.

Inputs: docs/long_runs/2026-10-22_converged_plateau/data/ (docs/long_runs/2026-10-22_converged_plateau/extract.py: the
operator's merge ``summary_round10_supp.json``, run with library 2.22.0 and reproduced bit for bit from the returned
outputs, the report, the raw extracts of ``raw/``), docs/long_runs/2026-10-14_qrs_scid_gpu/data/
(docs/long_runs/2026-10-14_qrs_scid_gpu/extract.py: the operator's merge ``summary_phase_a.json``, reproduced with
ultrafastq 2.22.0 to 1e-9), docs/long_runs/2026-10-15_bunching_400_samples/data/derived.json (the 400-sample bunching runs' R10-3b), and this
checkout's reproduce.toml. The measures and checks were stated before the runs in
docs/long_runs/2026-10-22_converged_plateau/specification.md and
docs/long_runs/2026-10-14_qrs_scid_gpu/specification.md.

What is re-analysed here:
* S1: the end with R10-3b's measure on the stored axis spectra (it equals the merge's), its status with the library's
  vocabulary (``floor``: no 2.5-decade drop although the grid reaches 1.3 times the law's end; ``capped``: the grid
  does not), the growth to 1.4 I_sat at l_max 300 against the 400-sample bunching runs' at l_max 150;
* S2 and S8: the plateau measures again on the stored axis spectra (they equal the merge's);
* S5: the statistical error of the four seeds (the merge's was NaN: it expected one error per expansion order) and the
  check with it;
* S6: level 2's findings sorted by cause, and the differences it reported weighed with the tolerances of reproduce.toml;
* S7 and the QRS, SCID and GPU runs: the eight configurations of PA-2 and the cell qrs-3d-harmonics; PA-1, PA-3 (with
  S8) and PA-4;
* S3, S4 and stage B of the 400-sample bunching runs: the merge's values;
* the readings of the authors' decisions (``benchmarks.decisions``): S1's end of a fully depleted
  shot by the midpoint between its 5-8 Up median and its floor (``depleted_shot_end = midpoint``), on S1's spectra
  and on the 400-sample bunching runs' R10-3b spectra at 0.35 and 0.7 I_sat; B3's mean level with its standard error
  (``ensemble_level = standard_error``).

Outputs: docs/long_runs/2026-10-22_converged_plateau/data/derived.json and its packaged copy
src/ultrafastq/benchmarks/data/long_runs/2026-10-22_converged_plateau.json, which the checks of these runs
and of the QRS, SCID and GPU runs read (``benchmarks.long_runs``).
"""
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(ROOT, "docs", "long_runs", "2026-10-22_converged_plateau", "data")
RAW = os.path.join(DATA, "raw")
PA = os.path.join(ROOT, "docs", "long_runs", "2026-10-14_qrs_scid_gpu", "data")
PACKAGED = os.path.join(ROOT, "src", "ultrafastq", "benchmarks", "data", "long_runs/2026-10-22_converged_plateau.json")
AU_I = 3.50944758e16
W800 = 0.057
IP_AR, IP_H = 15.7596 / 27.211386, 0.5
LAW = (10.007, 0.538)                                     # E = 10.007 Up + 0.538 Ip (Busuladzic et al. 2006)
SOURCE = ("the converged-plateau runs (Princeton Della; ultrafastq 2.22.0; returned 2026-10-22) and the QRS, SCID and GPU runs "
          "(ultrafastq 2.20.0; returned 2026-10-14)")


def _round(x, n=6):
    if isinstance(x, dict):
        return {k: _round(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, n) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(f"{float(x):.{n}g}") if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _up(intensity, omega=W800):
    return float(intensity) / AU_I / (4 * omega**2)


def _npz(name):
    z = np.load(os.path.join(RAW, f"{name}.npz"), allow_pickle=False)
    return z, json.loads(str(z["__meta__"]))


# -------------------------------------------------------------------------------------------------------------
def _band_end(E, S, up, drop=2.5):
    y = np.log10(np.maximum(S, 1e-300))
    msk = (E >= 5 * up) & (E <= 8 * up)
    med = float(np.median(y[msk]))
    idx = np.nonzero((E > 8 * up) & (y < med - drop))[0]
    above = y[E > 8 * up]
    return (float(E[idx[0]]) if idx.size else float("nan")), med, float(med - above.min()) if above.size else float("nan")


def _midpoint_end(E, y, up):
    """The alternative end of benchmarks.decisions' ``depleted_shot_end`` ("midpoint") on a smoothed log10 spectrum y:
    the last energy above 8 Up where y lies above the midpoint between its 5-8 Up median and its floor, the median over
    the top quarter of the grid or its top 20 Up, whichever is narrower.  Returns (end, median, floor)."""
    med = float(np.median(y[(E >= 5 * up) & (E <= 8 * up)]))
    floor = float(np.median(y[E >= max(0.75 * E[-1], E[-1] - 20.0 * up)]))
    above = np.nonzero((E > 8 * up) & (y > 0.5 * (med + floor)))[0]
    return (float(E[above[-1]]) if above.size else float("nan")), med, floor


def s1_midpoint(runs, r10):
    """S1 read with the midpoint end: S1's spectra at 1.4 and 2.8 I_sat and the 400-sample bunching runs' R10-3b spectra
    at 0.35 and 0.7 I_sat (grids to 122 and 61 Up; its 1.4 and 2.8 I_sat grids, to 31 and 15 Up, are S1's to 31 and 34
    Up); converged in l_max and in the surface within 3 %, the stated tolerance of the surface check."""
    from ultrafastq.numerics.spectra import moving_average
    k = max(int(round(W800 / 0.012)), 1)
    out = {}
    z, meta = _npz("s1")
    for shot in sorted(meta):
        E = np.asarray(z[f"{shot}__energies"], float)
        axis = np.asarray(z[f"{shot}__axis_two_angles"], float).sum(axis=1)
        up = runs[shot]["Up"]
        e, med, fl = _midpoint_end(E, moving_average(np.log10(np.maximum(axis, 1e-300)), k), up)
        out[shot] = {"end": e, "end_over_up": e / up, "median_5_8_Up": med, "floor": fl, "depth_decades": med - fl, "source": "S1"}
    z10 = np.load(os.path.join(ROOT, "docs", "long_runs", "2026-10-15_bunching_400_samples", "data", "raw", "r10_3b.npz"), allow_pickle=False)
    m10 = json.loads(str(z10["__meta__"]))
    for shot in ("f0.35_base_R20", "f0.7_base_R20"):
        E = np.asarray(z10[f"{shot}__energies"], float)
        up = _up(float(m10[shot]["intensity"]))
        e, med, fl = _midpoint_end(E, moving_average(np.log10(np.maximum(np.asarray(z10[f"{shot}__axis"], float), 1e-300)), k), up)
        out[shot] = {"end": e, "end_over_up": e / up, "median_5_8_Up": med, "floor": fl, "depth_decades": med - fl,
                     "source": "the 400-sample bunching runs, R10-3b (l_max 60)"}
    e28 = [out[s]["end"] for s in ("f2.8_l200_R20", "f2.8_l300_R20", "f2.8_l400_R20")]
    ch28 = max(abs(e28[1] / e28[0] - 1), abs(e28[2] / e28[1] - 1)) if all(np.isfinite(e28)) else float("nan")
    s14 = out["f1.4_l300_R30"]["end"] / out["f1.4_l300_R20"]["end"] - 1
    mods = r10["r10_3b"]["models"]["ends"]
    e035 = out["f0.35_base_R20"]["end"]
    return {"runs": out, "end_2p8_found": bool(all(np.isfinite(e28))), "end_2p8": e28[1], "end_2p8_over_up": out["f2.8_l300_R20"]["end_over_up"],
            "change_in_l_max_2p8": ch28, "converged_in_l_max_2p8": bool(np.isfinite(ch28) and ch28 <= 0.03),
            "surface_change_1p4": s14, "surface_converged_1p4": bool(np.isfinite(s14) and abs(s14) <= 0.03),
            "growth_0p35_to_1p4": out["f1.4_l300_R20"]["end"] / e035, "growth_0p35_to_2p8": e28[1] / e035,
            "orbit_growth_0p35_to_1p4": mods["1.4"]["orbit"] / mods["0.35"]["orbit"],
            "orbit_growth_0p35_to_2p8": mods["2.8"]["orbit"] / mods["0.35"]["orbit"],
            "sfa_growth_0p35_to_1p4": mods["1.4"]["sfa"] / mods["0.35"]["sfa"], "sfa_growth_0p35_to_2p8": mods["2.8"]["sfa"] / mods["0.35"]["sfa"]}


def s1(S, r10):
    """Hydrogen's depleted single-shot end at 1.4 and 2.8 I_sat (4.787e14 W/cm^2) with R10-3b's
    measure on the axis spectra smoothed over one photon energy (a moving average shortened at the ends)."""
    from ultrafastq.numerics.spectra import moving_average
    z, meta = _npz("s1")
    k = max(int(round(W800 / 0.012)), 1)
    runs = {}
    for shot, m in sorted(meta.items()):
        E = np.asarray(z[f"{shot}__energies"], float)
        ax2 = np.asarray(z[f"{shot}__axis_two_angles"], float)
        axis = ax2[:, 0] + ax2[:, 1]
        mr = S["s1"]["runs"][shot]
        I = float(mr["intensity"])
        up = _up(I)
        sm = 10 ** moving_average(np.log10(np.maximum(axis, 1e-300)), k)
        e, med, depth = _band_end(E, sm, up)
        law = (LAW[0] * up + LAW[1] * IP_H) / up
        status = "ok" if np.isfinite(e) else ("floor" if E[-1] / up >= 1.3 * law else "capped")
        runs[shot] = {"intensity": I, "Up": up, "l_max": int(m["prop"]["l_max"]), "R": float(m["prop"]["R"]),
                      "grid_top_Up": float(E[-1] / up), "end": e, "end_over_up": e / up, "median_5_8_Up": med,
                      "largest_drop_decades": depth, "status": status, "law_Up": law, "depletion": float(m["prop"]["depletion"]),
                      "ionization": float(m["prop"]["ionization"]), "merge_end": mr["end"],
                      "same_as_the_merge": bool((np.isnan(e) and mr["end"] is None) or (mr["end"] is not None and np.isfinite(e)
                                                                                          and abs(e - mr["end"]) < 1e-9)
                                                or (np.isnan(e) and isinstance(mr["end"], float) and np.isnan(mr["end"])))}
    r = runs
    med = {"l200_to_l300": r["f2.8_l300_R20"]["median_5_8_Up"] - r["f2.8_l200_R20"]["median_5_8_Up"],
           "l300_to_l400": r["f2.8_l400_R20"]["median_5_8_Up"] - r["f2.8_l300_R20"]["median_5_8_Up"]}
    sh = r10["r10_3b"]["shots"]
    e035, e14_150 = sh["f0.35_base_R20"]["end"], sh["f1.4_base_R20"]["end"]
    e14_300 = r["f1.4_l300_R20"]["end"]
    mods = r10["r10_3b"]["models"]
    return {"runs": runs, "midpoint": s1_midpoint(runs, r10), "median_change_decades_in_l_max_2p8": med,
            "converged_in_l_max_2p8": bool(max(abs(v) for v in med.values()) <= 0.01),
            "surface_median_change_decades_1p4": r["f1.4_l300_R30"]["median_5_8_Up"] - r["f1.4_l300_R20"]["median_5_8_Up"],
            "surface_converged_1p4": False if not np.isfinite(r["f1.4_l300_R30"]["end"]) else
            bool(abs(r["f1.4_l300_R30"]["end"] / e14_300 - 1) <= 0.03),
            "median_change_R30_l150_400_samples": sh["f1.4_base_R30"]["median_5_8_Up"] - sh["f1.4_base_R20"]["median_5_8_Up"],
            "end_2p8_status": sorted({r[s]["status"] for s in ("f2.8_l200_R20", "f2.8_l300_R20", "f2.8_l400_R20")}),
            "end_2p8_found": bool(any(np.isfinite(r[s]["end"]) for s in ("f2.8_l200_R20", "f2.8_l300_R20", "f2.8_l400_R20"))),
            "largest_drop_2p8": max(r[s]["largest_drop_decades"] for s in ("f2.8_l200_R20", "f2.8_l300_R20", "f2.8_l400_R20")),
            "end_1p4": {"l_max_150_400_samples": e14_150, "l_max_300": e14_300, "change": e14_300 / e14_150 - 1},
            "growth_0p35_to_1p4": {"l_max_150_400_samples": e14_150 / e035, "l_max_300": e14_300 / e035,
                                   "orbit": r10["r10_3b"]["growth_orbit_0p35_to_1p4"], "sfa": r10["r10_3b"]["growth_sfa_0p35_to_1p4"],
                                   "end_0p35": e035},
            "models": mods, "merge": {k: S["s1"][k] for k in ("check_converged",) if k in S["s1"]},
            "reading": ("at 2.8 I_sat the fully depleted shot (ground state 3e-4) has no end: its axis spectrum stays within "
                        "1.84 decades of its 5-8 Up plateau up to 34 Up, 3.4 times the law's end (a floor, as the fully depleted "
                        "shots of the headroom and replica runs); at 1.4 I_sat the end moves from 17.30 to 26.66 a.u. between l_max 150 and 300 and the "
                        "surface at 30 a.u. raises the plateau by 0.64 decades at both l_max: the 1.4 I_sat end is not converged")}


# -------------------------------------------------------------------------------------------------------------
def s2(S):
    """Argon's photoelectron plateau end (the break point of ``sfa_photoelectrons.plateau_end``) on the corrected grids,
    against the law and the SFA."""
    from ultrafastq.semiclassical.sfa_photoelectrons import classical_cutoffs, plateau_end
    z, meta = _npz("s2")
    runs = {}
    keys = sorted({s.rsplit("_", 2)[0] + "|" + s.rsplit("_", 1)[1] for s in meta})
    for key in keys:
        x, vary = key.split("|")
        k0, k1 = f"{x}_m0_{vary}", f"{x}_m1_{vary}"
        E = np.asarray(z[f"{k0}__energies"], float)
        a0, a1 = np.asarray(z[f"{k0}__axis"], float), np.asarray(z[f"{k1}__axis"], float)
        axis = (a0[:, 0] + 2 * a1[:, 0]) + (a0[:, 1] + 2 * a1[:, 1])
        I = float(meta[k0]["intensity"])
        Up = _up(I)
        T = 2 * np.pi / W800
        t = np.linspace(0, 8 * T, 2401)
        F = np.sqrt(I / AU_I) * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(W800 * t)
        ce = classical_cutoffs(F, t, omega=W800)["rescattered_end"]
        pe = plateau_end(E, axis, W800, (0.5 * ce, 1.4 * ce))
        lo, band = E <= 2 * Up, (E >= 4 * Up) & (E <= 8 * Up)
        law = (LAW[0] * Up + LAW[1] * IP_AR) / Up
        mr = S["s2"]["runs"][f"{x}_{vary}"]
        runs[f"{x}_{vary}"] = {"x": float(x[1:]), "vary": vary, "intensity": I, "Up": Up, "plateau_end_Up": pe / Up, "law_Up": law,
                               "deviation_from_law": pe / Up / law - 1, "plateau_over_direct_4_8": float(axis[band].sum() / axis[lo].sum()),
                               "r_abs": float(meta[k0]["r_abs"]), "surface": float(meta[k0]["surface"]),
                               "excursion": float(meta[k0]["excursion"]), "yield": float(meta[k0]["yield_"]) + 2 * float(meta[k1]["yield_"]),
                               "same_as_the_merge": bool(abs(pe / Up - mr["plateau_end_Up"]) < 1e-9
                                                         and abs(float(axis[band].sum() / axis[lo].sum()) / mr["plateau_over_direct_4_8"] - 1) < 1e-9)}
    base = {v["x"]: v for v in runs.values() if v["vary"] == "base"}
    sfa = S["s2"]["against_the_sfa"]
    rows = {}
    for x, b in sorted(base.items()):
        part = [v for v in runs.values() if v["x"] == x and v["vary"] != "base"]
        rows[f"{x:g}"] = {"plateau_end_Up": b["plateau_end_Up"], "law_Up": b["law_Up"], "deviation_from_law": b["deviation_from_law"],
                          "sfa_end_Up": sfa[f"x{x:g}"]["sfa_end_Up"], "deviation_from_sfa": sfa[f"x{x:g}"]["deviation"],
                          "partner_end_change_max": max(abs(p["plateau_end_Up"] / b["plateau_end_Up"] - 1) for p in part),
                          "partner_height_change_max": max(abs(p["plateau_over_direct_4_8"] / b["plateau_over_direct_4_8"] - 1) for p in part),
                          "absorber_beyond_surface_over_excursion": (b["r_abs"] - b["surface"]) / b["excursion"],
                          "base_end_Up_400_samples": (S["s2"]["round10"].get(f"x{x:g}_base") or {}).get("plateau_end_Up")}
    return {"runs": runs, "rows": rows, "tolerance": 0.06,
            "within_6pct_of_the_law_at": sorted(k for k, v in rows.items() if abs(v["deviation_from_law"]) <= 0.06),
            "outside_6pct_of_the_law_at": sorted(k for k, v in rows.items() if abs(v["deviation_from_law"]) > 0.06),
            "within_6pct_of_the_sfa_at": sorted(k for k, v in rows.items() if abs(v["deviation_from_sfa"]) <= 0.06),
            "converged": bool(all(v["partner_end_change_max"] <= 0.03 and v["partner_height_change_max"] <= 0.2 for v in rows.values())),
            "yields_at_most_one": bool(all(v["yield"] <= 1.0 for v in runs.values())),
            "all_same_as_the_merge": bool(all(v["same_as_the_merge"] for v in runs.values())),
            "plateau_rescore": plateau_rescore(runs),
            "merge": {k: S["s2"][k] for k in ("check_plateau_end_within_6pct", "check_sfa_within_6pct", "check_converged",
                                              "check_yields_at_most_one")}}


def plateau_rescore(runs):
    """The photoelectron and bunching runs' plateau heights (the yield at 4-8 Up over the yield below 2 Up along the
    axis) with S2's converged 3D runs in place of the photoelectron and bunching runs': 3D over the first-Born SFA (the
    Yukawa core and the Tong-Lin potential, the SFA's heights as the photoelectron and bunching runs computed them) and
    over the QRS-corrected SFA (the factors of the QRS, SCID and GPU runs). The cells sfa-3d-photoelectron-plateau and
    qrs-3d-photoelectron-plateau read it."""
    pkg = os.path.join(ROOT, "src", "ultrafastq", "benchmarks", "data")
    r8 = json.load(open(os.path.join(pkg, "long_runs/2026-10-10_bunching_photoelectrons.json")))["r8_2"]
    qa = json.load(open(os.path.join(pkg, "engine_cells_sfa.json")))["qrs"]["plateau_rescore"]
    out = {}
    for x in ("0.35", "0.5", "0.7"):
        k8 = f"x{x}_length_dt1"
        h8 = float(r8["runs"][k8]["plateau_over_direct_4_8"])
        h = float(runs[f"x{x}_base"]["plateau_over_direct_4_8"])
        tl = h8 / float(r8["plateau_height_3d_over_sfa_tonglin"][k8])
        yk = h8 / float(r8["plateau_height_3d_over_sfa_yukawa"][k8])
        f = float(qa[k8]["factor"])
        out[f"x{x}"] = {"height_3d": h, "height_3d_photoelectron_runs": h8, "s2_over_photoelectron_runs": h / h8, "sfa_tonglin": tl, "sfa_yukawa": yk,
                        "qrs_factor": f, "ratio_3d_over_sfa_tonglin": h / tl, "ratio_3d_over_sfa_yukawa": h / yk,
                        "ratio_3d_over_qrs": h / (tl * f), "photoelectron_runs_ratio_3d_over_sfa_tonglin": h8 / tl,
                        "photoelectron_runs_ratio_3d_over_sfa_yukawa": h8 / yk, "photoelectron_runs_ratio_3d_over_qrs": h8 / (tl * f)}
    return out


# -------------------------------------------------------------------------------------------------------
def s3(S):
    s = S["s3"]
    return {k: s[k] for k in ("replica", "I_sat_3d", "level", "c", "level_replica1", "c_replica1", "level_spread",
                              "check_certified", "check_c_in_the_band")} | {
        "ensembles": {x: {k: e[k] for k in ("shots", "end", "status", "end_16_84", "ess") if k in e} | {
            "status_counts": {kk: e.get(kk) for kk in ("n_ok", "n_floor", "n_undefined") if kk in e}}
            for x, e in s["ensembles"].items()}}


def s4(S):
    s = S["s4"]
    return {"tdse1d": s["tdse1d"], "long": s["long"], "check_tdse1d_c_within_0p1_of_the_derived": s["check_tdse1d_c_within_0p1_of_the_derived"]}


# -------------------------------------------------------------------------------------------------------------
def s5(S):
    """The expansion route at the field of alpha0 = 14 with 400 and 784 driver photons: the relative deviation of the
    order-2 Wigner route by order, with the statistical error of the four seeds (the mean of their errors over sqrt(4),
    each the error of the final order, real and imaginary parts), and the check stated before the runs."""
    runs = json.load(open(os.path.join(RAW, "s5.json")))
    by: dict = {}
    for name, r in runs.items():
        by.setdefault(float(r["alpha0"]), []).append(r)
    states = []
    for a0, ch in sorted(by.items()):
        ex_d = next(c["exact"] for c in ch if "exact" in c)
        ex = np.asarray(ex_d["re"]) + 1j * np.asarray(ex_d["im"])
        row = {"alpha0": a0, "n_bar": a0**2, "seeds": len(ch), "orders": ch[0]["orders"],
               "driver": next((c["driver"] for c in ch if "driver" in c), None)}
        for rep in ("W", "Q"):
            T = np.mean([np.asarray(c[rep]["terms"]) for c in ch], axis=0)
            nq = T.shape[1] // 2
            amp = T.sum(axis=0)[:nq] + 1j * T.sum(axis=0)[nq:]
            err = np.mean([np.asarray(c[rep]["stat_error"]) for c in ch], axis=0) / np.sqrt(len(ch))
            per = np.array([np.asarray(c[rep]["terms"]).sum(axis=0) for c in ch])
            spread = np.std(per[:, :nq] + 1j * per[:, nq:], axis=0, ddof=1) / np.sqrt(len(ch))
            row[rep] = {"relative_deviation": (np.abs(amp - ex) / np.abs(ex)).tolist(),
                        "relative_stat_error": (np.hypot(err[:nq], err[nq:]) / np.abs(ex)).tolist(),
                        "relative_seed_spread": (spread / np.abs(ex)).tolist()}
        row["exact_abs"] = np.abs(ex).tolist()
        states.append(row)
    big = next(s for s in states if s["alpha0"] == 28.0)
    d14 = np.asarray(S["s5"]["alpha0_14_round9"]["W"]["last"], float)
    d28 = np.asarray(big["W"]["relative_deviation"], float)
    s28 = np.asarray(big["W"]["relative_stat_error"], float)
    ok = d28 <= d14 + 2 * s28
    dr = [s["driver"] for s in states if s["driver"]]
    return {"states": states, "alpha0_14_round9": S["s5"]["alpha0_14_round9"], "orders": big["orders"],
            "deviation_196": d14.tolist(), "deviation_784": d28.tolist(), "stat_error_784": s28.tolist(),
            "not_larger_at_784_by_order": ok.tolist(), "check_not_larger_at_784_photons": bool(np.all(ok)),
            "check_h3_h5_within_10pct": bool(np.all(d28[:2] <= 0.10)),
            "driver_relative_change_max": max(abs(float(d.get("relative_change", 0.0))) for d in dr) if dr else None,
            "merge": {"check_not_larger_at_784_photons": S["s5"]["check_not_larger_at_784_photons"],
                      "stat_error_28": S["s5"]["deviation_14_vs_28"]["stat_error_28"]}}


# -------------------------------------------------------------------------------------------------------------
#: the causes of level 2's findings on the cluster, by rule: the order of the manifest (a rule read another's outputs
#: while their rerun had removed them), values that measure the run (timings, counts, flags, the control's own CPU
#: difference), round-off of the platform, adaptive decisions and ends that the round-off moves across their threshold,
#: and a rule that read such an output of another (cascade). clamp_focusing, focused_end_measures and clamp_universality
#: reproduce their stored values on the workstation
CAUSES = {
    "validation_suite": "order", "bunching_photoelectrons_analysis": "order", "engines_qrs_molecular": "order", "engines_orbits": "order",
    "engine_numbers_sfa": "order", "certificates": "threshold", "theory_core_numbers": "run", "focused_end_measures": "cascade",
    "clamp_focusing": "threshold", "clamp_universality": "threshold", "sfa_electron_clamp": "round-off", "native_tdse3d_argon_grids": "run",
    "headroom_replicas_analysis": "run", "native_tdse3d_analysis": "cascade", "engines_source3d": "round-off", "engines_manybody": "round-off",
    "engines_response_table": "round-off", "engines_sources_protocol": "round-off", "positive_p_gauge": "round-off",
    "quantum_xuv": "run", "autodiff_reference": "needs jax", "tdse3d_methods": "needs jax"}


def s6(cmds):
    """Containers, level 2 and the workflows on the cluster."""
    from pathlib import Path

    from ultrafastq.reproduce import _same_number, current_rule_name, load_manifest
    L2 = cmds["level2/level2_supp.json"]
    man = {r["name"]: r for r in load_manifest(Path(ROOT))["rules"]}
    rules, counts = {}, {}
    for k, v in L2["steps"].items():
        if not k.startswith("rule "):
            continue
        n = current_rule_name(k[5:])                   # the report's name, the rule's current name
        st = v.get("status")
        counts[st] = counts.get(st, 0) + 1
        if st == "reproduced":
            continue
        diffs = []
        for f, c in (v.get("outputs") or {}).items():
            if c.get("status") in ("differs", "not written"):
                for d in c.get("diffs", []):
                    diffs.append([f] + list(d))
        r = man.get(n, {})
        ign = set(r.get("ignore", ()))
        within = []
        for f, path, old, new, rel in diffs:
            keys = set(str(path).strip("/").split("/"))
            if keys & ign:
                within.append(True)
            elif old == "values" and isinstance(rel, (int, float)):           # an array of an .npz: its largest difference
                within.append(bool(rel <= r.get("rtol", 1e-6)))
            elif isinstance(old, (int, float)) and isinstance(new, (int, float)) and not isinstance(old, bool):
                within.append(bool(_same_number(old, new, r.get("rtol", 1e-6), r.get("atol", 1e-12))[0]))
            else:
                within.append(False)
        rules[n] = {"status": st, "cause": CAUSES.get(n, "unclassified"), "reported_differences": len(diffs),
                    "within_the_tolerances": sum(within),
                    "missing_order": [current_rule_name(m) for m in v.get("inputs_from_rules", [])
                                      if current_rule_name(m) not in r.get("after", [])]}
    paper = L2["steps"].get("paper on the recomputed results", {})
    traj = cmds.get("traj_supp/M4_adk_x0.35_n384_s0.json", {})
    smoke = cmds.get("apptainer_smoke_records.stderr", [])
    return {"level2": {"steps": int(sum(counts.values())), "by_status": counts, "rules": rules,
                       "by_cause": {c: sorted(n for n, v in rules.items() if v["cause"] == c) for c in sorted({v["cause"] for v in rules.values()})},
                       "order_missing_in_the_manifest": sorted(n for n, v in rules.items() if v["missing_order"]),
                       "paper_failed_without_pytest": any("produced no count" in p for p in paper.get("problems", [])),
                       "cpus": L2.get("cpus"), "jobs": L2.get("jobs"), "library": L2.get("library_version")},
            "container": {"version_printed": (cmds.get("apptainer_version.txt") or "").strip(),
                          "smoke_import_error": any("_aniso_numba" in line for line in smoke),
                          "image_sha256": (cmds.get("ultrafastq_sif.sha256") or "").split()[0] if cmds.get("ultrafastq_sif.sha256") else None},
            "workflows": {"clamp_scan_accepted": "H_800_8c_M1_adk.accepted.json" in " ".join(cmds) and
                          bool(cmds.get("clamp_supp/H_800_8c_M1_adk.accepted.json", {}).get("accepted")),
                          "trajectory_run": {"end": traj.get("end"), "ionization": traj.get("ionization")},
                          "trajectory_level_reference": {"end": 65.47176724137931, "ionization": 0.17521383059012108,
                                                          "library": "2.4.37 (the trajectory-level runs of 2026-09-26)"},
                          "trajectory_local_releases": {"2.15.0": 68.97025862068966, "2.17.0": 68.97025862068966,
                                                        "2.21.0": 68.97025862068966, "2.22.0": 68.97025862068966},
                          "trajectory_reading": ("the cluster's run equals this workstation's for every release from "
                                                 "2.15.0 on, bit for bit; the trajectory-level runs' stored run predates them: the "
                                                 "accept step compares with it value for value, so the stored scan must be "
                                                 "rerun with the workflow and ingested")}}


# ------------------------------------------------------------------- S7 and the QRS, SCID and GPU runs (PA-1..4)
def qrs_scid_gpu(S, P):
    """PA-1..PA-4 as decided after the supplement: PA-2's eight configurations (the six usable ones of the QRS, SCID and
    GPU runs and S7's two), PA-3 on the converged grids, PA-1 and PA-4 as returned."""
    pa2 = P["pa2"]
    s7 = S["s7"]["configurations"]
    rows = {}
    for k, v in pa2.items():
        n = s7.get(k)
        src = n if n is not None else v
        rows[k] = {"n_c": src["n_c"], "rms_db_qrs": src["rms_db_qrs"], "rms_db_sfa": src["rms_db_sfa"],
                   "phase_rms_qrs": src["phase_rms_qrs"], "qprop_rms_db": src["qprop_rms_db"], "usable": bool(src["usable"]),
                   "partner_lmax_rms_db": src.get("partner_lmax_rms_db"), "partner_dt_rms_db": src.get("partner_dt_rms_db"),
                   "decided_in": "S7" if n is not None else "PA-2", "orders": src["orders"],
                   "differences_db_qrs": src["differences_db_qrs"]}
        if n is not None:
            rows[k]["phase_a"] = n.get("phase_a")
            rows[k]["qprop_l_max"] = n.get("qprop_l_max")
    usable = {k: v["rms_db_qrs"] for k, v in rows.items() if v["usable"]}
    # diagnostics of the analysis of PA-2: without the first two orders above threshold, and without the tilt
    diag = {}
    for k, v in rows.items():
        o = np.asarray(v["orders"], float)
        d = np.asarray(v["differences_db_qrs"], float)
        rest = d[2:]
        orr = o[2:]
        a, b = np.polyfit(orr, rest, 1)
        diag[k] = {"first_two_db": d[:2].tolist(), "rms_without_first_two": float(np.sqrt(np.mean((rest - rest.mean()) ** 2))),
                   "tilt_db_per_10_orders": float(10 * a),
                   "rms_without_first_two_and_tilt": float(np.sqrt(np.mean((rest - (a * orr + b)) ** 2)))}
    s8 = S["s8"]
    pa3 = {x: {"cut20_over_qrs": v["cut20"]["over_qrs"], "cut40_over_qrs": v["cut40"]["over_qrs"], "full_over_qrs": v["cutnone"]["over_qrs"],
               "cut10_over_qrs": v["cut10"]["over_qrs"], "qrs_factor": v["qrs_factor"], "sfa_plateau_over_direct": v["sfa_plateau_over_direct"],
               "full_over_cut40": v["full_over_cut40"], "full_over_cut20": v["full_over_cut20"], "full_over_cut10": v["full_over_cut10"],
               "cut20_over_qrs_scid_gpu": v["cut20"].get("over_phase_a"), "qrs_scid_gpu_cut20_over_qrs": P["pa3"][x]["cut20"]["over_qrs"],
               "qrs_scid_gpu_full_over_cut20": P["pa3"][x]["full_over_cut20"]}
           for x, v in s8["intensities"].items()}
    return {"pa1": _pa1(P), "pa4_convergence": _pa4_convergence(),
            "pa2": {"rows": rows, "usable": usable, "n_usable": len(usable), "worst_db": max(usable.values()),
                    "best_db": min(usable.values()), "tolerance_db": 3.0, "status": "inconsistent" if max(usable.values()) > 3.0 else "consistent",
                    "diagnostics": diag, "cooper": {"Ar1600_8.00e+13": {"3d_over_sfa": s7["Ar1600_8.00e+13"].get("cooper_order_3d_over_sfa"),
                                                                        "qrs": s7["Ar1600_8.00e+13"].get("cooper_order_qrs")}},
                    "merge_cell": S["s7"]["cell"]["qrs-3d-harmonics"]},
            "pa3": {"rows": pa3, "cell": s8["cell"]["qrs-3d-photoelectron-plateau-coulomb"], "convergence_R80": s8.get("convergence_R80"),
                    "cut10": s8.get("cut10"), "yields_at_most_one": s8.get("check_yields_at_most_one"),
                    "qrs_scid_gpu_cell": P["cells"]["qrs-3d-photoelectron-plateau-coulomb"]},
            "pa4": P["pa4"], "cells": {"scid-3d-live": P["cells"]["scid-3d-live"]}}


def _pa1(P):
    """The harness on the GPU against the node's CPU: on the MIG slice of the first job and on the full A100 that the
    operator ran again (--constraint=gpu80); the speed-ups at the largest size of the two JAX engines."""
    h = json.load(open(os.path.join(PA, "raw", "pa1.json")))
    out = {}
    for tag, d in (("mig", "pa1"), ("full_a100", "pa1_fullgpu")):
        g, c = h[f"{d}/engine_harness_gpu.json"]["engines"], h[f"{d}/engine_harness_gpunode_cpu.json"]["engines"]
        out[tag] = {"device": h[f"{d}/agreement.json"].get("device_kind"),
                    "krylov_relative_difference": h[f"{d}/agreement.json"]["krylov_relative_difference"],
                    "batch_relative_difference": h[f"{d}/agreement.json"]["batch_relative_difference"],
                    "speedup": {e: c[e]["seconds"][-1] / g[e]["seconds"][-1] for e in ("krylov_fixed_jax", "tdse3d_batch_jax")},
                    "seconds_gpu": {e: g[e]["seconds"][-1] for e in ("krylov_fixed_jax", "tdse3d_batch_jax")},
                    "seconds_cpu": {e: c[e]["seconds"][-1] for e in ("krylov_fixed_jax", "tdse3d_batch_jax")},
                    "sizes": {e: g[e]["sizes"][-1] for e in ("krylov_fixed_jax", "tdse3d_batch_jax")}}
    out["checks"] = P["pa1"]["checks"]
    out["limits"] = {"krylov": 1e-10, "batch": 1e-9}
    return out


def _pa4_convergence():
    """SCID-TDSE's partners at 2.5e14 W/cm^2 (dt/2 and l_max 150 against the base's l_max 100): the largest relative
    differences of the accelerations and dipoles and of the ground population."""
    z = np.load(os.path.join(PA, "raw", "pa4.npz"), allow_pickle=False)
    meta = json.loads(str(z["__meta__"]))
    base = "pa4_scid/2.50e+14"
    out = {}
    for tag, key in (("dt_half", "pa4_scid_conv/2.50e+14_dt0.0025"), ("l_max_150", "pa4_scid_conv/2.50e+14_lmax150")):
        a0, a1 = np.asarray(z[f"{base}__a"], float), np.asarray(z[f"{key}__a"], float)
        d0, d1 = np.asarray(z[f"{base}__d"], float), np.asarray(z[f"{key}__d"], float)
        n = min(a0.size, a1.size)
        p0, p1 = meta[base]["meta_json"]["P_ground"], meta[key]["meta_json"]["P_ground"]
        out[tag] = {"acceleration_max_rel": float(np.max(np.abs(a1[:n] - a0[:n])) / np.max(np.abs(a0[:n]))),
                    "dipole_max_rel": float(np.max(np.abs(d1[:n] - d0[:n])) / np.max(np.abs(d0[:n]))),
                    "P_ground_rel": abs(p1 / p0 - 1), "l_max": meta[key]["meta_json"]["grid"]["l_max"],
                    "wall_s": meta[key]["meta_json"].get("wall_s"), "base_wall_s": meta[base]["meta_json"].get("wall_s")}
    return out


def s8_check():
    """S8's plateau measure again on the stored axis spectra, against the merge's."""
    z, meta = _npz("s8")
    S = json.load(open(os.path.join(DATA, "summary_round10_supp.json")))["s8"]["intensities"]
    worst = 0.0
    for x, v in S.items():
        for cut in ("cut40", "cut20", "cut10"):
            k0, k1 = f"{x}_{cut}_m0_base", f"{x}_{cut}_m1_base"
            if k0 not in meta:
                continue
            E = np.asarray(z[f"{k0}__energies"], float)
            a0, a1 = np.asarray(z[f"{k0}__axis"], float), np.asarray(z[f"{k1}__axis"], float)
            axis = (a0[:, 0] + 2 * a1[:, 0]) + (a0[:, 1] + 2 * a1[:, 1])
            Up = float(meta[k0].get("Up") or _up(meta[k0]["intensity"]))
            lo, band = E <= 2 * Up, (E >= 4 * Up) & (E <= 8 * Up)
            m = float(axis[band].sum() / axis[lo].sum())
            worst = max(worst, abs(m / v[cut]["plateau_over_direct_4_8"] - 1))
    return worst


# ---------------------------------------------------------------------------------------------------------- stage B
def stage_b(S):
    b3, b4 = S["stage_b"]["b3"], S["stage_b"]["b4"]
    c = np.asarray(b3["c_all"], float)
    med = float(np.median(c))
    pairs = {k: {kk: v.get(kk) for kk in ("I", "end", "end_status", "base_end", "base_status", "end_change", "certified")}
             for k, v in b4.items()}
    lev = np.asarray(b3["levels_all"], float)
    se = float(np.std(lev, ddof=1) / np.sqrt(lev.size))
    return {"b3": {"shots": b3["shots"], "levels": b3["levels_all"], "level_spread": b3["level_spread_all"], "c": b3["c_all"],
                   "c_median": med, "c_max_abs_from_median": float(np.max(np.abs(c - med))), "certified": b3["check_certified"],
                   "replicas": len(b3["levels_all"]), "level_mean": float(lev.mean()), "level_standard_error": se,
                   "certified_by_standard_error": bool(se <= 1.0)},
            "b4": {"pairs": pairs, "certified": sorted(k for k, v in pairs.items() if v["certified"] is True),
                   "not_certified": sorted(k for k, v in pairs.items() if v["certified"] is False),
                   "undecided": sorted(k for k, v in pairs.items() if v["certified"] is None)}}


def main():
    import ultrafastq
    p = os.path.join(DATA, "summary_round10_supp.json")
    S = json.load(open(p))
    P = json.load(open(os.path.join(PA, "summary_phase_a.json")))
    r10 = json.load(open(os.path.join(ROOT, "docs", "long_runs", "2026-10-15_bunching_400_samples", "data", "derived.json")))
    cmds = json.load(open(os.path.join(RAW, "commands.json")))
    out = {"source": SOURCE, "library": ultrafastq.__version__,
           "summary_sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(),
           "qrs_scid_gpu_summary_sha256": hashlib.sha256(open(os.path.join(PA, "summary_phase_a.json"), "rb").read()).hexdigest(),
           "s1": s1(S, r10), "s2": s2(S), "s3": s3(S), "s4": s4(S), "s5": s5(S), "s6": s6(cmds), "qrs_scid_gpu": qrs_scid_gpu(S, P),
           "s8_remeasured_max_rel": s8_check(), "stage_b": stage_b(S),
           "core_hours": 796.1, "core_hours_qrs_scid_gpu": 187.5, "tasks": 291, "tasks_failed": 0}
    out = _round(out)
    json.dump(out, open(os.path.join(DATA, "derived.json"), "w"), indent=1)
    json.dump(out, open(PACKAGED, "w"), separators=(",", ":"))
    print("written", os.path.join(DATA, "derived.json"), "and", PACKAGED)


if __name__ == "__main__":
    main()
