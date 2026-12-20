"""The 400-sample bunching runs (the first delivery, returned 2026-10-15): the numbers the library and the papers take
from it.

Inputs (docs/long_runs/2026-10-15_bunching_400_samples/data/): the operator's merge ``summary_round10.json`` (stage A;
its measures and checks were stated in docs/long_runs/2026-10-15_bunching_400_samples/specification.md before the runs),
the report, ``ops_r10_3b_axis.json`` and ``stage_b_report.json``, the raw extracts of ``raw/``
(docs/long_runs/2026-10-15_bunching_400_samples/extract.py); docs/long_runs/2026-10-15_bunching_400_samples/data/local/
(docs/long_runs/2026-10-15_bunching_400_samples/local.py: the SFA of R10-2's pulses); the
registered prediction 877f0f4a (benchmarks/data/predictions).

What is re-analysed here:
* R10-1: the merge's g2 of the three models (rebuilt from the returned amplitudes on the design of the photoelectron
  and bunching runs) with the checks it states; the harmonic-statistics answer in 3D;
* R10-2: the plateau end with the break-point measure (``sfa_photoelectrons.plateau_end``) on the axis spectra rebuilt from the returned angular spectra,
  against the cutoff law and against the SFA of the same pulses with depletion (the depleted ground state moves the
  rescattering to the rising edge: at 0.7 and 0.8 I_sat the law of the peak intensity overstates the end);
* R10-3b: the end with the merge's measure (2.5 decades below the 5-8 Up median of the shot's own backscattering
  plateau, the first energy above 8 Up) on the axis spectra smoothed by a moving average shortened at the ends (the
  merge's zero-padded average raised the top of the grid), and the depth the grid reaches;
* R10-5, R10-6: the merge's values; R10-6 scores prediction 877f0f4a.

Outputs: docs/long_runs/2026-10-15_bunching_400_samples/data/derived.json and its packaged copy src/ultrafastq/benchmarks/data/long_runs/2026-10-15_bunching_400_samples.json,
which the checks of these runs read (``benchmarks.long_runs``).
"""
import hashlib
import json
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(ROOT, "docs", "long_runs", "2026-10-15_bunching_400_samples", "data")
RAW = os.path.join(DATA, "raw")
LOCAL = os.path.join(DATA, "local")
PACKAGED = os.path.join(ROOT, "src", "ultrafastq", "benchmarks", "data", "long_runs/2026-10-15_bunching_400_samples.json")
AU_I = 3.50944758e16
W800, W780 = 0.057, 45.5634 / 780.0
IP_AR = 15.7596 / 27.211386
ISAT_AR = 4.2503550e14
LAW = (10.007, 0.538)                                     # E = 10.007 Up + 0.538 Ip (Busuladzic et al. 2006)
SOURCE = "the 400-sample bunching runs, first delivery (Princeton Della; ultrafastq 2.16.0; 2026-10-15)"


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


def _sin2(intensity, omega=W800, cycles=8.0, ppc=300):
    T = 2 * np.pi / omega
    t = np.linspace(0, cycles * T, int(cycles * ppc) + 1)
    return t, np.sqrt(intensity / AU_I) * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(omega * t)


def _npz(name):
    z = np.load(os.path.join(RAW, f"{name}.npz"), allow_pickle=False)
    return z, json.loads(str(z["__meta__"]))


# ------------------------------------------------------------------------------------------------------------
def r10_1(S):
    """The 3D part of the harmonic-statistics question at the headroom: g2 by order in the three models on the 16 driver
    samples of the photoelectron and bunching runs, the IC checks (|log10 g2 difference| <= 0.62 against 3D, stated),
    their 120-sample 3D g2 against the bootstrap interval of these runs, and the answer in 3D (the largest g2 at H9-H25
    against the undepleted SFA's 22.7)."""
    s = S["r10_1"]
    orders = [int(o) for o in s["tdse3d"]["orders"]]
    g = {m: np.asarray(s[m]["g2"], float) for m in ("tdse3d", "tdse1d", "sfa")}
    lo, hi = np.asarray(s["tdse3d"]["g2_lo"], float), np.asarray(s["tdse3d"]["g2_hi"], float)
    tol = 0.6238725
    d_sfa = np.log10(g["sfa"]) - np.log10(g["tdse3d"])
    d_1d = np.log10(g["tdse1d"]) - np.log10(g["tdse3d"])
    o = np.asarray(orders)
    return {"mean_intensity": float(s["mean_intensity"]), "n_samples": int(s["n_samples"]), "orders": orders,
            "g2": {m: v.tolist() for m, v in g.items()}, "g2_3d_interval": [lo.tolist(), hi.tolist()], "tolerance": tol,
            "log10_sfa_minus_3d": d_sfa.tolist(), "log10_1d_minus_3d": d_1d.tolist(),
            "tdse1d_within": bool(np.all(np.abs(d_1d) <= tol)), "sfa_within": bool(np.all(np.abs(d_sfa) <= tol)),
            "sfa_outside_orders": [int(q) for q, d in zip(orders, d_sfa) if abs(d) > tol],
            "max_abs_1d": float(np.max(np.abs(d_1d))), "max_abs_sfa": float(np.max(np.abs(d_sfa))),
            "photoelectron_runs_inside_interval": bool(all(s["round8_inside_round10_interval"])),
            "round8_minus_round10_log10_g2": s["round8_minus_round10_log10_g2"],
            "no_squeezing": bool(s["check_no_squeezing"]), "high_orders_3d_g2_max": float(np.max(g["tdse3d"][o >= 9])),
            "high_orders_3d_g2_argmax": int(o[o >= 9][np.argmax(g["tdse3d"][o >= 9])]), "undepleted_sfa_g2_min": 22.70411,
            "pts_per_cycle_3d": s["pts_per_cycle_3d"], "points_sha256": s["points_sha256"]}


# ------------------------------------------------------------------------------------------------------------
def r10_2(S):
    """Argon photoelectrons in 3D to 16 Up (0.35-0.8 x 4.25e14 W/cm^2, closed shell m = 0 + 2 x |m| = 1, with l_max x 1.5
    and R = 80 partners at 0.5 and 0.7): the plateau end on the axis (the two extreme angles of the returned grid)
    against the law and against the SFA of the same pulses with the p-shell depletion (Yukawa and Tong-Lin cores)."""
    from ultrafastq.semiclassical.sfa_photoelectrons import classical_cutoffs, plateau_end
    z, meta = _npz("r10_2")
    loc = np.load(os.path.join(LOCAL, "r10_2_sfa.npz")) if os.path.exists(os.path.join(LOCAL, "r10_2_sfa.npz")) else None
    runs = {}
    keys = sorted({s.rsplit("_", 2)[0] + "|" + s.rsplit("_", 1)[1] for s in meta})
    for key in keys:
        x, vary = key.split("|")
        k0, k1 = f"{x}_m0_{vary}", f"{x}_m1_{vary}"
        if k0 not in meta or k1 not in meta:
            continue
        E = np.asarray(z[f"{k0}__energies"], float)
        ct = np.asarray(z[f"{k0}__cos_theta"], float)
        Sx = 10.0 ** z[f"{k0}__log10_dPdEdOmega"].astype(float) + 2 * 10.0 ** z[f"{k1}__log10_dPdEdOmega"].astype(float)
        axis = Sx[:, int(np.argmax(ct))] + Sx[:, int(np.argmin(ct))]
        I = float(meta[k0]["intensity"])
        Up = _up(I)
        t, F = _sin2(I)
        ce = classical_cutoffs(F, t, omega=W800)["rescattered_end"]
        win = (0.5 * ce, min(1.4 * ce, E[-1]))
        pe = plateau_end(E, axis, W800, win)
        lo, band = E <= 2 * Up, (E >= 4 * Up) & (E <= 8 * Up)
        law = (LAW[0] * Up + LAW[1] * IP_AR) / Up
        row = {"x": float(x[1:]), "vary": vary, "intensity": I, "Up": Up, "grid_top_Up": float(E[-1] / Up), "classical_end_Up": ce / Up,
               "plateau_end_Up": pe / Up, "law_Up": law, "deviation_from_law": pe / Up / law - 1,
               "plateau_over_direct_4_8": float(axis[band].sum() / axis[lo].sum()),
               "yield": float(meta[k0]["yield_"]) + 2 * float(meta[k1]["yield_"]), "depletion_m0": float(meta[k0]["depletion"]),
               "merge_plateau_end_Up": S["r10_2"]["runs"][f"{x}_{vary}"]["plateau_end_Up"]}
        if loc is not None and vary == "base" and f"{x}__energies" in loc.files:
            El = np.asarray(loc[f"{x}__energies"], float)
            for tag in ("yukawa_depl", "tonglin_depl", "yukawa_nodepl"):
                d = np.asarray(loc[f"{x}_{tag}__density"], float)
                row[f"sfa_{tag}_end_Up"] = plateau_end(El, d[:, 0] + d[:, 1], W800, (0.5 * ce, min(1.4 * ce, El[-1]))) / Up
            row["deviation_from_sfa_yukawa_depl"] = row["plateau_end_Up"] / row["sfa_yukawa_depl_end_Up"] - 1
            row["sfa_yukawa_depl_from_law"] = row["sfa_yukawa_depl_end_Up"] / law - 1
        runs[f"{x}_{vary}"] = row
    conv = {}
    for k, v in runs.items():
        if v["vary"] != "base":
            b = runs[k.rsplit("_", 1)[0] + "_base"]
            conv[k] = {"end_change": v["plateau_end_Up"] / b["plateau_end_Up"] - 1,
                       "height_change": v["plateau_over_direct_4_8"] / b["plateau_over_direct_4_8"] - 1}
    best = {}
    for x in sorted({v["x"] for v in runs.values()}):
        rs = {v["vary"]: v for v in runs.values() if v["x"] == x}
        law = rs["base"]["law_Up"]
        part = [v["plateau_end_Up"] for k, v in rs.items() if k != "base"]
        if len(part) >= 2 and max(part) / min(part) - 1 <= 0.03:
            val, how, conv_ok = float(np.mean(part)), "the partners, which agree within 3 % (the base does not)", True
        elif part:
            val, how = rs["base"]["plateau_end_Up"], "the base; its partner moves it by %+.1f %%" % (100 * (part[0] / rs["base"]["plateau_end_Up"] - 1))
            conv_ok = abs(part[0] / rs["base"]["plateau_end_Up"] - 1) <= 0.03
        else:
            val, how, conv_ok = rs["base"]["plateau_end_Up"], "the base (no partner)", None
        devs = [v["plateau_end_Up"] / law - 1 for v in rs.values()]
        best[f"{x:g}"] = {"plateau_end_Up": val, "how": how, "converged": conv_ok, "law_Up": law, "deviation_from_law": val / law - 1,
                          "deviation_range": [min(devs), max(devs)], "sfa_yukawa_depl_end_Up": rs["base"].get("sfa_yukawa_depl_end_Up"),
                          "sfa_yukawa_depl_from_law": rs["base"].get("sfa_yukawa_depl_from_law"), "yield": rs["base"]["yield"]}
    return {"runs": runs, "convergence": conv, "best": best, "tolerance": 0.06,
            "within_6pct_at": sorted(k for k, v in best.items() if abs(v["deviation_from_law"]) <= 0.06),
            "outside_6pct_at": sorted(k for k, v in best.items() if abs(v["deviation_from_law"]) > 0.06),
            "merge": {k: S["r10_2"][k] for k in ("check_plateau_end_within_6pct", "check_converged", "check_yields_at_most_one")}}


# -----------------------------------------------------------------------------------------------------------
def _band_end(E, S, up, drop=2.5):
    y = np.log10(np.maximum(S, 1e-300))
    msk = (E >= 5 * up) & (E <= 8 * up)
    med = float(np.median(y[msk]))
    idx = np.nonzero((E > 8 * up) & (y < med - drop))[0]
    above = y[E > 8 * up]
    return (float(E[idx[0]]) if idx.size else float("nan")), med, float(med - above.min()) if above.size else float("nan")


def r10_3b(S):
    """The growth of the depleted 3D single-shot end of hydrogen (0.35-2.8 I_sat = 4.79e14 W/cm^2; the orbit model and the
    zero-range SFA with the exact rates as references): the end 2.5 decades below the 5-8 Up median of the shot's own
    backscattering plateau, the first energy above 8 Up, on the axis spectrum smoothed over one photon energy by a
    moving average shortened at the ends."""
    from ultrafastq.numerics.spectra import moving_average
    z, meta = _npz("r10_3b")
    k = max(int(round(W800 / 0.012)), 1)
    shots = {}
    for stem, m in sorted(meta.items()):
        E = np.asarray(z[f"{stem}__energies"], float)
        I = float(m["intensity"])
        up = _up(I)
        ax = np.asarray(z[f"{stem}__axis"], float)
        sm = 10 ** moving_average(np.log10(np.maximum(ax, 1e-300)), k)
        e, med, depth = _band_end(E, sm, up)
        shots[stem] = {"intensity": I, "Up": up, "grid_top_Up": float(E[-1] / up), "end": e, "end_over_up": e / up, "median_5_8_Up": med,
                       "largest_drop_decades": depth, "yield": float(m["yield_"]), "depletion": float(m["depletion"]),
                       "merge_end": S["r10_3b"]["shots"][stem]["end"]}
    ref = S["r10_3b"]["models"]
    out = {"shots": shots, "models": ref}
    s = shots
    if np.isfinite(s["f0.35_base_R20"]["end"]) and np.isfinite(s["f1.4_base_R20"]["end"]):
        out["growth_0p35_to_1p4"] = s["f1.4_base_R20"]["end"] / s["f0.35_base_R20"]["end"]
        out["growth_orbit_0p35_to_1p4"] = ref["ends"]["1.4"]["orbit"] / ref["ends"]["0.35"]["orbit"]
        out["growth_sfa_0p35_to_1p4"] = ref["ends"]["1.4"]["sfa"] / ref["ends"]["0.35"]["sfa"]
    out["undetermined"] = sorted(k for k, v in s.items() if not np.isfinite(v["end"]))
    out["note"] = ("at 2.8 I_sat the energy grid ends at 15.3 Up (e_top 45 a.u.) with the spectrum 1.1 decades below its 5-8 Up median: no "
                   "2.5-decade end on the grid; with R = 30 at 1.4 I_sat the spectrum flattens near 1e-6 above 10 Up (1.96 decades), with "
                   "R = 20 it falls 3.5: a surface-dependent floor")
    return out


# ------------------------------------------------------------------------------------------------------------
def r10_5(S):
    """Tilted H2+ in full 8-cycle pulses: the two-centre minimum against k R cos(theta) = pi with the kinetic momentum
    (the bracket's lower end) and with Ip added (its upper end), converged in m_max and l_max."""
    a = S["r10_5"]["angles"]
    rows = []
    for k, v in sorted(a.items()):
        up_end = v["bracket_order"] + v["Ip"] / W780
        rows.append({"run": k, "angle_deg": v["angle_deg"], "minimum_order": v["minimum_order"], "bracket_low_order": v["bracket_order"],
                     "bracket_high_order": up_end, "cutoff_order": v["cutoff_order"],
                     "off_low": None if v["minimum_order"] is None else v["minimum_order"] - v["bracket_order"],
                     "inside_bracket": bool(v["minimum_order"] is not None and v["bracket_order"] - 2 <= v["minimum_order"] <= up_end)})
    base = [r for r in rows if r["run"].endswith("_l50_m10")]
    return {"rows": rows, "follows_low_end_within_2": [r["angle_deg"] for r in base if r["off_low"] is not None and abs(r["off_low"]) <= 2],
            "misses_low_end": [r["angle_deg"] for r in base if r["off_low"] is not None and abs(r["off_low"]) > 2],
            "inside_bracket_at_every_angle": bool(all(r["inside_bracket"] for r in base)),
            "convergence": S["r10_5"]["convergence"], "converged": bool(S["r10_5"]["check_converged"])}


# ------------------------------------------------------------------------------------------------------------
def r10_6(S):
    """The noise-induced even harmonics of aligned H2+ (prediction 877f0f4a): the merge's measurement (40-cycle runs, the
    stated measure) with its relative uncertainty (the largest of the window and numerics changes), scored under the
    registered rule (``predictions.score``: the pull with k = 2, the budget's model terms as systematic ranges), as
    docs/long_runs/2026-10-15_bunching_400_samples/score_prediction.py scores it in the registry."""
    from ultrafastq.benchmarks.predictions import Measurement, project_registry, score
    s = S["r10_6"]
    m = s["measurement"]
    p = s["prediction_877f0f4a"]
    reg = project_registry().get("877f0f4a9c41bc0a")["registration"]
    assert abs(float(reg["value"]) - float(p["value"])) <= 1e-3 * abs(float(p["value"])), (reg["value"], p["value"])   # the merge rounds
    sig_m = float(m["value"]) * float(m["relative_uncertainty"])
    sc = score(float(reg["value"]), reg["budget"], Measurement(float(m["value"]), low=sig_m, high=sig_m, kind="simulation",
                                                                 source="the 400-sample bunching runs, R10-6 (summary_round10.json)"), k=2.0)
    return {"measurement": float(m["value"]), "relative_uncertainty": float(m["relative_uncertainty"]), "from": m["from"],
            "registered": float(p["value"]), "budget_high": float(p["budget_high"]), "rule": p["rule"], "pull": float(sc["pull"]),
            "outcome": sc["outcome"], "allowed_with_ranges": float(sc["allowed_with_ranges"]),
            "passes": sc["outcome"] != "inconsistent", "ratio": float(m["value"]) / float(p["value"]),
            "checks": {k: bool(s[k]) for k in ("check_linear_response", "check_window", "check_numerics")},
            "window_change": float(s["window_change"]), "numerics_change": s["numerics_change"],
            "floors_eps0": {k: v["floor_eps0"] for k, v in s["sets"].items()},
            "H30_per_eps2": {k: {e: v[e]["H30_per_eps2"] for e in v if e.startswith("eps")} for k, v in s["sets"].items()}}


# --------------------------------------------------------------------------------------------------------------- main
def main():
    import ultrafastq
    S = json.load(open(os.path.join(DATA, "summary_round10.json")))
    sha = hashlib.sha256(open(os.path.join(DATA, "summary_round10.json"), "rb").read()).hexdigest()
    sb = json.load(open(os.path.join(DATA, "stage_b_report.json")))
    out = {"source": SOURCE, "library": ultrafastq.__version__, "summary_sha256": sha,
           "r10_1": r10_1(S), "r10_2": r10_2(S), "r10_3b": r10_3b(S), "r10_5": r10_5(S), "r10_6": r10_6(S),
           "stage_b": {"report": sb, "returned": json.load(open(os.path.join(DATA, "outputs.json"))),
                       "status": "B3 (R8-7 replicas 5-8) 21 of 512 shots and B4 (R9-1 finer pairs) 0 of 6 returned at the partial "
                                 "delivery; B1/B2 (R9-2 replicas 2-4) held back"},
           "core_hours": 646.9}
    out = _round(out)
    json.dump(out, open(os.path.join(DATA, "derived.json"), "w"), indent=1)
    json.dump(out, open(PACKAGED, "w"), separators=(",", ":"))
    print("written", os.path.join(DATA, "derived.json"), "and", PACKAGED)


if __name__ == "__main__":
    main()
