"""Validation of the orbit-level clamp theory against the stored single-mode strong-field points.

    python docs/clamp_theory.py                # -> docs/data/clamp_theory.json (about 12 min)
    python docs/clamp_theory.py unbiased       # only the re-test against the unbiased c, merged (about 4 min)
    python docs/clamp_theory.py uniform        # only the re-score with the uniform tails, merged (about 6 min)
    python docs/clamp_theory.py peak-envelope  # only the peak-envelope section, merged

The first sections compare the model with the stored midpoint-node values of c (``clamp_universality.json``), which the
native 3D TDSE runs found biased. The section ``unbiased_retest`` is the like-for-like test: the unbiased c of the native
3D TDSE runs at every single-mode point up to 32 cycles (importance-sampled nodes, the corrected p-shell rates), each
read with the end measure of the strong-field ensemble it is compared with, and the I_sat of the same runs. The section
``uniform_rescore`` re-scores the same points with every half-cycle's cutoff taken from the uniform (Airy)
approximation of the short and long orbits (``clamp_factor_orbit(..., tail="uniform")``) instead of the Airy tail
joined at N_j, and records the shape of that cutoff against the model's.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.semiclassical.clamp_theory import COHERENCE_MODELS, clamp_factor_orbit  # noqa: E402


def peak_envelope_only():
    """Only the peak-envelope section, merged into the stored record (python docs/clamp_theory.py peak-envelope)."""
    ru = json.load(open(HERE / "data" / "clamp_universality.json"))
    pts = [p for p in ru["points"] if p["family"] in ("ADK", "exact+PPT") and p["n_modes"] == 1
           and not p["key"].endswith(("_traj", "_n24")) and p["n_cycles"] <= 100]
    out = json.load(open(HERE / "data" / "clamp_theory.json"))
    rows = []
    for p in pts:
        c = clamp_factor_orbit(p["Ip"], p["omega"], p["n_cycles"], p["rate_model"], measure="peak-envelope",
                               i_sat_wcm2=p["I_sat_wcm2"], n_grid=240, n_quantiles=400)["c"]
        rows.append({"key": p["key"], "n_cycles": p["n_cycles"], "stored_c": p["c"], "c": c})
        print(f"{p['key']:22s} stored {p['c']:.3f} | peak-envelope measure {c:.3f}", flush=True)
    r = np.array([row["c"] / row["stored_c"] for row in rows])
    out["peak_envelope_measure"] = {"points": rows, "n": int(r.size), "rms": float(np.sqrt(np.mean((r - 1) ** 2))),
                                    "mean_ratio": float(r.mean()), "relative_spread": float(r.std() / r.mean())}
    json.dump(out, open(HERE / "data" / "clamp_theory.json", "w"), indent=1)
    print(f"peak-envelope measure ({r.size} points): mean ratio {r.mean():.3f}, relative spread {r.std() / r.mean():.3f}")


TARGET_RMS = 0.05        # the target: c within 5 % rms at every point


def _ratio_stats(ratios) -> dict:
    r = np.asarray(ratios, float)
    return {"n": int(r.size), "rms": float(np.sqrt(np.mean((r - 1) ** 2))), "mean_ratio": float(r.mean()),
            "relative_spread": float(r.std() / r.mean()), "min_ratio": float(r.min()), "max_ratio": float(r.max())}


def unbiased_retest(out: dict) -> dict:
    """The re-test against the unbiased clamp factors of the native 3D TDSE runs: every single-mode point up to 32
    cycles, with the I_sat of the same runs, the model read with the end measure of the strong-field ensemble it is
    compared with: the peak-envelope end against the peak-envelope c, the dense comb spectrum (``measure="sfa"``) and
    the plateau mean (the measure of the first sections) against the dense-median c. The 100-1000-cycle points were
    re-estimated by the headroom and replica runs, not by the native 3D TDSE runs, so here they keep only the
    comparisons with the midpoint-node values above."""
    native = json.load(open(HERE / "long_runs" / "2026-10-09_native_tdse3d" / "data" / "derived.json"))["r7_7"]["points"]
    ru = {p["key"]: p for p in json.load(open(HERE / "data" / "clamp_universality.json"))["points"]}
    rows = []
    t0 = time.time()
    for p in sorted((p for p in native if p["modes"] == 1), key=lambda p: p["key"]):
        u = ru[p["key"]]
        isat = float(p["median"]["I_sat"])
        if abs(float(p["peak_envelope"]["I_sat"]) / isat - 1.0) > 1e-12:
            raise SystemExit(f"{p['key']}: the two end measures of the native 3D TDSE runs have different I_sat")
        args = (u["Ip"], u["omega"], u["n_cycles"], u["rate_model"])
        row = {"key": p["key"], "n_cycles": float(u["n_cycles"]), "rate_model": u["rate_model"], "I_sat_wcm2": isat,
               "sfa_c_peak_envelope": float(p["peak_envelope"]["c"]), "sfa_c_peak_envelope_interval": p["peak_envelope"]["c_interval"],
               "sfa_c_median": float(p["median"]["c"]), "sfa_c_median_interval": p["median"]["c_interval"],
               "midpoint_c": float(u["c"]),
               "orbit_c_peak_envelope": clamp_factor_orbit(*args, measure="peak-envelope", i_sat_wcm2=isat, n_grid=240,
                                                           n_quantiles=400)["c"],
               "orbit_c_comb": clamp_factor_orbit(*args, measure="sfa", i_sat_wcm2=isat, n_grid=160)["c"],
               "orbit_c_mean": clamp_factor_orbit(*args, i_sat_wcm2=isat)["c"]}
        rows.append(row)
        print(f"{row['key']:22s} native 3D TDSE: peak envelope {row['sfa_c_peak_envelope']:.3f}, median {row['sfa_c_median']:.3f} | orbit "
              f"peak envelope {row['orbit_c_peak_envelope']:.3f}, comb {row['orbit_c_comb']:.3f}, mean {row['orbit_c_mean']:.3f} "
              f"({time.time() - t0:.0f} s)", flush=True)
    pairs = {"peak_envelope": ("orbit_c_peak_envelope", "sfa_c_peak_envelope"), "comb_median": ("orbit_c_comb", "sfa_c_median"),
             "mean_median": ("orbit_c_mean", "sfa_c_median")}
    subsets = {"all": lambda r: True, "8_cycles": lambda r: r["n_cycles"] == 8.0, "16_32_cycles": lambda r: r["n_cycles"] > 8.0}
    summary = {name: {sub: _ratio_stats([r[a] / r[b] for r in rows if sel(r)]) for sub, sel in subsets.items()}
               for name, (a, b) in pairs.items()}
    sec = {"source": "docs/long_runs/2026-10-09_native_tdse3d/data/derived.json (r7_7: importance-sampled nodes, both end measures)",
           "points": rows, "summary": summary, "target_rms": TARGET_RMS,
           "target_met": {name: summary[name]["all"]["rms"] <= TARGET_RMS for name in pairs},
           "target_met_16_32_cycles": {name: summary[name]["16_32_cycles"]["rms"] <= TARGET_RMS for name in pairs},
           "waiting": "the 100-1000-cycle points: not re-estimated by the native 3D TDSE runs; the headroom and replica runs"}
    out["unbiased_retest"] = sec
    for name in pairs:
        s = summary[name]
        print(f"{name:14s} all: rms {s['all']['rms']:.3f}, mean ratio {s['all']['mean_ratio']:.3f} | 8 cycles: rms "
              f"{s['8_cycles']['rms']:.3f}, mean {s['8_cycles']['mean_ratio']:.3f} | 16-32 cycles: rms {s['16_32_cycles']['rms']:.3f}, "
              f"mean {s['16_32_cycles']['mean_ratio']:.3f}", flush=True)
    return sec


def uniform_rescore(out: dict) -> dict:
    """The re-score with the uniform tails: the points of ``unbiased_retest`` read with the same measures, and the
    cutoff shape of the uniform pair against the model's Airy tail (the x = (q - N)/dq of the -6 and -25 dB points, per
    species and wavelength, at the tabulated U_p)."""
    from ultrafastq.semiclassical.clamp_theory import uniform_tail_table
    base = {p["key"]: p for p in out["unbiased_retest"]["points"]}
    native = json.load(open(HERE / "long_runs" / "2026-10-09_native_tdse3d" / "data" / "derived.json"))["r7_7"]["points"]
    ru = {p["key"]: p for p in json.load(open(HERE / "data" / "clamp_universality.json"))["points"]}
    rows, shapes = [], {}
    t0 = time.time()
    for p in sorted((p for p in native if p["modes"] == 1), key=lambda p: p["key"]):
        u = ru[p["key"]]
        isat = float(p["median"]["I_sat"])
        args = (u["Ip"], u["omega"], u["n_cycles"], u["rate_model"])
        b = base[p["key"]]
        row = {"key": p["key"], "n_cycles": float(u["n_cycles"]), "rate_model": u["rate_model"], "I_sat_wcm2": isat,
               "sfa_c_peak_envelope": b["sfa_c_peak_envelope"], "sfa_c_median": b["sfa_c_median"],
               "airy_c_peak_envelope": b["orbit_c_peak_envelope"], "airy_c_comb": b["orbit_c_comb"],
               "orbit_c_peak_envelope": clamp_factor_orbit(*args, measure="peak-envelope", i_sat_wcm2=isat, n_grid=240,
                                                           n_quantiles=400, tail="uniform")["c"],
               "orbit_c_comb": clamp_factor_orbit(*args, measure="sfa", i_sat_wcm2=isat, n_grid=160, tail="uniform")["c"]}
        rows.append(row)
        sk = f"Ip={u['Ip']:.4f}, omega={u['omega']:.4f}"
        if sk not in shapes:
            tab = uniform_tail_table(float(u["Ip"]), float(u["omega"]))
            X = tab["x"]

            def cross(row_, db):
                return float(X[np.nonzero(20 * np.log10(np.maximum(row_, 1e-300)) >= -db)[0][-1]])
            shapes[sk] = {"Up_over_omega": [float(v) for v in tab["Up"] / tab["omega"]],
                          "x_6db": [cross(r_, 6) for r_ in tab["rows"]], "x_25db": [cross(r_, 25) for r_ in tab["rows"]]}
        print(f"{row['key']:22s} uniform tails: peak envelope {row['orbit_c_peak_envelope']:.3f} (Airy {row['airy_c_peak_envelope']:.3f}), "
              f"comb {row['orbit_c_comb']:.3f} (Airy {row['airy_c_comb']:.3f}) ({time.time() - t0:.0f} s)", flush=True)
    pairs = {"peak_envelope": ("orbit_c_peak_envelope", "sfa_c_peak_envelope"), "comb_median": ("orbit_c_comb", "sfa_c_median")}
    subsets = {"all": lambda r: True, "8_cycles": lambda r: r["n_cycles"] == 8.0, "16_32_cycles": lambda r: r["n_cycles"] > 8.0}
    summary = {name: {sub: _ratio_stats([r[a] / r[b] for r in rows if sel(r)]) for sub, sel in subsets.items()}
               for name, (a, b) in pairs.items()}
    change = {"peak_envelope": _ratio_stats([r["orbit_c_peak_envelope"] / r["airy_c_peak_envelope"] for r in rows]),
              "comb": _ratio_stats([r["orbit_c_comb"] / r["airy_c_comb"] for r in rows])}
    def x_model(db):                                   # exp(-(2/3) x^{3/2}) at -db dB in amplitude
        return float((1.5 * db * np.log(10.0) / 20.0) ** (2.0 / 3.0))
    sec = {"source": "unbiased_retest with clamp_factor_orbit(..., tail='uniform') (semiclassical.uniform)",
           "points": rows, "summary": summary, "change_against_airy": change, "target_rms": TARGET_RMS,
           "shapes": shapes, "model_x_6db": x_model(6.0), "model_x_25db": x_model(25.0)}
    out["uniform_rescore"] = sec
    for name in pairs:
        s_ = summary[name]
        print(f"{name:14s} uniform tails | 8 cycles: rms {s_['8_cycles']['rms']:.3f}, mean {s_['8_cycles']['mean_ratio']:.3f} | "
              f"16-32 cycles: rms {s_['16_32_cycles']['rms']:.3f}, mean {s_['16_32_cycles']['mean_ratio']:.3f}", flush=True)
    print(f"change against the Airy tails: peak envelope {change['peak_envelope']['mean_ratio']:.4f} "
          f"({change['peak_envelope']['min_ratio']:.4f}-{change['peak_envelope']['max_ratio']:.4f}), comb {change['comb']['mean_ratio']:.4f} "
          f"({change['comb']['min_ratio']:.4f}-{change['comb']['max_ratio']:.4f})", flush=True)
    return sec


def uniform_only():
    """Only the re-score with the uniform tails, merged into the stored record (python docs/clamp_theory.py uniform)."""
    out = json.load(open(HERE / "data" / "clamp_theory.json"))
    uniform_rescore(out)
    json.dump(out, open(HERE / "data" / "clamp_theory.json", "w"), indent=1)


def unbiased_only():
    """Only the re-test against the native 3D TDSE runs, merged into the stored record (python docs/clamp_theory.py
    unbiased)."""
    out = json.load(open(HERE / "data" / "clamp_theory.json"))
    unbiased_retest(out)
    json.dump(out, open(HERE / "data" / "clamp_theory.json", "w"), indent=1)


def main():
    if sys.argv[1:] == ["peak-envelope"]:
        return peak_envelope_only()
    if sys.argv[1:] == ["unbiased"]:
        return unbiased_only()
    if sys.argv[1:] == ["uniform"]:
        return uniform_only()
    ru = json.load(open(HERE / "data" / "clamp_universality.json"))
    pts = [p for p in ru["points"] if p["family"] in ("ADK", "exact+PPT") and p["n_modes"] == 1
           and not p["key"].endswith(("_traj", "_n24"))]
    out = {"points": [], "summary": {}}
    t0 = time.time()
    for p in pts:
        row = {"key": p["key"], "stored_c": p["c"], "n_cycles": p["n_cycles"], "rate_model": p["rate_model"]}
        for m in COHERENCE_MODELS:
            row[m] = clamp_factor_orbit(p["Ip"], p["omega"], p["n_cycles"], p["rate_model"], coherence=m,
                                        i_sat_wcm2=p["I_sat_wcm2"])["c"]
        out["points"].append(row)
        print(f"{p['key']:22s} stored {p['c']:.3f} | " + " | ".join(f"{m} {row[m]:.3f}" for m in COHERENCE_MODELS) + f" ({time.time() - t0:.0f} s)", flush=True)
    for m in COHERENCE_MODELS:
        r = np.array([row[m] / row["stored_c"] for row in out["points"]])
        out["summary"][m] = {"rms": float(np.sqrt(np.mean((r - 1) ** 2))), "mean_ratio": float(r.mean()),
                             "spread": float(r.std()), "rms_after_offset": float(r.std() / r.mean())}
    # the SFA's own end measure on dense comb spectra, for the points up to 32 cycles
    sfa_rows = []
    for p in pts:
        if p["n_cycles"] > 32:
            continue
        c = clamp_factor_orbit(p["Ip"], p["omega"], p["n_cycles"], p["rate_model"], measure="sfa", i_sat_wcm2=p["I_sat_wcm2"],
                               n_grid=160)["c"]
        sfa_rows.append({"key": p["key"], "n_cycles": p["n_cycles"], "stored_c": p["c"], "c": c})
        print(f"{p['key']:22s} stored {p['c']:.3f} | sfa measure (dense comb) {c:.3f} ({time.time() - t0:.0f} s)", flush=True)
    out["sfa_measure"] = {"points": sfa_rows}
    for name, sel in (("8_cycles", lambda r: r["n_cycles"] == 8.0), ("16_32_cycles", lambda r: r["n_cycles"] > 8.0)):
        r = np.array([row["c"] / row["stored_c"] for row in sfa_rows if sel(row)])
        out["sfa_measure"][name] = {"n": int(r.size), "rms": float(np.sqrt(np.mean((r - 1) ** 2))), "mean_ratio": float(r.mean()),
                                    "min_ratio": float(r.min()), "max_ratio": float(r.max())}
    # the peak-envelope measure (median of the odd-order peaks in dB, continuous crossing), points up to 100 cycles
    pe_rows = []
    for p in pts:
        if p["n_cycles"] > 100:
            continue
        c = clamp_factor_orbit(p["Ip"], p["omega"], p["n_cycles"], p["rate_model"], measure="peak-envelope",
                               i_sat_wcm2=p["I_sat_wcm2"], n_grid=240, n_quantiles=400)["c"]
        pe_rows.append({"key": p["key"], "n_cycles": p["n_cycles"], "stored_c": p["c"], "c": c})
    r = np.array([row["c"] / row["stored_c"] for row in pe_rows])
    out["peak_envelope_measure"] = {"points": pe_rows, "n": int(r.size), "rms": float(np.sqrt(np.mean((r - 1) ** 2))),
                                    "mean_ratio": float(r.mean()), "relative_spread": float(r.std() / r.mean())}
    print(f"peak-envelope measure ({r.size} points): mean ratio {r.mean():.3f}, relative spread {r.std() / r.mean():.3f}", flush=True)
    unbiased_retest(out)
    uniform_rescore(out)
    json.dump(out, open(HERE / "data" / "clamp_theory.json", "w"), indent=1)
    for m, s in out["summary"].items():
        print(f"{m:13s}: rms {s['rms']:.3f}, mean ratio {s['mean_ratio']:.3f}, spread {s['spread']:.3f}, relative spread {s['rms_after_offset']:.3f}")
    for name in ("8_cycles", "16_32_cycles"):
        print(f"sfa measure, {name}: {out['sfa_measure'][name]}")


if __name__ == "__main__":
    main()
