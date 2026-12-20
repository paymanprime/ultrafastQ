"""Collect the trajectory-level multimode scan: mean and standard error of the -25 dB end over seeds at each mean,
the clamp level (means >= 0.3 I_sat) and c from the stored single-atom curve of the same rate model.

    python traj_collect.py [--runs runs_traj] [--library-data ../../data/r1_universality] [--out traj_summary.json]"""
import argparse
import glob
import json
import os

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs_traj")
ap.add_argument("--library-data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reference"))
ap.add_argument("--out", default="traj_summary.json")
a = ap.parse_args()
rows = [json.load(open(f)) for f in glob.glob(os.path.join(a.runs, "M*_x*.json"))]      # production runs only (not the acceptance runs)
res = {}
for rates, point in (("adk", "H_800_8c_M1_adk.json"), ("ppt_exact", "H_800_8c_M1_ppt.json")):
    ref = json.load(open(os.path.join(a.library_data, point)))
    I = np.array([q["I"] for q in ref["saturation"]])
    ends = np.array([q["end"] for q in ref["saturation"]])
    sel = I >= 5e13
    mono = np.maximum.accumulate(ends[sel])
    isat = ref["I_sat_wcm2"]
    for M in sorted({r["modes"] for r in rows if r["rates"] == rates}):
        per = {}
        for r in rows:
            if r["rates"] == rates and r["modes"] == M:
                per.setdefault(round(r["x"], 2), []).append(r)
        means = {}
        for x, runs in sorted(per.items()):
            e = [q["end"] for q in runs]
            means[x] = {"end_mean": float(np.mean(e)), "end_se": float(np.std(e, ddof=1) / np.sqrt(len(e))) if len(e) > 1 else None,
                        "ionization": float(np.mean([q["ionization"] for q in runs])), "seeds": len(e)}
        cl = [m["end_mean"] for xx, m in means.items() if xx >= 0.3]
        level = float(np.mean(cl)) if cl else float("nan")
        c = float(np.exp(np.interp(level, mono, np.log(I[sel]))) / isat) if cl else float("nan")
        res[f"M{M}_{rates}"] = {"means": means, "clamp_level": level, "c": c}
        print(f"M={M} {rates}: " + ", ".join(f"{xx}: {m['end_mean']:.1f}+-{(m['end_se'] or 0):.1f}" for xx, m in means.items()) + f" | level {level:.1f}, c {c:.3f}")
json.dump(res, open(a.out, "w"), indent=1)
