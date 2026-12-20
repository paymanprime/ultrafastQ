"""Round-4 task B1, step 3: ensemble ends of the importance-stratified node sets, replica agreement, the level at
0.35 and 0.5 I_sat, c, and the flatness R over 0.35-0.7 I_sat for 3D hydrogen.

Run from the round-1 working directory after every run of the B1 run lists finished:
    python task4_clamp3d/b1/post_b1.py --runs runs_b4 --round1-runs runs --out results_round4/b1_importance.json
Spectra: Ehrenfest acceleration, Hann window, resampled at 800 samples per cycle (Nyquist H400, above N_c of the
strongest node); measure as in rounds 1-3 (uq_bridge.minus25_end, plateau H11..N_c of the mean)."""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
import uq_bridge as B  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--runs", default="runs_b4")
p.add_argument("--round1-runs", default="runs")
p.add_argument("--nodes", default=str(HERE / "nodes_b1.json"))
p.add_argument("--ppc", type=int, default=800)
p.add_argument("--out", default="results_round4/b1_importance.json")
a = p.parse_args()
nodes = json.load(open(a.nodes)); meta = nodes.pop("meta")
I_SAT = float(meta["I_sat"])


def spectrum(runs_dir, I):
    d = Path(runs_dir) / B.run_id(I)
    z = np.load(d / "acc.npz")
    return B.spectrum_from_acceleration(z["t"], z["a"], ppc=a.ppc)


# single-atom curve of round 1 (400 samples per cycle suffices below H200) for c
I1, E1 = [], []
for d in sorted(Path(a.round1_runs).glob("I_*")):
    try:
        I = float(d.name[2:]); z = np.load(d / "acc.npz")
        h, s = B.spectrum_from_acceleration(z["t"], z["a"])
        I1.append(I); E1.append(B.minus25_end(h, s, I))
    except Exception:
        continue
o = np.argsort(I1); I1 = np.array(I1)[o]; E1 = np.array(E1)[o]


def c_for(level):
    g = np.geomspace(0.5, 3.0, 400)
    ends = np.array([float(np.interp(np.log(x * I_SAT), np.log(I1), E1)) for x in g])
    return float(np.interp(level, np.maximum.accumulate(ends), g))


out, missing = {"meta": meta, "sets": {}, "means": {}}, []
by_x = {}
for key, v in nodes.items():
    try:
        specs = [spectrum(a.runs, I) for I in v["intensities"]]
    except FileNotFoundError as e:
        missing.append(str(e)); continue
    h = specs[0][0]
    S = sum(w * s for w, (_, s) in zip(v["weights"], specs)) / sum(v["weights"])
    w_cap = sum(w for w, c in zip(v["weights"], v["capped"]) if c)
    S_nocap = sum(w * s for w, (_, s), c in zip(v["weights"], specs, v["capped"]) if not c) / max(sum(v["weights"]) - w_cap, 1e-300)
    end = B.minus25_end(h, S, v["mean_I"])
    out["sets"][key] = {"x": v["x"], "replica": v["replica"], "end": end, "end_without_capped": B.minus25_end(h, S_nocap, v["mean_I"]),
                        "capped_weight": w_cap, "weight_sum": sum(v["weights"]), "strongest": max(v["intensities"])}
    by_x.setdefault(round(v["x"], 2), []).append((h, S, end, v["mean_I"]))
for x, reps in sorted(by_x.items()):
    mean = reps[0][3]
    hc, sc = spectrum(a.runs, float(f"{mean:.6e}"))
    coh = B.minus25_end(hc, sc, mean)
    ends = [e for _, _, e, _ in reps]
    S_comb = sum(S for _, S, _, _ in reps) / len(reps)
    out["means"][f"{x:.2f}"] = {"mean_I": mean, "replica_ends": ends, "replica_spread": float(max(ends) - min(ends)),
                                "accepted": bool(max(ends) - min(ends) <= 1.0), "end_combined": B.minus25_end(reps[0][0], S_comb, mean),
                                "coherent_end": coh}
m = out["means"]
if all(k in m for k in ("0.35", "0.50", "0.70")):
    rise_c = m["0.70"]["coherent_end"] - m["0.35"]["coherent_end"]
    R_rep = [(m["0.70"]["replica_ends"][i] - m["0.35"]["replica_ends"][i]) / rise_c for i in range(min(len(m["0.70"]["replica_ends"]), len(m["0.35"]["replica_ends"])))]
    level = 0.5 * (m["0.35"]["end_combined"] + m["0.50"]["end_combined"])
    out["summary"] = {"R": (m["0.70"]["end_combined"] - m["0.35"]["end_combined"]) / rise_c, "R_replicas": R_rep,
                      "rise_coherent": rise_c, "level": level, "c": c_for(level),
                      "c_at_means": [c_for(m["0.35"]["end_combined"]), c_for(m["0.50"]["end_combined"])],
                      "extension": {x: m[x]["end_combined"] - m[x]["coherent_end"] for x in m},
                      "all_replicas_accepted": all(v["accepted"] for v in m.values())}
out["missing"] = missing
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(a.out, "w"), indent=1)
for x, v in m.items():
    print(f"x = {x}: replica ends {[round(e, 2) for e in v['replica_ends']]} (spread {v['replica_spread']:.2f}, "
          f"{'accepted' if v['accepted'] else 'NOT accepted'}), combined {v['end_combined']:.2f}, coherent {v['coherent_end']:.2f}")
if "summary" in out:
    s = out["summary"]
    print(f"R = {s['R']:.3f} (replicas {[round(r, 3) for r in s['R_replicas']]}), level {s['level']:.2f}, c = {s['c']:.3f}")
print("missing runs:", len(missing))
