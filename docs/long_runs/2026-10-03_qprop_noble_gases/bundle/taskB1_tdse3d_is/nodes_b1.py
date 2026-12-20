"""Round-4 task B1, step 1: importance-stratified node sets for single-mode BSV ensembles of 3D hydrogen at
0.35, 0.5 and 0.7 I_sat (I_sat = 4.786e14 W/cm^2, 90 % ground-state depletion, round 1).

Run from the ROUND-1 working directory (~/cluster_bundle_v2_38), with this folder copied to task4_clamp3d/b1/:
    export UQ_RUNS=$PWD/runs_b4
    python task4_clamp3d/b1/nodes_b1.py [--replicas 2] [--seed0 1] [--i-max 2.5e15]

Design (stratified sampling in the CDF variable u of the single-mode BSV intensity law, Gamma(1/2, 2<I>)):
  * bulk: 16 equal strata on u in [0, 0.9];
  * tail: 8 strata on u in [0.9, 0.999] with 1 - u geometric from 0.1 to 1e-3;
  * last stratum u in [0.999, 1]: one node at u = 0.9995.
Each replica draws one point uniformly inside every stratum (independent random shift per replica, seed0 + replica);
the node weight is the stratum probability, so the weighted ensemble spectrum is an unbiased estimate of the BSV average
for any response (stratified Monte Carlo).  Intensities above --i-max are set to i-max and flagged (a depleted shot's
emission grows only slowly above saturation; a convergence pair at i-max tests the grid there).
Coherent references at the three means are added.  Runs go to $UQ_RUNS (runs_b4/, not runs/, so that no round-1..3
run at 400 samples per cycle is reused).

Writes task4_clamp3d/b1/nodes_b1.json and run lists by intensity band: runlist_b1_band{1,2,3,4}.txt
(<= 2e14, <= 6e14, <= 1.2e15, above), strongest first, only runs not yet present under $UQ_RUNS."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import gammaincinv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "common"))
import uq_bridge as B  # noqa: E402

I_SAT = 4.786e14
p = argparse.ArgumentParser()
p.add_argument("--x", type=float, nargs="+", default=[0.35, 0.5, 0.7])
p.add_argument("--replicas", type=int, default=2)
p.add_argument("--seed0", type=int, default=1)
p.add_argument("--i-max", type=float, default=2.5e15)
p.add_argument("--dry-run", action="store_true")
a = p.parse_args()

bulk = np.linspace(0.0, 0.9, 17)
tail = 1.0 - 0.1 * (1e-2) ** (np.arange(9) / 8.0)
edges = np.concatenate([bulk, tail[1:]])            # 0 ... 0.9 ... 0.999
strata = list(zip(edges[:-1], edges[1:])) + [(0.999, 1.0)]
COST_H = [(2.0e14, 0.2), (6.0e14, 0.8), (1.2e15, 3.0), (1e30, 10.0)]   # core-hours per run by band (rounds 1-3)


def band(I):
    return next(k for k, (top, _) in enumerate(COST_H) if I <= top * (1 + 1e-9))


nodes, runs = {}, {}
for x in a.x:
    mean = x * I_SAT
    theta = 2.0 * mean
    for r in range(a.replicas):
        rng = np.random.default_rng(a.seed0 + r)
        I_list, w_list, capped = [], [], []
        for k, (lo, hi) in enumerate(strata):
            u = 0.9995 if k == len(strata) - 1 else lo + (hi - lo) * rng.uniform()
            I = float(theta * gammaincinv(0.5, u))
            I_list.append(float(f"{min(I, a.i_max):.6e}"))
            w_list.append(float(hi - lo))
            capped.append(bool(I > a.i_max))
        key = f"x{x:.2f}|r{r + 1}"
        nodes[key] = {"x": x, "mean_I": mean, "replica": r + 1, "seed": a.seed0 + r, "intensities": I_list,
                      "weights": w_list, "capped": capped, "strata": [list(s) for s in strata]}
        for I in I_list:
            runs[I] = band(I)
    runs[float(f"{mean:.6e}")] = band(mean)                # coherent reference at the mean
nodes["meta"] = {"I_sat": I_SAT, "i_max": a.i_max, "samples_per_cycle": 800,
                 "design": "CDF strata: 16 bulk on [0,0.9], 8 geometric tail on [0.9,0.999], 1 last at u=0.9995; "
                           "one uniform point per stratum per replica; weights = stratum probabilities"}
todo = {I: b for I, b in runs.items() if not (B.runs_dir() / B.run_id(I) / "meta.json").exists()}
cost = sum(COST_H[b][1] for b in todo.values())
if not a.dry_run:
    json.dump(nodes, open(HERE / "nodes_b1.json", "w"), indent=1)
    for k in range(4):
        lst = sorted((I for I, b in todo.items() if b == k), reverse=True)
        with open(HERE / f"runlist_b1_band{k + 1}.txt", "w") as f:
            f.write(f"# round-4 task B1, band {k + 1}: intensities in W/cm^2, strongest first\n")
            f.write("\n".join(f"{I:.6e}" for I in lst) + ("\n" if lst else ""))
print(f"{len(nodes) - 1} node sets, {len(runs)} distinct runs, {len(todo)} to run; estimated {cost:.0f} core-h")
for k in range(4):
    n = sum(1 for b in todo.values() if b == k)
    print(f"  band {k + 1} (<= {COST_H[k][0]:.1e} W/cm^2): {n} runs, about {n * COST_H[k][1]:.0f} core-h")
print("capped nodes:", sum(sum(v["capped"]) for kk, v in nodes.items() if kk != "meta"),
      "| strongest uncapped:", f"{max(I for I in runs if I < a.i_max):.3e}")
