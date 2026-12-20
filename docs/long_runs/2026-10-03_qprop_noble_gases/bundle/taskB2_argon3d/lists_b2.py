"""Round-4 task B2 run lists.
    python task_argon/lists_b2.py sat                  -> runlist_b2a.txt: 16 intensities 5e13..1.2e15 W/cm^2 x m = 0, 1
    python task_argon/lists_b2.py ens                  -> runlist_b2b.txt: importance-stratified 16-node sets (m = 0) at
                                                           0.35, 0.5, 0.7 I_sat (I_sat from results_round4/b2a_saturation.json)
                                                           plus coherent runs at the three means; nodes_b2b.json
Lines are "<intensity> <m>", strongest first; runs already present under $UQ_RUNS_ARGON are left out."""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import gammaincinv

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import adapter_argon as A  # noqa: E402

mode = sys.argv[1] if len(sys.argv) > 1 else "sat"
rows = []
if mode == "sat":
    for I in np.geomspace(5e13, 1.2e15, 16):
        for m in (0, 1):
            rows.append((float(f"{I:.6e}"), m))
    target = HERE / "runlist_b2a.txt"
else:
    sat = json.load(open(HERE.parent / "results_round4" / "b2a_saturation.json"))
    i_sat = float(sat["I_sat_closed_shell"]); i_max = 5.0 * i_sat
    edges = np.concatenate([np.linspace(0.0, 0.9, 9), (1.0 - 0.1 * (1e-2) ** (np.arange(8) / 7.0))[1:]])
    strata = list(zip(edges[:-1], edges[1:])) + [(0.999, 1.0)]
    rng = np.random.default_rng(11)
    nodes = {"meta": {"I_sat": i_sat, "i_max": i_max, "samples_per_cycle": 800, "design": "8 bulk + 7 tail + 1 last CDF strata, one uniform point each"}}
    for x in (0.35, 0.5, 0.7):
        mean = x * i_sat; I_list, w, capped = [], [], []
        for k, (lo, hi) in enumerate(strata):
            u = 0.9995 if k == len(strata) - 1 else lo + (hi - lo) * rng.uniform()
            I = float(2.0 * mean * gammaincinv(0.5, u))
            I_list.append(float(f"{min(I, i_max):.6e}")); w.append(float(hi - lo)); capped.append(bool(I > i_max))
        nodes[f"x{x:.2f}"] = {"x": x, "mean_I": float(f"{mean:.6e}"), "intensities": I_list, "weights": w, "capped": capped}
        rows += [(I, 0) for I in I_list] + [(float(f"{mean:.6e}"), 0)]
    json.dump(nodes, open(HERE / "nodes_b2b.json", "w"), indent=1)
    target = HERE / "runlist_b2b.txt"
rows = sorted({r for r in rows if not (A.runs_dir() / A.run_id(*r) / "meta.json").exists()}, reverse=True)
target.write_text(f"# round-4 task B2 ({mode}): <intensity W/cm^2> <m>, strongest first\n" + "".join(f"{I:.6e} {m}\n" for I, m in rows))
print(f"{target.name}: {len(rows)} runs")
