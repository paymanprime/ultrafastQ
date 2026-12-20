"""Round-4 task B2b post-processing: 3D argon BSV ensembles (m = 0 orbital, dipole route): ends at 0.35, 0.5, 0.7
I_sat, flatness R, level at 0.35 and 0.5 I_sat and c on the 3D argon single-atom curve.  Writes
results_round4/b2b_argon_ensembles.json.   python task_argon/post_b2b.py"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import adapter_argon as A  # noqa: E402
import uq_bridge as B  # noqa: E402

nodes = json.load(open(HERE / "nodes_b2b.json")); meta = nodes.pop("meta")
sat = json.load(open(HERE.parent / "results_round4" / "b2a_saturation.json"))
I_sat = float(meta["I_sat"])
Is = np.array(sat["intensities"]); Es = np.array(sat["single_atom_ends"]["m0_dipole"])


def c_for(level):
    g = np.geomspace(0.5, 3.0, 400)
    ends = np.array([float(np.interp(np.log(x * I_sat), np.log(Is), Es)) for x in g])
    return float(np.interp(level, np.maximum.accumulate(ends), g))


out = {"meta": meta, "means": {}}
for key, v in nodes.items():
    specs = [A.spectrum(A.runs_dir() / A.run_id(I, 0)) for I in v["intensities"]]
    h = specs[0][0]
    S = sum(w * s for w, (_, s) in zip(v["weights"], specs)) / sum(v["weights"])
    hc, sc = A.spectrum(A.runs_dir() / A.run_id(v["mean_I"], 0))
    out["means"][f"{v['x']:.2f}"] = {"mean_I": v["mean_I"], "end": B.minus25_end(h, S, v["mean_I"]),
                                     "coherent_end": B.minus25_end(hc, sc, v["mean_I"]), "capped_weight": sum(w for w, c in zip(v["weights"], v["capped"]) if c)}
m = out["means"]
R = (m["0.70"]["end"] - m["0.35"]["end"]) / (m["0.70"]["coherent_end"] - m["0.35"]["coherent_end"])
level = 0.5 * (m["0.35"]["end"] + m["0.50"]["end"])
out["summary"] = {"R": R, "level": level, "c": c_for(level), "extension": {x: v["end"] - v["coherent_end"] for x, v in m.items()}}
json.dump(out, open(HERE.parent / "results_round4" / "b2b_argon_ensembles.json", "w"), indent=1)
print({x: (round(v["end"], 2), round(v["coherent_end"], 2)) for x, v in m.items()}, "| R", round(R, 3), "| level", round(level, 2), "| c", round(out["summary"]["c"], 3))
