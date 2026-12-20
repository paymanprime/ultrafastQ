"""Quantum phase matching of BSV-driven argon (800 nm, 8 cycles, ADK, thin jet at focus)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.propagation.macroscopic_bsv import single_atom_grid  # noqa: E402
from ultrafastq.propagation.quantum_phase_matching import macroscopic_statistics  # noqa: E402

t0 = time.time()
grid = single_atom_grid(np.geomspace(2e13, 6e15, 36), Ip=0.5792, omega=0.057, n_cycles=8, pts_per_cycle=300, rate_model="adk")
print(f"single-atom grid {time.time() - t0:.0f} s", flush=True)
H = [11, 15, 19, 23, 27]
res = {"harmonics": H, "cases": []}
for mean, M, p_bar in ((1e14, 1, 0.01), (1.5e14, 1, 0.01), (1.5e14, 1, 0.1), (1.5e14, 4, 0.1)):
    st = macroscopic_statistics(grid, mean, H, n_modes=M, pressure_bar=p_bar)
    row = {"mean_wcm2": mean, "n_modes": M, "pressure_bar": p_bar, "probability_clipped": st["probability_clipped"],
           "g2_macroscopic": st["macroscopic"]["g2"].tolist(), "g2_single_atom": st["single_atom"]["g2"].tolist(),
           "g2_no_plasma": st["no_plasma"]["g2"].tolist()}
    res["cases"].append(row)
    dev = float(np.max(np.abs(st["no_plasma"]["g2"] / st["single_atom"]["g2"] - 1)))
    print(f"<I> {mean:.1e}, M {M}, {p_bar} bar: g2 single atom (focal) " + ", ".join(f"H{q} {g:.1f}" for q, g in zip(H, st["single_atom"]["g2"]))
          + " | macroscopic " + ", ".join(f"{g:.1f}" for g in st["macroscopic"]["g2"]) + f" | no-plasma identity {dev:.1e}; clipped {st['probability_clipped']:.1e}", flush=True)
(HERE / "data" / "quantum_phase_matching.json").write_text(json.dumps(res, indent=1))
print(f"{time.time() - t0:.0f} s", flush=True)
