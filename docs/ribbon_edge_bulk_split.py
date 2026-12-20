"""The edge/bulk split of the harmonic current of Haldane ribbons (periodic along the field, zigzag edges)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.solids import sbe_velocity_gauge  # noqa: E402
from ultrafastq.solids.topological_models import haldane, ribbon  # noqa: E402

out = {}
for M in (0.3, 0.8):
    rib = ribbon(haldane(1.0, 0.1, np.pi / 2, M), 24)
    rows = rib.meta["rows"]
    masks = {"lower": rows < 4, "upper": rows >= 20, "bulk": (rows >= 4) & (rows < 20)}
    w, E0, nc = 0.05, 0.01, 6
    T = nc * 2 * np.pi / w
    t = np.linspace(0, T, nc * 200 + 1)
    t0 = time.time()
    r = sbe_velocity_gauge(rib, lambda tt: E0 * np.sin(np.pi * np.asarray(tt) / T) ** 2 * np.cos(w * np.asarray(tt)), t, n_k=48,
                           n_occupied=24, projectors=masks, record_every=2)
    sp, tot, tr = r["current_split"], r["current"], r["t"]
    resid = float(np.max(np.abs(sp["lower"] + sp["upper"] + sp["bulk"] - tot)) / np.max(np.abs(tot)))

    def amp(j, q):
        return float(abs(np.trapezoid(j * np.hanning(j.size) * np.exp(-1j * q * w * tr), tr)) ** 2)
    sh = {q: (amp(sp["lower"], q) + amp(sp["upper"], q)) / max(amp(tot, q), 1e-300) for q in (1, 3, 5, 7, 9)}
    out[str(M)] = {"sum_rule_residual": resid, "edge_share": sh, "runtime_s": time.time() - t0,
                   "edge_rows": 4, "rows": 24, "field": E0, "omega": w}
    print(f"M {M}: parts sum to the total within {resid:.1e}; edge share " + ", ".join(f"H{q} {v:.2f}" for q, v in sh.items())
          + f"  [{time.time() - t0:.0f} s]", flush=True)
for _d in (HERE / "data" / "topology", HERE.parent / "src" / "ultrafastq" / "benchmarks" / "data" / "topology"):
    (_d / "haldane_ribbon_split.json").write_text(json.dumps(out, indent=1))     # the figures' data and the record's
