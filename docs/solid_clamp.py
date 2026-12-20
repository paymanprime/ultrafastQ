"""The solid clamp for ZnO (Gamma-M, 3.25 um, 8-cycle sin^2): the breakdown field and BSV ensembles."""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.solids.clamp import breakdown_field, bsv_ensemble  # noqa: E402
from ultrafastq.solids.materials import material  # noqa: E402

zno = material("ZnO:Gamma-M")
w = 45.56335 / 3250.0
t0 = time.time()
Fbd = breakdown_field(zno, w)
print(f"breakdown field {Fbd * 51.422067:.3f} V/A ({time.time() - t0:.0f} s)", flush=True)
orders = list(range(1, 62, 2))
res = {"F_bd_vpa": Fbd * 51.422067, "ensembles": []}
for x, M in ((0.05, 1), (0.2, 1), (0.5, 1), (0.2, 4)):
    e = bsv_ensemble(zno, w, x, Fbd, orders, n_modes=M)
    res["ensembles"].append({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in e.items()})
    sh = np.asarray(e["share_beyond_breakdown_interband"])
    print(f"x = {x}, M = {M}: P(beyond breakdown) {e['probability_beyond_breakdown']:.3f}; ends: total H{e['end_total']:.1f}, interband H{e['end_interband']:.1f}; "
          f"share of the interband yield from beyond breakdown: H11 {sh[5]:.2f}, H21 {sh[10]:.2f}, H31 {sh[15]:.2f}  [{time.time() - t0:.0f} s]", flush=True)
for _d in (HERE / "data" / "solid_saturation", HERE.parent / "src" / "ultrafastq" / "benchmarks" / "data" / "solid_saturation"):
    (_d / "zno_solid_clamp.json").write_text(json.dumps(res, indent=1, default=float))    # the figures' data and the record's
