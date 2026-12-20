"""Single-shot scan of ZnO (Gamma-M, 3.25 um, 8-cycle sin^2) with ends and validity."""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.solids.materials import material  # noqa: E402
from ultrafastq.solids.saturation import critical_fraction, single_shot_scan  # noqa: E402

zno = material("ZnO:Gamma-M")
w = 45.56335 / 3250.0
t0 = time.time()
rows = single_shot_scan(zno, w, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8], list(range(1, 62, 2)))
out = {"critical": critical_fraction(zno, w), "rows": [{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()} for r in rows],
       "runtime_s": time.time() - t0}
for _d in (HERE / "data" / "solid_saturation", HERE.parent / "src" / "ultrafastq" / "benchmarks" / "data" / "solid_saturation"):
    (_d / "zno_single_shot.json").write_text(json.dumps(out, indent=1, default=float))     # the figures' data and the record's
for r in rows:
    v = r["validity"]
    print(f"{r['field_vpa']:.2f} V/A: end H{r['end']:.1f} (intra H{r['end_intraband']:.1f}, inter H{r['end_interband']:.1f}); spectral-run excitation "
          f"{r['excited_fraction_spectral_run']:.2e}; zone-averaged {v['excited_fraction']:.2e} = {v['ratio_to_critical']:.2g} x critical -> {v['verdict']}", flush=True)
print(f"{time.time() - t0:.0f} s", flush=True)
