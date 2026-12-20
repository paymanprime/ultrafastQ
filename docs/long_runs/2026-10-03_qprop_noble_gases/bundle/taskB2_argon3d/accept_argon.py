"""Round-4 task B2, step A: acceptance of the argon model before any production run.  Writes argon_config.json.

    python task_argon/accept_argon.py            (about 1-3 core-h; run it with srun or a 4 h batch job)

1. 3p energy of Qprop's discretisation for both potentials (m = 0) at dr = 0.05, 0.025, 0.0125.  Local reference
   (radial Numerov solver, dr -> 0): Tong-Lin -0.5797, Muller -0.5814, argon -0.5792.  Accept the potential and the
   coarsest dr whose energy is within 0.004 of -0.5792 AND within 0.002 of the dr/2 value.  Tong-Lin first.
2. m = 1 at the accepted dr must give the same energy within 1e-4 (spherical potential).
3. Field-free stationarity: real-time propagation of 3p with E0 = 0 over 8 cycles at dt = 0.05, 0.02, 0.01;
   accept the largest dt with |<3p|psi(tau)>|^2 >= 0.999.
4. Weak-field run at 1e14 W/cm^2 (m = 0) on the accepted grid: -25 dB ends of the dipole and Ehrenfest routes, and the
   wall time, which sets the cost projection printed at the end (B2a and B2b).
Stop B2 if 1 or 3 fails, and report the energies."""
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import adapter_argon as A  # noqa: E402

work = HERE / "accept_work"; work.mkdir(exist_ok=True)
out = {"energies": {}, "checks": {}}
chosen = None
for pot in ("tonglin", "muller"):
    E = {}
    for dr in (0.05, 0.025, 0.0125):
        d = work / f"{pot}_dr{dr}"; shutil.rmtree(d, ignore_errors=True)
        E[dr] = A.imag_energy(dr, 0, pot, d)
        print(f"{pot} dr {dr}: E_3p = {E[dr]:.6f}", flush=True)
    out["energies"][pot] = E
    for dr in (0.05, 0.025):
        if abs(E[dr] + A.IP_ARGON) <= 0.004 and abs(E[dr] - E[dr / 2]) <= 0.002:
            chosen = {"potential": pot, "dr": dr}
            break
    if chosen:
        break
if not chosen:
    json.dump(out, open(HERE / "accept_argon.json", "w"), indent=1)
    sys.exit("STOP B2: no potential reaches the argon 3p energy on the tested grids (see accept_argon.json)")
e_m1 = A.imag_energy(chosen["dr"], 1, chosen["potential"], work / "m1")
out["checks"]["m1_energy"] = e_m1
out["checks"]["m1_equal"] = bool(abs(e_m1 - out["energies"][chosen["potential"]][chosen["dr"]]) < 1e-4)
dt_ok = None
for dt in (0.05, 0.02, 0.01):
    d = work / f"free_dt{dt}"; shutil.rmtree(d, ignore_errors=True)
    meta = A.run_argon(1e8, 0, outdir=d, cfg={**chosen, "dt_max": dt, "l_max": 5, "r_abs": 100.0, "width": 100.0, "force": True})
    out["checks"][f"field_free_P_dt{dt}"] = meta["P_ground"]
    print(f"field-free dt {dt}: P_3p = {meta['P_ground']:.6f}", flush=True)
    if meta["P_ground"] >= 0.999 and dt_ok is None:
        dt_ok = dt
if dt_ok is None:
    json.dump(out, open(HERE / "accept_argon.json", "w"), indent=1)
    sys.exit("STOP B2: the 3p state is not stationary at dt = 0.01 (see accept_argon.json)")
cfg = {**chosen, "dt_max": dt_ok, "energy_tol": 0.004, "samples_per_cycle": 800}
json.dump(cfg, open(A.CONFIG, "w"), indent=1)
t0 = time.time()
d = work / "weak_1e14"; shutil.rmtree(d, ignore_errors=True)
meta = A.run_argon(1e14, 0, outdir=d, cfg={"force": True})
wall = time.time() - t0
import uq_bridge as B  # noqa: E402
ends = {r: B.minus25_end(*A.spectrum(d, route=r), 1e14) for r in ("dipole", "acceleration")}
out["checks"].update({"weak_field_ends": ends, "routes_agree_1_order": bool(abs(ends["dipole"] - ends["acceleration"]) <= 1.0),
                      "weak_field_P_ground": meta["P_ground"], "weak_field_wall_h": wall / 3600.0})
out["config"] = cfg
# cost projection: hydrogen round-1..3 band costs scaled by the run's wall time against hydrogen at 1e14 (about 0.15 h)
scale = (wall / 3600.0) / 0.15
out["cost_projection_core_h"] = {"B2a (32 runs)": round(32 * 1.6 * scale), "B2b (51 runs)": round(51 * 2.9 * scale), "scale_vs_hydrogen": round(scale, 2)}
json.dump(out, open(HERE / "accept_argon.json", "w"), indent=1)
print(json.dumps({"config": cfg, "checks": out["checks"], "cost_projection_core_h": out["cost_projection_core_h"]}, indent=1))
