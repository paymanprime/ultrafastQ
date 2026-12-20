"""The 400-sample bunching runs: the local computations that docs/long_runs/2026-10-15_bunching_400_samples/analysis.py
compares with the returned runs.

* ``local/r10_2_sfa.npz``: the SFA of R10-2's pulses (argon, 8-cycle sin^2 at 800 nm, 0.35, 0.5, 0.6, 0.7 and 0.8 x
  4.25e14 W/cm^2) on the 3D runs' energy grid and their two extreme angles, as docs/long_runs/2026-10-10_bunching_photoelectrons/local.py did for R8-2: the
  Yukawa core (Z = 1, screening 1) with and without the p-shell PPT depletion, and the Tong-Lin core of the 3D TDSE
  (``core=TongLin("Ar")``) with depletion; at least 300 time points per cycle and the alias-free number up to the top
  of the grid. About 15 min on two cores.

Usage: ``python docs/long_runs/2026-10-15_bunching_400_samples/local.py``; an output that exists is kept.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
OUT = os.path.join(HERE, "data", "local")
RAW = os.path.join(HERE, "data", "raw")
AU = 3.50944758e16
W800 = 0.057
IP_AR = 15.7596 / 27.211386


def r10_2():
    from ultrafastq.semiclassical.sfa_photoelectrons import alias_free_points, sfa_photoelectron_amplitudes
    from ultrafastq.tdse3d import TongLin
    path = os.path.join(OUT, "r10_2_sfa.npz")
    if os.path.exists(path):
        return
    z = np.load(os.path.join(RAW, "r10_2.npz"), allow_pickle=False)
    meta = json.loads(str(z["__meta__"]))
    out = {}
    for x in ("x0.35", "x0.5", "x0.6", "x0.7", "x0.8"):
        stem = f"{x}_m0_base"
        E = np.asarray(z[f"{stem}__energies"], float)
        ct = np.asarray(z[f"{stem}__cos_theta"], float)
        I = float(meta[stem]["intensity"])
        T = 2 * np.pi / W800
        n = max(8 * 300 + 1, alias_free_points(8 * T, np.sqrt(I / AU) / W800, IP_AR, float(E.max())))     # alias-free to the grid's top
        t = np.linspace(0, 8 * T, n)
        F = np.sqrt(I / AU) * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(W800 * t)
        th = np.arccos(np.array([ct.max(), ct.min()]))
        for tag, kw in (("yukawa_depl", dict(rate_model="ppt_p")), ("yukawa_nodepl", {}), ("tonglin_depl", dict(rate_model="ppt_p", core=TongLin("Ar")))):
            t0 = time.time()
            r = sfa_photoelectron_amplitudes(F, t, IP_AR, E, th, rescattering=True, screening=1.0, omega=W800, **kw)
            out[f"{x}_{tag}__density"] = r["density"]
            out[f"{x}_{tag}__density_direct"] = r["density_direct"]
            out[f"{x}_{tag}__alias_free_up_to"] = np.asarray(r["alias"]["free_up_to"])
            print(f"R10-2 SFA {x} {tag}: {time.time() - t0:.0f} s", flush=True)
        out[f"{x}__energies"] = E
        out[f"{x}__angles"] = th
        out[f"{x}__intensity"] = np.asarray(I)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(path, **out)


if __name__ == "__main__":
    r10_2()
