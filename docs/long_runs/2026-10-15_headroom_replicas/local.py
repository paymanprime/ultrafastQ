"""The headroom and replica runs: the local computation that docs/long_runs/2026-10-15_headroom_replicas/analysis.py
compares with the returned runs.

* ``local/alias_test.json``: does the decimated output of the FE-DVR solver alias the broadband content of a strongly
  ionized shot into a floor?  Argon's m = 1 channel (Tong-Lin potential), a 2-cycle sin^2 pulse at 800 nm and
  1.5e15 W/cm^2 (the brightest intensity of the headroom and replica runs) on a reduced grid (l_max 60, box 120 a.u.), the dipole
  acceleration output at 600 samples per cycle (decimated from the steps, as R9-2's workers) and at every step of
  dt 0.005 (2203 samples per cycle).  The spectra are reduced to their largest value within half an order of H5,
  H25, H45, ... (every tenth odd harmonic).
  About 20 minutes on two cores.

Usage: ``python docs/long_runs/2026-10-15_headroom_replicas/local.py``; an output that exists is kept.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "src"))
OUT = os.path.join(HERE, "data", "local")


def alias_test():
    from ultrafastq.numerics.spectra import spectrum_from_acceleration
    from ultrafastq.tdse3d import TongLin
    from ultrafastq.tdse3d.fedvr import TDSE3DFEDVR, graded_elements
    from ultrafastq.tdse3d.pulses import LibraryPulse
    path = os.path.join(OUT, "alias_test.json")
    if os.path.exists(path):
        return
    intensity, w = 1.5e15, 0.057
    E0 = (intensity / 3.50944758e16) ** 0.5
    s = TDSE3DFEDVR(TongLin("Ar"), l_max=60, bounds=graded_elements(120.0, inner=2.0, h_inner=0.2, h_outer=2.0), order=10, r_abs=80.0,
                    width=40.0, imag_ampl=100.0, m=1)
    p = LibraryPulse(E0, w, 2)
    out = {"intensity_wcm2": intensity, "omega_au": w, "cycles": 2, "channel": "argon m = 1 (Tong-Lin)", "dt": 0.005,
           "grid": {"l_max": 60, "box": 120.0, "r_abs": 80.0, "width": 40.0}, "bins": "the largest log10 spectrum in [q - 0.5, q + 0.5) for "
           "q = 5, 25, 45, ...", "runs": {}}
    for ppc in (600, 2200):
        t0 = time.time()
        r = s.run(p, dt=0.005, pts_per_cycle=ppc)
        sp = spectrum_from_acceleration(r["t"], r["acceleration"], w)
        h, S = np.asarray(sp["harmonics"]), np.asarray(sp["spectrum"])
        q0 = np.arange(5, int(min(h.max(), 1000)), 20)
        prof = [float(np.log10(np.max(S[(h >= q - 0.5) & (h < q + 0.5)]) + 1e-300)) for q in q0]
        out["runs"][str(ppc)] = {"samples": int(len(r["t"])), "nyquist_order": float(h.max()), "dt_used": r.get("dt"),
                                 "depletion": float(r["ground_state_depletion"]), "bin_starts": q0.tolist(), "log10_peak": prof,
                                 "seconds": round(time.time() - t0, 1)}
        print(ppc, f"{time.time() - t0:.0f} s", flush=True)
    a, b = out["runs"]["600"], out["runs"]["2200"]
    n = len(a["log10_peak"])
    out["decimated_minus_full_log10"] = [x - y for x, y in zip(a["log10_peak"], b["log10_peak"][:n])]
    os.makedirs(OUT, exist_ok=True)
    json.dump(out, open(path, "w"), indent=1)


if __name__ == "__main__":
    alias_test()
