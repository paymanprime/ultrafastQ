"""The native 3D TDSE runs, R7-5 redone locally: the windowed SFA kernel against the full kernel at 100 and 300 cycles,
with both end measures and the end flags.

R7-5 (cluster) used windows W = 1, 1.5, 2 and 3 cycles and the dense-median end: at 300 cycles every windowed end sat
at the top of the computed range (H130).  The spectra show why: for a long pulse the median of the dense spectrum over
the plateau band lies in the valleys between the narrow harmonic lines, and the window's broadband floor lies above
those valleys, so the dense-median end of a windowed spectrum is capped while its peak envelope is unchanged.  This
script recomputes the runs (hydrogen, ADK with depletion, 260 samples per cycle, the R7-5 settings) with the windows of
R7-5 and longer ones, and records both measures.  About half an hour on two cores.

Output: docs/long_runs/2026-10-09_native_tdse3d/data/windows_local.json.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))

AU_I = 3.50944758e16
OMEGA, IP, ISAT = 0.057, 0.5, 3.311e14                  # hydrogen, 800 nm, ADK (the R7-5 worker's settings)
CYCLES = (100.0, 300.0)
XS = (0.5, 1.0, 1.5)
WINDOWS = (0.0, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 10.0, 20.0)   # 0: the full kernel
OUT = os.path.join(ROOT, "docs", "long_runs", "2026-10-09_native_tdse3d", "data", "windows_local.json")


def _nc(intensity):
    return (IP + 3.17 * (intensity / AU_I) / (4 * OMEGA * OMEGA)) / OMEGA


def run(job):
    from ultrafastq.semiclassical.sfa import measured_end, sfa_dipole_response
    cycles, x, window = job
    intensity = x * ISAT
    kw = dict(n_cycles=cycles, pts_per_cycle=260, depletion=True, rate_model="adk")
    if window > 0:
        kw["excursion_max"] = window
    t0 = time.time()
    r = sfa_dipole_response(np.sqrt(intensity / AU_I), OMEGA, IP, **kw)
    h, s = np.asarray(r["harmonics"]), np.asarray(r["spectrum"])
    out = {"cycles": cycles, "x": x, "window": window, "seconds": round(time.time() - t0, 1)}
    for measure in ("median", "peak-envelope"):
        e = measured_end(h, s, plateau_band=(11.0, _nc(intensity)), nyquist_order=130.0, measure=measure)
        out[measure] = {"end": round(float(e.value), 4), "status": e.status}
    return out


def main():
    jobs = [(c, x, w) for c in CYCLES for x in XS for w in WINDOWS]
    with ProcessPoolExecutor(int(os.environ.get("UFQ_WORKERS", "2"))) as ex:
        rows = list(ex.map(run, jobs))
    import ultrafastq
    json.dump({"settings": {"atom": "hydrogen", "rate_model": "adk", "depletion": True, "pts_per_cycle": 260, "omega": OMEGA,
                            "I_sat_wcm2": ISAT, "top_of_range": 130.0, "library": ultrafastq.__version__},
               "runs": rows}, open(OUT, "w"), indent=1)
    print("written", OUT)


if __name__ == "__main__":
    main()
