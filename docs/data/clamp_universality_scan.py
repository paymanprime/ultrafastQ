"""Scan of the clamp factor c (manuscript Fig. 2(c), SM table "Scaling of the clamp"): the points of
ultrafastq.workflows.clamp.POINTS in one process, one after the other.

Every point uses ultrafastq.casestudies.clamp_factor's algorithm: saturation by 90% ground-state depletion, the -25 dB
end with the plateau level over H11..N_c on both sides, ensemble ends at fixed fractions of I_sat, c from the
single-atom curve.  The scan is the library's (ultrafastq.workflows.clamp.run_point); the workflow
workflows/clamp_scan computes the same points in jobs, bit for bit, and is the way to run the long ones.

Usage (from the repository root):
    python docs/data/clamp_universality_scan.py <point> [<point> ...]      # e.g. H_800_8c_M1_adk H_800_32c_M1_adk
Output: docs/data/clamp_universality/<point>.json."""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from ultrafastq.workflows.clamp import run_point  # noqa: E402

OUT = os.path.join(HERE, "clamp_universality")

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name in sys.argv[1:]:
        t0 = time.time()
        r = run_point(name)
        json.dump(r, open(os.path.join(OUT, f"{name}.json"), "w"), indent=1)
        print(name, f"I_sat {r['I_sat_wcm2']:.3e} level {r['clamp_level']:.1f} c {r['c']:.2f} ({time.time() - t0:.0f} s)", flush=True)
