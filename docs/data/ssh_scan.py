"""Resumable N-scan of the SSH contrasts: harmonic-3 yield and near-gap squeezing coefficient, both phases (Case III).

    python docs/data/ssh_scan.py [budget_s] [job ...]      # -> docs/data/ssh_scan.json

A job is ``<open|ring>:<cells>:<top|triv>:<intracell offset>``. Without jobs the scan runs the 26 of the stored file
(about 41 minutes on one core); without a budget it runs them all. Each finished job is written at once, so an
interrupted scan resumes."""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
from ultrafastq.media import SSHChain  # noqa: E402
from ultrafastq.media.sbe_multiband import harmonic_yields  # noqa: E402
from ultrafastq.qed import squeezing_spectrum  # noqa: E402

OUT = os.path.join(HERE, "ssh_scan.json")
JOBS = [f"open:{n}:{p}:0.5" for n in (6, 10, 14, 20, 30, 40, 60) for p in ("top", "triv")]
JOBS += [f"ring:40:{p}:{b}" for b in ("0.5", "0.4") for p in ("top", "triv")]
JOBS += [f"open:40:{p}:0.4" for p in ("top", "triv")]
JOBS += [f"open:{n}:{p}:0.5" for n in (80, 100, 150) for p in ("top", "triv")]
budget = float(sys.argv[1]) if len(sys.argv) > 1 else float("inf")
jobs = sys.argv[2:] or JOBS
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
w, g = 0.02, 0.05
grid = np.linspace(2.5 * w, 5.5 * w, 25)
t0 = time.time()
for job in jobs:
    if job in res:
        continue
    if time.time() - t0 > budget:
        break
    kind, N, phase, b = job.split(":")
    N, b = int(N), float(b)
    v, ww = (0.06, 0.10) if phase == "top" else (0.10, 0.06)
    ch = SSHChain(n_cells=N, v=v, w=ww, intracell_offset=b, periodic=(kind == "ring"))
    t1 = time.time()
    sq = squeezing_spectrum(ch, 0.002, w, grid, coupling=g, n_cycles=4, pts_per_cycle=60, gauge=("velocity" if kind == "ring" else "length"))
    coef = (np.asarray(sq["abs_m"]) - np.asarray(sq["n"])) / g**2
    h = harmonic_yields({"harmonics": sq["harmonics"], "spectrum": sq["spectrum"]}, (3, 5))
    res[job] = {"coef_max": float(np.max(coef)), "h3": float(h[3]), "h5": float(h[5]), "secs": round(time.time() - t1, 1)}
    json.dump(res, open(OUT, "w"), indent=1)
    print(job, res[job], flush=True)
