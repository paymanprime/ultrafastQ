# SPDX-License-Identifier: MIT
"""The strongest point of the gain scan of the independent-code runs, converged in the step: the
computation behind the check
``strong_coupling_converges_in_the_step`` of the record ``maxwell_bloch_cascade_domain``, stored in
docs/data/maxwell_bloch_gain.json.

    python docs/maxwell_bloch_gain.py

The medium of cell maxwell-bloch-linear-closure (200 emitters in 40 slices, Gamma_u 1, Gamma_l 5, all excited) at 64
times its coupling (gamma 0.064, gamma n = 12.8 over the unit length), tau 0-2 in 20 intervals: without a stability
bound the integrator gives NaN from its first step; with it, 29 steps per interval (finite, the photons 8 % above a
run with 116 on independent noise).  Here both noise variants run 400 trajectories at 29, 58, 116, 232 and 464 steps per interval on one
noise path per trajectory (``simulate(..., brownian_steps=464)``: the increments of the finest step aggregated exactly
onto the coarser ones), so the photons of two step counts differ by the step error alone."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "data" / "maxwell_bloch_gain.json"
PKG = Path(__file__).resolve().parents[1] / "src" / "ultrafastq" / "benchmarks" / "data" / "maxwell_bloch_gain.json"
STEPS = (29, 58, 116, 232, 464)


def run(variant: str, n_traj: int = 400, seed: int = 64) -> dict:
    from ultrafastq.propagation import maxwell_bloch as MB
    tau = np.linspace(0.0, 2.0, 21)
    med = MB.MaxwellBlochMedium(atoms=200.0, gamma=64 * 8.0 / 8000.0, gamma_u=1.0, gamma_l=5.0, n_slices=40)
    out: dict = {"variant": variant, "n_traj": n_traj, "seed": seed, "coupling_over_c12": 64, "brownian_steps": STEPS[-1], "steps": {}}
    prev = None
    for st in STEPS:
        t0 = time.perf_counter()
        r = MB.simulate(med, tau, n_traj, variant=variant, seed=seed, substeps=st, brownian_steps=STEPS[-1])
        ph = np.asarray(r["photons"])
        row = {"steps_used": int(r["diagnostics"]["substeps"]), "photons": float(ph.mean()), "photons_se": float(ph.std() / np.sqrt(ph.size)),
               "finite": bool(all(np.all(np.isfinite(np.asarray(r[k]))) for k in ("flux", "flux2", "g2", "pop_u", "photons"))),
               "populations_in_range": bool(np.all((r["pop_u"] >= 0.0) & (r["pop_u"] <= 1.0))),
               "depletion_end": float(1.0 - np.mean(r["pop_u"][-1]) / np.exp(-tau[-1])),
               "g2_end": float(r["g2"][-1]), "peak_flux": float(np.max(r["flux"])), "runtime_s": time.perf_counter() - t0}
        if prev is not None:
            row["change"] = float(ph.mean() - prev.mean())
            row["pathwise_rms_change"] = float(np.sqrt(np.mean((ph - prev) ** 2)))
        out["steps"][str(st)] = row
        prev = ph
        print(variant, st, {k: row[k] for k in row if k in ("photons", "photons_se", "change", "pathwise_rms_change", "runtime_s")}, flush=True)
    return out


def main() -> None:
    data = {v: run(v) for v in ("hermitian", "phenomenological")}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, indent=1))
    PKG.write_text(json.dumps(data, indent=1))
    print("wrote", OUT, PKG)


if __name__ == "__main__":
    main()
