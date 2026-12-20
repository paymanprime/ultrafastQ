# SPDX-License-Identifier: MIT
"""The numbers of the multimode truncated Wigner and of the jet and its second-order closure.

* ``multimode_wigner``: the values of the theory-core checks (``records_methods.multimode_wigner_values``);
* ``argon`` and ``neon_qed``, the jet: argon H19 under single-mode BSV (the SFA grid questions), the jet's gain over pressure
  and length with and without focal averaging, the absorption-limited gain; neon with the dipoles and the intrinsic
  variances of the few-mode QED engine (``correlations.jet.qed_emitter_grid``, H15 and H17 of the 1D neon atom);
* ``closure``: the exact propagation of N = 1-6 two-level emitters (the paper's emitter, 192 branches) against the
  second-order closure, branch by branch and global.

Writes ``docs/data/multimode_wigner_jet.json`` and the package copy.

    python docs/multimode_wigner_jet.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTS = (ROOT / "docs" / "data" / "multimode_wigner_jet.json", ROOT / "src" / "ultrafastq" / "benchmarks" / "data" / "multimode_wigner_jet.json")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, complex):
        return [x.real, x.imag]
    return x


def argon(out):
    from ultrafastq.correlations.jet import absorption_limited_gain, jet_decomposition, jet_scan, jet_shells
    from ultrafastq.propagation.macroscopic_bsv import single_atom_grid
    grid = single_atom_grid(np.geomspace(2e13, 6e15, 36), Ip=0.5792, omega=0.057, n_cycles=8, pts_per_cycle=300, rate_model="adk")
    base = {}
    for s1 in (0.31, 0.5, 0.86):
        d = jet_decomposition(jet_shells(grid, 1.5e14, 19, share=s1, pressure_bar=0.1, length_m=1e-3, n_shots=400))
        base[str(s1)] = {k: d[k] for k in ("share", "law", "gain", "F_eff", "tau", "N_c", "s_bar", "probability_clipped")}
    scan = jet_scan(grid, 1.5e14, 19, share=0.86, pressures_bar=(0.001, 0.01, 0.1, 1.0), lengths_m=(1e-4, 1e-3, 1e-2), n_shots=200)
    long_jet = jet_decomposition(jet_shells(grid, 1.5e14, 19, n_modes=0, share=0.5, pressure_bar=0.1, length_m=0.2, focal=False,
                                            phase_matching="no_plasma"))
    out["argon_h19"] = {"setup": "argon (SFA with depletion, ADK, 8 cycles at 800 nm), H19, single-mode BSV of mean 1.5e14 W/cm^2, "
                                 "thin target at focus, 0.1 bar and 1 mm unless scanned; full-sphere collection",
                        "base": base, "scan_share_for_s1_0.86": scan,
                        "absorption_limited_gain_no_plasma": absorption_limited_gain(19, 0.0, gas="Ar", pressure_bar=0.1),
                        "long_jet_gain_no_plasma": long_jet["gain"]}
    log("argon jet")


def neon_qed(out):
    from ultrafastq.correlations.jet import jet_decomposition, jet_shells, qed_emitter_grid
    I = np.geomspace(2e13, 4e14, 8)
    g = qed_emitter_grid(I, orders=(15, 17))
    log("QED table")
    jets = {}
    for q in (15, 17):
        d = jet_decomposition(jet_shells(g, 1e14, q, gas="Ne", pressure_bar=0.1, length_m=1e-3, n_shots=400))
        k = int(np.argmin(np.abs(I - 1e14)))
        col = (15, 17).index(q)
        jets[f"H{q}"] = {**{k2: d[k2] for k2 in ("share", "law", "gain", "F_eff", "tau", "N_c", "s_bar", "probability_clipped")},
                         "single_atom_share_at_the_nearest_grid_intensity": float(g["share"][k, col]),
                         "nearest_grid_intensity": float(I[k])}
    out["neon_qed"] = {"setup": "1D neon model atom (qedhhg.HarmonicModeQED: box 90, spacing 0.15, coupling 0.05, two cycles at 800 nm, "
                                "two quanta per mode), H15 and H17; neon jet 0.1 bar, 1 mm, single-mode BSV of mean 1e14 W/cm^2",
                       "table": {"intensities": I, "coherent": g["spectra"], "intrinsic": g["intrinsic"], "share": g["share"],
                                 "eta": g["eta_peak"], "Ip": g["Ip"], "settings": g["settings"]},
                       "jet": jets}


def closure(out):
    from ultrafastq.correlations.jet import closure_scan
    out["closure"] = closure_scan((1, 2, 3, 4, 6), n_branches=192)
    log("closure scan")


def multimode_wigner(out):
    from ultrafastq.benchmarks.records_methods import multimode_wigner_values
    out["multimode_wigner"] = multimode_wigner_values()
    log("multimode truncated Wigner")


if __name__ == "__main__":
    parts = sys.argv[1:] or ["multimode_wigner", "argon", "neon_qed", "closure"]
    out: dict = {}
    if OUTS[0].is_file():
        out = json.loads(OUTS[0].read_text())
    for p in parts:
        globals()[p](out)
    for path in OUTS:
        path.write_text(json.dumps(jsonable(out), indent=1) + "\n")
        log(f"wrote {path}")
