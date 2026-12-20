"""The argon single-atom grids of the experiment-facing, focusing, detection and observability tables, recomputed
with the current p-shell rates (task R7-3 of the native 3D TDSE runs, completed locally).

The stored grids predate the f(1, +-1) correction of the p-shell angular factor, which raises the closed-shell rate by
about 4 % near saturation. Task R7-3 recomputed the clamp factors of the five p-shell points on the cluster; task R7-14
recomputed the 1600 nm grid at four CEPs. This script recomputes the grids themselves with the library's
``single_atom_grid`` at the stored settings and intensities, so that every table built on them can be rerun:

* ``argon_grid_800nm.npz``: 800 nm, 8 cycles, ppt_p (closed shell), 500 samples per cycle, the 40 stored intensities;
* ``argon_grid_1600nm.npz``: 1600 nm (omega 0.0285), 13 cycles, ppt_p, 1800 samples per cycle, the 47 stored intensities.

The per-orbital grid (``clamp_focusing_grid_ar800_ppt_p1.npz``) is ``docs/clamp_focusing.py grids``'s: it is computed from the
intensities of ``argon_grid_800nm.npz`` with the current rates whenever it is missing.

Controls: the s-state ADK grid (``clamp_focusing_grid_ar800_adk.npz``, no p-shell factor) is recomputed at three
intensities and must equal the stored points (kept in ``argon_grids_2149.npz``, so that the rule reads no output of
clamp_focusing, which runs after it) within 1e-6 above 1e-12 of each spectrum's maximum (down to the floor, at 1e-8, the
comparison failed on another CPU with a relative difference of 4.66: task R8-11 of the headroom and replica runs); the
1600 nm grid is compared with the CEP-0 grid of task R7-14 (cluster, ultrafastq 2.8.2). The grids before the correction
(ultrafastq 2.14.9) are kept in ``docs/long_runs/2026-10-09_native_tdse3d/data/argon_grids_2149.npz`` (intensities, depletion and the spectra over the
compared bands), so that the script reruns from stored inputs (level 2 of the reproduction removes its outputs first)
and its comparison does not depend on which grids are in place. The saturation intensities (90 % depletion at the end of
the pulse) of the grids before and after the correction are written to ``docs/long_runs/2026-10-09_native_tdse3d/data/argon_grids.json``.
About 15 minutes on two cores.

Usage: ``python docs/long_runs/2026-10-09_native_tdse3d/argon_grids.py [800|1600|all]``.
"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(ROOT, "docs", "data")
RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SUMMARY = os.path.join(RUNS, "argon_grids.json")
OLD = os.path.join(RUNS, "argon_grids_2149.npz")      # the grids before the p-shell correction (ultrafastq 2.14.9)
KEEP = ("intensities", "harmonics", "spectra", "eta_end", "eta_peak")


def _one(job):
    from ultrafastq.propagation.macroscopic_bsv import single_atom_grid
    intensity, kw = job
    g = single_atom_grid([intensity], **kw)
    return float(intensity), np.asarray(g["harmonics"]), np.asarray(g["spectra"][0]), float(g["eta_end"][0]), float(g["eta_peak"][0])


def _save(name, g):
    """Atomically (other scripts read the grids while this one runs)."""
    tmp = os.path.join(DATA, name + ".tmp.npz")
    np.savez_compressed(tmp, **{k: g[k] for k in KEEP})
    os.replace(tmp, os.path.join(DATA, name))


def _grid(intensities, workers, **kw):
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_one, [(float(i), kw) for i in intensities]))
    rows.sort(key=lambda r: r[0])
    h0 = rows[0][1]
    assert all(np.array_equal(r[1], h0) for r in rows)
    return {"intensities": np.array([r[0] for r in rows]), "harmonics": h0, "spectra": np.array([r[2] for r in rows]),
            "eta_end": np.array([r[3] for r in rows]), "eta_peak": np.array([r[4] for r in rows])}


def isat(intensities, eta_end, level=0.9):
    """90 % depletion at the end of the pulse: ln(-ln(1 - eta)) interpolated monotonically in ln I."""
    from scipy.interpolate import PchipInterpolator
    from scipy.optimize import brentq
    I, D = np.asarray(intensities, float), np.asarray(eta_end, float)
    m = (D > 1e-6) & (D < 0.9999)
    x, y = np.log(I[m]), np.log(-np.log1p(-D[m]))
    p = PchipInterpolator(x, y)
    return float(np.exp(brentq(lambda v: p(v) - np.log(-np.log(1.0 - level)), x.min(), x.max())))


def main(which="all"):
    import ultrafastq
    workers = int(os.environ.get("UFQ_WORKERS", "2"))
    summary = {"library": ultrafastq.__version__}
    o = np.load(OLD)
    if which in ("800", "all"):
        I0, S0, D0 = o["adk_control_intensities"], o["adk_control_spectra"], o["adk_control_eta_end"]
        ctrl = _grid(I0, workers, Ip=0.5792, omega=0.057, n_cycles=8.0, pts_per_cycle=500, rate_model="adk")
        keep = S0 >= 1e-12 * S0.max(axis=1, keepdims=True)
        dev = float(np.max((np.abs(ctrl["spectra"] - S0) / np.maximum(np.abs(S0), 1e-300))[keep]))
        summary["control_adk_800nm"] = {"intensities": ctrl["intensities"].tolist(), "max_rel_difference": dev, "compared_above": 1e-12,
                                        "eta_end_difference": float(np.max(np.abs(ctrl["eta_end"] - D0)))}
        assert dev < 1e-6, f"the s-state ADK control differs from the stored points by {dev:.2e}"
        for name, rm in (("argon_grid_800nm.npz", "ppt_p"),):                 # the per-orbital grid is clamp_focusing.py's (grids)
            prev = {k: o[f"m3_{k}"] for k in ("intensities", "band_harmonics", "band_spectra", "eta_end")}
            t0 = time.time()
            g = _grid(prev["intensities"], workers, Ip=0.5792, omega=0.057, n_cycles=8.0, pts_per_cycle=500, rate_model=rm)
            band = (g["harmonics"] >= 11) & (g["harmonics"] <= 60)
            assert np.array_equal(g["harmonics"][band], prev["band_harmonics"])
            ratio = np.median(g["spectra"][:, band] / np.maximum(prev["band_spectra"], 1e-300), axis=1)
            summary[name] = {"rate_model": rm, "points": int(len(g["intensities"])), "seconds": round(time.time() - t0, 1),
                             "I_sat_new": isat(g["intensities"], g["eta_end"]), "I_sat_old": isat(prev["intensities"], prev["eta_end"]),
                             "median_spectrum_ratio_H11_60": {"min": float(ratio.min()), "max": float(ratio.max())},
                             "eta_end_max_change": float(np.max(np.abs(g["eta_end"] - prev["eta_end"])))}
            _save(name, g)
            print("wrote", name, summary[name], flush=True)
    if which in ("1600", "all"):
        prev = {k: o[f"m4_{k}"] for k in ("intensities", "band_harmonics", "band_spectra", "eta_end")}
        t0 = time.time()
        g = _grid(prev["intensities"], workers, Ip=0.5792, omega=0.0285, n_cycles=13.0, pts_per_cycle=1800, rate_model="ppt_p")
        band = (g["harmonics"] >= 11) & (g["harmonics"] <= 200)
        assert np.allclose(g["harmonics"][band], prev["band_harmonics"], rtol=0, atol=1e-6)
        ratio = np.median(g["spectra"][:, band] / np.maximum(prev["band_spectra"], 1e-300), axis=1)
        row = {"rate_model": "ppt_p", "points": int(len(g["intensities"])), "seconds": round(time.time() - t0, 1),
               "I_sat_new": isat(g["intensities"], g["eta_end"]), "I_sat_old": isat(prev["intensities"], prev["eta_end"]),
               "median_spectrum_ratio_H11_200": {"min": float(ratio.min()), "max": float(ratio.max())},
               "eta_end_max_change": float(np.max(np.abs(g["eta_end"] - prev["eta_end"])))}
        r14 = os.path.join(RUNS, "raw", "r7_14_cep0.npz")
        if os.path.exists(r14):                     # the CEP-0 grid of task R7-14 (cluster, ultrafastq 2.8.2), the same settings
            c = np.load(r14)
            assert np.allclose(c["intensity"], g["intensities"], rtol=1e-12)
            mine = g["spectra"][c["rows"]]
            floor = 1e-12 * np.abs(mine).max(axis=1, keepdims=True)
            sel = np.abs(mine) > floor
            rel = np.abs(c["spectra"] - mine)[sel] / np.abs(mine)[sel]
            row["against_r7_14_cep0"] = {"rows": c["rows"].tolist(), "max_rel_difference_above_1e-12_of_peak": float(np.max(rel)),
                                         "ionization_max_difference": float(np.max(np.abs(c["ionization_fraction"] - g["eta_end"])))}
        summary["argon_grid_1600nm.npz"] = row
        _save("argon_grid_1600nm.npz", g)
        print("wrote argon_grid_1600nm.npz", row, flush=True)
    os.makedirs(os.path.dirname(SUMMARY), exist_ok=True)
    json.dump(summary, open(SUMMARY, "w"), indent=1)
    print("written", SUMMARY)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
