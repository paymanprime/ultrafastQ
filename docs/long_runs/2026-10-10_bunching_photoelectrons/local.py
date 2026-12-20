"""The photoelectron and bunching runs: the local computations that
docs/long_runs/2026-10-10_bunching_photoelectrons/analysis.py compares with the returned runs.

* ``local/r8_2_sfa.npz``: the SFA of R8-2's pulses (argon, 8-cycle sin^2 at 800 nm, 0.35, 0.5 and 0.7 x 4.25e14 W/cm^2)
  on the 3D runs' energy grid and their two extreme angles: the Yukawa core (Z = 1, screening 1) with and without the
  p-shell PPT depletion, and the Tong-Lin core of the 3D TDSE (``core=TongLin("Ar")``) with depletion; at least 300 time
  points per cycle and the alias-free number up to the top of the grid. About 8 min.
* ``local/r8_4_midfields.json``: the zone-averaged ZnO spectra (the 25 transverse lines of R8-4's worker: a closed
  5 x 5 grid of the transverse zone with equal weights, ``kp_transverse_lines(material, 5, endpoint=True)``) at the
  geometric midpoints of the round's field grid between 0.28 and 0.62 V/A, near the breakdown fields, against which the
  merge's log-log interpolation in the field is tested. About 12 min. The stored file was computed with the SolidResponse
  amplitudes of the runs' spectra, which carry a static final polarization (ultrafastq 2.12.9); the library's
  amplitudes, with the field-free decay after the pulse, do not match the runs' spectra, so reproduce.toml keeps the
  file as a stored result.

Usage: ``python docs/long_runs/2026-10-10_bunching_photoelectrons/local.py [r8_2] [r8_4]`` (both by default); outputs that exist are kept.
"""
import dataclasses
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


def r8_2():
    from ultrafastq.semiclassical.sfa_photoelectrons import alias_free_points, sfa_photoelectron_amplitudes
    from ultrafastq.tdse3d import TongLin
    path = os.path.join(OUT, "r8_2_sfa.npz")
    if os.path.exists(path):
        return
    z = np.load(os.path.join(RAW, "r8_2.npz"))
    out = {}
    for x in (0.35, 0.5, 0.7):
        stem = f"r8_2_x{x:g}_m0_length_dt1"
        E = np.asarray(z[f"{stem}__energies"], float)
        ct = np.asarray(z[f"{stem}__cos_theta"], float)
        I = float(z[f"{stem}__intensity"])
        T = 2 * np.pi / W800
        n = max(8 * 300 + 1, alias_free_points(8 * T, np.sqrt(I / AU) / W800, IP_AR, float(E.max())))     # alias-free to the grid's top
        t = np.linspace(0, 8 * T, n)
        F = np.sqrt(I / AU) * np.sin(np.pi * t / t[-1]) ** 2 * np.cos(W800 * t)
        th = np.arccos(np.array([ct.max(), ct.min()]))
        for tag, kw in (("yukawa_depl", dict(rate_model="ppt_p")), ("yukawa_nodepl", {}), ("tonglin_depl", dict(rate_model="ppt_p", core=TongLin("Ar")))):
            t0 = time.time()
            r = sfa_photoelectron_amplitudes(F, t, IP_AR, E, th, rescattering=True, screening=1.0, omega=W800, **kw)
            out[f"x{x:g}_{tag}__density"] = r["density"]
            out[f"x{x:g}_{tag}__density_direct"] = r["density_direct"]
            out[f"x{x:g}_{tag}__alias_free_up_to"] = np.asarray(r["alias"]["free_up_to"])
            print(f"R8-2 SFA x = {x} {tag}: {time.time() - t0:.0f} s", flush=True)
        out[f"x{x:g}__energies"] = E
        out[f"x{x:g}__angles"] = th
        out[f"x{x:g}__intensity"] = np.asarray(I)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(path, **out)


def r8_4():
    from ultrafastq.solids.materials import material
    from ultrafastq.solids.response import SolidResponse
    from ultrafastq.solids.saturation import kp_transverse_lines
    path = os.path.join(OUT, "r8_4_midfields.json")
    if os.path.exists(path):
        return
    W3250, VPA = 45.5634 / 3250.0, 0.0194469
    grid = np.geomspace(0.01, 2.0, 40)                     # R8-4's common field grid (V/A)
    mid = np.sqrt(grid[:-1] * grid[1:])
    out = {}
    for mname in ("ZnO:Gamma-A", "ZnO:Gamma-M"):
        mat = material(mname)
        tag = mname.replace(":", "_").replace("-", "")
        out[tag] = {}
        for i in [i for i in range(mid.size) if 0.28 <= mid[i] <= 0.62]:
            F = float(mid[i]) * VPA
            T = 8.0 * 2 * np.pi / W3250
            t0 = time.time()
            tot = inter = 0.0
            for bm, wt in kp_transverse_lines(mat, 5, endpoint=True):      # the runs' grid: 25 lines, equal weights
                sr = SolidResponse(dataclasses.replace(mat, band_model=bm), W3250, n_cycles=8.0, pts_per_cycle=300, orders=list(range(1, 41)), n_k=128)
                b = sr.response([lambda tt: F * np.sin(np.pi * np.asarray(tt) / T) ** 2 * np.cos(W3250 * np.asarray(tt))],
                                ("harmonic_intensities", "interband_intensities"))
                tot = tot + wt * np.asarray(b["harmonic_intensities"][0])
                inter = inter + wt * np.asarray(b["interband_intensities"][0])
            out[tag][f"{mid[i]:.6f}"] = {"index_below": i, "harmonic": np.asarray(tot).tolist(), "interband": np.asarray(inter).tolist()}
            print(f"R8-4 {mname} {mid[i]:.4f} V/A: {time.time() - t0:.0f} s", flush=True)
    os.makedirs(OUT, exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    which = sys.argv[1:] or ["r8_2", "r8_4"]
    for name in which:
        {"r8_2": r8_2, "r8_4": r8_4}[name]()
