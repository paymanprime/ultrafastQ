# SPDX-License-Identifier: MIT
"""The remaining items of the native 3D TDSE: the computations behind the record ``tdse3d_kernels_and_fields``, stored
in docs/data/tdse3d_kernels_and_fields.json.

    python docs/tdse3d_kernels_and_fields.py [velocity|xp|two_colour|weak_colour|bsv|all]

* ``velocity``: the compiled velocity-gauge step (the even sub-steps share their rotation and their banded Cholesky
  factor, branch-free band products) against the plain compiled kernel (``backend="numba-reference"``), at l_max 60
  on the default grid (dr 0.1, 200 bohr): bit-identity over 50 steps, and the time per step of both and of the
  length-gauge interaction, single-threaded and on all cores of the machine that runs it.
* ``xp``: ``tdse3d.run_batch_xp`` (array operations only, parallel cyclic reduction for the Crank-Nicolson
  sweeps) with numpy against the numba batch, three shots on a 60-bohr grid at l_max 20.  With cupy the same code runs
  on a GPU (the requested long runs).
* ``two_colour``: parallel omega + 2 omega along x in the polarized solver against the linear FE-DVR solver
  along z; orthogonal omega - 2 omega (ratio 0.5): the selection rules of the dynamical symmetry (odd harmonics along
  omega's axis, even along 2 omega's) and their leakage through the envelope at 6 and 10 cycles.
* ``weak_colour``: a weak parallel second colour (eps = +-0.01, +-0.02 on the Numerov solver): the part of the
  acceleration odd in eps is first order (its norm doubles, its even-harmonic power quadruples when eps doubles).
* ``bsv``: hydrogen photoelectrons at omega = 0.3 a.u. (two-photon ionization) under single-mode BSV of mean
  peak field 0.0025 a.u., 10-cycle sin^2 shots, the 3D TDSE with tSURFF at 40 bohr on Gauss-gamma nodes (4 and 8): the
  above-threshold peaks of every node, the ensemble and the coherent spectrum at the mean, the enhancement of the
  two- and three-photon peaks against (2n - 1)!!, and the electron-number statistics (g2 of the K = 2 process against
  (4K - 1)!!/((2K - 1)!!)^2 = 35/3)."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "data" / "tdse3d_kernels_and_fields.json"
PKG = Path(__file__).resolve().parents[1] / "src" / "ultrafastq" / "benchmarks" / "data" / "tdse3d_kernels_and_fields.json"


def part_velocity(l_max: int = 60, n_steps: int = 50) -> dict:
    import numba

    from ultrafastq.tdse3d.grid import RadialGrid
    from ultrafastq.tdse3d.propagate import VelocityPairs, coupling_coefficients, length_gauge_step
    g = RadialGrid(0.1, 200.0)
    lv = np.arange(0, l_max + 1)
    c = coupling_coefficients(l_max + 1, 0)[:l_max]
    rng = np.random.default_rng(0)
    phi0 = (rng.normal(size=(lv.size, g.n)) + 1j * rng.normal(size=(lv.size, g.n))) * np.exp(-g.r / 20)[None, :]
    vp = VelocityPairs(g, lv, c)
    A = 0.4 * np.sin(0.02 * np.arange(n_steps))
    out: dict = {"l_max": l_max, "n_radial": int(g.n), "steps": n_steps, "cores": os.cpu_count()}
    states = {}
    for threads in (1, numba.config.NUMBA_NUM_THREADS):
        numba.set_num_threads(int(threads))
        row = {}
        blocks = {bk: [] for bk in ("numba-reference", "numba")}
        phis = {}
        for bk in blocks:
            phi = phi0.copy()
            vp.step(phi, 0.3, 0.05, backend=bk)                               # compile / warm up
            phis[bk] = phi0.copy()
        # the two kernels alternate in blocks of ten steps and each keeps its fastest block: robust to a loaded machine
        for b0 in range(0, n_steps, 10):
            for bk in blocks:
                t0 = time.perf_counter()
                for a in A[b0:b0 + 10]:
                    vp.step(phis[bk], float(a), 0.05, backend=bk)
                blocks[bk].append((time.perf_counter() - t0) / len(A[b0:b0 + 10]))
        for bk in blocks:
            row[bk] = min(blocks[bk])
            states[bk] = phis[bk]
        phi = phi0.copy()
        r = g.r
        length_gauge_step(phi, r, c, 0.05, 0.05)
        t0 = time.perf_counter()
        for a in A:
            length_gauge_step(phi, r, c, float(a), 0.05)
        row["length"] = (time.perf_counter() - t0) / n_steps
        out[f"threads_{int(threads)}"] = {"reference_ms": 1e3 * row["numba-reference"], "fast_ms": 1e3 * row["numba"],
                                          "length_ms": 1e3 * row["length"], "speedup": row["numba-reference"] / row["numba"]}
        print("velocity", threads, out[f"threads_{int(threads)}"], flush=True)
    out["bit_identical"] = bool(np.array_equal(states["numba"], states["numba-reference"]))
    return out


def part_xp() -> dict:
    from ultrafastq.tdse3d.batch import run_batch
    from ultrafastq.tdse3d.pulses import LibraryPulse
    from ultrafastq.tdse3d.solver import TDSE3D
    from ultrafastq.tdse3d.xp_batch import run_batch_xp
    sb = TDSE3D(l_max=20, dr=0.1, r_abs=40.0, width=20.0, n_bound=3, l_bound=2)
    pulses = [LibraryPulse(E0, 0.057, 2) for E0 in (0.04, 0.06, 0.08)]
    t0 = time.perf_counter()
    a = run_batch(sb, pulses, dt=0.05, pts_per_cycle=200)
    t1 = time.perf_counter()
    b = run_batch_xp(sb, pulses, dt=0.05, pts_per_cycle=200)
    t2 = time.perf_counter()
    dev = [float(np.abs(x["acceleration"] - y["acceleration"]).max() / np.abs(x["acceleration"]).max()) for x, y in zip(a, b)]
    ddev = [float(np.abs(x["dipole"] - y["dipole"]).max() / np.abs(x["dipole"]).max()) for x, y in zip(a, b)]
    gdev = [float(abs(x["ground_population"] - y["ground_population"])) for x, y in zip(a, b)]
    out = {"acceleration_dev": dev, "dipole_dev": ddev, "ground_dev": gdev, "pcr_residual": float(b[0]["pcr_residual"]),
           "numba_s": t1 - t0, "xp_numpy_s": t2 - t1, "grid": {"l_max": 20, "dr": 0.1, "r_max": 60.0},
           "shots": [0.04, 0.06, 0.08], "omega": 0.057, "n_cycles": 2}
    print("xp", out, flush=True)
    return out


def _band(h: np.ndarray, S: np.ndarray, n: float, half: float = 0.25) -> float:
    m = np.abs(h - n) < half
    return float(np.trapezoid(S[m], h[m]))


def part_two_colour() -> dict:
    from ultrafastq.numerics.spectra import spectrum_from_acceleration
    from ultrafastq.tdse3d.fedvr import TDSE3DFEDVR, graded_elements
    from ultrafastq.tdse3d.polarized import PolarizedAtom, TwoColourVectorPulse
    from ultrafastq.tdse3d.pulses import TwoColourPulse
    KW = dict(l_max=6, bounds=graded_elements(50.0, inner=2.0, h_inner=0.5, h_outer=4.0), order=8, r_abs=35.0, width=15.0,
              n_bound=3, l_bound=2)
    atom = PolarizedAtom(**KW)
    w, E0 = 0.114, 0.05
    out: dict = {"omega": w, "E0": E0}
    px = atom.run(TwoColourVectorPulse(E0, w, 2, ratio=0.4, phase=0.3, angle=0.0, flat=0.5), dt=0.05, pts_per_cycle=50)
    ref = TDSE3DFEDVR(**KW).run(TwoColourPulse(E0, w, 2, eps=0.4, phi=0.3, ramp_cycles=0.5), dt=0.05, pts_per_cycle=50)
    sc = float(np.abs(ref["dipole"]).max())
    out["parallel"] = {"dev": float(np.abs(px["dipole"][:, 0] - ref["dipole"]).max() / sc),
                       "transverse": float(np.abs(px["dipole"][:, 1:]).max() / sc), "ratio": 0.4, "phase": 0.3, "n_cycles": 2}
    print("parallel", out["parallel"], flush=True)
    orth = {}
    for nc in (6, 10):
        r = atom.run(TwoColourVectorPulse(E0, w, nc, ratio=0.5, angle=0.5 * np.pi, flat=1.0), dt=0.05, pts_per_cycle=60)
        spx = spectrum_from_acceleration(r["t"], r["acceleration"][:, 0], w)
        spy = spectrum_from_acceleration(r["t"], r["acceleration"][:, 1], w)
        rows = []
        for n in range(1, 12):
            rows.append([n, _band(np.asarray(spx["harmonics"]), np.asarray(spx["spectrum"]), n),
                         _band(np.asarray(spy["harmonics"]), np.asarray(spy["spectrum"]), n)])
        orth[str(nc)] = {"bands": rows,
                         "odd_leak": max(x[2] / x[1] for x in rows if x[0] % 2 == 1 and x[0] <= 9),
                         "even_leak": max(x[1] / x[2] for x in rows if x[0] % 2 == 0 and x[0] <= 10)}
        print("orthogonal", nc, orth[str(nc)]["odd_leak"], orth[str(nc)]["even_leak"], flush=True)
    out["orthogonal"] = orth
    return out


def part_weak_colour() -> dict:
    """A weak parallel second colour: the part of the acceleration odd in its amplitude, [a(eps) - a(-eps)] / 2, is
    first order in eps (the even harmonics' source); its norm doubles and its even-harmonic power quadruples when eps
    doubles.  (The power of the full spectrum in the even windows is not quadratic: the wings of the odd harmonics,
    present at eps = 0, interfere with it.)"""
    from ultrafastq.numerics.spectra import spectrum_from_acceleration
    from ultrafastq.tdse3d.pulses import TwoColourPulse
    from ultrafastq.tdse3d.solver import TDSE3D
    w, E0 = 0.114, 0.05
    sol = TDSE3D(l_max=16, dr=0.2, r_abs=40.0, width=20.0, n_bound=3, l_bound=2)
    acc = {}
    for eps in (0.01, -0.01, 0.02, -0.02):
        r = sol.run(TwoColourPulse(E0, w, 6, eps=eps, phi=0.0, ramp_cycles=1.0), dt=0.05, pts_per_cycle=60, omega=w)
        acc[eps] = (np.asarray(r["t"]), np.asarray(r["acceleration"]))
    out: dict = {"omega": w, "E0": E0, "n_cycles": 6}
    rows = {}
    for eps in (0.01, 0.02):
        t, a = acc[eps][0], 0.5 * (acc[eps][1] - acc[-eps][1])
        sp = spectrum_from_acceleration(t, a, w)
        h, S = np.asarray(sp["harmonics"]), np.asarray(sp["spectrum"])
        rows[str(eps)] = {"norm": float(np.sqrt(np.sum(a ** 2))), "even": {str(n): _band(h, S, n) for n in (2, 4, 6, 8)},
                          "odd": {str(n): _band(h, S, n) for n in (1, 3, 5)}}
    out["odd_part"] = rows
    out["norm_ratio"] = rows["0.02"]["norm"] / rows["0.01"]["norm"]
    out["even_power_ratio"] = {n: rows["0.02"]["even"][n] / rows["0.01"]["even"][n] for n in ("2", "4", "6", "8")}
    print("weak colour", out["norm_ratio"], out["even_power_ratio"], flush=True)
    return out


def part_bsv(n_nodes=(4, 8), E0_mean: float = 0.0025) -> dict:
    from ultrafastq.media.tdse3d import TDSEAtom3D
    from ultrafastq.qo_core.adapters import PhotoelectronResponse
    from ultrafastq.strong_field.photoelectron_spectra import (
        ati_peak_yields,
        bsv_moment_ratio,
        electron_number_statistics,
        photoelectron_quadrature,
    )
    w, nc = 0.3, 10.0
    I_mean = E0_mean ** 2 * 3.50944758e16
    med = TDSEAtom3D(grid=dict(l_max=6, dr=0.2, r_abs=60.0, width=30.0, dt=0.05), pts_per_cycle=40)
    x, wq = np.polynomial.legendre.leggauss(16)
    ang = np.arccos(-x)
    en = np.linspace(0.01, 1.3, 260)
    resp = PhotoelectronResponse(omega=w, energies=en, angles=ang, n_cycles=nc, pts_per_cycle=40, medium=med,
                                 surface_radius=40.0, post_time=250.0)
    out: dict = {"omega": w, "n_cycles": nc, "E0_mean": E0_mean, "I_mean_wcm2": I_mean, "energies": [float(en[0]), float(en[-1]), int(en.size)],
                 "angles": "16 Gauss-Legendre nodes in cos theta", "grid": {"l_max": 6, "dr": 0.2, "r_abs": 60.0, "width": 30.0, "dt": 0.05},
                 "surface": 40.0, "post_time": 250.0, "orders": [2, 3, 4]}
    for n in n_nodes:
        t0 = time.perf_counter()
        q = photoelectron_quadrature(resp, I_mean, n_modes=1.0, n_nodes=int(n))
        dPdE_nodes = 2 * np.pi * np.einsum("kea,a->ke", q["node_spectra"], wq)
        dPdE_coh = 2 * np.pi * (q["coherent_spectrum"] @ wq)
        E0s = np.sqrt(q["node_intensities"] / 3.50944758e16)
        peaks = np.array([ati_peak_yields(en, f, w, 0.5, (2, 3, 4), up=e ** 2 / (4 * w ** 2)) for f, e in zip(dPdE_nodes, E0s)])
        coh_peaks = ati_peak_yields(en, dPdE_coh, w, 0.5, (2, 3, 4), up=E0_mean ** 2 / (4 * w ** 2))
        ens_peaks = q["weights"] @ peaks
        total = np.array([np.trapezoid(f, en) for f in dPdE_nodes])
        total_coh = float(np.trapezoid(dPdE_coh, en))
        stats = electron_number_statistics(total, q["weights"], 10 ** 6)
        out[f"nodes_{n}"] = {
            "intensities_wcm2": q["node_intensities"].tolist(), "weights": q["weights"].tolist(), "E0": E0s.tolist(),
            "peak_yields": peaks.tolist(), "total_yields": total.tolist(),
            "ensemble_peaks": ens_peaks.tolist(), "coherent_peaks": coh_peaks.tolist(),
            "enhancement": (ens_peaks / coh_peaks).tolist(),
            "total_enhancement": float(q["weights"] @ total / total_coh), "electron_g2_1e6_atoms": stats["g2"],
            "electron_fano_1e6_atoms": stats["fano"], "electron_mean_1e6_atoms": stats["mean"],
            "two_photon_scaling": (peaks[:, 0] / E0s ** 4 / (coh_peaks[0] / E0_mean ** 4)).tolist(),
            "runtime_s": time.perf_counter() - t0}
        print("bsv", n, {k: out[f"nodes_{n}"][k] for k in ("enhancement", "total_enhancement", "electron_g2_1e6_atoms")}, flush=True)
    out["closed_forms"] = {"peak_enhancement": [bsv_moment_ratio(n) for n in (2, 3, 4)], "electron_g2_K2": (1 - 1e-6) * 105 / 9}
    return out


def main(which: str = "all") -> None:
    data = {}
    if which in ("velocity", "all"):
        data["velocity"] = part_velocity()
    if which in ("xp", "all"):
        data["xp"] = part_xp()
    if which in ("two_colour", "all"):
        data["two_colour"] = part_two_colour()
    if which in ("weak_colour", "all"):
        data["weak_colour"] = part_weak_colour()
    if which in ("bsv", "all"):
        data["bsv"] = part_bsv()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fresh = json.loads(OUT.read_text()) if OUT.exists() else {}
    fresh.update(data)
    OUT.write_text(json.dumps(fresh, indent=1))
    PKG.write_text(json.dumps(fresh, indent=1))
    print("wrote", OUT, PKG)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
