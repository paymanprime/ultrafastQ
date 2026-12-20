# SPDX-License-Identifier: MIT
"""Stored comparisons of the 3D TDSE methods: irECS against a large box, and the selection rules of circular and
bicircular drivers in 3D.

    python docs/tdse3d_methods.py [irecs|polarization|batch|all]

Writes ``docs/data/tdse3d_methods.json`` (and the packaged copy ``src/ultrafastq/benchmarks/data/tdse3d_methods.json``); every
part merges its own keys, so parts can run separately.

* ``irecs``: hydrogen, velocity gauge, 400 nm (omega = 0.114), E0 = 0.05 a.u., two sin^2 cycles and 40 a.u. field-free,
  l_max = 10.  irECS (R0 = 25 bohr, theta = 0.3 and 0.5, 20-30 infinite-element functions) against the unscaled box of
  the same inner elements extended to 400 bohr (Dirichlet; nothing returns within the run): the inner dipole, the inner
  norm and the final ground-state population; and the length-gauge FE-DVR with its Qprop absorber (r_abs = 100,
  width = 100) for the gauge-invariant ground-state population.
* ``polarization``: hydrogen (l_max = 6, r <= 50 bohr): the dipole spectra of linear and circular flat-top drivers
  (omega = 0.3, E0 = 0.06, 8 cycles) and of a counter-rotating bicircular driver (omega = 0.15 and 0.3, 0.05 each, 16 cycles of
  omega; a shorter flat top lets the envelope's spectral leakage dilute the helicities of the weak lines).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = [ROOT / "docs" / "data" / "tdse3d_methods.json", ROOT / "src" / "ultrafastq" / "benchmarks" / "data" / "tdse3d_methods.json"]


def part_irecs() -> dict:
    from ultrafastq.tdse3d.fedvr import TDSE3DFEDVR, graded_elements
    from ultrafastq.tdse3d.irecs import ECSRadialBasis, ECSVelocityAtom
    from ultrafastq.tdse3d.pulses import LibraryPulse
    R0, lmax = 25.0, 10
    inner = graded_elements(R0, inner=2.0, h_inner=0.5, h_outer=2.5)
    big = np.concatenate([inner, R0 + 2.5 * np.arange(1, int(375 / 2.5) + 1)])
    pulse = LibraryPulse(0.05, 0.114, 2)
    t0 = time.perf_counter()
    ref_atom = ECSVelocityAtom(basis=ECSRadialBasis(big, order=8, R0=R0), l_max=lmax, n_bound=3)
    ref = ref_atom.run(pulse, dt=0.05, pts_per_cycle=50, post_time=40.0)
    out = {"setup": {"R0": R0, "l_max": lmax, "E0": 0.05, "omega": 0.114, "n_cycles": 2, "post_time": 40.0, "dt": 0.05,
                     "reference_box": 400.0, "reference_points": int(ref_atom.basis.n)},
           "reference": {"ground_population": ref["ground_population"], "inner_norm_final": ref["inner_norm_final"],
                         "seconds": time.perf_counter() - t0}, "irecs": []}
    for theta, n_inf, alpha in ((0.3, 20, 0.5), (0.5, 30, 0.5)):
        t0 = time.perf_counter()
        at = ECSVelocityAtom(basis=ECSRadialBasis(inner, order=8, R0=R0, theta=theta, n_inf=n_inf, alpha=alpha), l_max=lmax, n_bound=3)
        r = at.run(pulse, dt=0.05, pts_per_cycle=50, post_time=40.0)
        out["irecs"].append({"theta": theta, "n_inf": n_inf, "alpha": alpha, "points": int(at.basis.n),
                             "dipole_dev": float(np.max(np.abs(r["dipole"] - ref["dipole"])) / np.max(np.abs(ref["dipole"]))),
                             "norm_dev": float(np.max(np.abs(r["norm_inner"] - ref["norm_inner"]))),
                             "ground_dev": float(r["ground_population"] - ref["ground_population"]), "seconds": time.perf_counter() - t0})
        print("irecs", out["irecs"][-1], flush=True)
    t0 = time.perf_counter()
    cap = TDSE3DFEDVR(l_max=lmax, bounds=graded_elements(200.0, inner=2.0, h_inner=0.5, h_outer=2.5), order=8, r_abs=100.0,
                      width=100.0, n_bound=3, l_bound=2).run(pulse, dt=0.05, pts_per_cycle=50)
    out["length_gauge_cap"] = {"ground_population": float(cap["ground_population"]), "seconds": time.perf_counter() - t0,
                               "difference_to_reference": float(cap["ground_population"] - ref["ground_population"])}
    print("cap", out["length_gauge_cap"], flush=True)
    return out


def part_polarization() -> dict:
    from ultrafastq.tdse3d.fedvr import graded_elements
    from ultrafastq.tdse3d.polarized import BicircularPulse, PolarizedAtom, PolarizedPulse
    atom = PolarizedAtom(l_max=6, bounds=graded_elements(50.0, inner=2.0, h_inner=0.5, h_outer=4.0), order=8, r_abs=35.0, width=15.0,
                         n_bound=3, l_bound=2)

    def lines(res, w, qs):
        d, t = res["dipole"], res["t"]
        F = np.fft.rfft(d * np.hanning(len(t))[:, None], axis=0)
        f = 2 * np.pi * np.fft.rfftfreq(len(t), t[1] - t[0]) / w
        out = {}
        for q in qs:
            sel = np.abs(f - q) < 0.25
            dp, dm = F[sel, 0] + 1j * F[sel, 1], F[sel, 0] - 1j * F[sel, 1]
            out[str(q)] = {"power": float(np.max(np.sum(np.abs(F[sel]) ** 2, axis=1))), "plus": float(np.max(np.abs(dp) ** 2)),
                           "minus": float(np.max(np.abs(dm) ** 2))}
        return out
    res = {}
    for name, pulse in (("linear", PolarizedPulse(0.06, 0.3, 8, axis="x", flat=2.0)), ("circular", PolarizedPulse(0.06, 0.3, 8, eps=1.0, flat=2.0))):
        t0 = time.perf_counter()
        res[name] = lines(atom.run(pulse, dt=0.05, pts_per_cycle=40), 0.3, (1, 2, 3, 4, 5))
        res[name]["seconds"] = time.perf_counter() - t0
        print(name, res[name], flush=True)
    t0 = time.perf_counter()
    res["bicircular"] = lines(atom.run(BicircularPulse(0.05, 0.15, 16, ratio=1.0, flat=2.0), dt=0.05, pts_per_cycle=60), 0.15, range(1, 9))
    res["bicircular"]["n_cycles"] = 16
    res["bicircular"]["seconds"] = time.perf_counter() - t0
    print("bicircular", res["bicircular"], flush=True)
    return res


def part_batch() -> dict:
    """The JAX comparison (stored for environments without JAX) and the wall time of a batch against single runs with
    the threads numba is given (NUMBA_NUM_THREADS)."""
    import os

    from ultrafastq.tdse3d.batch import run_batch, run_batch_jax
    from ultrafastq.tdse3d.pulses import LibraryPulse
    from ultrafastq.tdse3d.solver import TDSE3D
    sb = TDSE3D(l_max=8, dr=0.2, r_abs=30.0, width=15.0, n_bound=3, l_bound=2)
    pulses = [LibraryPulse(E0, 0.114, 1) for E0 in (0.03, 0.06, 0.09)]
    single = [sb.run(p, dt=0.05, pts_per_cycle=40) for p in pulses]
    jx = run_batch_jax(sb, pulses, dt=0.05, pts_per_cycle=40)
    out = {"jax": {"dipole_dev": max(float(np.max(np.abs(a["dipole"] - b["dipole"])) / np.max(np.abs(a["dipole"]))) for a, b in zip(single, jx)),
                   "backend": jx[0]["backend"]}}
    s = TDSE3D(l_max=20, dr=0.2, r_abs=60.0, width=30.0, n_bound=3, l_bound=2)
    shots = [LibraryPulse(0.03 + 0.005 * i, 0.114, 2) for i in range(8)]
    run_batch(s, shots[:1], dt=0.05, pts_per_cycle=5)
    t0 = time.perf_counter()
    for p in shots:
        s.run(p, dt=0.05, pts_per_cycle=50)
    t_single = time.perf_counter() - t0
    t0 = time.perf_counter()
    run_batch(s, shots, dt=0.05, pts_per_cycle=50)
    t_batch = time.perf_counter() - t0
    out["timing"] = {"threads": os.environ.get("NUMBA_NUM_THREADS", "default"), "shots": len(shots), "single_seconds": t_single,
                     "batch_seconds": t_batch, "speedup": t_single / t_batch}
    print("batch", out, flush=True)
    return out


def _written(key: str, value) -> None:
    for p in OUT:
        data = json.loads(p.read_text()) if p.exists() else {}
        data[key] = value
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("polarization", "all"):
        _written("polarization", part_polarization())
    if which in ("irecs", "all"):
        _written("irecs", part_irecs())
    if which in ("batch", "all"):
        res = part_batch()
        _written("jax", res["jax"])
        _written("batch_timing", res["timing"])
    print("wrote", OUT[0])
