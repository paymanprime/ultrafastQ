# SPDX-License-Identifier: MIT
"""Quantum orbits for sin^2 pulses with depletion: the computations behind the record ``quantum_orbits`` and the SM,
stored in docs/data/quantum_orbits.json.

    python docs/quantum_orbits.py [spectra|branches|clamp|all]

* ``spectra``: :func:`semiclassical.quantum_orbit_sfa.quantum_orbit_dipole_response` against the grid SFA with the same
  (Gaussian) bound state, ``sfa_dipole_response(matrix_element="gaussian")``, harmonic by harmonic: hydrogen at 800 nm
  (8 cycles at 1.5, 2 and 3 x 10^14 W/cm^2 with depletion and at 2 x 10^14 without; 16, 32 and 100 cycles at
  2 x 10^14) and at 1600 nm (8 cycles, 0.7 x 10^14).  Per case: the mean offset and the shape (rms about the mean) of
  the odd-harmonic peaks of the first returns' plateau (photon energies from I_p + U_p to the cutoff), the orders below
  it down to the threshold I_p, the -25 dB ends (dense-spectrum median and peak envelope) and the run times.  At
  8 cycles the low orders are also computed with the second returns (``returns=2``).
* ``branches``: the short and long branches (8, 32 and 100 cycles at 2 x 10^14 W/cm^2): short + long = all, the level
  10-30 orders beyond the cutoff against the plateau (the broadband floor that made the normal-order correction runs' excursion-time
  partition unusable from 16 cycles), and the ends of each branch; the grid partition (``orbit_partition``) at 8 and
  32 cycles for comparison.
* ``clamp``: the clamp factor c (``casestudies.clamp_factor``, depleted ADK, 24 nodes per mean, the peak-envelope end)
  of the branches (``QuantumOrbitJet.branch_set``: one orbit computation for the three) at hydrogen 800 nm, 8, 16, 32
  and 100 cycles, the points of the normal-order correction runs; at 8 and 16 cycles also with the grid SFA of the same bound state (the
  like-for-like check of the orbit computation of c)."""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

from ultrafastq.semiclassical.quantum_orbit_sfa import QuantumOrbitJet, quantum_orbit_dipole_response
from ultrafastq.semiclassical.sfa import orbit_partition, peak_envelope_cutoff, sfa_dipole_response, spectrum_cutoff
from ultrafastq.utils import intensity_wcm2_to_E0_au

warnings.filterwarnings("ignore", category=RuntimeWarning)
OUT = Path(__file__).resolve().parent / "data" / "quantum_orbits.json"
PKG = Path(__file__).resolve().parents[1] / "src" / "ultrafastq" / "benchmarks" / "data" / "quantum_orbits.json"
IP = 0.5
W800, W1600 = 0.057, 0.0285


def _nc(E0, w):
    return (IP + 3.17 * E0**2 / (4 * w**2)) / w


def _ends(r, band):
    return (float(spectrum_cutoff(r["harmonics"], r["spectrum"], plateau_band=band)),
            float(peak_envelope_cutoff(r["harmonics"], r["spectrum"], plateau_band=band)))


def _peaks(r, orders):
    h, S = r["harmonics"], r["spectrum"]
    return np.array([S[(h > o - 0.5) & (h < o + 0.5)].max() for o in orders])


def _odd_from(x):
    k = int(np.ceil(x))
    return k if k % 2 else k + 1


def _compare(q, g, E0, w):
    """The odd-harmonic peaks of the plateau of the first returns (photon energies from I_p + U_p to the cutoff), and
    of the orders below it down to the threshold I_p (where the higher returns contribute)."""
    up_au = E0**2 / (4 * w**2)
    Nc = _nc(E0, w)
    up = np.arange(_odd_from((IP + up_au) / w), int(Nc) + 1, 2)
    low = np.arange(_odd_from(IP / w), up[0], 2)
    lr = np.log10(_peaks(q, up) / _peaks(g, up))
    ll = np.log10(_peaks(q, low) / _peaks(g, low)) if low.size else np.zeros(0)
    return {"upper_orders": [int(up[0]), int(up[-1])], "offset": float(lr.mean()), "shape_rms": float(np.sqrt(np.mean((lr - lr.mean()) ** 2))),
            "rms": float(np.sqrt(np.mean(lr**2))), "low_orders": low.tolist(), "low_log_ratio": ll.tolist(), "upper_log_ratio": lr.tolist()}


CASES = [(8, 1.5e14, W800, True), (8, 2e14, W800, True), (8, 3e14, W800, True), (8, 2e14, W800, False),
         (16, 2e14, W800, True), (32, 2e14, W800, True), (100, 2e14, W800, True), (8, 0.7e14, W1600, True)]


def part_spectra() -> list:
    rows = []
    for nc, I, w, dep in CASES:
        E0 = intensity_wcm2_to_E0_au(I)
        Nc = _nc(E0, w)
        ppc = int(max(200, 2.2 * Nc))
        band = (11.0, Nc)
        t0 = time.time()
        q = quantum_orbit_dipole_response(E0, w, IP, n_cycles=nc, pts_per_cycle=ppc, depletion=dep)
        t1 = time.time()
        g = sfa_dipole_response(E0, w, IP, n_cycles=nc, pts_per_cycle=ppc, depletion=dep, matrix_element="gaussian")
        t2 = time.time()
        row = {"n_cycles": nc, "intensity_wcm2": I, "omega": w, "depletion": dep, "pts_per_cycle": ppc, "cutoff_order": Nc,
               **_compare(q, g, E0, w), "ends_grid": _ends(g, band), "ends_qo": _ends(q, band),
               "n_orbits": q["orbits"]["n_orbits"], "n_unconverged": q["orbits"]["n_unconverged"],
               "families_with_tails": sum(1 for f in q["families"] if f["tail_saddles"] > 0), "families": len(q["families"]),
               "runtime_s": {"qo": round(t1 - t0, 2), "grid": round(t2 - t1, 2)}}
        if nc == 8 and dep:
            q2 = quantum_orbit_dipole_response(E0, w, IP, n_cycles=nc, pts_per_cycle=ppc, depletion=dep, returns=2.0)
            row["returns_2"] = {k: v for k, v in _compare(q2, g, E0, w).items() if k in ("offset", "shape_rms", "low_log_ratio")}
        rows.append(row)
        print(f"spectra {nc}c {I:.1e} w={w} dep={dep}: offset {row['offset']:+.3f}, shape {row['shape_rms']:.3f}, low "
              f"{np.round(row['low_log_ratio'], 2)}, ends grid {np.round(row['ends_grid'], 2)} QO {np.round(row['ends_qo'], 2)}, "
              f"{row['runtime_s']}", flush=True)
    return rows


def _floor(r, Nc):
    h, S = r["harmonics"], r["spectrum"]
    pl = np.median(S[(h > 11) & (h < Nc)])
    fl = np.median(S[(h > Nc + 10) & (h < Nc + 30)])
    return float(10 * np.log10(fl / pl))


def part_branches() -> list:
    rows = []
    E0 = intensity_wcm2_to_E0_au(2e14)
    Nc = _nc(E0, W800)
    band = (11.0, Nc)
    part = orbit_partition(W800)
    for nc in (8, 32, 100):
        t0 = time.time()
        qs = quantum_orbit_dipole_response(E0, W800, IP, n_cycles=nc, pts_per_cycle=200, depletion=True, branch=("all", "short", "long"))
        t1 = time.time()
        tot = qs["all"]["amplitude"]
        row = {"n_cycles": nc, "intensity_wcm2": 2e14, "sum_check": float(np.max(np.abs(qs["short"]["amplitude"] + qs["long"]["amplitude"] - tot))
                                                                       / np.max(np.abs(tot))),
               "qo": {br: {"floor_db": _floor(qs[br], Nc), "ends": _ends(qs[br], band), "top": float(qs[br]["harmonics"].max())}
                      for br in qs},
               "runtime_s": {"qo_three_branches": round(t1 - t0, 2)}}
        if nc <= 32:
            t1 = time.time()
            gp = {br: sfa_dipole_response(E0, W800, IP, n_cycles=nc, pts_per_cycle=200, depletion=True, matrix_element="gaussian",
                                          excursion_weight=part[br]) for br in ("short", "long")}
            row["grid_partition"] = {br: {"floor_db": _floor(gp[br], Nc), "ends": _ends(gp[br], band)} for br in gp}
            row["runtime_s"]["grid_partition"] = round(time.time() - t1, 2)
        rows.append(row)
        print("branches", nc, {k: v for k, v in row.items() if k in ("sum_check", "qo", "grid_partition")}, flush=True)
    return rows


class _GaussianGridJet:
    """The grid SFA with the bound state of the quantum orbits (``matrix_element="gaussian"``) as a medium."""
    name = "grid SFA (Gaussian bound state)"
    default_n_cycles = 8.0

    def response(self, E0, omega, **kw):
        kw.setdefault("depletion", True)
        kw.setdefault("rate_model", "adk")
        return sfa_dipole_response(E0, omega, IP, matrix_element="gaussian", **kw)


def part_clamp(points=((8, True), (16, True), (32, False), (100, False)), end_measure: str = "peak-envelope") -> list:
    """c of the three branches with one end measure: the peak envelope, the measure the orbit computation resolves at
    every pulse length (the dense-spectrum median reads the spectrum some 65 dB below the peaks at 100 cycles, and the
    short branch's from 32 cycles, below the saddle terms: section ``branches``)."""
    from ultrafastq.casestudies import clamp_factor
    rows = []
    for nc, with_grid in points:
        t0 = time.time()
        jets = QuantumOrbitJet.branch_set(("all", "short", "long"), Ip=IP, depletion=True, rate_model="adk")
        res = {br: clamp_factor(Ip=IP, omega=W800, n_cycles=nc, rate_model="adk", medium=jets[br], end_measure=end_measure)
               for br in ("all", "short", "long")}
        t1 = time.time()
        row = {"key": f"H_800_{nc}c_M1_adk", "n_cycles": nc, "end_measure": end_measure,
               "qo": {br: {"c": r["c"], "c_range": r["c_range"], "I_sat_wcm2": r["I_sat_wcm2"], "clamp_level": r["clamp_level"],
                           "end_flags": r["end_flags"], "ensemble": [{k: e[k] for k in ("mean_over_isat", "end", "end_status")} for e in r["ensemble"]]}
                      for br, r in res.items()},
               "runtime_s": {"qo": round(t1 - t0, 1)}}
        if with_grid:
            g = clamp_factor(Ip=IP, omega=W800, n_cycles=nc, rate_model="adk", medium=_GaussianGridJet(), end_measure=end_measure)
            row["grid_gaussian"] = {"c": g["c"], "c_range": g["c_range"], "I_sat_wcm2": g["I_sat_wcm2"], "clamp_level": g["clamp_level"]}
            row["runtime_s"]["grid"] = round(time.time() - t1, 1)
        rows.append(row)
        print("clamp", nc, {br: round(v["c"], 4) for br, v in row["qo"].items()}, row.get("grid_gaussian", {}).get("c"), row["runtime_s"], flush=True)
    return rows


def main(which: str = "all") -> None:
    data = {}
    if which in ("spectra", "all"):
        data["spectra"] = part_spectra()
    if which in ("branches", "all"):
        data["branches"] = part_branches()
    if which in ("clamp", "all"):
        data["clamp"] = part_clamp()
    _written = set(data)
    data["setup"] = {"Ip": IP, "bound_state": "Gaussian (Lewenstein)", "pulse": "sin^2 field envelope, cep 0",
                     "defaults": {"returns": 1.0, "tau_min": 0.15, "taper": 0.2, "tail_start": 3.0, "tail_orders": 15.0}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fresh = json.loads(OUT.read_text()) if OUT.exists() else {}     # other parts may have been written meanwhile
    fresh.update({k: v for k, v in data.items() if k == "setup" or k in _written})
    OUT.write_text(json.dumps(fresh, indent=1))
    PKG.write_text(json.dumps(fresh, indent=1))                     # the copy the record reads in an installed package
    print("wrote", OUT, PKG)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
