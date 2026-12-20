# SPDX-License-Identifier: MIT
"""The dipole-fluctuation share of the one-dimensional atom: ``atom_1d`` of docs/data/dipole_fluctuations.json, from
the two-mode engine started in the stationary ground state.

    python docs/atom_fluctuation_share.py [--finite-difference-ground-state]

The two-mode engine (``qedhhg.HarmonicModeQED``: the soft-core atom on a 90-bohr grid at spacing 0.15, the third and
fifth harmonics, coupling 0.05, two cycles at 800 nm, two quanta per mode, the fourth-order step of 0.04 a.u.) gives
the photon state traced over the electron (``photon_rdm``); ``qedhhg.fluctuation_share_from_rdm`` splits each mode's
photons into the coherent part |<a>|^2 and the rest, the share of dipole fluctuations 1 - |<a>|^2 / n.

* **Coherent driver** at 1e14 and 2e14 W/cm^2.
* **Single-mode BSV** of mean intensity 5e13 W/cm^2 on its branches: the field of each branch is a coherent drive of
  amplitude sqrt(2) E_mean x_k at the Gauss-Hermite nodes x_k (weights w_k / sqrt(pi); 8 and 16 nodes), so that
  <E^2> = E_mean^2 and the intensity follows BSV's Gamma law of shape 1/2.  The share of the ensemble counts each
  branch's coherent part: s = 1 - sum_k w_k |<a>_k|^2 / sum_k w_k n_k with the photon state left in the box, not
  renormalized (the odd harmonics change sign with the branch's field, so the mixture's own <a> vanishes).  Branches of opposite sign give the same |<a>_k|^2 and n_k, so the
  positive nodes are run, each with its pair's weight.

The values stored under ``finite_difference`` (26 %/67 % at 1e14, 63 %/66 % at 2e14, 67 %/59 % under BSV with 16
branches) start from the finite-difference ground state of one mode's self-energy (the default of
``qedhhg.atoms.ModelAtom.ground_state``), which is not stationary under the propagator and radiates without a drive;
``--finite-difference-ground-state`` reruns that start (1e14 and the eight branches): it gives 0.2589 and 0.6742 at 1e14
and 0.6614 and 0.5781 with eight branches, the stored values to the digit, so both starts use the same branch rule."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "data" / "dipole_fluctuations.json"
SETTINGS = {"grid": "90 a.u., spacing 0.15", "coupling": 0.05, "cycles": 2.0, "fock_cutoff": 2, "absorber": 15.0, "dt": 0.04,
            "order": 4, "orders": [3, 5], "omega": 0.057}


def _atom(fd: bool):
    from ultrafastq.qedhhg import ElectronGrid, ModelAtom

    class FiniteDifferenceGroundAtom(ModelAtom):
        """The finite-difference ground state of one mode's self-energy, whatever is asked."""

        def ground_state(self, **kw):                      # noqa: D102
            return ModelAtom.ground_state(self)
    cls = FiniteDifferenceGroundAtom if fd else ModelAtom
    return cls(ElectronGrid(90.0, 0.15), coupling=0.05, absorber_width=15.0)


def _parts(intensity: float, fd: bool) -> dict:
    from ultrafastq.qedhhg import HarmonicModeQED
    from ultrafastq.qedhhg.harmonic_modes import fluctuation_share_from_rdm
    q = HarmonicModeQED(_atom(fd), omega=0.057, orders=(3, 5), intensity_w_cm2=float(intensity), fock_cutoff=2, dt=0.04, cycles=2.0)
    s = fluctuation_share_from_rdm(q.propagate(order=4)["photon_rdm"])
    return {m: {"n": s[m]["n"], "coherent": s[m]["coherent"], "share": s[m]["share"]} for m in ("mode1", "mode2")} | {"trace": s["trace"]}


def bsv(mean: float, n_nodes: int, fd: bool) -> dict:
    x, w = np.polynomial.hermite.hermgauss(int(n_nodes))
    w = w / math.sqrt(math.pi)
    pos = x > 0
    rows = []
    for xk, wk in zip(x[pos], 2 * w[pos]):                # each positive node with its pair's weight
        I = 2.0 * xk**2 * mean
        p = _parts(I, fd)
        rows.append({"x": float(xk), "weight": float(wk), "intensity": I, **p})
        print(f"  branch x = {xk:.4f} (I = {I:.3e}): n = {p['mode1']['n']:.3e}, {p['mode2']['n']:.3e}", flush=True)
    # the light left in the box: each branch's |<a>|^2 and n unnormalized (fluctuation_share_from_rdm divides them by
    # the trace and its square), so that photons of the ionized part, absorbed at the grid's edge, are not counted
    share = [1 - sum(r["weight"] * r[m]["coherent"] * r["trace"] ** 2 for r in rows)
             / sum(r["weight"] * r[m]["n"] * r["trace"] for r in rows) for m in ("mode1", "mode2")]
    return {"share": share, "branches": rows}


def main(argv) -> None:
    fd = "--finite-difference-ground-state" in argv
    t0 = time.time()
    out: dict = {"settings": SETTINGS, "ground_state": "finite difference" if fd else "stationary", "coherent_driver": {}}
    for I in ((1e14,) if fd else (1e14, 2e14)):
        p = _parts(I, fd)
        out["coherent_driver"][f"{I:.0e}".replace("+", "")] = {"H3": p["mode1"]["share"], "H5": p["mode2"]["share"]}
        print(f"coherent {I:.0e}: H3 {p['mode1']['share']:.4f}, H5 {p['mode2']['share']:.4f}", flush=True)
    out["bsv_mean_5e13"] = {}
    for n in ((8,) if fd else (8, 16)):
        b = bsv(5e13, n, fd)
        out["bsv_mean_5e13"][f"branches_{n}"] = b["share"]
        out.setdefault("bsv_branches", {})[str(n)] = b["branches"]
        print(f"BSV, {n} branches: H3 {b['share'][0]:.4f}, H5 {b['share'][1]:.4f}", flush=True)
    out["seconds"] = time.time() - t0
    if fd:
        print(json.dumps(out, indent=1))
        return
    data = json.loads(OUT.read_text())
    prev = data.get("atom_1d", {})
    data["atom_1d"] = {**{k: out[k] for k in ("coherent_driver", "bsv_mean_5e13", "bsv_branches", "settings", "ground_state")},
                       "finite_difference": prev.get("finite_difference")}
    OUT.write_text(json.dumps(data, indent=1) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main(sys.argv[1:])
