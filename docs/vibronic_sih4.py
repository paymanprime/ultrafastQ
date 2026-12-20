# SPDX-License-Identifier: MIT
"""The B-C coherence of silane in a vibronic-coupling model: the computations behind the record ``vibronic_sih4``,
stored in docs/data/vibronic_sih4.json.

    python docs/vibronic_sih4.py [parameters] [groups] [degenerate [bond ...]]

* ``parameters``: the couplings of the two T2 states B (2t2^-1 4a1) and C (2t2^-1 5a1) from the EOM-CCSD/aug-cc-pVDZ
  scans of the independent-code runs (one Hessian eigenvector per mode type, q = -2..2 in dimensionless
  normal coordinates):
  each state's three components are the roots whose dominant excitation leaves the 2t2 hole for its particle orbital
  (the three of largest weight); the Jahn-Teller constant F of the e and t2 modes from the components' splitting about
  their centroid (``vibronic.jahn_teller_constant``) at q = +-1 and +-2, its sign relative to the other state from the
  splittings paired by the hole orbital; for the a1 stretch the gradient and the curvature change of the (degenerate)
  energies; the centroids' curvature changes along the degenerate modes (quadratic couplings, reported).
* ``groups``: the linear vibronic-coupling model of B and C (the Jahn-Teller constants at q = +-1, the a1 stretch's
  gradients and curvature changes; no quadratic couplings along the degenerate modes) one mode type at a time, dense,
  from (|B_z> + |C_z>) / sqrt 2 times the reference's ground state, 0-80 fs: the coherence C(t) of the two states
  (``vibronic.manifold_coherence``, the orientation average for a linearly polarized pump) at two basis sizes.
* ``degenerate``: the eight modes of the e and t2 types together as a matrix product state (two-site TDVP) at the bond
  dimensions given (default 32, 48, 64; a requested long run), 0-80 fs.  The a1 stretch couples through the
  identity on each state's components and commutes with the rest, so the coherence is exactly the a1 stretch's overlap
  times that of the eight others (tests/test_vibronic.py): C(t) = C_a1(t) C_deg(t).  Here the product of the three
  degenerate mode types computed separately stands for C_deg (their coupling through the shared components left out);
  nine modes at bond dimensions 12 and 20 discarded 43 % of the weight (not converged), so the joint run is a requested
  long run (F2-8).

The measured coherence (Matselyukh et al., Nature Physics 18, 1206 (2022)) beats at 1.31-1.39 fs, decoheres within
15 fs and revives after 40-55 fs (the paper: 15 states, quadratic vibronic coupling fitted to EOM-CCSD/aug-cc-pVTZ,
MCTDH; the B population moves to the dark state A within 7 fs).  The harmonic model of B and C of those runs (one
component per mode type) decohered in 21.3 fs with no revival."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RAW = HERE / "long_runs" / "2026-11-03_independent_codes" / "data" / "raw" / "pc9.json"
OUT = HERE / "data" / "vibronic_sih4.json"
PKG = HERE.parent / "src" / "ultrafastq" / "benchmarks" / "data" / "vibronic_sih4.json"
EV = 27.211386245988
CM1 = 4.556335252912e-6
AU_FS = 2.4188843265857e-2
HOLES = (6, 7, 8)                     # the 2t2 orbitals (aug-cc-pVDZ, q = 0)
PARTICLE = {"B": 9, "C": 16}          # 4a1 and 5a1
TYPES = {"a1_stretch": "a1", "e_bend": "e", "t2_bend": "t2", "t2_stretch": "t2"}


def _components(r: dict, particle: int) -> list:
    rows = [(float(e), int(c[0]), float(c[2])) for e, c in zip(r["excitation_ev"], r["character"]) if c[1] == particle and c[0] in HOLES]
    rows.sort(key=lambda x: -x[2])
    return rows


def part_parameters() -> dict:
    from ultrafastq.manybody.vibronic import jahn_teller_constant
    d = json.loads(RAW.read_text())
    e0 = d["eom_q0"]["e_ccsd"]
    E0 = {k: float(np.mean([x[0] for x in _components(d["eom_q0"], p)])) for k, p in PARTICLE.items()}
    out: dict = {"source": "the independent-code runs: EOM-CCSD/aug-cc-pVDZ (PySCF), one Hessian eigenvector per mode type",
                 "vertical_ev": E0, "modes": {}}
    for name, sym in TYPES.items():
        om = float(d[f"eom_{name}_q+1"]["freq_cm"]) * CM1 * EV
        rows: dict = {}
        for q in (-2, -1, 1, 2):
            r = d[f"eom_{name}_q{q:+d}"]
            g = (r["e_ccsd"] - e0) * EV
            row: dict = {"ground_shift_ev": g}
            for lab, part in PARTICLE.items():
                c = _components(r, part)
                top = c[:3]
                E = np.array([x[0] for x in top]) + g
                row[lab] = {"energies_ev": E.tolist(), "holes": [x[1] for x in top], "weights": [x[2] for x in top],
                            "candidates": len(c), "distinct_holes": len({x[1] for x in top}) == 3,
                            "centroid_ev": float(E.mean())}
                if sym != "a1" and len(top) == 3:
                    row[lab]["F_ev"] = jahn_teller_constant(E - E.mean(), q, sym)
            if sym != "a1" and row["B"]["distinct_holes"] and row["C"]["distinct_holes"]:
                lb = dict(zip(row["B"]["holes"], np.asarray(row["B"]["energies_ev"]) - row["B"]["centroid_ev"]))
                lc = dict(zip(row["C"]["holes"], np.asarray(row["C"]["energies_ev"]) - row["C"]["centroid_ev"]))
                corr = sum(lb[h] * lc[h] for h in HOLES)
                row["relative_sign"] = float(np.sign(corr))
                row["correlation"] = float(corr / math.sqrt(sum(v**2 for v in lb.values()) * sum(v**2 for v in lc.values())))
            rows[str(q)] = row
        m: dict = {"symmetry": sym, "omega_ev": om, "scan": rows}
        for lab in PARTICLE:
            c = {q: rows[str(q)][lab]["centroid_ev"] for q in (-2, -1, 1, 2)}
            c[0] = E0[lab]
            m[lab] = {"kappa_ev": (c[1] - c[-1]) / 2.0, "gamma_ev": c[1] + c[-1] - 2.0 * c[0] - om,
                      "gamma_ev_q2": (c[2] + c[-2] - 2.0 * c[0]) / 4.0 - om}
            if sym != "a1":
                F1 = [rows[str(q)][lab]["F_ev"] for q in (-1, 1)]
                F2 = [rows[str(q)][lab].get("F_ev") for q in (-2, 2) if rows[str(q)][lab]["distinct_holes"]]
                m[lab].update({"F_ev": float(np.mean(F1)), "F_spread_ev": float(abs(F1[1] - F1[0]) / 2.0),
                               "F_ev_q2": [float(x) for x in F2 if x is not None], "kappa_ev": 0.0})
        if sym != "a1":
            m["relative_sign"] = [rows[str(q)].get("relative_sign") for q in (-2, -1, 1, 2)]
            m["F_ratio_C_over_B"] = m["C"]["F_ev"] / m["B"]["F_ev"]
        out["modes"][name] = m
        print(name, {lab: {k: round(v, 4) for k, v in m[lab].items() if isinstance(v, float)} for lab in PARTICLE},
              m.get("relative_sign"), flush=True)
    return out


def model(par: dict, mode_types=("a1_stretch", "e_bend", "t2_bend", "t2_stretch"), *, quadratic_degenerate: bool = False):
    from ultrafastq.manybody.vibronic import tetrahedral_t2_model
    states, omega = {}, {}
    for lab in PARTICLE:
        st = {"E": par["vertical_ev"][lab] / EV}
        for name in mode_types:
            m = par["modes"][name]
            omega[name] = m["omega_ev"] / EV
            if m["symmetry"] == "a1":
                st[name] = (m[lab]["kappa_ev"] / EV, m[lab]["gamma_ev"] / EV)
            else:
                sgn = 1.0 if lab == "B" else float(np.sign(np.nansum([s for s in m["relative_sign"] if s is not None])) or 1.0)
                st[name] = (sgn * m[lab]["F_ev"] / EV, (m[lab]["gamma_ev"] / EV) if quadratic_degenerate else 0.0)
        states[lab] = st
    return tetrahedral_t2_model(states, omega, mode_types=mode_types)


def _times(t_fs: float, dt_fs: float) -> np.ndarray:
    return np.arange(0.0, t_fs + 1e-9, dt_fs) / AU_FS


def _coherence(res: dict) -> dict:
    from ultrafastq.manybody.nuclear_motion import decoherence_times
    from ultrafastq.manybody.vibronic import manifold_coherence
    C = manifold_coherence(res["rho"], [0, 1, 2], [3, 4, 5])
    tf = res["t"] * AU_FS
    dt = decoherence_times(tf, C)
    return {"t_fs": tf.tolist(), "abs_C": np.abs(C).tolist(), "phase": np.unwrap(np.angle(C)).tolist(),
            "decoherence_fs": dt["decoherence"], "revival_fs": dt["revival"], "revival_height": dt["revival_height"],
            "beat_fs": dt["beat_period"], "min_abs_C": float(np.min(np.abs(C))), "norm_dev": float(np.max(np.abs(res["norm"] - 1)))}


def part_groups(par: dict) -> dict:
    out: dict = {}
    bases = {"a1_stretch": (16, 24), "e_bend": (28, 36), "t2_bend": (18, 24), "t2_stretch": (10, 14)}
    t = _times(80.0, 0.2)
    for name in TYPES:
        m = model(par, (name,))
        row: dict = {}
        for nb in bases[name]:
            t0 = time.perf_counter()
            r = m.propagate(np.array([0, 0, 1, 0, 0, 1]) / math.sqrt(2), t, n_basis=nb, method="dense", observe_modes=True)
            row[str(nb)] = {**_coherence(r), "edge_max": float(np.max(r["edge"])), "q_max": float(np.max(np.abs(r["q"]))),
                            "runtime_s": time.perf_counter() - t0}
            print(name, nb, {k: row[str(nb)][k] for k in ("decoherence_fs", "revival_fs", "min_abs_C", "edge_max", "q_max", "runtime_s")}, flush=True)
        a, b = (row[str(nb)] for nb in bases[name])
        row["basis_dev"] = float(np.max(np.abs(np.asarray(a["abs_C"]) - np.asarray(b["abs_C"]))))
        out[name] = row
    # the a1 stretch alone is diagonal: its coherence is the harmonic layer's overlap
    m = model(par, ("a1_stretch",))
    D = m.harmonic_surfaces().overlap(2, 5, t, n_basis=80)
    out["a1_stretch"]["harmonic_layer_dev"] = float(np.max(np.abs(np.abs(D) - np.asarray(out["a1_stretch"]["24"]["abs_C"]))))
    prod = np.ones(t.size)
    for name in TYPES:
        prod = prod * np.asarray(out[name][str(bases[name][-1])]["abs_C"])
    from ultrafastq.manybody.nuclear_motion import decoherence_times
    dt = decoherence_times(t * AU_FS, prod.astype(complex))
    out["product"] = {"abs_C": prod.tolist(), "decoherence_fs": dt["decoherence"], "revival_fs": dt["revival"], "min_abs_C": float(prod.min())}
    print("product of the groups", out["product"]["decoherence_fs"], out["product"]["revival_fs"], out["product"]["min_abs_C"], flush=True)
    return out


def part_degenerate(par: dict, bonds=(32, 48, 64), t_fs: float = 80.0) -> dict:
    out: dict = {"bonds": [int(b) for b in bonds]}
    m = model(par, ("e_bend", "t2_bend", "t2_stretch"))
    nb = [36, 36, 24, 24, 24, 14, 14, 14]
    t = _times(t_fs, 0.5)
    for D in bonds:
        t0 = time.perf_counter()
        r = m.propagate(np.array([0, 0, 1, 0, 0, 1]) / math.sqrt(2), t, n_basis=nb, method="mps", max_bond=int(D), n_steps=4)
        out[str(D)] = {**_coherence(r), "discarded": r["discarded"], "max_bond": r["max_bond"], "n_basis": nb,
                       "runtime_s": time.perf_counter() - t0}
        print("degenerate", D, {k: out[str(D)][k] for k in ("min_abs_C", "discarded", "runtime_s")}, flush=True)
    if len(bonds) >= 2:
        a, b = (out[str(D)] for D in bonds[-2:])
        out["bond_dev"] = float(np.max(np.abs(np.asarray(a["abs_C"]) - np.asarray(b["abs_C"]))))
    return out


def main(parts) -> None:
    fresh = json.loads(OUT.read_text()) if OUT.exists() else {}
    par = fresh.get("parameters")
    if "parameters" in parts or par is None:
        par = part_parameters()
        fresh["parameters"] = par
    if "groups" in parts:
        fresh["groups"] = part_groups(par)
    if "degenerate" in parts:
        bonds = [int(x) for x in parts[parts.index("degenerate") + 1:] if x.isdigit()] or [32, 48, 64]
        fresh["degenerate"] = part_degenerate(par, bonds)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(fresh, indent=1))
    PKG.write_text(json.dumps(fresh, indent=1))
    print("wrote", OUT, PKG)


if __name__ == "__main__":
    main(sys.argv[1:] or ["parameters", "groups"])
