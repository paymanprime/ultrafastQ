# SPDX-License-Identifier: MIT
"""TDCIS in a circularly polarized field: the computations behind the record ``vector_tdcis`` and the reduced
computation of ``ruberti2024``, stored in docs/data/vector_tdcis.json.

    python docs/vector_tdcis.py [argon|all] [l_max ...]

* ``argon``: argon (Hartree-Fock on an FE-DVR grid to 60 bohr), its 3p spin-orbital holes with the ion's fine structure
  (0.1775 eV), photoionized by the circularly polarized three-cycle pulse of Ruberti et al. (2 eV photons, 5e13 W/cm^2,
  sin^2), TDCIS without particle-hole Coulomb coupling but with the hole's monopole (the ion's -1/r) at l_max 6 and 8
  here (reduced; l_max 10-14 in the requested long runs) (e_cut 4 hartree, a quadratic CAP from 40 bohr): the ionization, the density matrix of the ion's (j, m_j) state and the photoelectron's spin at the end of the
  pulse (positive-energy particle states), its negativity and the largest CHSH value of its two-hole reductions, the
  spin polarization along the propagation axis, and the share of the counter-rotating (m_l = -1) hole.  The paper's
  values (S up to 2.17 with post-selection on the photoelectron energy, 2.45 with energy and angle) are for resolved
  photoelectrons and the full Coulomb coupling (RMT); these are angle- and energy-integrated, without that coupling.

The hydrogen checks (the z and x fields against the m-conserving TDCIS and its rotation, the helicity mirror, the 3D
TDSE in a circular field) run live in the record."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "data" / "vector_tdcis.json"
PKG = Path(__file__).resolve().parents[1] / "src" / "ultrafastq" / "benchmarks" / "data" / "vector_tdcis.json"
EV = 27.211386245988
SPLITTING = 0.1775 / EV          # Ar+ 2P1/2 - 2P3/2 (NIST: 15.9371 - 15.7596 eV)


def part_argon(l_max: int, smoke: bool = False) -> dict:
    """One run of argon at ``l_max`` (module docstring); ``smoke``: twenty steps of the pulse (the requested long runs's
    environment check)."""
    from ultrafastq.manybody.hartree_fock import hartree_fock
    from ultrafastq.manybody.tdcis_vector import VectorTDCIS, ion_spin_entanglement
    from ultrafastq.tdse3d.polarized import PolarizedPulse
    ar = hartree_fock("Ar", r_max=60.0)
    vt = VectorTDCIS(ar, holes=[(3, 1)], spin="spin_orbital", splitting={(3, 1): SPLITTING}, l_max=int(l_max), e_cut=4.0,
                     cap=(40.0, 2e-3, 2), ion_potential="monopole")
    w = 2.0 / EV
    E0 = float(np.sqrt(5e13 / 3.50944758e16) * np.sqrt(2.0))   # PolarizedPulse divides by sqrt(2) at eps = 1: |E| = sqrt(I / I_au)
    p = PolarizedPulse(E0, w, 3.0, eps=1.0, helicity=1)
    dt = 0.2
    n = int(round(p.tau / dt))
    ts = np.linspace(0.0, p.tau, n + 1)
    if smoke:
        ts = ts[:21]
    t0 = time.perf_counter()
    r = vt.run(p, ts, observe_every=max(1, n // 200) if not smoke else 10)
    y = r["state"]
    den = vt.ion_spin_density_matrix(y)
    ent = ion_spin_entanglement(den["rho"], len(vt.holes))
    rho = den["rho"] / max(den["trace"], 1e-300)
    sz = np.array([0.5 if lab[1] > 0 else -0.5 for lab in den["labels"]])
    pol = float(np.real(np.sum(np.diag(rho) * 2 * sz)))              # <sigma_z> of the photoelectron
    hole_pop = {}
    for k, (lab, s) in enumerate(den["labels"]):
        hole_pop[lab] = hole_pop.get(lab, 0.0) + float(np.real(rho[k, k]))
    ml = {-1: 0.0, 0: 0.0, 1: 0.0}
    for I, h in enumerate(vt.holes):                                 # the holes' orbital m content, weighted
        pI = sum(float(np.real(rho[2 * I + s, 2 * I + s])) for s in range(2))
        for (sig, m, wgt) in h.components:
            if wgt != 0.0:                                           # (j, m_j) = (3/2, -+3/2) list m_l = -+2 with weight 0
                ml[int(m)] += pI * wgt ** 2
    out = {"l_max": int(l_max), "dim": int(vt.dim), "ion_potential": "monopole", "omega": w, "E0": E0, "n_cycles": 3.0, "dt": dt, "e_cut": 4.0, "cap": [40.0, 2e-3, 2],
           "ionized": float(den["trace"]), "norm_end": float(r["norm"][-1]), "negativity": ent["negativity"], "chsh_max": ent["chsh_max"],
           "chsh_pair": None if ent["pair"] is None else [vt.holes[ent["pair"][0]].label, vt.holes[ent["pair"][1]].label, float(ent["pair"][2])],
           "spin_polarization": pol, "hole_populations": hole_pop, "orbital_m_shares": {str(k): v for k, v in ml.items()},
           "rho_real": np.real(rho).tolist(), "rho_imag": np.imag(rho).tolist(), "labels": [[a, float(b)] for a, b in den["labels"]],
           "runtime_s": time.perf_counter() - t0, "krylov_error": float(r["krylov_error"])}
    print("argon", l_max, {k: out[k] for k in ("ionized", "negativity", "chsh_max", "spin_polarization", "runtime_s")}, flush=True)
    return out


def main(which: str = "all", lmaxes=(6, 8)) -> None:
    data = {}
    if which in ("argon", "all"):
        for L in lmaxes:
            data[f"argon_l{int(L)}"] = part_argon(int(L))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fresh = json.loads(OUT.read_text()) if OUT.exists() else {}
    fresh.update(data)
    OUT.write_text(json.dumps(fresh, indent=1))
    PKG.write_text(json.dumps(fresh, indent=1))
    print("wrote", OUT, PKG)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all", [int(x) for x in sys.argv[2:]] or (6, 8))
