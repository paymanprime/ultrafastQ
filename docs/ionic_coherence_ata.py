# SPDX-License-Identifier: MIT
"""Ionic coherence probed by attosecond transient absorption: the computation behind the record ``ionic_coherence_ata``,
stored in docs/data/ionic_coherence_ata.json.

    python docs/ionic_coherence_ata.py [kr] [l_max:coupling ...]

* ``kr``: krypton (Hartree-Fock to 50 bohr), its 4p spin-orbital holes with the ion's fine structure (0.666 eV), ionized
  by a four-cycle sin^2 pulse at 750 nm (intensity FWHM 1.46 cycles, 3.6 fs; 1.5e14 W/cm^2), TDCIS in the length gauge
  (e_cut 4 hartree, a quadratic CAP from 35 bohr) at reduced partial-wave cutoffs with and without the Coulomb coupling:
  the ion's density matrix at the end of the pulse (in the box and absorbed), the degree of coherence of the m_j = 1/2
  fine-structure pair, and the 3d -> 4p^-1 line strengths over two beat periods with the depth-product retrieval of g.
  Goulielmakis et al. (Nature 466, 739 (2010)) measured g = 0.63; the reduced cutoffs here are not converged for
  strong-field ionization at 750 nm (a requested long run)."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "data" / "ionic_coherence_ata.json"
PKG = Path(__file__).resolve().parents[1] / "src" / "ultrafastq" / "benchmarks" / "data" / "ionic_coherence_ata.json"
EV = 27.211386245988


def part_kr(l_max: int, coupling: str, *, e_cut: float = 4.0, intensity: float = 1.5e14, smoke: bool = False) -> dict:
    """One run of krypton (module docstring) at ``l_max`` with the particle-hole ``coupling`` ('none' or 'full'), the
    energy cutoff ``e_cut`` (hartree) and the peak ``intensity`` (W/cm^2); ``smoke``: twenty-five steps of the pulse (an
    environment check before a long run)."""
    from ultrafastq.atto_interferometry.ionic_coherence import (
        coherence_from_beats,
        degree_of_coherence,
        ion_beat_period_fs,
        kr_dipole_setup,
        line_strengths,
    )
    from ultrafastq.manybody.hartree_fock import hartree_fock
    from ultrafastq.manybody.tdcis import TDCIS
    from ultrafastq.tdse3d.pulses import LibraryPulse
    kr = hartree_fock("Kr", r_max=50.0)
    so = 0.6658 / EV
    e = TDCIS(kr, [(4, 1)], l_max=int(l_max), coupling=coupling, spin="spin_orbital", splitting={(4, 1): so}, e_cut=float(e_cut),
              cap=(35.0, 2e-3, 2))
    w = 45.5633525 / 750.0
    p = LibraryPulse(math.sqrt(float(intensity) / 3.50944758e16), w, 4.0)
    ts = np.linspace(0.0, p.tau, int(round(p.tau / 0.2)) + 1)
    if smoke:
        ts = ts[:26]
    t0 = time.perf_counter()
    r = e.run(p, ts, observe_every=50 if not smoke else 25)
    rho = np.asarray(r["ion_density_matrix"])
    labels = [h.label for h in e.holes]
    i32 = labels.index("4p3/2 mj=+1/2")
    i12 = labels.index("4p1/2 mj=+1/2")
    g = degree_of_coherence(rho, i32, i12)
    setup = kr_dipole_setup(kr)
    # the ATA model on the TDCIS ion: the core state 3d_3/2 m = +1/2 couples both holes of m_j = +1/2
    v_labels = [h.label for h in setup["valence"]]
    perm = [labels.index(lab) for lab in v_labels]                        # the TDCIS order onto the setup's holes
    rho_v = rho[np.ix_(perm, perm)]
    T = 2 * math.pi / so
    taus = np.linspace(0.0, 2 * T, 401)
    S = line_strengths(rho_v, setup["E_valence"], setup["dipoles"], taus)
    c_labels = [h.label for h in setup["core"]]
    c = c_labels.index("3d3/2 mj=+1/2")
    a, b = v_labels.index("4p3/2 mj=+1/2"), v_labels.index("4p1/2 mj=+1/2")
    ret = coherence_from_beats(S[:, c, a], S[:, c, b], taus, so)
    out = {"l_max": int(l_max), "coupling": coupling, "e_cut": float(e_cut), "dim": int(e.dim), "intensity_wcm2": float(intensity), "wavelength_nm": 750.0,
           "n_cycles": 4.0, "ionization": float(1 - r["norm"][-1] + 0.0), "rho_real": np.real(rho).tolist(), "rho_imag": np.imag(rho).tolist(),
           "labels": labels, "g_m_half": g, "populations": {lab: float(np.real(rho[k, k])) for k, lab in enumerate(labels)},
           "ratio_j12_over_j32": float(np.real(rho[i12, i12]) / np.real(rho[i32, i32])), "beat_period_fs": ion_beat_period_fs(so),
           "retrieval": ret, "runtime_s": time.perf_counter() - t0}
    print("kr", l_max, coupling, {k: out[k] for k in ("ionization", "g_m_half", "ratio_j12_over_j32", "runtime_s")}, ret, flush=True)
    return out


def main(args) -> None:
    runs = [a.split(":") for a in args] or [["6", "none"], ["6", "full"], ["10", "full"]]
    data = {}
    for L, coup in runs:
        data[f"kr_l{int(L)}_{coup}"] = part_kr(int(L), coup)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fresh = json.loads(OUT.read_text()) if OUT.exists() else {}
    fresh.update(data)
    OUT.write_text(json.dumps(fresh, indent=1))
    PKG.write_text(json.dumps(fresh, indent=1))
    print("wrote", OUT, PKG)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "kr":
        a = a[1:]
    main(a)
