# SPDX-License-Identifier: MIT
"""Stored outputs of the independent SBE code CUED for the independent-code check of the velocity-gauge SBE: the
regression references of CUED's tests 01 and 02 (two-band Dirac model, velocity gauge), decimated, with their
parameters, the commit and CUED's licence notice.

    python docs/cued_reference.py /path/to/CUED [commit]

CUED: J. Wilhelm, P. Groessing, A. Seith, J. Crewse, M. Nitsch, L. Weigl, C. Schmid and F. Evers, Semiconductor-Bloch
formalism: derivation and application to high-harmonic generation from Dirac fermions, Phys. Rev. B 103, 125419 (2021);
https://github.com/ccmt-regensburg/CUED (MIT licence).  The files read are tests/01_Dirac_Nk1_2_Nk2_2_velocity and
tests/02_Dirac_Nk1_5_Nk2_2_velocity_gidx_0.4 (reference_time_data.dat: time and the current along the field, j_E_dir,
in atomic units); their SHA-256 are kept with the decimated series (every 20th of the 40001 time points).  Writes
src/ultrafastq/benchmarks/data/external/cued_dirac_velocity.json."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "src" / "ultrafastq" / "benchmarks" / "data" / "external" / "cued_dirac_velocity.json"
TESTS = {"01": ("01_Dirac_Nk1_2_Nk2_2_velocity", 2, 2), "02": ("02_Dirac_Nk1_5_Nk2_2_velocity_gidx_0.4", 5, 2)}
STRIDE = 20


def main(cued: str, commit: str = "") -> None:
    root = Path(cued)
    lic = (root / "LICENSE.md").read_text()
    out = {"code": "CUED", "repository": "https://github.com/ccmt-regensburg/CUED", "commit": commit,
           "reference": "Wilhelm et al., Phys. Rev. B 103, 125419 (2021)", "licence": lic.strip(),
           "model": "BiTe(C0=0, C2=0, A=0.1974, R=0, mz=0): H = A (k_y sigma_x - k_x sigma_y) (a.u.), two bands, velocity gauge",
           "field": "E(t) = E0 exp(-t^2/sigma^2) sin(2 pi f t), E0 = 5 MV/cm, f = 25 THz, sigma = 50 fs, along x; CUED's "
                    "conversions 1 fs = 41.34137335 a.u., 1 MV/cm = 1.944690381e-4 a.u., 1 THz = 2.4188843266e-5 a.u.",
           "damping": "T1 = 1000 fs (populations to their initial values), T2 = 1 fs (coherences)",
           "mesh": "rectangle, length 0.5 a.u. along the field and 0.1 across, Nk1 x Nk2 points at the cell centres",
           "time": "t0 = -1000 fs, dt = 0.05 fs, 40001 points",
           "current": "j_E_dir = -sum_k [v_vv (rho_vv - 1) + v_cc rho_cc + 2 Re(v_vc rho_cv)] x (dk_E dk_o / (2 pi)^2): the filled "
                      "valence band's current at k + A subtracted",
           "stride": STRIDE, "tests": {}}
    for key, (name, nk1, nk2) in TESTS.items():
        f = root / "tests" / name / "reference_time_data.dat"
        sha = hashlib.sha256(f.read_bytes()).hexdigest()
        d = np.loadtxt(f)
        out["tests"][key] = {"directory": name, "Nk1": nk1, "Nk2": nk2, "sha256_reference_time_data": sha,
                             "t0": float(d[0, 0]), "dt": float(d[1, 0] - d[0, 0]), "n_points": int(d.shape[0]),
                             "j_E_dir": [float(x) for x in d[::STRIDE, 1]], "max_abs_j_E_dir": float(np.abs(d[:, 1]).max())}
    OUT.write_text(json.dumps(out, indent=0))
    print("wrote", OUT, OUT.stat().st_size, "bytes")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")
