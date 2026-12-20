# SPDX-License-Identifier: MIT
"""The Coulomb-corrected SFA against the 3D spectra of hydrogen.

The plateau peak heights of the plane-wave SFA (ppt_exact depletion, the library's 8-cycle sin^2 pulse at 800 nm) and of
``semiclassical.coulomb_sfa`` (exact recombination, with and without the Coulomb factor of ionization) against the 3D
spectra of hydrogen computed with Qprop 3.2 (``docs/data/tdse3d/task3_spectra_I_*.csv``, the acceleration route), at
1, 1.5, 2 and 2.5e14 W/cm^2, over the odd harmonics above threshold (H9 to the cutoff) and over the plateau of the
library's measures (H11 to the cutoff), at 400 and 600 points per cycle.  Also the trial of the eikonal Coulomb phase
along the Coulomb-free saddle trajectories (soft-core end points, r_c = 0.5, 1 and 2), not adopted: it is computed here
with a 1.5-cycle excursion window and compared with the same window without it.

Writes ``docs/data/coulomb_sfa.json`` and the package copy.

    python docs/coulomb_sfa.py
"""
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTS = (ROOT / "docs" / "data" / "coulomb_sfa.json", ROOT / "src" / "ultrafastq" / "benchmarks" / "data" / "coulomb_sfa.json")
W, IP = 0.057, 0.5


def load_3d():
    d = json.loads((ROOT / "src" / "ultrafastq" / "benchmarks" / "data" / "tdse3d_hydrogen.json").read_text())
    out = []
    for row in d["comparison"]:
        I = float(row["I_wcm2"])
        csv = np.loadtxt(ROOT / "docs" / "data" / "tdse3d" / f"task3_spectra_I_{I:.6e}.csv", delimiter=",", skiprows=1)
        out.append({"I": I, "N_c": float(row["N_c"]), "q": csv[:, 0], "S": csv[:, 1]})
    return out


def eikonal_kernel():
    import numba

    @numba.njit(cache=False)
    def kernel(t, E, A, intA, intA2, a_t, Ip, n_win, Z, rc, eik):
        n = t.size
        out = np.zeros(n, dtype=np.complex128)
        dt = t[1] - t[0]
        eps = 1e-6
        for j in range(1, n):
            lo = max(0, j - n_win)
            acc = 0j
            for i in range(lo, j):
                tau = t[j] - t[i]
                ps = -(intA[j] - intA[i]) / max(tau, eps)
                S = Ip * tau + 0.5 * ps * ps * tau + ps * (intA[j] - intA[i]) + 0.5 * (intA2[j] - intA2[i])
                phase = 0.0
                if eik:
                    for m in range(i, j + 1):
                        x = ps * (t[m] - t[i]) + intA[m] - intA[i]
                        wgt = 0.5 if (m == i or m == j) else 1.0
                        phase += wgt * Z / np.sqrt(x * x + rc * rc)
                    phase *= dt
                pref = (eps + 0.5j * tau) ** (-1.5)
                p1 = ps + A[j]
                p0 = ps + A[i]
                d1 = p1 / (p1 * p1 + 2.0 * Ip) ** 3
                d0 = p0 / (p0 * p0 + 2.0 * Ip) ** 3
                wgt = 0.5 if i == lo else 1.0
                acc += wgt * pref * d1 * E[i] * d0 * np.exp(-1j * (S - phase)) * a_t[i] * a_t[j]
            out[j] = 1j * acc * dt
        return out
    return kernel


def main():
    from ultrafastq.semiclassical.coulomb_sfa import (
        coulomb_corrected_response,
        peak_height_rms,
        recombination_correction,
    )
    from ultrafastq.semiclassical.sfa import _sfa_finish, _sfa_setup, sfa_dipole_response
    from ultrafastq.utils import intensity_wcm2_to_E0_au
    t0 = time.time()
    rows = []
    kern = eikonal_kernel()
    for ref in load_3d():
        E0 = intensity_wcm2_to_E0_au(ref["I"])
        nc = int(np.floor(ref["N_c"]))
        bands = {"H9": np.arange(9, nc + 1, 2), "H11": np.arange(11, nc + 1, 2)}
        row = {"I_wcm2": ref["I"], "N_c": ref["N_c"], "models": {}}
        for ppc in (400, 600):
            plain = sfa_dipole_response(E0, W, IP, n_cycles=8, pts_per_cycle=ppc, depletion=True, rate_model="ppt_exact")
            cc = coulomb_corrected_response(E0, W, IP, n_cycles=8, pts_per_cycle=ppc, depletion=True, rate_model="ppt_exact")
            rec = coulomb_corrected_response(E0, W, IP, n_cycles=8, pts_per_cycle=ppc, depletion=True, rate_model="ppt_exact",
                                             ionization=False)
            for name, r in (("plane_wave", plain), ("coulomb_corrected", cc), ("recombination_only", rec)):
                for b, orders in bands.items():
                    m = peak_height_rms(r["harmonics"], r["spectrum"], ref["q"], ref["S"], orders)
                    row["models"].setdefault(name, {}).setdefault(str(ppc), {})[b] = {"rms_db": m["rms_db"],
                                                                                      "differences_db": m["differences_db"].tolist()}
        # the eikonal trial: a 1.5-cycle window at 400 points per cycle, with and without the phase
        st = _sfa_setup(E0, W, IP, 8, 400, "sin2", None, True, "ppt_exact", 0.0, None, None)
        trial = {}
        for label, eik, rc in (("window_no_phase", False, 1.0), ("eikonal_rc_0.5", True, 0.5), ("eikonal_rc_1", True, 1.0),
                               ("eikonal_rc_2", True, 2.0)):
            dd = kern(st["t"], st["E"], st["A"], st["intA"], st["intA2"], st["a_t"].astype(np.complex128), IP, 600, 1.0, rc, eik)
            r = _sfa_finish(st, dd, W, None)
            R = recombination_correction(r["harmonics"], W, IP)
            S = np.asarray(r["spectrum"]) * np.where(np.isfinite(R), R, 1.0)
            trial[label] = {b: peak_height_rms(r["harmonics"], S, ref["q"], ref["S"], o)["rms_db"] for b, o in bands.items()}
        row["eikonal_trial_with_exact_recombination"] = trial
        rows.append(row)
        print(f"[{time.time() - t0:6.1f}s] {ref['I']:.2e}: plane wave {row['models']['plane_wave']['400']['H9']['rms_db']:.2f} dB, "
              f"Coulomb-corrected {row['models']['coulomb_corrected']['400']['H9']['rms_db']:.2f} dB (H9-N_c); eikonal "
              + ", ".join(f"{k} {v['H9']:.2f}" for k, v in trial.items()), flush=True)
    summary = {}
    for name in ("plane_wave", "coulomb_corrected", "recombination_only"):
        for b in ("H9", "H11"):
            v = [r["models"][name]["400"][b]["rms_db"] for r in rows]
            v6 = [r["models"][name]["600"][b]["rms_db"] for r in rows]
            summary[f"{name}_{b}"] = {"range_db": [min(v), max(v)], "values_db": v, "change_at_600_db": float(np.max(np.abs(np.subtract(v6, v))))}
    out = {"setup": "hydrogen, 800 nm (omega = 0.057), 8-cycle sin^2 field envelope, ppt_exact depletion; 3D: Qprop 3.2, acceleration "
                    "route; measure: rms of the dB difference of the odd-harmonic peak heights (maximum within +-0.5 orders) after "
                    "removing the mean, over H9 (the first above threshold) or H11 to the cutoff",
           "target_db": 3.0, "rows": rows, "summary": summary}
    for p in OUTS:
        p.write_text(json.dumps(out, indent=1) + "\n")
        print("wrote", p)


if __name__ == "__main__":
    main()
