# SPDX-License-Identifier: MIT
"""The cylindrical (rho, z) electron against the 3D runs of hydrogen, and its few-mode QED engine.

* the ground state on grids of spacing 0.3, 0.25 and 0.2 (the core parameter that gives I_p = 0.5, <r>);
* the electron in the library's 8-cycle sin^2 pulse at 800 nm, 1-2.5e14 W/cm^2, against Qprop's 3D runs of
  ``benchmarks/data/tdse3d_hydrogen.json`` (ionization beyond r = 20, ground-state depletion, the plateau peak heights
  of ``docs/data/tdse3d``), with the 1D soft-core atom's stored numbers beside them; spacing 0.25, and 0.2 at the two
  ends of the range;
* the QED engine: the first-order photon amplitude against the classical dipole (1e13 W/cm^2, no ionization), and the
  dipole-fluctuation share of H3 and H5 of hydrogen at 1e14 W/cm^2 in a two-cycle pulse (coupling 0.05, two quanta per
  mode), the setting of the 1D atoms' shares.

Writes ``docs/data/cylindrical_electron.json`` and the package copy.

    python docs/cylindrical_electron.py
"""
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUTS = (ROOT / "docs" / "data" / "cylindrical_electron.json", ROOT / "src" / "ultrafastq" / "benchmarks" / "data" / "cylindrical_electron.json")
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def electron_vs_3d(spacing, intensities):
    from ultrafastq.qedhhg.cylindrical import CylindricalAtom, CylindricalGrid, radiated_spectrum, sin2_pulse
    from ultrafastq.semiclassical.coulomb_sfa import peak_height_rms
    d = json.loads((ROOT / "src" / "ultrafastq" / "benchmarks" / "data" / "tdse3d_hydrogen.json").read_text())
    rows = {float(r["I_wcm2"]): r for r in d["comparison"]}
    at = CylindricalAtom(CylindricalGrid(rho_max=50, z_max=80, spacing=spacing))
    out = []
    for I in intensities:
        row = rows[float(I)]
        E = sin2_pulse(I, 0.057, 8)
        r = at.propagate(E, E.duration, 0.05, record_every=4)
        q, S = radiated_spectrum(r["t"], r["acceleration"], 0.057)
        csv = np.loadtxt(ROOT / "docs" / "data" / "tdse3d" / f"task3_spectra_I_{float(I):.6e}.csv", delimiter=",", skiprows=1)
        nc = int(np.floor(row["N_c"]))
        p3 = peak_height_rms(q, S, csv[:, 0], csv[:, 1], np.arange(3, nc + 1, 2))
        dephasing_excitonic = peak_height_rms(q, S, csv[:, 0], csv[:, 1], np.arange(9, nc + 1, 2))
        out.append({"I_wcm2": float(I), "ionization": r["ionization"], "ionization_3d": row["ionization_r20_3d"],
                    "ionization_ratio": r["ionization"] / row["ionization_r20_3d"],
                    "depletion": 1 - r["ground_population"], "depletion_3d": row["ground_depletion_3d"],
                    "depletion_ratio": (1 - r["ground_population"]) / row["ground_depletion_3d"],
                    "ionization_1d_ratio": row["tdse1d_ionization"] / row["ionization_r20_3d"],
                    "peaks_rms_db_H3": p3["rms_db"], "peaks_rms_db_H9": dephasing_excitonic["rms_db"], "peaks_differences_db_H3": p3["differences_db"].tolist(),
                    "peaks_rms_db_1d_stored": row["peak_rms_db_vs_3d"]["tdse1d"]})
        log(f"h = {spacing}, {I:.2e}: ionization x{out[-1]['ionization_ratio']:.3f}, depletion x{out[-1]['depletion_ratio']:.3f}, "
            f"peaks {p3['rms_db']:.2f} dB")
    return out


def main():
    from ultrafastq.qedhhg.cylindrical import CylindricalAtom, CylindricalGrid, CylindricalHarmonicQED, sin2_pulse
    from ultrafastq.qedhhg.harmonic_modes import fluctuation_share_from_rdm
    res: dict = {"setup": "hydrogen (Z = 1, the core parameter set for I_p = 0.5 on the grid); rho <= 50, |z| <= 80, cos^(1/8) absorbers "
                          "of 15 a.u.; Crank-Nicolson along rho and z, Strang splitting, dt = 0.05; the 3D references are Qprop 3.2's runs "
                          "of benchmarks/data/tdse3d_hydrogen.json (the library's 8-cycle pulse at 800 nm)"}
    gs = {}
    for h in (0.3, 0.25, 0.2):
        g = CylindricalAtom(CylindricalGrid(rho_max=50, z_max=80, spacing=h)).ground_state()
        gs[str(h)] = {"core": g["core"], "energy": g["energy"], "mean_radius": g["mean_radius"]}
    res["ground_state"] = gs
    log("ground states")
    res["electron_h0.25"] = electron_vs_3d(0.25, (1e14, 1.5e14, 2e14, 2.5e14))
    res["electron_h0.2"] = electron_vs_3d(0.2, (1e14, 2.5e14))
    # QED: the first order against the classical dipole (no ionization)
    small = CylindricalAtom(CylindricalGrid(rho_max=25, z_max=40, spacing=0.3, absorber_width=8))
    lam = 0.002
    q = CylindricalHarmonicQED(small, omega=0.057, orders=(3, 5), intensity_w_cm2=1e13, fock_cutoff=2, dt=0.05, cycles=1.0, coupling=lam)
    out = q.propagate()
    E = sin2_pulse(1e13, 0.057, 1.0)
    cl = small.propagate(E, E.duration, out["dt"])
    t, z = cl["t"], cl["dipole"]
    f = np.sin(np.pi * t / E.duration) ** 2
    a = np.diag(np.sqrt(np.arange(1, 3)), 1)
    amps = [np.einsum("ik,kjij->", a, out["photon_rdm"]), np.einsum("jl,ilij->", a, out["photon_rdm"])]
    first = {}
    for o, amp in zip((3, 5), amps):
        w = o * 0.057
        pred = -1j * lam * np.sqrt(w / 2) * np.exp(-1j * w * E.duration) * np.trapezoid(np.exp(1j * w * t) * f * z, t)
        first[f"H{o}"] = {"qed": [amp.real, amp.imag], "classical_dipole": [pred.real, pred.imag], "relative_difference": float(abs(amp / pred - 1))}
    res["qed_first_order_1e13"] = first
    log("QED first order")
    big = CylindricalAtom(CylindricalGrid(rho_max=50, z_max=80, spacing=0.25))
    qq = CylindricalHarmonicQED(big, omega=0.057, orders=(3, 5), intensity_w_cm2=1e14, fock_cutoff=2, dt=0.05, cycles=2.0, coupling=0.05)
    o2 = qq.propagate()
    sh = fluctuation_share_from_rdm(o2["photon_rdm"])
    res["qed_share_1e14_2cycles"] = {"H3": sh["mode1"], "H5": sh["mode2"], "ionization": o2["ionization"], "norm": o2["norm"]}
    log(f"QED shares: H3 {sh['mode1']['share']:.3f}, H5 {sh['mode2']['share']:.3f}")
    for p in OUTS:
        p.write_text(json.dumps(res, indent=1, default=float) + "\n")
        log(f"wrote {p}")


if __name__ == "__main__":
    main()
