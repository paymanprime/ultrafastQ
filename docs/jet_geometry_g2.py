"""g2 of a macroscopic harmonic against the length and the position of the gas jet.

H19 of argon under single-mode BSV at a mean peak intensity of 1.5e14 W/cm^2 at the focus (800 nm, 8 cycles, ADK), a
Gaussian focus of waist 30 um (z_R = 3.5 mm), 0.1 bar: propagation.quantum_phase_matching.focused_jet_statistics with
the lines of macroscopic_bsv.focused_spectrum for every tabulated shot (the longitudinal intensity, the Gouy and dipole
phases, the plasma and absorption, the phase integrated within each slice; the model of the paper's focusing tables).
Two scans: the jet's centre from -z_R to +z_R at a length of 1 mm, and the length from 0.25 to 4 mm at the focus; 96
lines and 32 slices, certified by doubling both at five of the twelve geometries. The thin-target model's value (exact focal integral, 1D phase
matching over the same length) is given for each length. Writes docs/data/jet_geometry_g2.json and its packaged copy
benchmarks/data/jet_geometry_g2.json (record collective_emission).

    python docs/jet_geometry_g2.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.propagation.quantum_phase_matching import focused_jet_statistics, macroscopic_statistics  # noqa: E402
from ultrafastq.questions.directions import _sfa_grid  # noqa: E402

T0 = time.time()
W0, LAM, P, MEAN, Q = 30e-6, 45.5634 / 0.057 * 1e-9, 0.1, 1.5e14, 19          # the library's 800-nm carrier, omega = 0.057
ZR = np.pi * W0**2 / LAM
grid = _sfa_grid(0.5792, 0.057, 8.0, "adk")
kw = dict(w0_m=W0, pressure_bar=P, gas="Ar", wavelength_m=LAM, n_nodes=320, n_table=24, n_r=96, n_z=32)


def row(L, z0, certify=False):
    r = focused_jet_statistics(grid, MEAN, [Q], jet_length_m=L, jet_position_m=z0, **kw)
    out = {"length_mm": L * 1e3, "position_zR": z0 / ZR, "g2": float(r["macroscopic"]["g2"][0]), "g2_thin_jet": float(r["thin"]["g2"][0]),
           "mean_yield": float(r["macroscopic"]["mean"][0]), "peak_ionization": float(np.max(r["table_peak_ionization"])),
           "probability_clipped": float(r["probability_clipped"]), "n_r": r["geometry"]["n_r"], "n_z": r["geometry"]["n_z"]}
    if certify:                                 # the radial grid and the slices doubled (the macroscopic policy's doubling)
        r2 = focused_jet_statistics(grid, MEAN, [Q], jet_length_m=L, jet_position_m=z0, **{**kw, "n_r": 2 * kw["n_r"], "n_z": 2 * kw["n_z"]})
        out["certificate"] = {"parameter": "n_r and n_z", "schedule": [[kw["n_r"], kw["n_z"]], [2 * kw["n_r"], 2 * kw["n_z"]]],
                              "observable": [out["g2"], float(r2["macroscopic"]["g2"][0])], "tolerance": 0.02,
                              "converged": bool(abs(float(r2["macroscopic"]["g2"][0]) - out["g2"]) <= 0.02)}
    return out


positions = [row(1e-3, f * ZR, certify=f in (-1.0, 0.0, 1.0)) for f in (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0)]
lengths = []
for L in (0.25e-3, 0.5e-3, 1e-3, 2e-3, 4e-3):
    r = row(L, 0.0, certify=L in (0.25e-3, 4e-3))
    thin = macroscopic_statistics(grid, MEAN, [Q], n_nodes=320, pressure_bar=P, length_m=L, wavelength_nm=LAM * 1e9)
    r["g2_thin_target_model"] = float(thin["macroscopic"]["g2"][0])
    lengths.append(r)
# the thin, dilute jet: Parseval (the macroscopic g2 is the focal integral's)
dilute = focused_jet_statistics(grid, MEAN, [Q], jet_length_m=0.01 * ZR, jet_position_m=0.0, **{**kw, "pressure_bar": 1e-4})
single = macroscopic_statistics(grid, MEAN, [Q], n_nodes=320, pressure_bar=1e-4)
out = {"source": "docs/jet_geometry_g2.py", "harmonic": Q, "mean_wcm2": MEAN, "n_modes": 1, "w0_um": W0 * 1e6, "z_R_mm": ZR * 1e3,
       "pressure_bar": P, "gas": "Ar", "wavelength_nm": LAM * 1e9, "positions": positions, "lengths": lengths,
       "thin_dilute": {"length_mm": 0.01 * ZR * 1e3, "pressure_bar": 1e-4, "g2": float(dilute["macroscopic"]["g2"][0]),
                       "g2_thin_jet": float(dilute["thin"]["g2"][0]), "g2_single_atom_exact": float(single["single_atom"]["g2"][0])},
       "runtime_s": round(time.time() - T0, 1)}
(HERE / "data").mkdir(exist_ok=True)
(HERE / "data" / "jet_geometry_g2.json").write_text(json.dumps(out, indent=1) + "\n")
(HERE.parent / "src" / "ultrafastq" / "benchmarks" / "data" / "jet_geometry_g2.json").write_text(json.dumps(out, indent=1) + "\n")
for r in positions:
    print(f"z0 = {r['position_zR']:+.2f} z_R, L = 1 mm: g2 = {r['g2']:.3f} (thin jet {r['g2_thin_jet']:.3f})")
for r in lengths:
    print(f"L = {r['length_mm']:.2f} mm at focus: g2 = {r['g2']:.3f} (thin-target model {r['g2_thin_target_model']:.3f})")
print("dilute thin jet:", out["thin_dilute"], f"{out['runtime_s']} s")
