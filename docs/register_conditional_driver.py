"""Register the driver back-action prediction: the BSV driver's photon number conditioned on a harmonic click, in units
of its mean (qhhg.backaction_mixture). Idempotent.

    python docs/register_conditional_driver.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.benchmarks.predictions import project_registry, register_prediction  # noqa: E402
from ultrafastq.propagation.macroscopic_bsv import _interp_log, single_atom_grid  # noqa: E402
from ultrafastq.qhhg.backaction_mixture import joint_driver_harmonic_mixture  # noqa: E402
from ultrafastq.scenario import DriverSpec, MediumSpec, Scenario, TargetSpec  # noqa: E402

Ip, w = 0.5792, 0.057
sc = Scenario(DriverSpec("bsv", 1.5e14, omega_au=w, n_cycles=8.0, params={"n_modes": 1}), TargetSpec("atom", "Ar", params={"rate_model": "adk"}),
              MediumSpec("gas_jet", {"pressure_mbar": 10.0, "length_mm": 1.0, "position_zR": 0.0, "waist_um": 30.0}), None,
              {"photons_per_pulse": 2e12, "quantity": "E[u | click]: driver photon number given an H19 click, over its mean",
               "detected_H19_photons_at_mean_intensity": 100.0, "atoms_in_focus": 1e9},
              label="Ar, 800 nm, single-mode BSV of 2e12 photons at <I> = 1.5e14 W/cm^2: the driver conditioned on H19")
if project_registry().find(question="conditional_driver_photon_number", scenario_fingerprint=sc.fingerprint()):
    print("already registered")
else:
    grid = single_atom_grid(np.geomspace(2e13, 6e15, 36), Ip=Ip, omega=w, n_cycles=8, pts_per_cycle=300, rate_model="adk")
    col = int(np.argmin(np.abs(grid["harmonics"] - 19)))
    S0 = _interp_log(grid, np.array([1.5e14]))[0][0, col]

    def yld(Y0):
        return lambda I: Y0 * _interp_log(grid, np.clip(np.atleast_1d(np.asarray(I, float)), grid["intensities"][0], grid["intensities"][-1]))[0][:, col] / S0

    def ion(I):
        I = np.atleast_1d(np.asarray(I, float))
        return np.interp(np.log(np.clip(I, grid["intensities"][0], grid["intensities"][-1])), np.log(grid["intensities"]), grid["eta_end"])
    kw = dict(mean_photons=2e12, mean_intensity_wcm2=1.5e14, Ip=Ip, omega=w, n_atoms=1e9, n_modes=1)
    v = joint_driver_harmonic_mixture(yld(1e3), ion, 19, eta_d=0.1, **kw)["u_given_click"]          # 100 detected photons at the mean
    lo = joint_driver_harmonic_mixture(yld(1e4), ion, 19, eta_d=0.1, **kw)["u_given_click"]         # ten times more
    hi = joint_driver_harmonic_mixture(yld(1e2), ion, 19, eta_d=0.1, **kw)["u_given_click"]         # ten times fewer
    budget = {"contributions": [{"name": "detected H19 yield (ten times fewer or more photons at the mean)", "kind": "definition",
                                 "low": max(v - min(lo, hi), 0.0), "high": max(max(lo, hi) - v, 0.0), "correlated_with": [],
                                 "note": f"{lo:.2f} at 1000 detected photons, {hi:.2f} at 10"}]}
    e = register_prediction("conditional_driver_photon_number", sc, value=float(v), units="", budget=budget,
                            quantity="E[u | click] (driver photon number given an H19 click, over its mean)",
                            target_experiment=("photon-number measurement of a single-mode BSV driver conditioned on detecting H19 from an argon "
                                               "jet (the Tsatrafyllis et al. 2017 scheme with a quantum driver)"),
                            notes=("selection of strong shots raises the conditioned driver; the photons paid for the harmonics (-q per photon) "
                                   "are about 1e-12 of it; depletion 0.36 % (fixed driver valid) with 1e9 atoms"))
    print(f"registered {e['id']}: E[u|click] = {v:.3f} (range {min(lo, hi):.2f}-{max(lo, hi):.2f})")
