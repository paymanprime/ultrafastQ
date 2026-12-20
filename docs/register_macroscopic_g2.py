"""Register the collective-emission prediction: the photon statistics (g2) of H19 from a gas jet of argon driven by
single-mode BSV, lowered by quantum phase matching (propagation.quantum_phase_matching). Idempotent.

    python docs/register_macroscopic_g2.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.benchmarks.predictions import project_registry, register_prediction  # noqa: E402
from ultrafastq.propagation.macroscopic_bsv import single_atom_grid  # noqa: E402
from ultrafastq.propagation.quantum_phase_matching import macroscopic_statistics  # noqa: E402
from ultrafastq.scenario import DriverSpec, MediumSpec, Scenario, TargetSpec  # noqa: E402

grid = single_atom_grid(np.geomspace(2e13, 6e15, 36), Ip=0.5792, omega=0.057, n_cycles=8, pts_per_cycle=300, rate_model="adk")
sc = Scenario(DriverSpec("bsv", 1.5e14, omega_au=0.057, n_cycles=8.0, params={"n_modes": 1}),
              TargetSpec("atom", "Ar", params={"rate_model": "adk"}),
              MediumSpec("gas_jet", {"pressure_mbar": 100.0, "length_mm": 1.0, "position_zR": 0.0, "waist_um": 30.0}), None,
              {"photons_per_pulse": 1e12, "quantity": "g2 of the macroscopic harmonic", "harmonic": 19,
               "geometry": "thin jet at focus; the thin-target model uses relative intensities only (the waist is nominal)"},
              label="Ar, 800 nm, 8 cycles, single-mode BSV, <I> = 1.5e14 W/cm^2, 1-mm jet at 100 mbar")
if project_registry().find(question="macroscopic_harmonic_g2", scenario_fingerprint=sc.fingerprint()):
    print("already registered")
else:
    peak = macroscopic_statistics(grid, 1.5e14, [19], pressure_bar=0.1, plasma="peak")
    end = macroscopic_statistics(grid, 1.5e14, [19], pressure_bar=0.1, plasma="end")
    low = macroscopic_statistics(grid, 1.5e14, [19], pressure_bar=0.01, plasma="peak")
    v, ve = float(peak["macroscopic"]["g2"][0]), float(end["macroscopic"]["g2"][0])
    budget = {"contributions": [
        {"name": "plasma seen at emission (pulse peak against pulse end)", "kind": "model", "low": max(v - ve, 0.0), "high": max(ve - v, 0.0),
         "correlated_with": [], "note": f"g2 = {ve:.2f} with the ionization at the end of the pulse"}]}
    e = register_prediction("macroscopic_harmonic_g2", sc, value=v, units="", budget=budget, quantity="g2 of H19 (macroscopic)",
                            target_experiment=("photon statistics of H19 from a 1-mm argon jet driven by single-mode BSV at 800 nm, "
                                               "<I> = 1.5e14 W/cm^2, against the jet pressure (0.01-0.3 bar)"),
                            notes=(f"the focal-averaged single atom gives {float(peak['single_atom']['g2'][0]):.2f}; the macroscopic g2 is "
                                   f"{float(low['macroscopic']['g2'][0]):.2f} at 0.01 bar and saturates near {v:.2f} above 0.1 bar (plasma-limited "
                                   "phase matching filters the strong shots). ADK rates; the rate model (PPT) is not yet budgeted"))
    print(f"registered {e['id']}: g2(H19) = {v:.3f} (plasma at the end {ve:.3f})")

# The first correction. The entry above was computed with a 40-node shot quadrature, which is not converged for g2 under single-mode BSV (2.91, 3.54, 3.72, 3.74, 3.74 at 40-640 nodes). The registry is never edited:
# the corrected prediction is a new entry that names the one it supersedes.
old = project_registry().find(question="macroscopic_harmonic_g2", scenario_fingerprint=sc.fingerprint())
if old and not any(e["registration"].get("supersedes") for e in old):
    first = [e for e in old if not e["registration"].get("supersedes")][0]
    peak = macroscopic_statistics(grid, 1.5e14, [19], pressure_bar=0.1, plasma="peak", n_nodes=400)
    end = macroscopic_statistics(grid, 1.5e14, [19], pressure_bar=0.1, plasma="end", n_nodes=400)
    hi_n = macroscopic_statistics(grid, 1.5e14, [19], pressure_bar=0.1, plasma="peak", n_nodes=1280)
    v, ve, vh = (float(x["macroscopic"]["g2"][0]) for x in (peak, end, hi_n))
    budget = {"contributions": [
        {"name": "plasma seen at emission (pulse peak against pulse end)", "kind": "model", "low": max(v - ve, 0.0), "high": max(ve - v, 0.0),
         "correlated_with": [], "note": f"g2 = {ve:.2f} with the ionization at the end of the pulse"},
        {"name": "shot quadrature (400 against 1280 nodes)", "kind": "numerical", "low": max(v - vh, 0.0) + 0.01, "high": max(vh - v, 0.0) + 0.01,
         "correlated_with": [], "note": f"g2 = {vh:.3f} at 1280 nodes"}]}
    e = register_prediction("macroscopic_harmonic_g2", sc, value=v, units="", budget=budget, quantity="g2 of H19 (macroscopic)",
                            target_experiment=first["registration"]["target_experiment"],
                            notes="converged shot quadrature (400 nodes); ADK rates; the rate model (PPT) is not yet budgeted",
                            supersedes={"id": first["id"], "reason": "computed with a 40-node shot quadrature that is not converged for g2 under "
                                        "single-mode BSV (2.91 at 40 nodes against 3.74 at 320-1280); the old default of "
                                        "propagation.quantum_phase_matching.macroscopic_statistics"})
    print(f"registered {e['id']}: g2(H19) = {v:.3f}, superseding {first['id'][:8]}")

# The second correction. The thin-target model's focal average summed 48 nodes uniform in ln u, and the
# step of the integrand at the bottom of the single-atom grid left that sum converging as 1/n: 3.74, 3.85, 3.92, 3.95,
# 3.97 at 48-800 nodes against 3.98 from the exact integral in the log of the local intensity (focal="exact", the
# default). The shot quadrature of the entry above was certified; the focal one was not. The corrected prediction keeps
# the model (a thin target) and adds the geometry of the scenario's jet as a model range: the 1-mm jet in the 30-um focus
# (z_R = 3.5 mm) by the lines model of focused_jet_statistics (the focused model of propagation.macroscopic_bsv for
# every shot of the table: radial lines through the jet with the Gouy, dipole and plasma phases).
from ultrafastq.propagation.quantum_phase_matching import focused_jet_statistics  # noqa: E402

old = project_registry().find(question="macroscopic_harmonic_g2", scenario_fingerprint=sc.fingerprint())
superseded = {e["registration"]["supersedes"]["id"] for e in old if e["registration"].get("supersedes")}
live = [e for e in old if e["id"] not in superseded]
if len(live) == 1 and live[0]["registration"].get("supersedes") and "focal" not in live[0]["registration"]["supersedes"]["reason"]:
    prev = live[0]
    peak = macroscopic_statistics(grid, 1.5e14, [19], pressure_bar=0.1, plasma="peak", n_nodes=400)
    end = macroscopic_statistics(grid, 1.5e14, [19], pressure_bar=0.1, plasma="end", n_nodes=400)
    hi_n = macroscopic_statistics(grid, 1.5e14, [19], pressure_bar=0.1, plasma="peak", n_nodes=1280)
    nodes48 = macroscopic_statistics(grid, 1.5e14, [19], pressure_bar=0.1, plasma="peak", n_nodes=400, focal="nodes", n_focal=48)
    geo = sc.medium.si(sc.driver)
    jet = focused_jet_statistics(grid, 1.5e14, [19], w0_m=geo["w0_m"], jet_length_m=geo["jet_length_m"], jet_position_m=geo["jet_position_m"],
                                 pressure_bar=geo["pressure_bar"], gas="Ar", wavelength_m=sc.driver.wavelength * 1e-9, n_nodes=400, n_table=24)
    v, ve, vh, v48, vj = (float(x["macroscopic"]["g2"][0]) for x in (peak, end, hi_n, nodes48, jet))
    budget = {"contributions": [
        {"name": "plasma seen at emission (pulse peak against pulse end)", "kind": "model", "low": max(v - ve, 0.0), "high": max(ve - v, 0.0),
         "correlated_with": [], "note": f"g2 = {ve:.2f} with the ionization at the end of the pulse"},
        {"name": "jet geometry (thin target against the focused 1-mm jet)", "kind": "model", "low": max(v - vj, 0.0), "high": max(vj - v, 0.0),
         "correlated_with": [], "note": f"g2 = {vj:.2f} for the scenario's jet in its 30-um focus (diffraction, Gouy and dipole phases)"},
        {"name": "shot quadrature (400 against 1280 nodes)", "kind": "numerical", "low": abs(v - vh) + 0.005, "high": abs(v - vh) + 0.005,
         "correlated_with": [], "note": f"g2 = {vh:.4f} at 1280 nodes; the focal integral is exact on the grid's interpolation"}]}
    cert = {"parameter": "n_nodes", "schedule": [400, 1280], "observable": [v, vh], "tolerance": 0.02, "converged": bool(abs(v - vh) <= 0.02),
            "method": "driver_ensemble", "note": "the shot quadrature, with the exact focal integral"}
    e = register_prediction("macroscopic_harmonic_g2", sc, value=v, units="", budget=budget, quantity="g2 of H19 (macroscopic)",
                            certificates=[cert], target_experiment=prev["registration"]["target_experiment"],
                            notes=("thin target with the exact focal integral; converged shot quadrature (400 nodes); ADK rates; the rate "
                                   f"model (PPT) is not yet budgeted. The focused-jet model of the scenario's jet gives {vj:.2f}"),
                            supersedes={"id": prev["id"], "reason": (f"the focal average summed 48 nodes uniform in ln u, which the step of the "
                                                                     f"integrand at the grid's bottom left 6 % low ({v48:.3f} against {v:.3f} from "
                                                                     "the exact integral); the default of propagation.quantum_phase_matching "
                                                                     "until release 2.17.0")})
    print(f"registered {e['id']}: g2(H19) = {v:.3f} (48 focal nodes {v48:.3f}; focused jet {vj:.3f}), superseding {prev['id'][:8]}")

