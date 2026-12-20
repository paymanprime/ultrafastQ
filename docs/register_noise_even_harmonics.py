"""Register the molecular prediction: the even harmonics that a thermal (phase-random) 2 omega mode opens in aligned H2+
(qhhg.noise_symmetry_breaking, from the stored single half-cycle runs). Idempotent.

    python docs/register_noise_even_harmonics.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.benchmarks.predictions import project_registry, register_prediction  # noqa: E402
from ultrafastq.qhhg.noise_symmetry_breaking import h2plus_even_harmonic_response  # noqa: E402
from ultrafastq.scenario import DriverSpec, Scenario, TargetSpec  # noqa: E402

RHO = 1e-4
sc = Scenario(DriverSpec("coherent", 2e14, omega_au=45.5634 / 780.0, n_cycles=8.0),
              TargetSpec("molecule", "H2+", "tdse3d", {"R_bohr": 2.0, "alignment": "parallel", "l_max": 50}), None, None,
              {"photons_per_pulse": 1e12, "quantity": "even/odd harmonic intensity ratio at H30",
               "second_harmonic_mode": "thermal (phase random)", "second_harmonic_relative_intensity": RHO},
              label="aligned H2+ (R = 2) at 780 nm, 2e14 W/cm^2, with a thermal 2w mode at 1e-4 of the driver: H30")
if project_registry().find(question="noise_induced_even_harmonics", scenario_fingerprint=sc.fingerprint()):
    print("already registered")
else:
    def ratio(gate):
        r = h2plus_even_harmonic_response(gate=gate)
        i = int(np.flatnonzero(r["orders"] == 30)[0])
        return float(RHO * (abs(r["chi_plus"][i]) ** 2 + abs(r["chi_minus"][i]) ** 2) / abs(r["B0"][i]) ** 2)
    v, alt = ratio(0.95), ratio(0.90)
    budget = {"contributions": [
        {"name": "single-trajectory gate (0.95 T against 0.90 T)", "kind": "model", "low": max(v - alt, 0.0), "high": max(alt - v, 0.0),
         "correlated_with": [], "note": f"{alt:.2e} with the gate at 0.90 T"},
        {"name": "linear response at 1 % of the field", "kind": "model", "low": 0.04 * v, "high": 0.04 * v, "correlated_with": [],
         "note": "second-order terms about eps |B''/B'|, a few per cent"}]}
    e = register_prediction("noise_induced_even_harmonics", sc, value=v, units="", budget=budget,
                            quantity="even/odd intensity ratio (H30 against the geometric mean of H29 and H31)",
                            target_experiment=("a long-pulse 3D TDSE of aligned H2+ with a weak phase-random 2w field (cluster), or an H2+ "
                                               "ion-target experiment with a seeded thermal 2w mode"),
                            notes=("the even harmonics carry the half-cycle burst's linear response to the mode, the odd ones the burst; "
                                   "a squeezed vacuum of the same intensity steers the ratio by its angle (0.4-200 % of this value, the "
                                   "lower end not robust)"))
    print(f"registered {e['id']}: {v:.3e} (gate 0.90 T: {alt:.3e})")
