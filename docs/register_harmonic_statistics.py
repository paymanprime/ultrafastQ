"""Register the harmonic-state predictions: the g2 of H5 of a BSV-driven argon jet against the BSV
mode number. A squeezing prediction needs the collective coupling of a gas (the collective questions); a single atom's
harmonics carry no measurable squeezing.

Setup: argon (SFA, p-shell PPT rates, ground-state depletion); 800 nm, 8 cycles; mean intensity 0.5 I_sat
(1.573e14 W/cm^2); BSV with 1e12 photons in M = 1, 2, 4 equally weighted modes. Each answer of
``ask("harmonic_statistics", ...)`` (64 Wigner samples, with its bootstrap and finite-difference budget) is registered in
the project registry. Idempotent.

    python docs/register_harmonic_statistics.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.benchmarks.predictions import project_registry  # noqa: E402
from ultrafastq.questions import ask, register_prediction  # noqa: E402
from ultrafastq.scenario import DriverSpec, Scenario, TargetSpec  # noqa: E402

I_SAT = 3.1453e14
TARGET = ("photon statistics (g2) of the fifth harmonic of an argon jet driven by bright squeezed vacuum at 800 nm, against the "
          "BSV mode number (a source of the Rasputnyi et al. type with a mode-number control)")

for M in (1, 2, 4):
    sc = Scenario(DriverSpec("bsv", 0.5 * I_SAT, omega_au=0.057, n_cycles=8.0, params={"n_modes": M}), TargetSpec("atom", "Ar"),
                  conditions={"photons_per_pulse": 1e12}, label=f"argon, 800 nm, 8 cycles, BSV with {M} modes, 0.5 I_sat")
    if project_registry().find(question="harmonic_statistics", scenario_fingerprint=sc.fingerprint()):
        print(f"M = {M}: already registered", flush=True)
        continue
    a = ask("harmonic_statistics", sc, order=5, coupling=1e-6, n_samples=64, pts_per_cycle=120)
    print(f"M = {M}: {a.summary()}", flush=True)
    if a.validity.verdict == "invalid":
        print("   not registered (invalid)", flush=True)
        continue
    e = register_prediction(a, sc, target_experiment=TARGET, quantity="g2 of H5",
                            notes="single-emitter SFA with depletion; the macroscopic medium (C6) may change the order's statistics")
    print(f"   registered {e['id']}", flush=True)
