"""Register the photoelectron predictions: the electron clamp factor c_e for hydrogen and argon at 800
nm (single-mode BSV, 8 cycles), from the orbit model with depletion weights (strong_field.electron_clamp).

* Value: the level, the mean of c_e at x = <I>/I_sat = 0.35 and 0.5, with the scale-free end (the highest energy within
  2.5 decades of the spectrum at half that energy).
* Budget: a definition range down to the end at a fixed reference energy (2.5 decades below the level at 3 Up(<I>)),
  and a model contribution of 6 % (the orbit model reproduces the growth of the depleted SFA single-shot end from 0.35 to
  2.8 I_sat to 5.3 %).
* The SFA ensemble and the 3D part are computed in the photoelectron and bunching runs. Idempotent.

    python docs/register_electron_clamp.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.benchmarks.predictions import project_registry, register_prediction  # noqa: E402
from ultrafastq.scenario import DriverSpec, Scenario, TargetSpec  # noqa: E402
from ultrafastq.strong_field.electron_clamp import electron_clamp_factor  # noqa: E402

for species, Ip, rate in (("H", 0.5, "ppt_exact"), ("Ar", 15.7596 / 27.211386, "ppt_p")):
    half = electron_clamp_factor(Ip, 0.057, 8, rate, n_nodes=800)
    ref = electron_clamp_factor(Ip, 0.057, 8, rate, n_nodes=800, measure="reference")
    level, low = half["level"], ref["level"]
    sc = Scenario(DriverSpec("bsv", 0.35 * half["I_sat"], omega_au=0.057, n_cycles=8.0, params={"n_modes": 1}),
                  TargetSpec("atom", species, params={"rate_model": rate}),
                  conditions={"photons_per_pulse": 1e12, "quantity": "electron clamp factor c_e", "x_range": (0.35, 0.5),
                              "end_measure": "scale-free (2.5 decades below the spectrum at half the energy)"},
                  label=f"{species}, 800 nm, 8 cycles, single-mode BSV, 0.35-0.5 I_sat")
    # a registered entry is never edited: when the orbit model's level differs from the registered one, the level is a
    # new entry that names the one it supersedes
    old = [e for e in project_registry().entries() if e["registration"]["question"] == "electron_clamp_factor"
           and e["registration"]["scenario"]["target"]["species"] == species]
    superseded = {e["registration"]["supersedes"]["id"] for e in old if e["registration"].get("supersedes")}
    live = [e for e in old if e["id"] not in superseded]
    supersedes = None
    if live:
        if abs(live[-1]["registration"]["value"] / level - 1) < 1e-6:
            print(f"{species}: already registered")
            continue
        supersedes = {"id": live[-1]["id"],
                      "reason": (f"computed with the amplitude tail exp(-(2/3) xi^1.5) on the probability weights of the orbit model and "
                                 f"with the returns of the cutoff orbits read at the time samples ({live[-1]['registration']['value']:.3f}); "
                                 f"the weights take the squared Airy tail exp(-(4/3) xi^1.5) and the returns are interpolated between "
                                 f"the samples ({level:.3f})")}
    budget = {"contributions": [
        {"name": "end measure (fixed reference energy)", "kind": "definition", "low": max(level - low, 0.0), "high": 0.0, "correlated_with": [],
         "note": f"c_e level {low:.2f} with the end 2.5 decades below the level at 3 Up(<I>)"},
        {"name": "orbit model against the SFA", "kind": "model", "low": 0.06 * level, "high": 0.06 * level, "correlated_with": [],
         "note": ("growth of the depleted single-shot end from 0.35 to 2.8 I_sat, orbit model against SFA: 5.3 % (hydrogen, ADK)"
                  if supersedes is None else "the model term of the photoelectron predictions, 6 % of the level, which the SFA at the "
                  "registered configuration tests (record photoelectrons)")}]}
    e = register_prediction("electron_clamp_factor", sc, value=level, units="", budget=budget, quantity="electron clamp factor c_e (level)",
                            target_experiment=(f"the high-energy end of the rescattered photoelectron spectrum of a {species} target driven by "
                                               "single-mode BSV at 800 nm (velocity-map imaging), against the single-atom end curve, at "
                                               "0.35-0.5 I_sat"),
                            notes=(f"orbit model with depletion weights; I_sat {half['I_sat']:.3e} W/cm^2 ({rate}, 90 % depletion); c_e = "
                                   f"{half['c_e'][0.35]['c_e']:.2f} and {half['c_e'][0.5]['c_e']:.2f} at x = 0.35 and 0.5. The harmonic c of R1 "
                                   "(1.2-1.7) is lower under either end measure. SFA ensemble and 3D: cluster round 8 (R8-3)"),
                            **({"supersedes": supersedes} if supersedes else {}))
    print(f"{species}: c_e level {level:.2f} (definition range down to {low:.2f}); registered {e['id']}"
          + (f", superseding {supersedes['id'][:8]}" if supersedes else ""))
