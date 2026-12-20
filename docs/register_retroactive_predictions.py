"""Register retroactively, and score, the long-pulse clamp predictions made before the results of the 3D hydrogen
ensemble runs.

Source of the predictions: the specification of the trajectory-level runs
(``docs/long_runs/2026-09-26_trajectory_level/specification.md``), section M6, the predictions recorded before the results.
It was written while tasks B1 and B2 of the 3D hydrogen ensemble runs were running; the 1000-cycle exact + PPT values are
repeated in the same specification. The values are those of that table, not a rounded summary.
* **I_sat** (90 % ground-state depletion over the pulse, from the survival alone). Stated accuracy: "the survival-only
  values reproduce the SFA scans within 1 % at 8–32 cycles, so the B1 values should match them to that level". It is
  registered as a stated tolerance of 1 %.
* **c** (the depletion-time argument, ``casestudies.depletion_time_clamp``: shot of 2 I_sat, survival 0.1). No tolerance
  was stated, so it is registered without one; the qualitative statement (c falls slowly beyond 32 cycles) is in the
  notes.

The scores use the stored results of tasks B1 and B2 (``benchmarks/data/clamp_long_pulses.json``): c under
the definition in use when the predictions were made (the level over 0.35–0.7 I_sat), with its spread over the means
as the measurement's definition range, and I_sat. These are simulations by this library, so the checks are MI, not RD.

Idempotent: a prediction already in the registry (same question and scenario) is not registered again.

    python docs/register_retroactive_predictions.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.benchmarks.predictions import (  # noqa: E402
    Measurement,
    project_registry,
    register_prediction,
    score_prediction,
    stated_tolerance,
)
from ultrafastq.casestudies import depletion_time_clamp  # noqa: E402
from ultrafastq.scenario import DriverSpec, Scenario, TargetSpec  # noqa: E402
from ultrafastq.semiclassical.sfa import ground_state_survival  # noqa: E402

W, IP = 0.057, 0.5
# the specification of the trajectory-level runs, section M6 (cycles: I_sat ADK, c ADK, I_sat exact + PPT, c exact + PPT)
M6 = {100: (1.758e14, 1.46, 1.871e14, 1.60), 300: (1.411e14, 1.43, 1.393e14, 1.53), 1000: (1.136e14, 1.40, 1.051e14, 1.48)}
RETRO = {"made_on": "2026-09-25, while round-2 tasks B1 and B2 were running, before their results",
         "source": "cluster_round3.md, section M6 (predictions recorded before the round-2 results); the round-3 operator prompt "
                   "(1000 cycles, exact + PPT: I_sat about 1.05e14, c about 1.48); CHANGELOG 2.4.37 and 2.4.38",
         "justification": "the registry did not exist; the Pillar C scope plan names the long-pulse clamp test as the prediction "
                          "made before its results"}
NOTE = ("The plan file was revised after the results (its modification time is later); its M6 text says the runs were running. "
        "The values are reproduced with the current library in 'reproduced_now'.")


def survival_isat(nc, rate):
    g = np.geomspace(3e13, 2e15, 50)
    dep = []
    for I in g:
        tt = np.linspace(0, 2 * np.pi / W * nc, int(nc * 120))
        E = np.sqrt(I / 3.50944758e16) * np.sin(np.pi * tt / tt[-1]) ** 2 * np.cos(W * tt)
        dep.append(1 - float(np.asarray(ground_state_survival(tt, E, IP, rate_model=rate, omega=W)["population"])[-1]))
    return float(np.exp(np.interp(0.9, np.maximum.accumulate(dep), np.log(g))))


def scenario(nc, rate, mean_I, quantity):
    return Scenario(DriverSpec("bsv", mean_I, omega_au=W, n_cycles=float(nc), params={"n_modes": 1}),
                    TargetSpec("atom", "H", "sfa", {"rate_model": rate}),
                    conditions={"quantity": quantity, "level_definition": "level over 0.35-0.7 I_sat (in use when registered)",
                                "depletion_threshold": 0.9, "survival": 0.1},
                    label=f"hydrogen, 800 nm, {nc} cycles, one-mode BSV, {rate}")


def main():
    reg = project_registry()
    stored = {(q["rate_model"], int(q["n_cycles"])): q
              for q in json.load(open(HERE.parent / "src/ultrafastq/benchmarks/data/clamp_long_pulses.json"))["points"]
              if q["n_modes"] == 1 and q.get("n_samples", 16) == 16}
    for nc, (isat_adk, c_adk, isat_ppt, c_ppt) in M6.items():
        for rate, isat_p, c_p in (("adk", isat_adk, c_adk), ("ppt_exact", isat_ppt, c_ppt)):
            isat_now = survival_isat(nc, rate)
            c_now = float(depletion_time_clamp(Ip=IP, omega=W, n_cycles=nc, rate_model=rate, i_sat_wcm2=isat_now, survival=0.1,
                                               pts_per_cycle=120))
            q = stored[(rate, nc)]
            target = "round-3 cluster task B2 (1000 cycles, exact + PPT)" if (rate, nc) == ("ppt_exact", 1000) else "round-2 cluster task B1"
            for question, value, budget, units, quantity, meas in (
                    ("saturation_intensity", isat_p, stated_tolerance(isat_p, relative=0.01, note="stated in cluster_round3.md M6"),
                     "W/cm^2", "I_sat: 90 % ground-state depletion over the pulse",
                     Measurement(q["I_sat_wcm2"], kind="simulation", source=f"clamp_long_pulses.json, {q['label']} ({target})",
                                 definition="90 % ground-state depletion over the pulse, from the ensemble scan")),
                    ("clamp_factor", c_p, {"contributions": []}, "", "c from the depletion-time argument",
                     Measurement(q["c"], range_low=q["c"] - min(q["c_range"]), range_high=max(q["c_range"]) - q["c"], kind="simulation",
                                 source=f"clamp_long_pulses.json, {q['label']} ({target})",
                                 definition="level over 0.35-0.7 I_sat; the range is c over the individual means"))):
                sc = scenario(nc, rate, isat_p if question == "saturation_intensity" else 0.5 * isat_p, quantity)
                if reg.find(question=question, scenario_fingerprint=sc.fingerprint()):
                    print(f"{question} {rate} {nc}: already registered")
                    continue
                e = register_prediction(question, sc, value=value, units=units, budget=budget, quantity=quantity, target_experiment=target,
                                        retroactive=RETRO,
                                        notes=NOTE + f" reproduced_now: I_sat {isat_now:.4e}, c {c_now:.4f}"
                                              + ("; qualitative: c falls slowly beyond 32 cycles" if question == "clamp_factor" else ""))
                s = score_prediction(e["id"], meas, notes="scored with the stored simulation results")
                print(f"{question:21s} {rate:9s} {nc:5d} cycles: predicted {value:.4g}, measured {meas.value:.4g} -> {s['outcome']} "
                      f"(relative {100 * s['relative_difference']:+.2f} %)")


if __name__ == "__main__":
    main()
