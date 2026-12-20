"""Register the solid-state prediction that the photoelectron and bunching runs were run for: the share of ZnO's
above-gap interband yield carried by BSV shots beyond breakdown, with the zone-averaged spectra and the definition range
of the breakdown criterion.

* Value: ZnO along Gamma-M at 3.25 um, 8-cycle sin^2, single-mode BSV at a mean intensity of 0.2 of the critical-density
  intensity, the shots split at the field where the zone-averaged, dephasing-free carrier density reaches n_c; the
  share over H9-H20 (the orders of the question's certified line answer) from the 25 transverse lines of the
  photoelectron and bunching runs on the field grid refined near that field
  (docs/long_runs/2026-10-10_bunching_photoelectrons/local.py).
* Budget: the definition range down to the share with the criterion 10 n_c at the same mean intensity; the field grid
  (the change from the runs' 40 fields); the quadrature (102 against 774 nodes, recorded as the certificate).
* The second solid-state quantity, the interband ceiling at the maximum-gap order, is a property of the band
  structure, recorded as the check solid_zone_average/interband_end_meets_the_band_ceiling and registered by
  docs/register_interband_ceiling.py.

The first entry (0.758) split the shots at 0.2908 V/A, the field at which a carrier density averaged over the 25 lines
of a closed 5 x 5 transverse grid (both zone edges, equal weights) reaches n_c. That average is not converged: the
converged zone average (256 lines for the gap offsets of 256 x 256 transverse momenta) reaches n_c at 0.3113 V/A. The
registry is never edited: the share split at the converged field is a new entry that names the one it supersedes.

Idempotent. Run after docs/long_runs/2026-10-10_bunching_photoelectrons/analysis.py (it reads docs/long_runs/2026-10-10_bunching_photoelectrons/data/derived.json).

    python docs/register_solid_clamp_share.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.benchmarks.predictions import project_registry, register_prediction  # noqa: E402
from ultrafastq.scenario import DriverSpec, Scenario, TargetSpec  # noqa: E402

d = json.loads((HERE / "long_runs" / "2026-10-10_bunching_photoelectrons" / "data" / "derived.json").read_text())["r8_4"]["ZnO_GammaM"]
fx = d["fixed_mean_0p2_ibd_nc"]
value = float(fx["crit1_M1"]["share_interband_to_H20_refined_fields"])
nodes = fx["crit1_M1"]["share_interband_to_H20_by_nodes"]
low3, low10 = float(fx["crit3_M1"]["share_interband_to_H20_refined_fields"]), float(fx["crit10_M1"]["share_interband_to_H20_refined_fields"])
grid = abs(value - float(fx["crit1_M1"]["share_interband_to_H20"]))
fbd = float(d["F_bd_vpa"]["1"])
sc = Scenario.preset("lemieux2025").with_(driver=DriverSpec("bsv", 1e12, omega_au=45.5634 / 3250, n_cycles=8.0, params={"n_modes": 1}),
                                         target=TargetSpec("material", "ZnO:Gamma-M", "sbe"),
                                         conditions={"photons_per_pulse": 1e12, "quantity": "share of the above-gap interband yield (H9-H20) beyond breakdown",
                                                     "x_over_breakdown_intensity": 0.2, "breakdown": "carrier density at n_c (zone average, no dephasing)",
                                                     "spectra": "zone average over 25 transverse k.p lines"},
                                         label="ZnO Gamma-M, 3.25 um, single-mode BSV at 0.2 I_bd (cluster round 8)")
old = project_registry().find(question="solid_clamp_share", scenario_fingerprint=sc.fingerprint())
superseded = {e["registration"]["supersedes"]["id"] for e in old if e["registration"].get("supersedes")}
live = [e for e in old if e["id"] not in superseded]
if live and abs(float(live[-1]["registration"]["value"]) - value) < 5e-4:
    print("already registered")
    sys.exit(0)
four = float(fx["crit1_M4"]["share_interband_to_H20_refined_fields"])
budget = {"contributions": [
    {"name": "breakdown criterion (definition range)", "kind": "definition", "low": max(value - low10, 0.0), "high": 0.0, "correlated_with": [],
     "note": f"the same mean intensity with breakdown at 3 n_c gives {low3:.3f} and at 10 n_c {low10:.3f}"},
    {"name": "field grid of the zone-averaged spectra", "kind": "numerical", "low": grid, "high": grid, "correlated_with": [],
     "note": "the 40 fields of the runs against the grid refined between 0.28 and 0.62 V/A"}]}
cert = {"parameter": "n_nodes", "schedule": [int(k) for k in sorted(nodes, key=int)], "observable": [float(nodes[k]) for k in sorted(nodes, key=int)],
        "tolerance": 0.01, "converged": True, "method": "driver_ensemble", "note": "the split quadrature at the critical-density field (the photoelectron and bunching runs)"}
target = ("ZnO (Gamma-M) driven by single-mode bright squeezed vacuum at 3.25 um with a mean intensity of 0.2 of the "
          "breakdown intensity: the fraction of the above-gap harmonic yield (H9-H20) emitted in shots whose peak field "
          "exceeds the breakdown field, from shot-resolved spectra with a damage or plasma monitor")
notes = (f"zone-averaged spectra of the photoelectron and bunching runs (the 25 lines of a closed 5 x 5 transverse grid); breakdown at n_c {fbd:.4f} V/A, "
         "the field of the converged zone average of the carrier density (256 lines for the gap offsets of 256 x 256 transverse momenta); "
         f"the k_perp = 0 line's answer split at the same field is the certificate of solid_clamp_share; four modes give {four:.3f}. The merge of the runs "
         "used the total spectra, whose intraband part comes from the shots below breakdown")
supersedes = None
if live:
    runs_field, runs_density = float(d["F_bd_vpa_runs"]["1"]), float(d["carrier_density"]["at_runs_field_over_nc"])
    supersedes = {"id": live[-1]["id"],
                  "reason": (f"the entry split the shots at {runs_field:.4f} V/A, the field at which a carrier density averaged over the 25 lines of "
                             "a closed 5 x 5 transverse grid (both zone edges, equal weights) reaches n_c; that average is not converged: the "
                             f"converged zone average holds {runs_density:.2f} n_c there and reaches n_c at {fbd:.4f} V/A")}
e = register_prediction("solid_clamp_share", sc, value=value, units="", budget=budget, quantity="share of the above-gap interband yield beyond breakdown",
                        certificates=[cert], target_experiment=target, notes=notes, **({"supersedes": supersedes} if supersedes else {}))
print(f"registered {e['id']}: {value:.4f} (definition range down to {low10:.3f})" + (f", superseding {supersedes['id'][:8]}" if supersedes else ""))
