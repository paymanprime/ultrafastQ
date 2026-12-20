"""Register the second solid-state prediction: the interband ceiling of ZnO along Gamma-A. The photoelectron and bunching runs
found that the end of the zone-averaged interband spectrum of single shots stays between H17.4 and H19.2 for peak fields
from 0.15 to 0.45 V/A, above the maximum-gap order 15.7 of the band structure. Under a fluctuating driver every shot in
the window ends at the same order: the shot-resolved interband end does not follow the shot energy, while the yield does.

The window is the one registered: the fields of the runs' grid from 0.15 V/A up to the last one below the field that the
runs' own bisection gave for 10 n_c (0.50 V/A, a carrier density averaged over the 25 lines of a closed 5 x 5 transverse
grid), which the scenario's conditions name. With the converged zone average of the carrier density the fields of n_c,
3 n_c and 10 n_c along Gamma-A are 0.43, 0.49 and 0.59 V/A: the window ends below the field of 3 n_c, the ceiling holds
up to 0.51 V/A (H17.3-H19.2 at ten fields of the grid), and the end is H25 at 0.59 V/A, at the field of 10 n_c
(`interband_ceiling` of the analysis). The registered value and window are statements at fixed fields and stand.

* Value: the midpoint of the window's ends, H18.3; the range of the ends over the fields in the window (H17.4-H19.2, the
  end alternating between the shoulders of H17 and H19) is a model range of the ceiling, not an error.
* Scenario: ZnO along Gamma-A at 3.25 um, 8-cycle sin^2, a coherent driver at the window's middle field (0.30 V/A in the
  material); the statement holds for every shot whose peak field lies in 0.15-0.45 V/A, whatever the driver's statistics.
* Numerical: the runs' field grid (adjacent fields 15 % apart; the ends are read on it, not interpolated) and the zone
  average over 25 transverse lines; no certificate beyond the runs' own (the quantity is read off single shots).

The prediction is filed under the solid-state question solid_harmonic_yield, whose extras carry the interband end.
Idempotent. Run after docs/long_runs/2026-10-10_bunching_photoelectrons/analysis.py (it reads
docs/long_runs/2026-10-10_bunching_photoelectrons/data/derived.json).

    python docs/register_interband_ceiling.py
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.benchmarks.predictions import project_registry, register_prediction  # noqa: E402
from ultrafastq.scenario import DriverSpec, Scenario, TargetSpec  # noqa: E402

d = json.loads((HERE / "long_runs" / "2026-10-10_bunching_photoelectrons" / "data" / "derived.json").read_text())["r8_4"]["ZnO_GammaA"]
WINDOW = (0.15, 0.45)                                        # V/A: the registered window (the docstring says how it was set)
q_max_gap = float(d["q_max_gap"])
ends = json.loads(d["interband_end_by_field"]) if isinstance(d["interband_end_by_field"], str) else d["interband_end_by_field"]
inside = [(float(f), float(e)) for f, e in ends if WINDOW[0] <= float(f) <= WINDOW[1]]
f_lo, f_hi = inside[0][0], inside[-1][0]
lo, hi = min(e for _, e in inside), max(e for _, e in inside)
ceiling = d["interband_ceiling"]                             # the fields whose end lies within four orders above the maximum-gap order
assert ceiling["fields_vpa"][0] <= f_lo and f_hi <= ceiling["fields_vpa"][1] and lo >= q_max_gap and hi <= q_max_gap + 4.0
value = 0.5 * (lo + hi)
f_mid = 0.30                                                  # V/A, the window's middle field
I_mid = (f_mid * 0.0194469) ** 2 * 3.50944758e16            # W/cm^2 of a linear field of that peak amplitude
sc = Scenario(DriverSpec("coherent", I_mid, omega_au=45.5634 / 3250, n_cycles=8.0), TargetSpec("material", "ZnO:Gamma-A", "sbe"),
              None, None, {"quantity": "end of the interband harmonic spectrum (harmonic order)", "field_window_vpa": (f_lo, f_hi),
                           "spectra": "zone average over 25 transverse k.p lines", "breakdown": "carrier density at 10 n_c"},
              label="ZnO Gamma-A, 3.25 um: the interband ceiling of single shots (cluster round 8)")
if project_registry().find(question="solid_harmonic_yield", scenario_fingerprint=sc.fingerprint()):
    print("already registered")
    sys.exit(0)
budget = {"contributions": [
    {"name": "ends over the field window (the ceiling's model range)", "kind": "model", "low": value - lo, "high": hi - value, "correlated_with": [],
     "note": f"single-shot ends between H{lo:.2f} and H{hi:.2f} at {len(inside)} fields from {f_lo:.3f} to {f_hi:.3f} V/A"},
    {"name": "field grid of the round", "kind": "numerical", "low": 0.0, "high": 0.0, "correlated_with": [],
     "note": "the ends are read on the round's fields (15 % apart), not interpolated between them"}]}
e = register_prediction("solid_harmonic_yield", sc, value=value, units="harmonic order", budget=budget,
                        quantity="interband end of single shots with peak fields of 0.15-0.45 V/A (Gamma-A)",
                        uncertified_reason=("a band-structure property read off single shots of the round's zone-averaged spectra "
                                            "(R8-4); no driver ensemble enters, so no quadrature to certify"),
                        target_experiment=("shot-resolved harmonic spectra of ZnO cut along Gamma-A (field along the c axis) at 3.25 um, "
                                           "driven by a fluctuating (BSV or thermal) source whose shots span 0.15-0.45 V/A in the "
                                           "material: the interband end of every such shot at H17-H19, independent of the shot energy, "
                                           "above the maximum-gap order " + f"{q_max_gap:.1f}"),
                        notes=(f"cluster round 8 (R8-4), docs/round8_analysis.py: the maximum-gap order along Gamma-A is {q_max_gap:.2f}; the "
                               f"end reaches it from {f_lo:.3f} V/A and stays within four orders above it up to "
                               f"{ceiling['fields_vpa'][1]:.3f} V/A, past the fields of n_c ({d['F_bd_vpa']['1']:.3f} V/A) and 3 n_c "
                               f"({d['F_bd_vpa']['3']:.3f} V/A); at {ceiling['first_field_beyond_vpa']:.3f} V/A, at the field of 10 n_c "
                               f"({d['F_bd_vpa']['10']:.3f} V/A), it is H{ceiling['end_beyond']:.1f}; along Gamma-M the maximum-gap order "
                               "(H31) is reached only beyond the field of n_c, so no ceiling is predicted there"))
print(f"registered {e['id']}: H{value:.2f} (window H{lo:.2f}-H{hi:.2f}, {len(inside)} fields)")
assert math.isfinite(value)
