"""Score prediction 877f0f4a (the noise-induced even harmonics of aligned H2+) with the 400-sample bunching runs' R10-6.

* The measurement: H30 against the geometric mean of H29 and H31 of the 2 omega-induced dipole difference, averaged over
  eight phases of the weak 2 omega field, per eps^2 at the registered relative intensity 1e-4; the exact harmonic
  frequencies over the flat top with a Hann window; the 40-cycle runs (the window test, 40 against 20 cycles, passed).
  The measure and its checks were stated before the runs (docs/long_runs/2026-10-15_bunching_400_samples/specification.md). A simulation by this library (MI).
* Its uncertainty: the largest of the window change and the numerics changes (dt/2, l_max 60), as the merge states it.

Idempotent: a prediction already scored from this source is not scored again.

    python docs/long_runs/2026-10-15_bunching_400_samples/score_prediction.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src"))
from ultrafastq.benchmarks.predictions import Measurement, project_registry, score_prediction  # noqa: E402

PID = "877f0f4a9c41bc0a"
SOURCE = "docs/long_runs/2026-10-15_bunching_400_samples/data/derived.json (the 400-sample bunching runs of 2026-10-15; ultrafastq 2.16.0)"
d = json.loads((HERE / "data" / "derived.json").read_text())["r10_6"]
reg = project_registry()
e = reg.get(PID)
if any(s["measurement"]["source"] == SOURCE for s in e.get("scores", [])):
    print(f"{PID}: already scored from {SOURCE}")
    raise SystemExit(0)
sig = d["measurement"] * d["relative_uncertainty"]
m = Measurement(d["measurement"], low=sig, high=sig, kind="simulation", source=SOURCE,
                definition=("H30 against sqrt(H29 H31) of the 2 omega-induced dipole difference of aligned H2+ (R = 2, 780 nm, 2e14 W/cm^2), "
                            "averaged over eight phases of the weak 2 omega field, per eps^2 at the relative intensity 1e-4, on the exact "
                            "harmonic frequencies of the flat top with a Hann window (40 cycles); the uncertainty is the largest of the "
                            f"window change ({100 * d['window_change']:+.1f} %) and the numerics changes (dt/2 "
                            f"{100 * d['numerics_change']['dt2']:+.1f} %, l_max 60 {100 * d['numerics_change']['lmax60']:+.1f} %); "
                            "measure and checks stated before the runs"))
s = score_prediction(PID, m, notes="the 400-sample bunching runs at the registered configuration (MI): the 3D TDSE with the measure stated before the runs")
print(f"{PID}: predicted {e['registration']['value']:.4g}, measured {d['measurement']:.4g} +- {sig:.2g} -> {s['outcome']} "
      f"(pull {s['pull']:+.2f}, relative {100 * s['relative_difference']:+.1f} %)")
