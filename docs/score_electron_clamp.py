"""Score the photoelectron predictions (the electron clamp factor of hydrogen and argon, single-mode BSV at 800 nm) with
the SFA at the registered configurations.

* The measurement: the level of the SFA, the mean of c_e at x = 0.35 and 0.5, from depleted SFA shots, alias-free, with
  the zero-range core, on 24 nodes of the Gamma law, inverted through the refined grid of single shots (the 13 registered
  shots at 0.1-11 I_sat and 15 more from 2 I_sat up; ``refine`` in docs/sfa_electron_clamp.py). A simulation by this library:
  the scores are MI, not IC or RD.
* Its numerical uncertainty, in quadrature:
  - the ensemble's nodes: the orbit model on the same nodes and the refined grid against its converged level (800 nodes,
    its own inversion grid of 300 shots);
  - the inversion grid: at each mean, the largest change of c_e from the registered grid and the grid with the
    midpoints to the refined grid, and for the level half the quadrature sum of the two (the ends of strongly depleted
    SFA shots do not rise monotonically, so c_e depends on the grid, and the changes at the two means can cancel in the
    level).

Idempotent: a prediction already scored from this source is not scored again. Run after docs/sfa_electron_clamp.py H Ar.

    python docs/score_electron_clamp.py
"""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.benchmarks.predictions import Measurement, project_registry, score_prediction  # noqa: E402

DATA = HERE / "data" / "electron_clamp"
reg = project_registry()
for species, rate in (("H", "ppt_exact"), ("Ar", "ppt_p")):
    r = json.loads((DATA / f"sfa_{species}_M1_refined.json").read_text())
    level = r["level"]["refined"]
    same = r["orbit_level_same_quadrature"]["refined"]
    conv = r["orbit_level"]
    grid = 0.5 * math.hypot(*(max(abs(r["c_e"][x]["refined"] - r["c_e"][x][k]) for k in ("registered", "midpoints")) for x in ("0.35", "0.50")))
    entries = [e for e in reg.entries() if e["registration"]["question"] == "electron_clamp_factor"
               and e["registration"]["scenario"]["target"]["species"] == species]
    superseded = {x["registration"]["supersedes"]["id"] for x in entries if x["registration"].get("supersedes")}
    entries = [x for x in entries if x["id"] not in superseded]          # the entry in force
    if len(entries) != 1:
        raise SystemExit(f"{species}: expected one registered electron_clamp_factor prediction, found {len(entries)}")
    e = entries[0]
    source = f"docs/data/electron_clamp/sfa_{species}_M1_refined.json (zero-range SFA)"
    if any(s["measurement"]["source"] == source for s in e.get("scores", [])):
        print(f"{species}: already scored from {source}")
        continue
    sig = math.hypot(same - conv, grid)
    n_single = len(r["grids"]["refined"])
    m = Measurement(level, low=sig, high=sig, kind="simulation", source=source,
                    definition=("the level (mean of c_e at x = 0.35 and 0.5) of depleted SFA shots (" + rate + "), alias-free, zero-range core, both "
                                "directions along the axis, the scale-free end of each spectrum's falling envelope, 24 nodes of the Gamma law and "
                                f"{n_single} single shots; the uncertainty combines the orbit model's level on the same nodes and single shots "
                                f"({same:.3f}) against its converged level ({conv:.3f}) and the single-shot grid ({grid:.3f}: half the quadrature "
                                "sum of the largest changes of c_e at the two means from the registered grid and the grid with the midpoints; "
                                f"levels {r['level']['registered']:.3f} and {r['level']['midpoints']:.3f} on those grids)"))
    s = score_prediction(e["id"], m, notes="the SFA at the registered configuration (MI): the model contribution of the budget, tested")
    print(f"{species}: predicted {e['registration']['value']:.3f}, SFA {level:.3f} +- {sig:.3f} -> {s['outcome']} "
          f"(pull {s['pull']:+.2f}, relative {100 * s['relative_difference']:+.1f} %)")
