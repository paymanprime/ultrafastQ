"""The shipped cells of the consistency matrix: the computed comparisons and the orbit model's re-test.

    python docs/consistency_cells.py     # -> src/ultrafastq/benchmarks/data/consistency_cells.json (about 30 s)

``hierarchy.consistency_matrix`` builds its cells from data shipped with the library. This script computes the cells
that need a computation (``hierarchy.consistency.computed_cells``: the SFA's ends against the stored 3D TDSE, the thin
jet in the (r, z) and (r, z, t) models, the PDC source against the Gamma law) and copies the summary of the orbit
model's re-test against the native 3D TDSE runs' unbiased c from ``docs/data/clamp_theory.json``
(``docs/clamp_theory.py``), so that the matrix needs neither the computation nor the documentation tree. The record
``consistency_matrix`` computes the same cells again in the suite.
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.hierarchy.consistency import computed_cells  # noqa: E402

OUT = HERE.parent / "src" / "ultrafastq" / "benchmarks" / "data" / "consistency_cells.json"


def main():
    t0 = time.time()
    comp = computed_cells()
    a4 = json.load(open(HERE / "data" / "clamp_theory.json"))["unbiased_retest"]
    orbit = {"source": "docs/data/clamp_theory.json (unbiased_retest; docs/clamp_theory.py)", "summary": a4["summary"],
             "target_rms": a4["target_rms"], "waiting": a4["waiting"],
             "points": [{k: p[k] for k in ("key", "n_cycles", "rate_model", "sfa_c_peak_envelope", "sfa_c_median", "orbit_c_peak_envelope",
                                           "orbit_c_comb", "orbit_c_mean")} for p in a4["points"]]}
    json.dump({"computed": comp, "orbit_model": orbit}, open(OUT, "w"), indent=1)
    print(f"sfa-3d-ends {comp['sfa_3d_ends']['max_abs_difference']:.3f} orders; thin jet (r, z) rms {comp['thin_jet_rz']['rms']:.4f}; "
          f"(r, z, t) Parseval {comp['thin_target_propagation']['max']:.4f}; PDC against Gamma {comp['gamma_pdc']['max_abs_relative']:.4f} "
          f"({time.time() - t0:.0f} s) -> {OUT.relative_to(HERE.parent)}")


if __name__ == "__main__":
    main()
