"""Recorded ends with their detection uncertainty, from the spectra of docs/clamp_detection.py.

    python docs/clamp_detection_uncertainty.py   # -> docs/data/clamp_detection_uncertainty.json and .md

Each recorded end is the value at 30 dB of dynamic range and ideal resolution, with two ranges kept apart (never
combined with each other or with errors): the dynamic range from 20 to 40 dB (definition) and a spectrometer resolution
from 0 to 1 harmonic order FWHM (model).  The 20/30/40 dB values of docs/data/clamp_detection.json are unchanged.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))
from clamp_detection import DATA, FOCUSED_800, FOCUSED_1600, configs  # noqa: E402

from ultrafastq.povm import recorded_end_uncertain  # noqa: E402
from ultrafastq.propagation.macroscopic_bsv import focused_spectrum  # noqa: E402
from ultrafastq.uq import budget_rows, budget_table  # noqa: E402


def main():
    out, items = {}, []
    g = np.load(DATA / "argon_grid_800nm.npz")
    grid = {k: g[k] for k in g.files}
    from ultrafastq.strong_field.calibration import saturation_from_curve
    isat8 = saturation_from_curve(grid["intensities"], grid["eta_end"])           # as in clamp_detection
    cases = [("800nm", isat8, 0.01, 1e-3, 800.0, 30.0, 0.0, FOCUSED_800, 1.5498, configs(60.0), grid)]
    g4 = np.load(DATA / "argon_grid_1600nm.npz")
    isat4 = saturation_from_curve(g4["intensities"], g4["eta_end"])
    cases.append(("1600nm", isat4, 0.17, 60e-6, 1600.0, 4.0, 0.0, FOCUSED_1600, 0.7749, configs(200.0), {k: g4[k] for k in g4.files}))
    for name, isat, p_bar, L, wl, waist, zc, nz, ev, cfgs, gr in cases:
        for x in (0.35, 0.5, 0.7):
            for kind, nm in (("BSV", 1), ("coh", 0)):
                kw = dict(nz)
                r = focused_spectrum(gr, x * isat, n_modes=nm, pressure_bar=p_bar, length_m=L, wavelength_nm=wl, waist_um=waist,
                                     z_center_m=zc, **kw)
                for cfg, resp in cfgs.items():
                    label = f"{name} {x} I_sat {kind}, {cfg}"
                    uv = recorded_end_uncertain(r["harmonics"], r["spectrum"], photon_ev_per_order=ev, response=resp, label=label)
                    items.append((label, uv))
                    out[label] = {"value": uv.value, "ranges": uv.budget.ranges()}
    json.dump(out, open(DATA / "clamp_detection_uncertainty.json", "w"), indent=1)
    (DATA / "clamp_detection_uncertainty.md").write_text(budget_table(items, "markdown", digits=3) + "\n")
    print(budget_table(items[:8], "markdown", digits=3))
    print(f"{len(items)} recorded ends -> docs/data/clamp_detection_uncertainty.json and .md; rows certified: "
          f"{sum(r['certified'] for r in budget_rows(items))}")


if __name__ == "__main__":
    main()
