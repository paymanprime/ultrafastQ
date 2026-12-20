"""Detection model for the recorded end.

    python docs/clamp_detection.py    # -> docs/data/clamp_detection.json

Emitted spectra from the focused model (propagation.macroscopic_bsv.focused_spectrum): 800 nm, argon closed shell,
30 um waist, 1 mm at 10 mbar at the focus and z_R/2 after it; 1600 nm experiment-facing, 4 um waist, 60 um at 170 mbar
at the focus.  Spectrometers (povm.SpectrometerResponse, representative curves): ideal (flat); 200 nm Al or Zr, or
100 nm C, with a flat-field grating (efficiency peak at 60 eV for 800 nm, 200 eV for 1600 nm) and a back-illuminated
CCD.  Source-side end: -25 dB below the plateau; recorded end: highest order within 20, 30 or 40 dB of the brightest
recorded order at or above H11 (the start of the plateau band; lower orders are removed by the filters or by the
spectrometer's acceptance)."""
import json
import sys
from functools import partial
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.povm import SpectrometerResponse, grating_efficiency, recorded_end  # noqa: E402
from ultrafastq.propagation.macroscopic_bsv import focused_spectrum, plateau_ends  # noqa: E402

DATA = HERE / "data"

# The discretization of the focused model, refined by the certificate audit (docs/certificate_audit.md):
# with the phase integrated within each slice, the 800 nm ends converge (a doubling of the shells and slices moves them
# by at most 0.5 order) from 24 shells and 32 slices in all but two configurations, whose -25 dB level crosses a shelf;
# at 1600 nm the finest audited level, 48 shells and 96 slices, is used.
FOCUSED_800 = {"n_r": 24, "n_z": 32}
FOCUSED_1600 = {"n_r": 48, "n_z": 96}


def configs(e_peak):
    g = partial(grating_efficiency, e_peak=e_peak)
    return {"ideal": None, "Al 200 nm": SpectrometerResponse(filters=(("Al", 200.0),), grating=g),
            "Zr 200 nm": SpectrometerResponse(filters=(("Zr", 200.0),), grating=g),
            "C 100 nm": SpectrometerResponse(filters=(("C", 100.0),), grating=g)}


def analyse(res, mean, Ip, w, ev_per_order, cfgs):
    out = {"source_end_25dB": float(plateau_ends(res["harmonics"], res["spectrum"], mean, Ip=Ip, omega=w)[25.0])}
    for name, resp in cfgs.items():
        for dr in (20.0, 30.0, 40.0):
            r = recorded_end(res["harmonics"], res["spectrum"], photon_ev_per_order=ev_per_order, response=resp, dynamic_range_db=dr,
                             q_min=11.0)
            out[f"{name}|{dr:g} dB"] = r["order"]
    return out


def main():
    out = {"800nm": {}, "1600nm": {}}
    g = np.load(DATA / "argon_grid_800nm.npz")
    grid = {k: g[k] for k in g.files}
    from ultrafastq.strong_field.calibration import saturation_from_curve
    isat, zr = saturation_from_curve(grid["intensities"], grid["eta_end"]), np.pi * (30e-6) ** 2 / 0.8e-6     # the grid's
    cf = configs(60.0)
    for pos, zc in (("focus", 0.0), ("zR/2 after", zr / 2)):
        for x in (0.35, 0.5, 0.7):
            for kind, nm in (("BSV", 1), ("coh", 0)):
                r = focused_spectrum(grid, x * isat, n_modes=nm, pressure_bar=0.01, length_m=1e-3, wavelength_nm=800.0, waist_um=30.0, z_center_m=zc,
                                     **FOCUSED_800)
                out["800nm"][f"{x}|{pos}|{kind}"] = analyse(r, x * isat, 0.5792, 0.057, 1.5498, cf)
    g = np.load(DATA / "argon_grid_1600nm.npz")
    grid = {k: g[k] for k in g.files}
    isat = saturation_from_curve(grid["intensities"], grid["eta_end"])
    cf = configs(200.0)
    for x in (0.35, 0.5, 0.7):
        for kind, nm in (("BSV", 1), ("coh", 0)):
            r = focused_spectrum(grid, x * isat, n_modes=nm, pressure_bar=0.17, length_m=60e-6, wavelength_nm=1600.0, waist_um=4.0, z_center_m=0.0,
                                 **FOCUSED_1600)
            out["1600nm"][f"{x}|focus|{kind}"] = analyse(r, x * isat, 0.5792, 0.0285, 0.7749, cf)
    json.dump(out, open(DATA / "clamp_detection.json", "w"), indent=1)
    for case, pos in (("800nm", "focus"), ("800nm", "zR/2 after"), ("1600nm", "focus")):
        for kind in ("BSV", "coh"):
            rows = [out[case][f"{x}|{pos}|{kind}"] for x in (0.35, 0.5, 0.7)]
            print(f"{case} {pos:10s} {kind}: source {[round(r['source_end_25dB'], 1) for r in rows]}")
            for cfg in ("ideal", "Al 200 nm", "Zr 200 nm", "C 100 nm"):
                print(f"     {cfg:10s} 20/30/40 dB: " + " | ".join(str([r[f'{cfg}|{dr:g} dB'] for dr in (20.0, 30.0, 40.0)]) for r in rows))


if __name__ == "__main__":
    main()
