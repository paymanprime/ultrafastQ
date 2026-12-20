"""The experiment-facing clamp with the rate anchored to 3D argon at its own pulse.

The headroom and replica runs ran the closed 3p shell of argon in 3D at the experiment-facing pulse (1600 nm, 13
cycles): I_sat = 3.05e14 W/cm^2, 19 % above the p-shell PPT rate's 2.55e14, and its calibration map
(``calibrated:ar_1600nm_13c_ppt_p_3d``, rms ln Y 0.012). This script recomputes the 47-point single-atom grid of the
experiment-facing case (docs/data/argon_grid_1600nm.npz: the same intensities, 13 cycles, 1800 samples per cycle) with
that rate, and the clamp at the intensity level on it exactly as docs/experiment_facing_clamp.py does on the PPT grid
(60,000 samples per law; level at 0.35 and 0.5 I_sat; c from the single-atom ends; flatness R), with the mean photon
numbers that set 0.35-0.7 I_sat. About 10 minutes on two cores.

    python docs/experiment_facing_clamp_3d.py [grid]     # -> docs/data/argon_grid_1600nm_3d.npz, docs/data/experiment_facing_clamp_3d.json
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
DATA = HERE / "data"
IP, W = 0.5792, 0.0285
RATE = "calibrated:ar_1600nm_13c_ppt_p_3d"
GRID = DATA / "argon_grid_1600nm_3d.npz"


def ncut(I):
    return (IP + 3.17 * (np.asarray(I) / 3.50944758e16) / (4 * W**2)) / W


def _one(intensity):
    from ultrafastq.propagation.macroscopic_bsv import single_atom_grid
    g = single_atom_grid([float(intensity)], Ip=IP, omega=W, n_cycles=13.0, pts_per_cycle=1800, rate_model=RATE)
    return float(intensity), np.asarray(g["harmonics"]), np.asarray(g["spectra"][0]), float(g["eta_end"][0]), float(g["eta_peak"][0])


def grid():
    ref = np.load(DATA / "argon_grid_1600nm.npz")
    with ProcessPoolExecutor(int(os.environ.get("UFQ_WORKERS", "2"))) as ex:
        rows = sorted(ex.map(_one, ref["intensities"]), key=lambda r: r[0])
    h0 = rows[0][1]
    assert all(np.array_equal(r[1], h0) for r in rows) and np.array_equal(h0, ref["harmonics"])
    tmp = DATA / "argon_grid_1600nm_3d.tmp.npz"
    np.savez_compressed(tmp, intensities=np.array([r[0] for r in rows]), harmonics=h0, spectra=np.array([r[2] for r in rows]),
                        eta_end=np.array([r[3] for r in rows]), eta_peak=np.array([r[4] for r in rows]))
    os.replace(tmp, GRID)


def clamp():
    from ultrafastq.bsv_source import grid_weights, intensity_samples, kern2026_preset
    from ultrafastq.bsv_source.source import photons_for_peak_intensity
    from ultrafastq.semiclassical.sfa import spectrum_cutoff
    from ultrafastq.strong_field.calibration import saturation_from_curve
    g = np.load(GRID)
    I, h, S = g["intensities"], g["harmonics"], g["spectra"]
    isat = float(saturation_from_curve(I, g["eta_end"]))
    ends_sa = np.array([spectrum_cutoff(h, S[i], plateau_band=(11.0, float(min(ncut(I[i]), h[-1])))) for i in range(I.size)])
    ok = (ncut(I) >= 15) & (ncut(I) < 0.97 * h[-1]) & (ends_sa < 0.99 * h[-1])
    mono, Iv = np.maximum.accumulate(ends_sa[ok]), I[ok]

    def c_for(lv):
        return float(np.exp(np.interp(lv, mono, np.log(Iv))) / isat)

    def coh(m):
        return float(np.interp(np.log(m), np.log(Iv), ends_sa[ok]))
    nk = np.asarray(kern2026_preset()["n_k"], float)
    laws = {"K1": ("one mode", dict(k_eff=1.0)), "kern2026": ("Kern et al. preset weights", dict(k_eff=1.5244, weights=nk / nk.sum()))}
    ppt = json.load(open(DATA / "experiment_facing_clamp.json"))
    out = {"rate_model": RATE, "I_sat": isat, "I_sat_ppt_p": ppt["I_sat"], "I_sat_ratio": isat / ppt["I_sat"], "grid_points": int(I.size),
           "cases": {}, "method": "as docs/experiment_facing_clamp.py, on the 47-point grid recomputed with the rate calibrated to 3D argon "
                                  "at 1600 nm, 13 cycles (the headroom and replica runs of 2026-10-15)"}
    for key, (label, kw) in laws.items():
        e = {x: float(spectrum_cutoff(h, (grid_weights(I, intensity_samples(x * isat, **kw))[:, None] * S).sum(0),
                                      plateau_band=(11.0, float(ncut(x * isat))))) for x in (0.35, 0.5, 0.7)}
        lv = 0.5 * (e[0.35] + e[0.5])
        out["cases"][key] = {"label": label, "ends": {str(x): v for x, v in e.items()}, "coherent": {str(x): coh(x * isat) for x in e},
                             "level": lv, "c": c_for(lv), "R": (e[0.7] - e[0.35]) / (coh(0.7 * isat) - coh(0.35 * isat)),
                             "ppt_p": {k: ppt["cases"][key][k] for k in ("ends", "level", "c", "R")}}
    out["photons"] = {f"{w0:g}um": {str(x): float(photons_for_peak_intensity(x * isat, wavelength_nm=1600, fwhm_fs=25.3, waist_um=w0))
                                    for x in (0.35, 0.5, 0.7)} for w0 in (3.0, 4.0, 5.0)}
    json.dump(out, open(DATA / "experiment_facing_clamp_3d.json", "w"), indent=1)
    for key, r in out["cases"].items():
        print(f"{r['label']:28s} ends {[round(v, 1) for v in r['ends'].values()]} level {r['level']:.1f} c {r['c']:.3f} R {r['R']:.2f} "
              f"(ppt_p: level {r['ppt_p']['level']:.1f} c {r['ppt_p']['c']:.3f})")
    print(f"I_sat {isat:.4e} W/cm^2 ({out['I_sat_ratio']:.3f} x ppt_p)")


if __name__ == "__main__":
    if len(sys.argv) == 1 or sys.argv[1] == "grid":
        if not GRID.exists():
            grid()
    clamp()
