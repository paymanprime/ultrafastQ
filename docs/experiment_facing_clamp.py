"""The experiment-facing clamp at the intensity level (argon, 1600 nm, 13 cycles, closed 3p shell with PPT).

    python docs/experiment_facing_clamp.py     # -> docs/data/experiment_facing_clamp.json

Single-atom grid docs/data/argon_grid_1600nm.npz: 47 intensities, 1e13-2.6e15 W/cm2, dense across the fully depleted
tail (the 24-point grid to 6e14, argon_grid_1600nm_24pt.npz, gave strong shots the 6e14 spectrum and biased the ends
high by up to 20 orders).  Laws (bsv_source.intensity_samples, 60,000 samples): one mode; 1.52 equal modes; the Kern
et al. preset's weights.  Spectra interpolated linearly in the shot intensity (bsv_source.grid_weights); level (0.35,
0.5 I_sat), c from the single-atom ends (points whose cutoff exceeds the computed range, and the weakest point whose
end sits at the top of the range, excluded), flatness R.

The brightness table (SM Table tab:brightness): the mean photon number per pulse that sets 0.35, 0.5 and 0.7 I_sat
(bsv_source.photons_for_peak_intensity; sin^2 pulses of intensity FWHM 7.7 fs at 800 nm and 25.3 fs at 1600 nm) and
the share of single-mode shots above 2e13 photons, erfc(sqrt(2e13 / 2 N)), computed here with each argon grid's own
I_sat; 3D hydrogen has I_sat = 4.79e14 W/cm^2 (the native solver and Qprop)."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.bsv_source import grid_weights, intensity_samples, kern2026_preset  # noqa: E402
from ultrafastq.bsv_source.source import photons_for_peak_intensity  # noqa: E402
from ultrafastq.semiclassical.sfa import spectrum_cutoff  # noqa: E402
from ultrafastq.strong_field.calibration import saturation_from_curve  # noqa: E402

DATA = HERE / "data"
IP, W = 0.5792, 0.0285


def ncut(I):
    return (IP + 3.17 * (np.asarray(I) / 3.50944758e16) / (4 * W**2)) / W


def main():
    g = np.load(DATA / "argon_grid_1600nm.npz")
    I, h, S = g["intensities"], g["harmonics"], g["spectra"]
    ISAT = saturation_from_curve(I, g["eta_end"])      # 90 % depletion of the grid
    ends_sa = np.array([spectrum_cutoff(h, S[i], plateau_band=(11.0, float(min(ncut(I[i]), h[-1])))) for i in range(I.size)])
    ok = (ncut(I) >= 15) & (ncut(I) < 0.97 * h[-1]) & (ends_sa < 0.99 * h[-1])
    mono, Iv = np.maximum.accumulate(ends_sa[ok]), I[ok]

    def c_for(lv):
        return float(np.exp(np.interp(lv, mono, np.log(Iv))) / ISAT)

    def coh(m):
        return float(np.interp(np.log(m), np.log(Iv), ends_sa[ok]))

    nk = np.asarray(kern2026_preset()["n_k"], float)
    laws = {"K1": ("one mode (g2 = 3: Rasputnyi et al., Spasibko et al.)", dict(k_eff=1.0)),
            "K1.5244": ("1.52 equal modes", dict(k_eff=1.5244)),
            "kern2026": ("Kern et al. preset weights (1.52 modes, first mode 80 %)", dict(k_eff=1.5244, weights=nk / nk.sum()))}
    out = {"I_sat": ISAT, "grid_top": float(I[-1]), "grid_points": int(I.size), "cases": {}, "brightness": brightness(ISAT),
           "method": "intensity level, 60,000 samples; spectra interpolated linearly in the shot intensity on the 47-point grid"}
    for key, (label, kw) in laws.items():
        e = {x: float(spectrum_cutoff(h, (grid_weights(I, intensity_samples(x * ISAT, **kw))[:, None] * S).sum(0),
                                      plateau_band=(11.0, float(ncut(x * ISAT))))) for x in (0.35, 0.5, 0.7)}
        lv = 0.5 * (e[0.35] + e[0.5])
        out["cases"][key] = {"label": label, "ends": {str(x): v for x, v in e.items()}, "coherent": {str(x): coh(x * ISAT) for x in e},
                             "level": lv, "c": c_for(lv), "c_at_means": [c_for(e[0.35]), c_for(e[0.5])],
                             "R": (e[0.7] - e[0.35]) / (coh(0.7 * ISAT) - coh(0.35 * ISAT))}
        r = out["cases"][key]
        print(f"{label:58s} ends {[round(v, 1) for v in e.values()]} level {lv:.1f} c {r['c']:.3f} R {r['R']:.2f}")
    json.dump(out, open(DATA / "experiment_facing_clamp.json", "w"), indent=1)


def brightness(isat_1600):
    """Mean photons per pulse at 0.35, 0.5 and 0.7 I_sat and the share of single-mode shots above 2e13 photons."""
    from math import erfc, sqrt
    g800 = np.load(DATA / "argon_grid_800nm.npz")
    rows = []
    for case, isat, wl, fwhm, waists in (("800 nm, 8 cycles, H (3D)", 4.79e14, 800, 7.7, (30.0,)),
                                         ("800 nm, 8 cycles, Ar (closed shell)", saturation_from_curve(g800["intensities"], g800["eta_end"]),
                                          800, 7.7, (30.0,)),
                                         ("1600 nm, 13 cycles, Ar (closed shell)", isat_1600, 1600, 25.3, (3.0, 4.0, 5.0))):
        for w in waists:
            row = {"case": case, "waist_um": w, "I_sat": float(isat)}
            for x in (0.35, 0.5, 0.7):
                n = photons_for_peak_intensity(x * isat, wavelength_nm=wl, fwhm_fs=fwhm, waist_um=w)
                row[str(x)] = {"mean_photons": float(n), "shots_above_2e13": float(erfc(sqrt(2e13 / (2.0 * n))))}
            rows.append(row)
    return rows


if __name__ == "__main__":
    main()
