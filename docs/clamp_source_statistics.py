"""Source statistics of the clamp: ends, level, c and flatness R under seven shot-intensity laws at
fixed mean, for the model case (hydrogen, 800 nm, 8 cycles, ADK and exact rates + PPT) and the experiment-facing case
(argon, 1600 nm, 13 cycles, closed 3p shell with PPT).

    python docs/clamp_source_statistics.py grids      # single-shot SFA spectra on a 30-point grid (about 4 min)
    python docs/clamp_source_statistics.py laws       # ensembles, level, c, R -> docs/data/clamp_source_statistics.json

Laws (bsv_source.intensity_samples): one mode (g2 = 3); saturated to g2 = 2.5 and 2.0 at fixed mean; K_eff = 1.5 and
3 with equal and with geometric Schmidt weights.  Ensembles on the grid by linear interpolation of the spectra in the
shot intensity (bsv_source.grid_weights; shots above the grid top take its spectrum)."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.bsv_source import grid_weights, intensity_samples  # noqa: E402
from ultrafastq.semiclassical.sfa import sfa_dipole_response, spectrum_cutoff  # noqa: E402
from ultrafastq.utils import intensity_wcm2_to_E0_au  # noqa: E402

DATA = HERE / "data"
MODEL = {"adk": 3.311e14, "ppt_exact": 4.583e14}
LAWS = {"one mode (g2 3)": dict(k_eff=1.0), "saturated g2 2.5": dict(k_eff=1.0, g2=2.5), "saturated g2 2.0": dict(k_eff=1.0, g2=2.0),
        "K 1.5 equal": dict(k_eff=1.5), "K 1.5 geometric": dict(k_eff=1.5, weights="geometric"),
        "K 3 equal": dict(k_eff=3.0), "K 3 geometric": dict(k_eff=3.0, weights="geometric")}


def ncut(I, Ip, w):
    return (Ip + 3.17 * (np.asarray(I) / 3.50944758e16) / (4 * w**2)) / w


def grids():
    for rm, isat in MODEL.items():
        out = DATA / f"clamp_source_grid_h800_{rm}.npz"
        if out.exists():
            continue
        grid = np.geomspace(0.01 * isat, 14 * isat, 30)
        S = []
        for I in grid:
            r = sfa_dipole_response(intensity_wcm2_to_E0_au(I), 0.057, 0.5, n_cycles=8, pts_per_cycle=700, depletion=True, rate_model=rm)
            S.append(np.asarray(r["spectrum"]))
            h = np.asarray(r["harmonics"])
        np.savez_compressed(out, intensities=grid, harmonics=h, spectra=np.array(S), I_sat=isat, rate_model=rm)
        print("wrote", out.name, flush=True)


def analyse(grid, h, S, isat, Ip, w):
    ends_sa = np.array([spectrum_cutoff(h, S[i], plateau_band=(11.0, ncut(grid[i], Ip, w))) for i in range(grid.size)])
    ok = (ncut(grid, Ip, w) >= 15) & (ends_sa < 0.99 * h[-1])
    mono = np.maximum.accumulate(ends_sa[ok])
    Iv = grid[ok]

    def c_for(lv):
        return float(np.exp(np.interp(lv, mono, np.log(Iv))) / isat)

    def coh(m):
        return float(np.interp(np.log(m), np.log(Iv), ends_sa[ok]))
    res = {}
    for name, kw in LAWS.items():
        e = {}
        for x in (0.35, 0.5, 0.7):
            mean = x * isat
            wts = grid_weights(grid, intensity_samples(mean, **kw))
            e[x] = float(spectrum_cutoff(h, (wts[:, None] * S).sum(0), plateau_band=(11.0, float(ncut(mean, Ip, w)))))
        level = 0.5 * (e[0.35] + e[0.5])
        res[name] = {"ends": {f"{x}": v for x, v in e.items()}, "level": level, "c": c_for(level),
                     "R": (e[0.7] - e[0.35]) / (coh(0.7 * isat) - coh(0.35 * isat)),
                     "coherent": {f"{x}": coh(x * isat) for x in e}}
    return res


def laws():
    out = {"laws": {k: {kk: vv for kk, vv in v.items()} for k, v in LAWS.items()}, "cases": {}}
    for rm, isat in MODEL.items():
        z = np.load(DATA / f"clamp_source_grid_h800_{rm}.npz")
        out["cases"][f"model H 800 nm 8 cycles {rm}"] = analyse(z["intensities"], z["harmonics"], z["spectra"], isat, 0.5, 0.057)
    z = np.load(DATA / "argon_grid_1600nm.npz")
    from ultrafastq.strong_field.calibration import saturation_from_curve
    isat = saturation_from_curve(z["intensities"], z["eta_end"])          # the grid's own
    out["cases"]["experiment-facing Ar 1600 nm 13 cycles"] = analyse(z["intensities"], z["harmonics"], z["spectra"], isat, 0.5792, 0.0285)
    json.dump(out, open(DATA / "clamp_source_statistics.json", "w"), indent=1)
    for case, res in out["cases"].items():
        print(case)
        for name, r in res.items():
            print(f"   {name:18s} ends {[round(v, 1) for v in r['ends'].values()]}  level {r['level']:.1f}  c {r['c']:.3f}  R {r['R']:.2f}")


if __name__ == "__main__":
    {"grids": grids, "laws": laws}[sys.argv[1] if len(sys.argv) > 1 else "laws"]()
