"""Carrier-envelope phase of the clamp.

    python docs/clamp_cep.py grids [budget_s]   # model-case single-shot grids at CEP pi/4, pi/2, 3pi/4 (CEP 0: m2e grids)
    python docs/clamp_cep.py check1600 [budget_s]  # experiment-facing single-shot ends at CEP pi/2 on six grid intensities
    python docs/clamp_cep.py analyse            # -> docs/data/clamp_cep.json

For an inversion-symmetric atom the field sign flip (CEP + pi) leaves the spectrum unchanged, so the BSV sign flip that
the amplitude level samples adds nothing to a fixed CEP, and a free-running pump (uniform CEP) is the average over
CEP in [0, pi).  Single-mode BSV, 8-cycle sin2 at 800 nm, hydrogen with ADK and with the exact rates + PPT."""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.bsv_source import grid_weights, intensity_samples  # noqa: E402
from ultrafastq.semiclassical.sfa import sfa_dipole_response, spectrum_cutoff  # noqa: E402
from ultrafastq.utils import intensity_wcm2_to_E0_au  # noqa: E402

DATA = HERE / "data"
CEPS = {"0": 0.0, "pi/4": np.pi / 4, "pi/2": np.pi / 2, "3pi/4": 3 * np.pi / 4}
MODEL = {"adk": 3.311e14, "ppt_exact": 4.583e14}


def ncut(I, Ip, w):
    return (Ip + 3.17 * (np.asarray(I) / 3.50944758e16) / (4 * w**2)) / w


def grids(budget=270.0):
    t0 = time.time()
    for rm in MODEL:
        base = np.load(DATA / f"clamp_source_grid_h800_{rm}.npz")
        grid = base["intensities"]
        for name, cep in list(CEPS.items())[1:]:
            out = DATA / f"clamp_cep_grid_h800_{rm}_cep{name.replace('/', '')}.npz"
            part = DATA / f"m3e_part_{rm}_{name.replace('/', '')}.npz"
            if out.exists():
                continue
            done = dict(np.load(part, allow_pickle=True)["done"].item()) if part.exists() else {}
            for i, I in enumerate(grid):
                if i in done:
                    continue
                if time.time() - t0 > budget:
                    np.savez(part, done=np.array(done, dtype=object))
                    print(f"budget: {rm} {name} {len(done)}/{grid.size}")
                    return
                r = sfa_dipole_response(intensity_wcm2_to_E0_au(I), 0.057, 0.5, n_cycles=8, pts_per_cycle=700, depletion=True, rate_model=rm, cep=cep)
                done[i] = np.asarray(r["spectrum"])
            np.savez_compressed(out, intensities=grid, harmonics=base["harmonics"], spectra=np.array([done[i] for i in range(grid.size)]), cep=cep)
            part.unlink(missing_ok=True)
            print("wrote", out.name, flush=True)
    print("grids complete")


def check1600(budget=270.0):
    out = DATA / "clamp_cep_check_ar1600.json"
    res = json.load(open(out)) if out.exists() else {}
    z = np.load(DATA / "argon_grid_1600nm.npz")
    # 0.33, 0.47, 0.68, 0.97, 1.38 and 1.97 I_sat on the 47-point grid
    idx = [12, 14, 16, 18, 20, 26]
    t0 = time.time()
    for i in idx:
        key = f"{z['intensities'][i]:.6e}"
        if key in res:
            continue
        if time.time() - t0 > budget:
            break
        I = float(z["intensities"][i])
        r = sfa_dipole_response(intensity_wcm2_to_E0_au(I), 0.0285, 0.5792, n_cycles=13, pts_per_cycle=1800, depletion=True, rate_model="ppt_p", cep=np.pi / 2)
        e0 = spectrum_cutoff(z["harmonics"], z["spectra"][i], plateau_band=(11.0, float(ncut(I, 0.5792, 0.0285))))
        e1 = spectrum_cutoff(np.asarray(r["harmonics"]), np.asarray(r["spectrum"]), plateau_band=(11.0, float(ncut(I, 0.5792, 0.0285))))
        res[key] = {"I": I, "end_cep0": float(e0), "end_cep_pi2": float(e1)}
        json.dump(res, open(out, "w"), indent=1)
        print(f"{I:.3e}: CEP 0 {e0:.1f}, CEP pi/2 {e1:.1f}", flush=True)
    print(len(res), "of", len(idx), "done")


def analyse():
    out = {"model": {}, "experiment_facing_single_shot": None}
    for rm, isat in MODEL.items():
        base = np.load(DATA / f"clamp_source_grid_h800_{rm}.npz")
        grid, h = base["intensities"], base["harmonics"]
        S = {"0": base["spectra"]}
        for name in list(CEPS)[1:]:
            S[name] = np.load(DATA / f"clamp_cep_grid_h800_{rm}_cep{name.replace('/', '')}.npz")["spectra"]
        S["uniform"] = sum(S[k] for k in CEPS) / len(CEPS)
        res = {}
        for name, SS in S.items():
            ends_sa = np.array([spectrum_cutoff(h, SS[i], plateau_band=(11.0, float(ncut(grid[i], 0.5, 0.057)))) for i in range(grid.size)])
            ok = (ncut(grid, 0.5, 0.057) >= 15) & (ends_sa < 0.99 * h[-1])
            mono = np.maximum.accumulate(ends_sa[ok])
            Iv = grid[ok]
            e = {}
            for x in (0.35, 0.5, 0.7):
                wts = grid_weights(grid, intensity_samples(x * isat, k_eff=1.0))
                e[x] = float(spectrum_cutoff(h, (wts[:, None] * SS).sum(0), plateau_band=(11.0, float(ncut(x * isat, 0.5, 0.057)))))
            level = 0.5 * (e[0.35] + e[0.5])
            coh = [float(np.interp(np.log(x * isat), np.log(Iv), ends_sa[ok])) for x in (0.35, 0.7)]
            res[name] = {"ends": {f"{x}": v for x, v in e.items()}, "level": level,
                         "c": float(np.exp(np.interp(level, mono, np.log(Iv))) / isat), "R": (e[0.7] - e[0.35]) / (coh[1] - coh[0])}
        out["model"][rm] = res
    p = DATA / "clamp_cep_check_ar1600.json"
    if p.exists():
        chk = json.load(open(p))
        d = [v["end_cep_pi2"] - v["end_cep0"] for v in chk.values()]
        out["experiment_facing_single_shot"] = {"points": chk, "max_abs_change": float(np.max(np.abs(d))), "rms_change": float(np.sqrt(np.mean(np.square(d))))}
    json.dump(out, open(DATA / "clamp_cep.json", "w"), indent=1)
    for rm, res in out["model"].items():
        print(rm)
        for name, r in res.items():
            print(f"   CEP {name:7s} ends {[round(v, 1) for v in r['ends'].values()]}  level {r['level']:.1f}  c {r['c']:.3f}  R {r['R']:.2f}")
    if out["experiment_facing_single_shot"]:
        e = out["experiment_facing_single_shot"]
        print(f"1600 nm single shots, CEP pi/2 against 0: max |change| {e['max_abs_change']:.1f}, rms {e['rms_change']:.1f} orders")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "analyse"
    arg = float(sys.argv[2]) if len(sys.argv) > 2 else 270.0
    {"grids": lambda: grids(arg), "check1600": lambda: check1600(arg), "analyse": analyse}[cmd]()
