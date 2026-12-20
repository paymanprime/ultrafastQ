"""The harmonic-statistics runs: photon statistics and squeezing coefficients of the harmonics of argon driven by bright squeezed vacuum,
with and without ground-state depletion (SFA) and with the 1D TDSE.

The question: does the depletion ceiling that clamps the cutoff extension (the clamp of the paper) also limit the
statistics transferred to the high orders?

Setup:
* argon (15.7596 eV);
* 800 nm, 8 cycles (sin^2), single-mode BSV with 1e12 photons;
* mean intensities 0.35, 0.5 and 0.7 I_sat, with I_sat = 3.145e14 W/cm^2: 90 % ground-state depletion over the pulse,
  p-shell PPT rates;
* orders H3 to H25.

The harmonic state is built on 64 stratified Wigner samples with the local normal-ordering correction
(qhhg.HarmonicState).

Outputs per order:
* g2 with a bootstrap interval over the components;
* the photon number in relative units;
* the squeezing coefficient: the extreme eigenvalues of K, where the quadrature covariance is exactly 1/2 I + g^2 K in
  the coupling g. Squeezing in dB is (20 / ln 10) g^2 lambda_min(K) for small g.

    python docs/harmonic_statistics_runs.py sfa          # 3 intensities x depletion on/off
    python docs/harmonic_statistics_runs.py tdse1d       # 0.5 I_sat of the SFA (soft-core a = 1.189276 gives Ip = 0.579155)
    python docs/harmonic_statistics_runs.py tdse1d_own   # 0.5 of the 1D atom's own I_sat, 3.7791e14 W/cm^2 (90 % depletion)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.qhhg.harmonic_state import HarmonicState  # noqa: E402
from ultrafastq.scenario import DriverSpec, Scenario, TargetSpec  # noqa: E402

I_SAT = 3.1453e14
I_SAT_1D = 3.7791e14            # the 1D soft-core argon atom (a = 1.189276), 90 % ground-state depletion, 800 nm, 8 cycles
ORDERS = tuple(range(3, 27, 2))
OUT = HERE / "data" / "harmonic_statistics"


def run(model: str, x: float, depletion: bool, n: int = 64, seed: int = 0, isat: float = I_SAT) -> dict:
    tgt = (TargetSpec("atom", "Ar", params={"depletion": depletion}) if model == "sfa"
           else TargetSpec("atom", "Ar", "tdse1d", {"soft_core_a": 1.189276}))
    sc = Scenario(DriverSpec("bsv", x * isat, omega_au=0.057, n_cycles=8.0), tgt, conditions={"photons_per_pulse": 1e12})
    t0 = time.time()
    hs = HarmonicState.from_scenario(sc, ORDERS, coupling=1.0, n=n, method="stratified", rng=np.random.default_rng(seed),
                                     decomposition="W", pts_per_cycle=120)
    nums = hs.photon_numbers()
    g2 = [hs.g2(i) if nums[i] > 0 else float("nan") for i in range(len(ORDERS))]
    rng = np.random.default_rng(seed + 1)
    S = hs.mixture.weights.size
    reps = []
    for _ in range(400):
        idx = rng.integers(0, S, S)
        w = hs.mixture.weights[idx]
        from ultrafastq.theory.harmonic_state import HarmonicMixture
        sub = HarmonicState(hs.orders, "mixture", mixture=HarmonicMixture(hs.orders, w / w.sum(), hs.mixture.means[idx], hs.mixture.covs[idx], {}))
        nn = sub.photon_numbers()
        reps.append([sub.g2(i) if nn[i] > 0 else np.nan for i in range(len(ORDERS))])
    reps = np.array(reps)
    lo, hi = np.nanquantile(reps, 0.16, axis=0), np.nanquantile(reps, 0.84, axis=0)
    K = hs.mixture.total_covariance() - 0.5 * np.eye(2 * len(ORDERS))
    kmin, kmax = [], []
    for i in range(len(ORDERS)):
        ev = np.linalg.eigvalsh(K[2 * i:2 * i + 2, 2 * i:2 * i + 2])
        kmin.append(float(ev[0]))
        kmax.append(float(ev[1]))
    return {"model": model, "x": x, "i_sat_wcm2": isat, "mean_intensity_wcm2": x * isat, "depletion": depletion, "n_samples": n, "seed": seed,
            "orders": list(ORDERS), "g2": g2, "g2_lo": lo.tolist(), "g2_hi": hi.tolist(), "photon_number_rel": nums.tolist(),
            "kappa_min": kmin, "kappa_max": kmax, "squeezing_db_per_g2": [20 / np.log(10) * k for k in kmin],
            "scenario": sc.fingerprint(), "runtime_s": time.time() - t0}


if __name__ == "__main__":
    which = sys.argv[1]
    OUT.mkdir(parents=True, exist_ok=True)
    configs = ([("sfa", x, dep) for x in (0.35, 0.5, 0.7) for dep in (True, False)] if which == "sfa"
               else [("tdse1d", 0.5, True)] if which == "tdse1d" else [("tdse1d_own", 0.5, True)])
    for model, x, dep in configs:
        f = OUT / f"{model}_x{x:.2f}_{'dep' if dep else 'nodep'}.json"
        if f.exists():
            print("exists", f.name, flush=True)
            continue
        r = run("tdse1d" if model.startswith("tdse1d") else model, x, dep, n=64 if model == "sfa" else 32,
                isat=I_SAT_1D if model == "tdse1d_own" else I_SAT)
        r["label"] = model
        f.write_text(json.dumps(r, indent=1))
        print(f"{f.name}: {r['runtime_s']:.0f} s; g2 H3 {r['g2'][0]:.3g}, H11 {r['g2'][4]:.3g}, H21 {r['g2'][9]:.3g}", flush=True)
