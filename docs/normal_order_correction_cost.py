"""The cost of the first normal-order correction against the classical average.

    python docs/normal_order_correction_cost.py      # -> docs/data/normal_order_correction_cost.json (about 10 min on 2 cores)

The targets: the first Moyal correction costs at most 5 times the classical (Wigner, order-0) average with the
strong-field approximation and at most 10 times with the 1D TDSE. The correction is the Laplacian of the response in the
driver's mode amplitudes at every sample of the classical average, whose values at the samples it reuses
(``theory.expansion``, ``f0``): a central-difference stencil of 4 M points per Richardson level (M modes;
``mode_laplacian``), or Hutchinson's estimator with K probes, 2 K points per level (``hutchinson_laplacian``). Measured:
the time of the classical average (the response at n = 64 samples, batched) against the time of the Laplacian at the
same samples with

* the default specification (two Richardson levels at every sample: 8 M responses per sample);
* one level (4 M responses, error O(h^2) without an estimate);
* one level at every sample and two on 1/8 of them (``DerivativeSpec(richardson_fraction=1/8)``: 4.5 M responses, the
  error of the first level measured on the subset);

for single-mode BSV (M = 1), and for four-mode BSV with the economical stencil and Hutchinson's estimator (K = 4, one
level: 8 responses).  The response is the harmonic intensity of H11-H21 (``qo_core.adapters.MediumResponse``): the SFA
with depletion (``media.GasJet``, 8 cycles at 800 nm, 160 points per cycle) and the 1D TDSE (``media.TDSEAtom1D``, 512
points, 4 cycles, 60 points per cycle).  The ratio of the economical specification is also a tracked kernel of
``benchmarks.performance`` (``moyal_first_correction``).
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from ultrafastq.drivers import BSVDriver  # noqa: E402
from ultrafastq.media import GasJet, TDSEAtom1D  # noqa: E402
from ultrafastq.qo_core.adapters import MediumResponse, amplitude_functional  # noqa: E402
from ultrafastq.theory.expansion import DerivativeSpec, hutchinson_laplacian, mode_laplacian  # noqa: E402
from ultrafastq.utils import intensity_wcm2_to_E0_au  # noqa: E402

W = 0.057
ORDERS = list(range(11, 22, 2))
TARGETS = {"sfa": 5.0, "tdse1d": 10.0}


def _best(fn, repeats=2):
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def measure(name, medium, n_cycles, ppc, n_samples, modes=(1, 4), rng_seed=0):
    E0 = intensity_wcm2_to_E0_au(1.5e14)
    out = {}
    for M in modes:
        st = BSVDriver(M).phase_space(E0, W, n_cycles=n_cycles, nbar=1e12)
        model = MediumResponse(medium, W, n_cycles=n_cycles, pts_per_cycle=ppc, orders=ORDERS)
        G = amplitude_functional(model, st.field_map, "harmonic_intensities")
        count = [0]

        def F(p):
            count[0] += p.shape[0]
            return G(p)
        pts = st.sample("W", n_samples, np.random.default_rng(rng_seed))
        h = DerivativeSpec().steps(pts, float(np.sqrt(np.sum(st.nbar) + 0.5)))
        f0 = F(pts)                                                   # warm-up; the classical values the stencils reuse
        t_cl = _best(lambda: F(pts))
        row = {"modes": M, "n_samples": n_samples, "classical_seconds": t_cl}
        econ = DerivativeSpec(richardson_fraction=1 / 8)
        sub = econ.richardson_subset(n_samples)
        cases = {"two_levels": lambda: mode_laplacian(F, pts, h, 2, f0=f0),
                 "one_level": lambda: mode_laplacian(F, pts, h, 1, f0=f0),
                 "two_levels_on_an_eighth": lambda: mode_laplacian(F, pts, h, 2, f0=f0, subset=sub)}
        if M > 1:
            cases = {"two_levels_on_an_eighth": cases["two_levels_on_an_eighth"],
                     "hutchinson_4_one_level": lambda: hutchinson_laplacian(F, pts, h, 4, 1, np.random.default_rng(1), f0=f0)}
        for key, fn in cases.items():
            count[0] = 0
            t = _best(fn, 1)
            row[key] = {"seconds": t, "ratio": t / t_cl, "evaluations_per_sample": count[0] / n_samples}
        out[f"M{M}"] = row
        print(f"{name} M={M}: classical {t_cl:.2f} s; " + "; ".join(f"{k} {v['ratio']:.2f}x ({v['evaluations_per_sample']:g})"
                                                                for k, v in row.items() if isinstance(v, dict)), flush=True)
    return out


def main():
    t0 = time.time()
    res = {"sfa": measure("sfa", GasJet(0.5), 8.0, 160, 64),
           "tdse1d": measure("tdse1d", TDSEAtom1D(x_max=100.0, n_x=512, dt=0.1), 4.0, 60, 64, modes=(1,))}
    for k, target in TARGETS.items():
        r1 = res[k]["M1"]
        res[k]["target"] = target
        res[k]["target_met"] = {key: bool(r1[key]["ratio"] <= target) for key in ("two_levels", "one_level", "two_levels_on_an_eighth")}
    res["note"] = ("ratios: the time of the first Laplacian at the samples, reusing the classical values there, over the time of "
                   "the classical average (the response at the same samples, batched); measured on 2 cores")
    res["runtime_s"] = round(time.time() - t0, 1)
    json.dump(res, open(HERE / "data" / "normal_order_correction_cost.json", "w"), indent=1)
    print(f"done in {time.time() - t0:.0f} s -> docs/data/normal_order_correction_cost.json")


if __name__ == "__main__":
    main()
