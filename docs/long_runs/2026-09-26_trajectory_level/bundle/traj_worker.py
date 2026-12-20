"""One trajectory-level BSV ensemble for the multimode clamp scan (Referee C, M3).

    python traj_worker.py --modes 4 --rates ppt_exact --x 0.5 --seed 2 --n 384 [--out runs_traj]

Mean intensity x * I_sat with I_sat from the library's stored single-mode point of the same rate model
(docs/data/r1_universality/H_800_8c_M1_{adk,ppt}.json); 8 cycles at 800 nm, hydrogen.  Writes
<out>/M{modes}_{rates}_x{x}_s{seed}.json with the -25 dB end, the ionization and the binned ensemble spectrum."""
import argparse
import json
import os
import time

import numpy as np

from ultrafastq.drivers import BSVDriver
from ultrafastq.experiment import _stratified_nodes, run_experiment
from ultrafastq.media import GasJet
from ultrafastq.semiclassical.sfa import spectrum_cutoff
from ultrafastq.utils import intensity_wcm2_to_E0_au

ISAT = {"adk": 3.311e14, "ppt_exact": 4.583e14}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", type=int, required=True)
    ap.add_argument("--rates", choices=tuple(ISAT), required=True)
    ap.add_argument("--x", type=float, default=0.5)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, default=384)
    ap.add_argument("--headroom", type=float, default=3.0)
    ap.add_argument("--out", default="runs_traj")
    ap.add_argument("--mean-wcm2", type=float, default=None, help="absolute mean intensity (overrides --x; acceptance test)")
    ap.add_argument("--ppc", type=int, default=None, help="samples per cycle (overrides the headroom rule; acceptance test)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tag = f"x{a.x:.2f}" if a.mean_wcm2 is None else f"I{a.mean_wcm2:.3e}"
    out = os.path.join(a.out, f"M{a.modes}_{a.rates}_{tag}_n{a.n}_s{a.seed}.json")
    if os.path.exists(out):
        return
    w, Ip = 0.057, 0.5
    mean = a.x * ISAT[a.rates] if a.mean_wcm2 is None else float(a.mean_wcm2)
    nc = (Ip + 3.17 * intensity_wcm2_to_E0_au(mean) ** 2 / (4 * w**2)) / w
    amps, _, _, _ = _stratified_nodes(BSVDriver(a.modes), intensity_wcm2_to_E0_au(mean), 24)
    i_top = float((np.max(amps) / intensity_wcm2_to_E0_au(mean)) ** 2 * mean) * a.headroom
    ppc = int(max(200, np.ceil(2.2 * (Ip + 3.17 * intensity_wcm2_to_E0_au(i_top) ** 2 / (4 * w**2)) / w))) if a.ppc is None else int(a.ppc)
    t0 = time.time()
    r = run_experiment(BSVDriver(a.modes), GasJet(Ip=Ip, depletion=True, rate_model=a.rates), intensity_wcm2_to_E0_au(mean), w,
                       n_samples=a.n, mode="trajectory", pts_per_cycle=ppc, rng=np.random.default_rng(a.seed))
    h, s = np.asarray(r["harmonics"]), np.asarray(r["spectrum"])
    json.dump({"modes": a.modes, "rates": a.rates, "x": a.x, "seed": a.seed, "n": a.n, "mean_wcm2": mean, "pts_per_cycle": ppc,
               "end": float(spectrum_cutoff(h, s, plateau_band=(11.0, nc))), "ionization": float(r["ionization_fraction"]),
               "secs": time.time() - t0}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
