# SPDX-License-Identifier: MIT
"""The trajectory-level scan as a workflow: the multimode clamp with stochastic BSV waveforms, the campaign of the
trajectory-level runs (docs/long_runs/2026-09-26_trajectory_level/specification.md), whose worker and collector were the
bundle's scripts (docs/long_runs/2026-09-26_trajectory_level/bundle/).

* :func:`run`: one ensemble of ``n`` waveforms of an ``M``-mode BSV source at a mean intensity ``x`` I_sat, with its
  seed (hydrogen, 800 nm, 8 cycles; I_sat of the stored single-mode point of the rate model): the -25 dB end and the
  ionization.  A job of the workflow.
* :func:`collect`: the mean and standard error of the end over the seeds at each mean, the clamp level and c from the
  stored single-atom curve of the same rate model.
* :func:`accept`: a run against the stored run of the trajectory-level runs with the same parameters, value for value.

``python -m ultrafastq.workflows.trajectory run|collect|accept`` runs a step for the rules of
``workflows/trajectory_scan``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

__all__ = ["ISAT", "run", "run_name", "collect", "accept", "main"]

#: I_sat (W/cm^2) of the stored single-mode 8-cycle points (docs/data/clamp_universality/H_800_8c_M1_{adk,ppt}.json).
ISAT = {"adk": 3.311e14, "ppt_exact": 4.583e14}
_W, _IP = 0.057, 0.5


def run_name(modes: int, rates: str, x: Optional[float], seed: int, n: int, mean_wcm2: Optional[float] = None) -> str:
    """The file name of a run, as the trajectory-level runs named them: M<modes>_<rates>_x<x>_n<n>_s<seed>."""
    tag = f"x{x:.2f}" if mean_wcm2 is None else f"I{mean_wcm2:.3e}"
    return f"M{modes}_{rates}_{tag}_n{n}_s{seed}"


def run(modes: int, rates: str, x: float = 0.5, seed: int = 0, n: int = 384, *, headroom: float = 3.0,
        mean_wcm2: Optional[float] = None, ppc: Optional[int] = None) -> dict:
    """One trajectory-level ensemble (the worker of the trajectory-level runs, unchanged): ``n`` stochastic waveforms of
    ``modes``-mode BSV at the mean ``x`` I_sat (or ``mean_wcm2``), samples per cycle from the strongest stratified node
    times ``headroom`` (or ``ppc``), the generator seeded with ``seed``."""
    from ..drivers import BSVDriver
    from ..experiment import _stratified_nodes, run_experiment
    from ..media import GasJet
    from ..semiclassical.sfa import spectrum_cutoff
    from ..utils import intensity_wcm2_to_E0_au
    if rates not in ISAT:
        raise KeyError(f"rates {rates!r} (one of {', '.join(ISAT)})")
    mean = x * ISAT[rates] if mean_wcm2 is None else float(mean_wcm2)
    nc = (_IP + 3.17 * intensity_wcm2_to_E0_au(mean) ** 2 / (4 * _W**2)) / _W
    amps, _, _, _ = _stratified_nodes(BSVDriver(modes), intensity_wcm2_to_E0_au(mean), 24)
    i_top = float((np.max(amps) / intensity_wcm2_to_E0_au(mean)) ** 2 * mean) * headroom
    if ppc is None:
        ppc = int(max(200, np.ceil(2.2 * (_IP + 3.17 * intensity_wcm2_to_E0_au(i_top) ** 2 / (4 * _W**2)) / _W)))
    t0 = time.time()
    r = run_experiment(BSVDriver(modes), GasJet(Ip=_IP, depletion=True, rate_model=rates), intensity_wcm2_to_E0_au(mean),
                       _W, n_samples=n, mode="trajectory", pts_per_cycle=int(ppc), rng=np.random.default_rng(seed))
    h, s = np.asarray(r["harmonics"]), np.asarray(r["spectrum"])
    return {"modes": modes, "rates": rates, "x": x, "seed": seed, "n": n, "mean_wcm2": mean, "pts_per_cycle": int(ppc),
            "end": float(spectrum_cutoff(h, s, plateau_band=(11.0, nc))), "ionization": float(r["ionization_fraction"]),
            "secs": time.time() - t0}


def collect(rows: Sequence[dict], reference_dir) -> dict:
    """The scan from its runs (the collector of the trajectory-level runs, unchanged): per rate model and number of
    modes, the mean and standard error of the end at each mean, the clamp level (means at or above 0.3 I_sat) and c from
    the stored single-atom curve."""
    res = {}
    for rates, point in (("adk", "H_800_8c_M1_adk.json"), ("ppt_exact", "H_800_8c_M1_ppt.json")):
        ref = json.loads((Path(reference_dir) / point).read_text())
        I = np.array([q["I"] for q in ref["saturation"]])
        ends = np.array([q["end"] for q in ref["saturation"]])
        sel = I >= 5e13
        mono = np.maximum.accumulate(ends[sel])
        isat = ref["I_sat_wcm2"]
        for M in sorted({r["modes"] for r in rows if r["rates"] == rates}):
            per: dict = {}
            for r in rows:
                if r["rates"] == rates and r["modes"] == M:
                    per.setdefault(round(r["x"], 2), []).append(r)
            means = {}
            for x, runs in sorted(per.items()):
                e = [q["end"] for q in runs]
                means[x] = {"end_mean": float(np.mean(e)),
                            "end_se": float(np.std(e, ddof=1) / np.sqrt(len(e))) if len(e) > 1 else None,
                            "ionization": float(np.mean([q["ionization"] for q in runs])), "seeds": len(e)}
            cl = [m["end_mean"] for xx, m in means.items() if xx >= 0.3]
            level = float(np.mean(cl)) if cl else float("nan")
            c = float(np.exp(np.interp(level, mono, np.log(I[sel]))) / isat) if cl else float("nan")
            res[f"M{M}_{rates}"] = {"means": means, "clamp_level": level, "c": c}
    return res


def accept(result: dict, reference: dict) -> dict:
    """A run or a collected scan against the stored one: every value of the stored one reproduced exactly (times
    excepted); entries it lacks are listed in ``added``."""
    from ..reproduce import compare_values
    c = compare_values(json.loads(json.dumps(reference)), json.loads(json.dumps(result)), rtol=0.0, atol=0.0)
    added = [d[0] for d in c["diffs"] if d[1] == "new in the rerun"]
    diffs = [d for d in c["diffs"] if d[1] != "new in the rerun"]
    return {"accepted": not diffs, "values": c["values"], "diffs": diffs[:20], "added": added}


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m ultrafastq.workflows.trajectory STEP ...``: a step of the trajectory-level scan."""
    from . import provenance
    ap = argparse.ArgumentParser(prog="python -m ultrafastq.workflows.trajectory", description=main.__doc__)
    sub = ap.add_subparsers(dest="step", required=True)
    a = sub.add_parser("run")
    a.add_argument("--modes", type=int, required=True)
    a.add_argument("--rates", choices=tuple(ISAT), required=True)
    a.add_argument("--x", type=float, default=0.5)
    a.add_argument("--seed", type=int, required=True)
    a.add_argument("--n", type=int, default=384)
    a.add_argument("--headroom", type=float, default=3.0)
    a.add_argument("--mean-wcm2", type=float, default=None)
    a.add_argument("--ppc", type=int, default=None)
    a.add_argument("--out", required=True)
    a = sub.add_parser("collect")
    a.add_argument("--runs", nargs="+", required=True)
    a.add_argument("--reference-dir", required=True, help="the stored single-mode points (docs/data/clamp_universality)")
    a.add_argument("--out", required=True)
    a = sub.add_parser("accept")
    a.add_argument("--result", required=True)
    a.add_argument("--reference", required=True)
    a.add_argument("--out")
    args = ap.parse_args(argv)
    t0 = time.time()
    if args.step == "accept":
        rep = accept(json.loads(Path(args.result).read_text()), json.loads(Path(args.reference).read_text()))
        print(("accepted" if rep["accepted"] else f"rejected, {len(rep['diffs'])} values differ: {rep['diffs'][:3]}"))
        if args.out:
            Path(args.out).write_text(json.dumps(rep, indent=1) + "\n")
        return 0 if rep["accepted"] else 1
    if args.step == "run":
        out, inputs = run(args.modes, args.rates, args.x, args.seed, args.n, headroom=args.headroom,
                          mean_wcm2=args.mean_wcm2, ppc=args.ppc), []
    else:
        inputs = list(args.runs)
        out = collect([json.loads(Path(p).read_text()) for p in args.runs], args.reference_dir)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(p, "w"), indent=1)
    provenance(p, command=[sys.executable, "-m", "ultrafastq.workflows.trajectory", *(argv or sys.argv[1:])],
               inputs=inputs, seconds=time.time() - t0)
    return 0


if __name__ == "__main__":                                  # pragma: no cover
    sys.exit(main())
