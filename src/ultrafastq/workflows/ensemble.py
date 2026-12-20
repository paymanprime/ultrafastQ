# SPDX-License-Identifier: MIT
"""Ensembles of any medium in jobs: the native 3D solver and the undepleted average.

The clamp scan (:mod:`.clamp`) splits the SFA ensembles of the paper's scan into jobs.  This worker does the same for
any medium of :data:`MEDIA` and any point of :data:`POINTS`:

* ``tdse3d``: hydrogen in the library's native 3D solver (``media.tdse3d.TDSEAtom3D``, the grid rules of the Qprop
  campaigns and the output headroom), the level whose node ensembles the native 3D TDSE runs compared with Qprop's;
* ``undepleted``: the strong-field approximation without ground-state depletion (``media.GasJet(depletion=False)``), the
  undepleted average of the scaling laws and of the positive-P comparison;
* ``tdse3d_small``, ``undepleted_small``: small versions for the tests and for a dry run on one core.

A point is a medium, a driver (BSV with ``n_modes`` modes, or coherent), a mean intensity, a wavelength, a pulse
length and the samples of the ensemble.  Its steps, each a rule of ``workflows/ensemble``:

1. :func:`plan`: the field amplitudes and the options of every response the ensemble asks for (the nodes and, in the
   same batch, the coherent reference), from ``workflows.store.ensemble_requests``;
2. :func:`node`: one response, computed and stored in the content-keyed store (one job per node);
3. :func:`collect`: the ensemble averaged by ``run_experiment`` from the stored responses (no response computed): the
   mean spectrum, the plateau end, the ionization; equal bit for bit to the ensemble computed in one process;
4. :func:`accept`: the point against a stored one when the repository has it (``docs/data/ensembles/<point>.json``),
   exactly; a point without one is reported as new and becomes the reference when ingested.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

__all__ = ["MEDIA", "POINTS", "medium", "plan", "node", "collect", "run_point", "accept", "cost_minutes", "main"]


def _top_intensity(cfg: dict) -> float:
    """The intensity of the strongest node of the point's ensemble (W/cm^2)."""
    from ..drivers import BSVDriver, CoherentDriver
    from ..experiment import _stratified_nodes
    from ..utils import intensity_wcm2_to_E0_au
    drv = BSVDriver(int(cfg["n_modes"])) if cfg.get("n_modes") else CoherentDriver()
    E0 = intensity_wcm2_to_E0_au(float(cfg["intensity"]))
    amps = _stratified_nodes(drv, E0, int(cfg["n_samples"]))[0]
    return float((np.max(amps) / E0) ** 2 * float(cfg["intensity"]))


def _tdse3d(small: bool, cfg: Optional[dict] = None):
    """The native 3D atom on one grid for the whole point: the grid rules' grid of its strongest node (as
    ``response_batch`` gives a band the grid of its strongest member), so that every job of the point, and the coherent
    reference, run on the grid of the computation in one process."""
    from ..media.tdse3d import TDSEAtom3D
    if small:
        return TDSEAtom3D(grid=dict(l_max=8, dr=0.2, r_abs=30.0, width=15.0, dt=0.05), pts_per_cycle=60)
    from ..tdse3d.rules import auto_grid
    return TDSEAtom3D(grid=auto_grid(_top_intensity(cfg), float(cfg["omega"]), gauge="length"))


def _undepleted(small: bool, cfg: Optional[dict] = None):
    from ..media import GasJet
    return GasJet(0.5, depletion=False)


#: The media of the workflow: name -> (builder, its options for run_experiment).
MEDIA = {
    "tdse3d": (lambda cfg: _tdse3d(False, cfg), {}),
    "tdse3d_small": (lambda cfg: _tdse3d(True, cfg), {}),
    "undepleted": (lambda cfg: _undepleted(False, cfg), {"pts_per_cycle": 200}),
    "undepleted_small": (lambda cfg: _undepleted(True, cfg), {"pts_per_cycle": 120}),
}

#: The points: medium, driver ("bsv" with n_modes, or "coherent"), mean intensity (W/cm^2), omega, cycles, samples.
POINTS = {
    "tdse3d_H_800_8c_M1_1.5e14": dict(medium="tdse3d", n_modes=1, intensity=1.5e14, omega=0.057, n_cycles=8.0, n_samples=24),
    "tdse3d_H_800_8c_M1_3e14": dict(medium="tdse3d", n_modes=1, intensity=3.0e14, omega=0.057, n_cycles=8.0, n_samples=24),
    "tdse3d_H_800_8c_M4_3e14": dict(medium="tdse3d", n_modes=4, intensity=3.0e14, omega=0.057, n_cycles=8.0, n_samples=24),
    "undepleted_H_800_8c_M1_1.5e14": dict(medium="undepleted", n_modes=1, intensity=1.5e14, omega=0.057, n_cycles=8.0, n_samples=64),
    "undepleted_H_800_32c_M1_1.5e14": dict(medium="undepleted", n_modes=1, intensity=1.5e14, omega=0.057, n_cycles=32.0, n_samples=64),
    "tdse3d_small_H_400_1c_M1": dict(medium="tdse3d_small", n_modes=1, intensity=8e13, omega=0.114, n_cycles=1.0, n_samples=3),
    "undepleted_small_H_800_2c_M1": dict(medium="undepleted_small", n_modes=1, intensity=1.5e14, omega=0.057, n_cycles=2.0, n_samples=4),
}


def medium(point: str):
    cfg = POINTS[point]
    return MEDIA[cfg["medium"]][0](cfg)


def _run(cfg: dict, med):
    from ..drivers import BSVDriver, CoherentDriver
    from ..experiment import run_experiment
    from ..utils import intensity_wcm2_to_E0_au
    drv = BSVDriver(int(cfg["n_modes"])) if cfg.get("n_modes") else CoherentDriver()
    opts = dict(MEDIA[cfg["medium"]][1])
    return run_experiment(drv, med, intensity_wcm2_to_E0_au(float(cfg["intensity"])), float(cfg["omega"]), n_samples=int(cfg["n_samples"]),
                          mode="intensity", n_cycles=float(cfg["n_cycles"]), **opts)


def plan(point: str) -> dict:
    """Every response the ensemble asks for: field amplitudes and options (step 1)."""
    from .store import all_requests
    if point not in POINTS:
        raise KeyError(f"no point {point!r} (one of {', '.join(POINTS)})")
    cfg = POINTS[point]
    req = all_requests(lambda m: _run(cfg, m), medium(point))
    return {"point": point, "config": cfg, "E0": [float(e) for e, _ in req], "options": [o for _, o in req]}


def node(point: str, plan1: dict, k: int, store) -> dict:
    """Response ``k``, computed and stored (step 2)."""
    from .store import StoredMedium
    cfg = POINTS[point]
    med = StoredMedium(medium(point), store, compute=True)
    E, opts = float(plan1["E0"][int(k)]), dict(plan1["options"][int(k)])
    t0 = time.perf_counter()
    med.response(E, float(cfg["omega"]), **opts)
    return {"point": point, "k": int(k), "E0": E, "key": med.key(E, float(cfg["omega"]), **opts), "computed": int(med.computed),
            "seconds": time.perf_counter() - t0}


def _summary(point: str, res: dict) -> dict:
    from ..semiclassical.sfa import spectrum_cutoff
    cfg = POINTS[point]
    q, S = np.asarray(res["harmonics"]), np.asarray(res["spectrum"])
    Up = float(cfg["intensity"]) / 3.50944758e16 / (4 * float(cfg["omega"]) ** 2)
    n_c = (0.5 + 3.17 * Up) / float(cfg["omega"])                    # the three-step cutoff of the mean intensity (hydrogen)
    try:
        end = float(spectrum_cutoff(q, S, plateau_band=(min(11.0, 0.5 * n_c), max(n_c, 3.0))))
    except Exception:                                                  # pragma: no cover - a spectrum without a plateau
        end = float("nan")
    keep = q <= 60
    return {"point": point, "config": POINTS[point], "harmonics": q[keep].tolist(), "mean_spectrum": S[keep].tolist(),
            "plateau_end": end, "ionization_fraction": float(res.get("ionization_fraction", float("nan"))),
            "n_samples": int(POINTS[point]["n_samples"])}


def collect(point: str, store) -> dict:
    """The ensemble from the stored responses (step 3; no response is computed)."""
    from .store import StoredMedium
    return _summary(point, _run(POINTS[point], StoredMedium(medium(point), store, compute=False)))


def run_point(point: str, store=None) -> dict:
    """The point in one process (no store: plain run_experiment; with a store: the jobs' steps)."""
    if store is None:
        return _summary(point, _run(POINTS[point], medium(point)))
    p1 = plan(point)
    for k in range(len(p1["E0"])):
        node(point, p1, k, store)
    return collect(point, store)


def accept(result: dict, reference: Optional[dict]) -> dict:
    """The point against the stored one, exactly; without a stored point it is new."""
    if reference is None:
        return {"accepted": True, "new": True, "diffs": []}
    from ..reproduce import compare_values
    c = compare_values(reference, result, rtol=0.0, atol=0.0)
    diffs = [d for d in c["diffs"] if d[1] != "new in the rerun"]
    return {"accepted": not diffs, "new": False, "values": c["values"], "diffs": diffs[:20]}


def cost_minutes(point: str, step: str) -> float:
    """A rough run time of one job (a cluster's time request): the 3D runs scale with the pulse and the intensity."""
    cfg = POINTS[point]
    base = {"tdse3d": 120.0, "tdse3d_small": 1.0, "undepleted": 0.5, "undepleted_small": 0.2}[cfg["medium"]]
    scale = cfg["n_cycles"] / 8.0 * (cfg["intensity"] / 1.5e14) ** 0.5
    return {"plan": 1.0, "node": base * max(scale, 0.1), "collect": 2.0, "accept": 1.0}[step] + 1.0


def _write(path, data) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    tmp.replace(p)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m ultrafastq.workflows.ensemble STEP ...``: one step of an ensemble, for a rule of the workflow."""
    from . import provenance
    ap = argparse.ArgumentParser(prog="python -m ultrafastq.workflows.ensemble", description=main.__doc__)
    sub = ap.add_subparsers(dest="step", required=True)
    for step in ("plan", "node", "collect", "run", "accept"):
        a = sub.add_parser(step)
        a.add_argument("--point", required=True)
        a.add_argument("--out", required=True)
        if step in ("node", "collect", "run"):
            a.add_argument("--store", required=step != "run")
        if step == "node":
            a.add_argument("--plan", required=True)
            a.add_argument("--k", type=int, required=True)
        if step == "accept":
            a.add_argument("--result", required=True)
            a.add_argument("--reference", default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    inputs: list = []
    if a.step == "plan":
        out = plan(a.point)
    elif a.step == "node":
        inputs = [a.plan]
        out = node(a.point, json.loads(Path(a.plan).read_text()), a.k, a.store)
    elif a.step == "collect":
        out = collect(a.point, a.store)
    elif a.step == "run":
        out = run_point(a.point, a.store)
    else:
        ref = Path(a.reference) if a.reference else None
        rep = accept(json.loads(Path(a.result).read_text()), json.loads(ref.read_text()) if ref is not None and ref.is_file() else None)
        print(f"{a.point}: " + ("new (no stored point)" if rep.get("new") else "accepted" if rep["accepted"] else f"rejected: {rep['diffs'][:3]}"))
        _write(a.out, rep)
        return 0 if rep["accepted"] else 1
    _write(a.out, out)
    provenance(a.out, command=[sys.executable, "-m", "ultrafastq.workflows.ensemble", *(argv or sys.argv[1:])], inputs=inputs,
               seconds=time.time() - t0)
    return 0


if __name__ == "__main__":                                           # pragma: no cover
    sys.exit(main())
