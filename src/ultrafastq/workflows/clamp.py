# SPDX-License-Identifier: MIT
"""The clamp scan as a workflow: the clamp factor c of a point of the scan (manuscript Fig. 2(c), the SM's table of the
scan) in jobs that a cluster runs in parallel.

A point (:data:`POINTS`) is an atom, a wavelength, a pulse length, a number of BSV modes and a rate model.  Its scan has
two stages, which :func:`run_point` runs in one process:

1. the saturation curve: one coherent single-atom run per intensity of a 28-point geometric grid (:func:`grid`); from
   them :func:`stage` takes I_sat (90 % ground-state depletion) and the nodes of the BSV ensembles at fixed fractions of
   I_sat;
2. the ensembles: one job per node of the BSV distribution (:func:`node`) and one coherent run per mean
   (:func:`coherent`); :func:`collect` averages them through :func:`ultrafastq.experiment.run_experiment` from the
   stored responses and writes the point.

The responses go to a content-keyed store (:mod:`ultrafastq.workflows.store`), so a point computed in jobs equals, bit
for bit, the one :func:`run_point` computes in one process; :func:`accept` compares a point with the stored one.  The
command line, ``python -m ultrafastq.workflows.clamp``, runs each step for the rules of ``workflows/clamp_scan``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

__all__ = ["POINTS", "LONG_PULSES", "DEFAULTS", "GRID_POINTS", "config", "grid_intensities", "grid", "stage", "node", "coherent",
           "collect", "run_point", "accept", "cost_minutes", "main"]

#: The points of the scan that the library computes in one process (the 8- to 32-cycle points of
#: docs/data/clamp_universality), and the long pulses of the long runs of the 3D hydrogen ensemble runs and
#: trajectory-level runs (100, 300 and 1000 cycles at 800 nm, stored in docs/data/clamp_universality; their workflow
#: runs on a cluster and is accepted against them), with the 32-cycle point at 1600 nm, which has no stored counterpart
#: and becomes one when its first run is ingested.
POINTS = {
    "H_800_8c_M1_adk": dict(), "H_800_8c_M1_ppt": dict(rate_model="ppt_exact"),
    "H_800_8c_M2_adk": dict(n_modes=2), "H_800_8c_M4_adk": dict(n_modes=4), "H_800_8c_M10_adk": dict(n_modes=10),
    "H_800_16c_M1_adk": dict(n_cycles=16), "H_800_32c_M1_adk": dict(n_cycles=32, n_samples=16),
    "H_1600_8c_M1_adk": dict(omega=0.0285, n_samples=12, means=(0.35, 0.5, 0.7), grid_max=1.2e15),
    "Ar_800_8c_M1_adk": dict(Ip=0.5792), "Xe_800_8c_M1_adk": dict(Ip=0.4458),
    "H_800_100c_M1_adk": dict(n_cycles=100, n_samples=16), "H_800_100c_M1_ppt": dict(n_cycles=100, n_samples=16, rate_model="ppt_exact"),
    "H_800_100c_M2_adk": dict(n_cycles=100, n_samples=16, n_modes=2),
    "H_800_300c_M1_adk": dict(n_cycles=300, n_samples=16), "H_800_300c_M1_ppt": dict(n_cycles=300, n_samples=16, rate_model="ppt_exact"),
    "H_800_1000c_M1_adk": dict(n_cycles=1000, n_samples=16), "H_800_1000c_M1_ppt": dict(n_cycles=1000, n_samples=16, rate_model="ppt_exact"),
    "H_1600_32c_M1_adk": dict(omega=0.0285, n_cycles=32, n_samples=12, means=(0.35, 0.5, 0.7), grid_max=1.2e15),
}
#: The long-pulse points: cluster jobs through the workflow.
LONG_PULSES = ("H_800_100c_M1_adk", "H_800_100c_M1_ppt", "H_800_100c_M2_adk", "H_800_300c_M1_adk", "H_800_300c_M1_ppt",
               "H_800_1000c_M1_adk", "H_800_1000c_M1_ppt", "H_1600_32c_M1_adk")
DEFAULTS = dict(Ip=0.5, omega=0.057, n_cycles=8.0, n_modes=1, rate_model="adk", n_samples=24, means=(0.2, 0.35, 0.5, 0.7),
                grid_max=3e15)
#: The intensities of the saturation curve.
GRID_POINTS = 28


def config(name: str) -> dict:
    """The parameters of a point: :data:`DEFAULTS` updated with its entry of :data:`POINTS`."""
    if name not in POINTS:
        raise KeyError(f"no point {name!r} (one of {', '.join(POINTS)})")
    return {**DEFAULTS, **POINTS[name]}


def grid_intensities(name: str) -> np.ndarray:
    return np.geomspace(2e13, config(name)["grid_max"], GRID_POINTS)


def _n_c(cfg, i):
    from ..utils import intensity_wcm2_to_E0_au
    return (cfg["Ip"] + 3.17 * intensity_wcm2_to_E0_au(i) ** 2 / (4 * cfg["omega"] ** 2)) / cfg["omega"]


def _ppc(cfg, i) -> int:
    """Samples per cycle: enough for the cutoff of intensity i."""
    return int(max(200, np.ceil(2.2 * _n_c(cfg, i))))


def _end(cfg, r, i) -> float:
    from ..semiclassical.sfa import spectrum_cutoff
    return float(spectrum_cutoff(np.asarray(r["harmonics"]), np.asarray(r["spectrum"]), plateau_band=(11.0, _n_c(cfg, i))))


def _medium(cfg):
    from ..media import GasJet
    return GasJet(Ip=cfg["Ip"], depletion=True, rate_model=cfg["rate_model"])


def _stored(cfg, store, compute):
    from .store import StoredMedium
    return StoredMedium(_medium(cfg), store, compute=compute)


def _coherent_run(cfg, medium, i, ppc):
    from ..drivers import CoherentDriver
    from ..experiment import run_experiment
    from ..utils import intensity_wcm2_to_E0_au
    return run_experiment(CoherentDriver(), medium, intensity_wcm2_to_E0_au(i), cfg["omega"], mode="intensity",
                          n_cycles=cfg["n_cycles"], pts_per_cycle=ppc)


def _bsv_run(cfg, medium, mean, ppc):
    from ..drivers import BSVDriver
    from ..experiment import run_experiment
    from ..utils import intensity_wcm2_to_E0_au
    return run_experiment(BSVDriver(cfg["n_modes"]), medium, intensity_wcm2_to_E0_au(mean), cfg["omega"],
                          n_samples=cfg["n_samples"], mode="intensity", n_cycles=cfg["n_cycles"], pts_per_cycle=ppc)


def grid(name: str, index: int, store=None) -> dict:
    """The coherent single-atom run at intensity ``index`` of the grid: its depletion and its -25 dB end."""
    cfg = config(name)
    i = grid_intensities(name)[int(index)]
    med = _stored(cfg, store, True) if store is not None else _medium(cfg)
    r = _coherent_run(cfg, med, i, _ppc(cfg, i))
    return {"I": float(i), "depletion": float(r["ionization_fraction"]), "end": _end(cfg, r, i)}


def stage(name: str, rows: Sequence[dict]) -> dict:
    """I_sat from the saturation curve, and for each mean of the point its intensity, samples per cycle, and the field
    amplitudes of the BSV nodes that run_experiment will ask for."""
    from ..drivers import BSVDriver
    from ..experiment import _stratified_nodes
    from ..utils import intensity_wcm2_to_E0_au
    from .store import ensemble_requests
    cfg = config(name)
    sat = sorted((dict(r) for r in rows), key=lambda x: x["I"])
    I = np.array([x["I"] for x in sat])
    dep = np.maximum.accumulate([x["depletion"] for x in sat])
    i_sat = float(np.exp(np.interp(0.9, dep, np.log(I))))
    means = []
    for x in cfg["means"]:
        mean = x * i_sat
        amps, _, _, _ = _stratified_nodes(BSVDriver(cfg["n_modes"]), intensity_wcm2_to_E0_au(mean), cfg["n_samples"])
        i_top = float((np.max(amps) / intensity_wcm2_to_E0_au(mean)) ** 2 * mean)
        ppc = _ppc(cfg, i_top)
        req, options = ensemble_requests(lambda m: _bsv_run(cfg, m, mean, ppc), _medium(cfg))
        means.append({"x": x, "mean": mean, "pts_per_cycle": ppc, "nodes": req, "options": options})
    return {"point": name, "I_sat": i_sat, "saturation": sat, "means": means}


def node(name: str, staged: dict, x: float, k: int, store) -> dict:
    """The response of node ``k`` of the ensemble at mean ``x`` I_sat, computed and stored."""
    cfg = config(name)
    m = next(m for m in staged["means"] if m["x"] == x)
    med = _stored(cfg, store, True)
    E = m["nodes"][int(k)]
    med.response(E, cfg["omega"], **m["options"])
    return {"point": name, "x": x, "k": int(k), "E0": E, "key": med.key(E, cfg["omega"], **m["options"])}


def coherent(name: str, staged: dict, x: float, store) -> dict:
    """The coherent run at the mean ``x`` I_sat (its response stored: run_experiment also asks for it with the BSV
    ensemble), and its end."""
    cfg = config(name)
    m = next(m for m in staged["means"] if m["x"] == x)
    r = _coherent_run(cfg, _stored(cfg, store, True), m["mean"], m["pts_per_cycle"])
    return {"point": name, "x": x, "coherent_end": _end(cfg, r, m["mean"])}


def _result(name, cfg, sat, ens, i_sat) -> dict:
    """The point as the scan writes it (the dictionary of docs/data/clamp_universality_scan.py, key for key)."""
    ens = sorted(ens, key=lambda e: e["mean_over_isat"])
    I = np.array([x["I"] for x in sat])
    ends = np.array([x["end"] for x in sat])
    cl = [e["end"] for e in ens if e["mean_over_isat"] >= 0.3]
    level = float(np.mean(cl))
    v = np.array([_n_c(cfg, i) >= 15 for i in I])
    mono = np.maximum.accumulate(ends[v])

    def cof(lv):
        return float(np.exp(np.interp(lv, mono, np.log(I[v]))) / i_sat)
    w, Ip = cfg["omega"], cfg["Ip"]
    return {"label": name, **{k: cfg[k] for k in ("Ip", "omega", "n_cycles", "n_modes", "rate_model", "n_samples")},
            "saturation_definition": "ground-state depletion", "I_sat_wcm2": i_sat, "saturation": sat, "ensemble": ens,
            "clamp_level": level, "clamp_spread": float(max(cl) - min(cl)), "c": cof(level), "c_range": [cof(min(cl)), cof(max(cl))],
            "single_atom_end_at_Isat": float(np.interp(np.log(i_sat), np.log(I[v]), ends[v])),
            "three_step_c": float(((level * w - Ip) / 3.17) * 4 * w**2 * 3.50944758e16 / i_sat)}


def collect(name: str, staged: dict, coherent_rows: Sequence[dict], store) -> dict:
    """The point from the stored responses: each BSV ensemble averaged by run_experiment (no response computed)."""
    cfg = config(name)
    coh = {r["x"]: r["coherent_end"] for r in coherent_rows}
    ens = []
    for m in staged["means"]:
        b = _bsv_run(cfg, _stored(cfg, store, False), m["mean"], m["pts_per_cycle"])
        ens.append({"mean_over_isat": m["x"], "mean_I": m["mean"], "end": _end(cfg, b, m["mean"]),
                    "coherent_end": coh[m["x"]], "ionization": float(b["ionization_fraction"]),
                    "pts_per_cycle": m["pts_per_cycle"], "weight_sum": float(np.sum(b["weights"]))})
    return _result(name, cfg, [dict(s) for s in staged["saturation"]], ens, staged["I_sat"])


def run_point(name: str, store=None) -> dict:
    """The point in one process: the scan of docs/data/clamp_universality_scan.py.  With ``store``, the same steps as the
    workflow's jobs (every response through the store); without, plain run_experiment calls."""
    cfg = config(name)
    rows = [grid(name, i, store) for i in range(GRID_POINTS)]
    if store is None:
        sat = sorted(rows, key=lambda x: x["I"])
        I = np.array([x["I"] for x in sat])
        dep = np.maximum.accumulate([x["depletion"] for x in sat])
        i_sat = float(np.exp(np.interp(0.9, dep, np.log(I))))
        from ..drivers import BSVDriver
        from ..experiment import _stratified_nodes
        from ..utils import intensity_wcm2_to_E0_au
        ens, med = [], _medium(cfg)
        for x in cfg["means"]:
            mean = x * i_sat
            amps, _, _, _ = _stratified_nodes(BSVDriver(cfg["n_modes"]), intensity_wcm2_to_E0_au(mean), cfg["n_samples"])
            ppc = _ppc(cfg, float((np.max(amps) / intensity_wcm2_to_E0_au(mean)) ** 2 * mean))
            b, c_ = _bsv_run(cfg, med, mean, ppc), _coherent_run(cfg, med, mean, ppc)
            ens.append({"mean_over_isat": x, "mean_I": mean, "end": _end(cfg, b, mean), "coherent_end": _end(cfg, c_, mean),
                        "ionization": float(b["ionization_fraction"]), "pts_per_cycle": ppc, "weight_sum": float(np.sum(b["weights"]))})
        return _result(name, cfg, sat, ens, i_sat)
    s1 = json.loads(json.dumps(stage(name, rows)))          # through JSON, as the jobs pass it
    for m in s1["means"]:
        for k in range(len(m["nodes"])):
            node(name, s1, m["x"], k, store)
    coh = [coherent(name, s1, m["x"], store) for m in s1["means"]]
    return collect(name, s1, coh, store)


def accept(result: dict, reference: Optional[dict]) -> dict:
    """A point against the stored one: every value of the stored point reproduced exactly (times excepted). Entries that
    the stored point lacks (the scan has written ``n_samples`` since its points were stored) are listed in ``added``,
    not counted against it. A point without a stored one (the long pulses) is new."""
    if reference is None:
        return {"accepted": True, "new": True, "values": 0, "diffs": [], "added": []}
    from ..reproduce import compare_values
    c = compare_values(reference, result, rtol=0.0, atol=0.0)
    added = [d[0] for d in c["diffs"] if d[1] == "new in the rerun"]
    diffs = [d for d in c["diffs"] if d[1] != "new in the rerun"]
    return {"accepted": not diffs, "values": c["values"], "diffs": diffs[:20], "added": added}


def cost_minutes(name: str, step: str) -> float:
    """A rough run time of one job of a point (a cluster's time request): proportional to the pulse length and to the
    samples per cycle at the top of the grid."""
    cfg = config(name)
    scale = cfg["n_cycles"] / 8.0 * (0.057 / cfg["omega"]) ** 2
    return {"grid": 0.2, "node": 0.2, "coherent": 0.2, "stage": 0.5, "collect": 2.0}[step] * max(1.0, scale) + 1.0


def _write(path, data) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    tmp.replace(p)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m ultrafastq.workflows.clamp STEP ...``: one step of the clamp scan, for a rule of the workflow."""
    from . import provenance
    ap = argparse.ArgumentParser(prog="python -m ultrafastq.workflows.clamp", description=main.__doc__)
    sub = ap.add_subparsers(dest="step", required=True)
    for step in ("grid", "stage", "node", "coherent", "collect", "run", "accept"):
        a = sub.add_parser(step)
        a.add_argument("--point", required=True)
        a.add_argument("--out", required=step != "accept")
        if step in ("grid", "node", "coherent", "collect", "run"):
            a.add_argument("--store", required=step != "run")
        if step == "grid":
            a.add_argument("--index", type=int, required=True)
        if step == "stage":
            a.add_argument("--rows", nargs="+", required=True)
        if step in ("node", "coherent", "collect"):
            a.add_argument("--stage", required=True)
        if step in ("node", "coherent"):
            a.add_argument("--x", type=float, required=True)
        if step == "node":
            a.add_argument("--k", type=int, required=True)
        if step == "collect":
            a.add_argument("--coherent", nargs="+", required=True)
        if step == "accept":
            a.add_argument("--result", required=True)
            a.add_argument("--reference", required=True)
    a = ap.parse_args(argv)
    t0 = time.time()
    inputs: list = []
    if a.step == "grid":
        out = grid(a.point, a.index, a.store)
    elif a.step == "stage":
        inputs = a.rows
        out = stage(a.point, [json.loads(Path(p).read_text()) for p in a.rows])
    elif a.step in ("node", "coherent", "collect"):
        inputs = [a.stage]
        s1 = json.loads(Path(a.stage).read_text())
        if a.step == "node":
            out = node(a.point, s1, a.x, a.k, a.store)
        elif a.step == "coherent":
            out = coherent(a.point, s1, a.x, a.store)
        else:
            inputs += a.coherent
            out = collect(a.point, s1, [json.loads(Path(p).read_text()) for p in a.coherent], a.store)
    elif a.step == "run":
        out = run_point(a.point, a.store)
    else:
        ref = Path(a.reference)
        rep = accept(json.loads(Path(a.result).read_text()), json.loads(ref.read_text()) if ref.is_file() else None)
        print(f"{a.point}: " + ("new (no stored point)" if rep.get("new") else "accepted" if rep["accepted"]
                                 else f"rejected, {len(rep['diffs'])} values differ: {rep['diffs'][:3]}"))
        if a.out:
            _write(a.out, rep)
        return 0 if rep["accepted"] else 1
    if a.step in ("collect", "run"):                     # the point exactly as the scan writes it
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        json.dump(out, open(p, "w"), indent=1)
    else:
        _write(a.out, out)
    provenance(a.out, command=[sys.executable, "-m", "ultrafastq.workflows.clamp", *(argv or sys.argv[1:])], inputs=inputs,
               seconds=time.time() - t0)
    return 0


if __name__ == "__main__":                                  # pragma: no cover
    sys.exit(main())
