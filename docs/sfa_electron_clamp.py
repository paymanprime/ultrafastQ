"""The electron clamp factor in the SFA at the orbit model's definitions.

The SFA shots are depleted, alias-free (``semiclassical.sfa_photoelectrons.alias_free_points``), rescatter on the
zero-range core, and are read along the polarization axis in both directions (``strong_field.electron_clamp``): with a
Yukawa core, the soft forward rescattering rises up to four decades above the plateau at low energies
in strong shots, and the scale-free end of a single shot stopped there (the photoelectron and bunching runs of
2026-10-10); one direction sees every other half-cycle, the orbit model all of them. The end is the scale-free end
(``end_half``) of each spectrum's falling envelope, which leaves the orbit model's spectra unchanged.

Configurations (800 nm, 8-cycle sin^2, x = <I>/I_sat = 0.35 and 0.5, 24 nodes of the Gamma law down to a tail
probability of 1e-5):
* ``M4``: 4-mode BSV, hydrogen, ADK, single shots at 0.1-2.8 I_sat;
* ``H`` and ``Ar``: the registered configurations of the photoelectron predictions (single-mode BSV; hydrogen with the exact rates,
  argon with ppt_p), single shots at 0.1-11 I_sat. Their levels score the predictions (docs/score_electron_clamp.py).

**The inversion grid.** The ends of strongly depleted SFA shots do not rise monotonically with the intensity: beyond a
few I_sat the spectrum is a main plateau and shoulders one to four decades lower, from the half-cycles after depletion,
and the scale-free end lands on or below a shoulder (argon at 4 and 5.6 I_sat: 23.0 and 22.9 a.u.). c_e is the lowest
single-shot intensity that reaches the ensemble end (``strong_field.electron_clamp.c_e_from_ends``), so it depends on the
single-shot grid where the ends jump. ``refine`` adds three single shots, evenly spaced in log I, inside every interval of
the grid from ``REFINE_FROM`` I_sat up, on the same energy grid; it gives c_e and the orbit model on the same nodes on
the registered grid, with the midpoints, and on the refined grid (``sfa_<config>_refined.json``). The refined level and
the change from the coarser grids score the predictions.

**The energy grids.** Every shot of a configuration runs on one grid, 0.012 a.u. apart up to ``E_TOP`` (31.1, 94.7 and
61.8 a.u. for M4, H and Ar), which lies above 1.25 times the orbit model's end of the configuration's strongest shot.

    python docs/sfa_electron_clamp.py [M4 H Ar]      # default: all; M4 about 20 min, H about 4 h, Ar about 2 h on one core
    python docs/sfa_electron_clamp.py orbit [M4 H Ar]   # the orbit model's entries of the stored runs alone (a minute)

Writes docs/data/electron_clamp/ and the copy that the records read in the package's data (one JSON per run and its
spectra as float32 log10 values; one JSON of the refinement per configuration). A run whose JSON exists is skipped.
``orbit`` recomputes, for the stored runs, what the orbit model contributes to their files (its converged c_e, and its
c_e, ensemble end and single-shot ends on each run's nodes and single shots) and keeps the SFA's spectra and ends."""
import json
import sys
import time
from itertools import pairwise
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.strong_field.electron_clamp import (  # noqa: E402
    c_e_from_ends,
    electron_clamp_factor,
    end_half,
    falling_envelope,
    orbit_c_e_on,
    sfa_clamp_factors,
    sfa_rescattered_envelope,
)

SINGLES_M4 = (0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8)
SINGLES_REG = (0.1, 0.2, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0, 5.6, 8.0, 11.0)
CONFIGS = {
    "M4": {"Ip": 0.5, "rate": "adk", "n_modes": 4.0, "singles": SINGLES_M4, "tag": "sfa_M4_x{x:.2f}"},
    "H": {"Ip": 0.5, "rate": "ppt_exact", "n_modes": 1.0, "singles": SINGLES_REG, "tag": "sfa_H_M1_x{x:.2f}"},
    "Ar": {"Ip": 15.7596 / 27.211386, "rate": "ppt_p", "n_modes": 1.0, "singles": SINGLES_REG, "tag": "sfa_Ar_M1_x{x:.2f}"},
}
REFINE_FROM = {"M4": 1.0, "H": 2.0, "Ar": 2.0}     # I_sat: the c_e of the configuration lies above (M4 1.7-2.3, H and Ar 3.4-6.6)
E_TOP = {"M4": 31.146, "H": 94.722, "Ar": 61.758}  # a.u.: the grids end at 31.140, 94.716 and 61.752 a.u. (0.012 a.u. apart)
out = HERE / "data" / "electron_clamp"
pkg = HERE.parent / "src" / "ultrafastq" / "benchmarks" / "data" / "electron_clamp"     # the records' copy


def _copy(stem: str) -> None:
    pkg.mkdir(parents=True, exist_ok=True)
    for g in (out / f"{stem}.json", out / f"{stem}_spectra.npz"):
        (pkg / g.name).write_bytes(g.read_bytes())


def run(name: str) -> None:
    """Both means of one configuration (the single shots are computed once); a configuration whose two JSON files
    exist is skipped."""
    c = CONFIGS[name]
    stems = {x: c["tag"].format(x=x) for x in (0.35, 0.5)}
    if all((out / f"{st}.json").exists() for st in stems.values()):
        return
    t0 = time.time()
    res = sfa_clamp_factors(c["Ip"], 0.057, 8, c["rate"], xs=tuple(stems), n_modes=c["n_modes"], single_grid=c["singles"],
                            e_top=E_TOP[name])
    orb = electron_clamp_factor(c["Ip"], 0.057, 8, c["rate"], xs=tuple(stems), n_modes=c["n_modes"], n_nodes=800)
    lg = lambda a: np.log10(np.maximum(np.asarray(a, float), 1e-300)).astype(np.float32)   # noqa: E731
    for x, stem in stems.items():
        r = res[x]
        np.savez_compressed(out / f"{stem}_spectra.npz", energies=r.pop("energies"), log10_ensemble=lg(r.pop("ensemble_spectrum")),
                            log10_singles=lg(r.pop("single_spectra")), node_intensities=r.pop("node_intensities"),
                            node_weights=r.pop("node_weights"))
        r.update({"config": name, "Ip": c["Ip"], "orbit_c_e": orb["c_e"][x]["c_e"], "orbit_ensemble_end": orb["c_e"][x]["ensemble_end"],
                  "runtime_s": round(time.time() - t0, 1)})
        (out / f"{stem}.json").write_text(json.dumps(r, indent=1))
        _copy(stem)
        print(f"{name} x = {x}: SFA c_e {r['c_e']:.3f} (ensemble end {r['ensemble_end']:.2f} a.u.), orbit on the same shots "
              f"{r['orbit_c_e_same_quadrature']:.3f}, converged orbit {r['orbit_c_e']:.3f}; {r['runtime_s']:.0f} s", flush=True)


def refined_singles(singles, start: float, k: int = 3) -> list:
    """``k`` single shots evenly spaced in log I inside every interval of ``singles`` from ``start`` up (with k = 3 the
    second is the interval's geometric midpoint)."""
    g = [float(v) for v in singles]
    return [round(a * (b / a) ** (j / (k + 1)), 6) for a, b in pairwise(g) if a >= start for j in range(1, k + 1)]


def refine(name: str) -> None:
    """c_e of one configuration on the registered single-shot grid, with the midpoints and on the refined grid, and the
    orbit model on the same nodes and grids (``sfa_<config>_refined.json``); skipped if that file exists."""
    c = CONFIGS[name]
    base = c["tag"].split("_x")[0]
    path = out / f"{base}_refined.json"
    if path.exists():
        return
    t0 = time.time()
    xs = (0.35, 0.5)
    runs = {x: json.loads((out / f"{c['tag'].format(x=x)}.json").read_text()) for x in xs}
    z = {x: np.load(out / f"{c['tag'].format(x=x)}_spectra.npz") for x in xs}
    en = z[0.35]["energies"]
    isat = runs[0.35]["I_sat"]
    reg = [float(v) for v in c["singles"]]
    extra = refined_singles(reg, REFINE_FROM[name])
    mid = extra[1::3]
    ends = {float(f): float(v) for f, v in runs[0.35]["single_ends"].items()}
    for f in extra:
        sp = sfa_rescattered_envelope(f * isat, c["Ip"], 0.057, 8, en, c["rate"])
        ends[f] = float(end_half(en, falling_envelope(sp), 2.5))
        print(f"{name} {f:.3f} I_sat: end {ends[f]:.3f} a.u.", flush=True)
    grids = {"registered": reg, "midpoints": sorted(reg + mid), "refined": sorted(reg + extra)}
    res = {"config": name, "I_sat": isat, "refine_from": REFINE_FROM[name], "extra_singles": extra, "single_ends": {str(f): ends[f] for f in sorted(ends)},
           "grids": grids, "c_e": {}, "orbit_c_e_same_quadrature": {}, "orbit_c_e": {}, "ensemble_end": {}}
    for x in xs:
        r = runs[x]
        nd, w = z[x]["node_intensities"], z[x]["node_weights"]
        res["ensemble_end"][f"{x:.2f}"] = r["ensemble_end"]
        res["orbit_c_e"][f"{x:.2f}"] = r["orbit_c_e"]
        res["c_e"][f"{x:.2f}"] = {k: c_e_from_ends(r["ensemble_end"], g, [ends[f] for f in g]) for k, g in grids.items()}
        res["orbit_c_e_same_quadrature"][f"{x:.2f}"] = {
            k: orbit_c_e_on(c["Ip"], 0.057, 8, c["rate"], nd, w, np.asarray(g) * isat)["c_e_wcm2"] / isat for k, g in grids.items()}
        assert abs(res["c_e"][f"{x:.2f}"]["registered"] / r["c_e"] - 1) < 1e-12, (name, x)
        assert abs(res["orbit_c_e_same_quadrature"][f"{x:.2f}"]["registered"] / r["orbit_c_e_same_quadrature"] - 1) < 1e-9, (name, x)
    mean = lambda d: {k: (d["0.35"][k] + d["0.50"][k]) / 2 for k in grids}   # noqa: E731
    res["level"] = mean(res["c_e"])
    res["orbit_level_same_quadrature"] = mean(res["orbit_c_e_same_quadrature"])
    res["orbit_level"] = (res["orbit_c_e"]["0.35"] + res["orbit_c_e"]["0.50"]) / 2
    res["runtime_s"] = round(time.time() - t0, 1)
    path.write_text(json.dumps(res, indent=1))
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / path.name).write_bytes(path.read_bytes())
    print(f"{name}: level {res['level']['registered']:.3f} (registered grid), {res['level']['midpoints']:.3f} (midpoints), "
          f"{res['level']['refined']:.3f} (refined); orbit on the same nodes {res['orbit_level_same_quadrature']['refined']:.3f}, "
          f"converged {res['orbit_level']:.3f}; {res['runtime_s']:.0f} s", flush=True)


def orbit(name: str) -> None:
    """The orbit model's entries of the stored runs of one configuration, from their nodes, weights and single shots:
    the converged c_e (800 nodes), and c_e, the ensemble end and the single-shot ends on the same quadrature, in the
    file of each mean and, on the three single-shot grids, in the file of the refinement. The SFA's entries stay."""
    c = CONFIGS[name]
    base = c["tag"].split("_x")[0]
    xs = (0.35, 0.5)
    conv = electron_clamp_factor(c["Ip"], 0.057, 8, c["rate"], xs=xs, n_modes=c["n_modes"], n_nodes=800)
    rf_path = out / f"{base}_refined.json"
    rf = json.loads(rf_path.read_text()) if rf_path.exists() else None
    for x in xs:
        stem = c["tag"].format(x=x)
        r = json.loads((out / f"{stem}.json").read_text())
        z = np.load(out / f"{stem}_spectra.npz")
        nd, w, isat = z["node_intensities"], z["node_weights"], r["I_sat"]
        g = [float(f) for f in r["single_ends"]]
        o = orbit_c_e_on(c["Ip"], 0.057, 8, c["rate"], nd, w, np.asarray(g) * isat)
        r.update({"orbit_c_e_same_quadrature": o["c_e_wcm2"] / isat, "orbit_ensemble_end_same_quadrature": o["ensemble_end"],
                  "orbit_single_ends": dict(zip(g, o["single_ends"])), "orbit_c_e": conv["c_e"][x]["c_e"],
                  "orbit_ensemble_end": conv["c_e"][x]["ensemble_end"]})
        (out / f"{stem}.json").write_text(json.dumps(r, indent=1))
        _copy(stem)
        if rf is not None:
            rf["orbit_c_e"][f"{x:.2f}"] = r["orbit_c_e"]
            rf["orbit_c_e_same_quadrature"][f"{x:.2f}"] = {
                k: orbit_c_e_on(c["Ip"], 0.057, 8, c["rate"], nd, w, np.asarray(gk) * isat)["c_e_wcm2"] / isat
                for k, gk in rf["grids"].items()}
            assert abs(rf["orbit_c_e_same_quadrature"][f"{x:.2f}"]["registered"] / r["orbit_c_e_same_quadrature"] - 1) < 1e-9, (name, x)
        print(f"{name} x = {x}: orbit on the same shots {r['orbit_c_e_same_quadrature']:.3f}, converged orbit {r['orbit_c_e']:.3f} "
              f"(SFA c_e {r['c_e']:.3f})", flush=True)
    if rf is not None:
        rf["orbit_level_same_quadrature"] = {k: (rf["orbit_c_e_same_quadrature"]["0.35"][k] + rf["orbit_c_e_same_quadrature"]["0.50"][k]) / 2
                                             for k in rf["grids"]}
        rf["orbit_level"] = (rf["orbit_c_e"]["0.35"] + rf["orbit_c_e"]["0.50"]) / 2
        rf_path.write_text(json.dumps(rf, indent=1))
        pkg.mkdir(parents=True, exist_ok=True)
        (pkg / rf_path.name).write_bytes(rf_path.read_bytes())
        print(f"{name}: orbit level on the same nodes {rf['orbit_level_same_quadrature']['refined']:.3f}, converged {rf['orbit_level']:.3f} "
              f"(SFA level {rf['level']['refined']:.3f})", flush=True)


if __name__ == "__main__":
    out.mkdir(parents=True, exist_ok=True)
    args = sys.argv[1:]
    if args[:1] == ["orbit"]:
        for name in (args[1:] or list(CONFIGS)):
            orbit(name)
    else:
        for name in (args or list(CONFIGS)):
            run(name)
            refine(name)
