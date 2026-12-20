"""The native 3D TDSE runs: the raw extracts kept in the repository (docs/long_runs/2026-10-09_native_tdse3d/data/raw/),
from the returned runs.

The operator returned every run JSON (2,083 files; the full-precision archive stays on Della, see
docs/long_runs/2026-10-09_native_tdse3d/data/cluster_results_round7.md).  This script keeps what the library re-merges
with the end measure and its status flags, in float32 where the arrays are long:

* ``r7_10_runs.npz``: the 3D hydrogen node and importance-shot spectra (H0-H110), with intensity, mean, weight;
* ``r7_10_ati.json``: the native tSURFF photoelectron spectrum at 1e14 W/cm^2;
* ``r7_11_runs.npz``: the argon and xenon dipole accelerations by channel (the saturation scans; the importance-sampled ensemble shots);
* ``r7_3_runs.json``, ``r7_7_runs.json``, ``r7_12_runs.json``, ``r7_13_runs.json``: the small runs whole;
* ``r7_14_cep0.npz``: six rows of R7-14's CEP-0 grid in full precision (against the grid recomputed locally) and the
  ionization of all 47; ``r7_14_ensembles.json``: the CEP ensembles with the exact saturation intensity, and the
  single-shot ends of all 47 intensities at every CEP (the SM's single-shot CEP table).

The windowed-kernel spectra of the native 3D TDSE runs are not kept: docs/long_runs/2026-10-09_native_tdse3d/windows.py
recomputes them (and longer windows) in about half an hour on two cores.

Usage: ``python docs/long_runs/2026-10-09_native_tdse3d/extract.py <runs dir>`` (the directory rebuilt from
round7_runs_compact.tar.xz), or without an argument: the deposit ``long-runs-2026-10-09-native-tdse3d`` is fetched and verified by
``ultrafastq.data.fetch`` (the cache, a mirror or its record) and rebuilt in a temporary directory.
"""
import glob
import json
import os
import sys

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))


def _load(root, family):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(root, family, "*.json")))]


def main(root):
    os.makedirs(OUT, exist_ok=True)
    r10 = _load(root, "r7_10")
    nodes = [r for r in r10 if r["kind"] == "node"]
    np.savez_compressed(os.path.join(OUT, "r7_10_runs.npz"),
                        harmonics=np.asarray(nodes[0]["harmonics"], float),
                        spectra=np.array([r["spectrum"] for r in nodes], np.float32),
                        intensity=np.array([r["intensity"] for r in nodes]), mean=np.array([r["mean"] for r in nodes]),
                        n_nodes=np.array([r["n_nodes"] for r in nodes]), node=np.array([r["node"] for r in nodes]),
                        weight=np.array([r["weight"] for r in nodes]), depletion=np.array([r["depletion"] for r in nodes]))
    ati = next(r for r in r10 if r["kind"] == "ati")
    json.dump({k: ati[k] for k in ("energies", "dPdE", "yield", "ionization", "library")}, open(os.path.join(OUT, "r7_10_ati.json"), "w"))
    r11 = _load(root, "r7_11")
    t0 = np.asarray(r11[0]["t"], float)
    assert all(len(r["t"]) == t0.size for r in r11)
    np.savez_compressed(os.path.join(OUT, "r7_11_runs.npz"), t=t0,
                        acceleration=np.array([r["acceleration"] for r in r11], np.float32),
                        atom=np.array([r["atom"] for r in r11]), intensity=np.array([r["intensity"] for r in r11]),
                        m=np.array([r["m"] for r in r11]), stage=np.array([r.get("stage", 1) for r in r11]),
                        mean=np.array([r["mean"] for r in r11]), node=np.array([r["node"] for r in r11]),
                        weight=np.array([r["weight"] for r in r11]), P_ground=np.array([r["P_ground"] for r in r11]),
                        valence_energy=np.array([r["valence_energy"] for r in r11]))
    for fam in ("r7_3", "r7_7", "r7_12", "r7_13"):
        rows = _load(root, fam)
        for r in rows:
            r.pop("args", None)
        json.dump(rows, open(os.path.join(OUT, f"{fam}_runs.json"), "w"))
    rows = [row for f in sorted(glob.glob(os.path.join(root, "r7_14", "cep0_c*.json"))) for row in json.load(open(f))["rows"]]
    rows.sort(key=lambda r: r["intensity"])
    keep = [10, 18, 20, 25, 35, 46]                 # six rows of R7-14's CEP-0 grid in full precision, against the local grid
    h = json.load(open(os.path.join(root, "r7_14", "cep0_c0.json")))["harmonics"]
    np.savez_compressed(os.path.join(OUT, "r7_14_cep0.npz"), harmonics=np.asarray(h, float), rows=np.array(keep),
                        intensity=np.array([r["intensity"] for r in rows]), ionization_fraction=np.array([r["ionization_fraction"] for r in rows]),
                        spectra=np.array([rows[i]["spectrum"] for i in keep], float))
    json.dump(r7_14_ensembles(root), open(os.path.join(OUT, "r7_14_ensembles.json"), "w"), indent=1)
    print("written:", sorted(os.listdir(OUT)))


def r7_14_ensembles(root):
    """The experiment-facing CEP ensembles of the native 3D TDSE runs (the merge's construction,
    docs/experiment_facing_clamp.py) with the exact saturation intensity of the CEP-0 depletion
    (strong_field.calibration.saturation_from_curve, equal to the root of the pulse-integrated rate to 1e-4) instead of
    the merge's linear interpolation between grid points (2.3 % higher)."""
    from ultrafastq.bsv_source import grid_weights, intensity_samples, kern2026_preset
    from ultrafastq.semiclassical.sfa import spectrum_cutoff
    from ultrafastq.strong_field.calibration import saturation_from_curve
    grids, h = {}, None
    for f in sorted(glob.glob(os.path.join(root, "r7_14", "*.json"))):
        r = json.load(open(f))
        h = np.asarray(r["harmonics"]) if h is None else h
        for row in r["rows"]:
            grids.setdefault(r["cep_name"], {})[row["index"]] = row
    n = len(grids["0"])
    Igrid = np.array([grids["0"][i]["intensity"] for i in range(n)])
    ion0 = np.array([grids["0"][i]["ionization_fraction"] for i in range(n)])
    isat = saturation_from_curve(Igrid, ion0)
    isat_merge = float(np.exp(np.interp(0.9, np.maximum.accumulate(ion0), np.log(Igrid))))
    W, IP, AU = 0.0285, 0.5792, 3.50944758e16

    def ncut(I):
        return (IP + 3.17 * (np.asarray(I) / AU) / (4 * W**2)) / W
    nk = np.asarray(kern2026_preset()["n_k"], float)
    laws = {"K1": dict(k_eff=1.0), "K1.5244": dict(k_eff=1.5244), "kern2026": dict(k_eff=1.5244, weights=nk / nk.sum())}
    spectra = {c: np.array([g[i]["spectrum"] for i in range(n)]) for c, g in grids.items()}
    spectra["uniform"] = np.mean([spectra[c] for c in ("0", "pi4", "pi2", "3pi4")], axis=0)
    cases, single = {}, {}
    for c, S in spectra.items():
        ends_sa = np.array([spectrum_cutoff(h, S[i], plateau_band=(11.0, float(min(ncut(Igrid[i]), h[-1])))) for i in range(n)])
        single[c] = [float(v) for v in ends_sa]
        ok = (ncut(Igrid) >= 15) & (ncut(Igrid) < 0.97 * h[-1]) & (ends_sa < 0.99 * h[-1])
        mono, Iv = np.maximum.accumulate(ends_sa[ok]), Igrid[ok]
        res = {}
        for key, kw in laws.items():
            e = {x: float(spectrum_cutoff(h, (grid_weights(Igrid, intensity_samples(x * isat, **kw))[:, None] * S).sum(0),
                                          plateau_band=(11.0, float(ncut(x * isat))))) for x in (0.35, 0.5, 0.7)}
            lv = 0.5 * (e[0.35] + e[0.5])
            coh = {x: float(np.interp(np.log(x * isat), np.log(Iv), ends_sa[ok])) for x in e}
            res[key] = {"ends": {str(x): v for x, v in e.items()}, "level": lv, "c": float(np.exp(np.interp(lv, mono, np.log(Iv))) / isat),
                        "R": (e[0.7] - e[0.35]) / (coh[0.7] - coh[0.35])}
        cases[c] = res
    return {"I_sat": isat, "I_sat_merge": isat_merge, "cases": cases,
            "single_shots": {"intensities": [float(v) for v in Igrid], "ends": single,
                             "measure": "-25 dB end of each single-atom spectrum (plateau H11 to its own N_c)"},
            "method": "docs/experiment_facing_clamp.py (60,000 samples, spectra interpolated linearly in the shot intensity), I_sat of the "
                      "CEP-0 depletion by strong_field.calibration.saturation_from_curve"}


def rebuild_runs(archive, out):
    """The run directory from the compact archive: ``runs_meta/<family>/*.json`` with every long array replaced by
    ``"npz:<hash>"``, a key of ``runs_arrays_float32.npz`` (the cluster's pack_runs.py); the arrays are put back (float32
    values, as returned).  The archive is unpacked with tarfile's data filter."""
    import tarfile
    with tarfile.open(archive) as t:
        t.extractall(out, filter="data")
    arrays = np.load(os.path.join(out, "runs_arrays_float32.npz"))

    def fill(x):
        if isinstance(x, str) and x.startswith("npz:"):
            return arrays[x[4:]].astype(float).tolist()
        if isinstance(x, list):
            return [fill(v) for v in x]
        if isinstance(x, dict):
            return {k: fill(v) for k, v in x.items()}
        return x
    meta, runs = os.path.join(out, "runs_meta"), os.path.join(out, "runs")
    for dp, _, files in os.walk(meta):
        for f in files:
            if f.endswith(".json"):
                dst = os.path.join(runs, os.path.relpath(os.path.join(dp, f), meta))
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                with open(os.path.join(dp, f)) as fin, open(dst, "w") as fout:
                    json.dump(fill(json.load(fin)), fout)
    return runs


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        import tempfile

        from ultrafastq.data import fetch
        with tempfile.TemporaryDirectory() as tmp:
            main(rebuild_runs(fetch("long-runs-2026-10-09-native-tdse3d") / "round7_runs_compact.tar.xz", tmp))
