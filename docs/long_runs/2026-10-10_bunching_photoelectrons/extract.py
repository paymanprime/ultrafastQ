"""The photoelectron and bunching runs: the raw extracts kept in the repository
(docs/long_runs/2026-10-10_bunching_photoelectrons/data/raw/), from the returned runs.

The operator returned every run of the photoelectron and bunching runs to R8-6 (371 files) in ``results_round8_compact.npz`` (keys ``<run>::<array>``,
long arrays in float32; for R8-3a the 3000 x 24 densities replaced by the views that the merge evaluates, the sum of the
two extreme angle columns ``__axis`` and of all 24 ``__all``). The full-precision archive stays on Della
(docs/long_runs/2026-10-10_bunching_photoelectrons/data/cluster_results_round8.md). This script keeps what docs/long_runs/2026-10-10_bunching_photoelectrons/analysis.py re-analyses:

* ``r8_1.npz``: the complex amplitudes and the driver rows of every sample and model (SFA, 1D, 3D);
* ``r8_2.npz``: the argon tSURFF spectra, all 24 angles of the length-gauge runs, the axis and dP/dE of the
  velocity-gauge runs, with yields, ionization and depletion;
* ``r8_3a.npz``: the SFA shots' axis view on every third energy (the shots' grids end at 14 Up of the mean, so that the
  ends of the strong shots lie beyond them), with intensity and weight;
* ``r8_3b.npz``: the 3D shots' axis (the two extreme angles) and all-angle sums on every second energy, per channel;
* ``r8_4.npz``: the zone-averaged ZnO spectra of the 40 fields per direction (total and interband) and the breakdown
  fields;
* ``r8_5.npz``: the dipoles along and across the field of the tilted H2+ runs;
* ``r8_6.npz``: the dipoles of the two-colour H2+ runs.

Usage: ``python docs/long_runs/2026-10-10_bunching_photoelectrons/extract.py <results_round8_compact.npz>`` (from
results_round8_compact.npz.xz), or without an argument: the deposit ``long-runs-2026-10-10-bunching-photoelectrons`` is fetched and verified
by ``ultrafastq.data.fetch`` (the cache, a mirror or its record) and decompressed in a temporary directory.
"""
import os
import sys
from collections import defaultdict

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "raw")


def _runs(z, prefix):
    out = defaultdict(dict)
    for k in z.files:
        stem, arr = k.split("::", 1)
        if stem.startswith(prefix):
            out[stem][arr] = z[k]
    return dict(sorted(out.items()))


def main(path):
    os.makedirs(OUT, exist_ok=True)
    z = np.load(path, allow_pickle=False)
    # R8-1
    a = {}
    for stem, v in _runs(z, "r8_1_").items():
        a[f"{stem}__amplitudes"] = np.asarray(v["amplitudes"], complex)
        a[f"{stem}__rows"] = np.asarray(v["rows"], complex)
        a[f"{stem}__seconds"] = np.asarray(v["seconds"], float)
    np.savez_compressed(os.path.join(OUT, "r8_1.npz"), **a)
    # R8-2
    a = {}
    for stem, v in _runs(z, "r8_2_").items():
        for key in ("energies", "cos_theta", "dPdE", "yield_", "ionization", "depletion", "intensity", "m", "seconds"):
            a[f"{stem}__{key}"] = np.asarray(v[key])
        S = np.asarray(v["dPdEdOmega"], np.float32)
        if "_length_" in stem:
            a[f"{stem}__dPdEdOmega"] = S
        else:
            ct = np.asarray(v["cos_theta"], float)
            a[f"{stem}__axis"] = S[:, int(np.argmax(ct))] + S[:, int(np.argmin(ct))]
    np.savez_compressed(os.path.join(OUT, "r8_2.npz"), **a)
    # The axis view on every third energy
    a = {}
    for stem, v in _runs(z, "r8_3a_").items():
        E = np.asarray(v["energies"], float)
        a[f"{stem}__grid"] = np.array([E[0], E[-1], E.size], float)
        a[f"{stem}__axis"] = np.asarray(v["density__axis"], np.float32)[::3]
        a[f"{stem}__axis_direct"] = np.asarray(v["density_direct__axis"], np.float32)[::3]
        for key in ("intensity", "weight", "seconds"):
            a[f"{stem}__{key}"] = np.asarray(v[key], float)
    np.savez_compressed(os.path.join(OUT, "r8_3a.npz"), **a)
    # Axis and all-angle sums on every second energy
    a = {}
    for stem, v in _runs(z, "r8_3b_").items():
        E = np.asarray(v["energies"], float)
        S = np.asarray(v["dPdEdOmega"], float)
        a[f"{stem}__grid"] = np.array([E[0], E[-1], E.size], float)
        a[f"{stem}__axis"] = (S[:, 0] + S[:, -1]).astype(np.float32)[::2]
        a[f"{stem}__all"] = S.sum(axis=1).astype(np.float32)[::2]
        for key in ("intensity", "weight", "m", "seconds"):
            a[f"{stem}__{key}"] = np.asarray(v[key], float)
    np.savez_compressed(os.path.join(OUT, "r8_3b.npz"), **a)
    # R8-4
    a = {}
    for stem, v in _runs(z, "r8_4_").items():
        for key, val in v.items():
            a[f"{stem}__{key}"] = np.asarray(val)
    np.savez_compressed(os.path.join(OUT, "r8_4.npz"), **a)
    # The dipoles
    for fam in ("r8_5_", "r8_6_"):
        a = {}
        for stem, v in _runs(z, fam).items():
            for key, val in v.items():
                val = np.asarray(val)
                a[f"{stem}__{key}"] = val.astype(np.float32) if (val.ndim and val.size >= 200 and key != "t") else val
        np.savez_compressed(os.path.join(OUT, fam[:-1] + ".npz"), **a)
    for f in sorted(os.listdir(OUT)):
        print(f, os.path.getsize(os.path.join(OUT, f)))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        import lzma
        import shutil
        import tempfile
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "src"))
        from ultrafastq.data import fetch
        src = fetch("long-runs-2026-10-10-bunching-photoelectrons") / "results_round8_compact.npz.xz"
        with tempfile.TemporaryDirectory() as tmp:
            npz = os.path.join(tmp, "results_round8_compact.npz")
            with lzma.open(src) as fin, open(npz, "wb") as fout:
                shutil.copyfileobj(fin, fout)
            main(npz)
