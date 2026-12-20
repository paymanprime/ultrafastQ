# SPDX-License-Identifier: MIT
"""Checkpoints of the 3D solvers on disk.

``TDSE3D.run`` and ``TDSE3DFEDVR.run`` stop after ``stop_after`` output samples and return a checkpoint, a dict with the
state, the records so far and the position in the run; ``resume=`` continues it, and the result equals the
uninterrupted run's. These two functions write such a dict to one ``.npz`` file and read it back:

* ``None`` values are left out and come back as ``None`` (``ground_population_t`` of a run without ``record_ground``);
* the nested surface record (``"surface"``: R, t, phi, dphi, A) is stored under ``surface__<key>``;
* the file is written to a temporary name and renamed, so a job killed while writing leaves the previous checkpoint.

Cluster jobs that may outlast their wall time loop over segments, writing a checkpoint after each, and resume from it
when restarted (``docs/long_runs/2026-10-15_bunching_400_samples/specification.md``)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Union

import numpy as np

__all__ = ["save_checkpoint", "load_checkpoint"]

_OPTIONAL = ("ground_population_t", "surface")


def save_checkpoint(path: Union[str, os.PathLike[str]], checkpoint: dict[str, Any]) -> Path:
    """Write ``checkpoint`` (a solver's checkpoint dict) to ``path`` atomically; returns the path."""
    path = Path(path)
    arrays: dict[str, Any] = {}
    for key, val in checkpoint.items():
        if val is None:
            continue
        if key == "surface":
            for k2, v2 in val.items():
                arrays[f"surface__{k2}"] = np.asarray(v2)
        else:
            arrays[key] = np.asarray(val)
    tmp = path.with_name(path.name + ".tmp.npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
    return path


def load_checkpoint(path: Union[str, os.PathLike[str]]) -> dict[str, Any]:
    """Read a checkpoint written by :func:`save_checkpoint` into the dict that ``resume=`` takes."""
    z = np.load(Path(path), allow_pickle=False)
    out: dict[str, Any] = {k: None for k in _OPTIONAL}
    surface = {}
    for key in z.files:
        val = z[key]
        if key.startswith("surface__"):
            surface[key[len("surface__"):]] = val
            continue
        out[key] = val.item() if val.ndim == 0 else val
    if surface:
        surface["R"] = float(surface["R"])
        out["surface"] = surface
    return out
