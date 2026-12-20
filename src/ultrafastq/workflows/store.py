# SPDX-License-Identifier: MIT
"""Content-keyed responses for workflows.

A workflow splits an ensemble into jobs, one per node of the driver's distribution: each job computes one single-shot
response of a medium and stores it under the key of its content (the medium, the field amplitude, the frequency, the
options of the response and the library version), and the job that assembles the ensemble reads the responses back.
:class:`StoredMedium` answers :func:`ultrafastq.experiment.run_experiment` from the store, through the same averaging
code as a computation in one process, so the two agree bit for bit (the tests check it).  Only what the ensemble average
reads is stored: the harmonic grid, the spectrum, the complex amplitude, the ionization fraction and the ground-state
depletion; the time series of a response, which long pulses make large, are not.

This generalizes the run store of the 3D solver (:class:`ultrafastq.tdse3d.RunStore`) to any medium.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path
from typing import Optional

import numpy as np

__all__ = ["KEPT", "medium_spec", "response_key", "ResponseStore", "StoredMedium", "ensemble_requests", "all_requests"]

#: The entries of a single-shot response that the ensemble average reads, and therefore the ones a store keeps.
KEPT = ("harmonics", "spectrum", "amplitude", "ionization_fraction", "ground_state_depletion")


def _canon(x):
    if isinstance(x, dict):
        return {str(k): _canon(v) for k, v in sorted(x.items())}
    if isinstance(x, (list, tuple)):
        return [_canon(v) for v in x]
    if isinstance(x, np.ndarray):
        return _canon(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (np.integer, int)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return float(x)
    if x is None or isinstance(x, str):
        return x
    if dataclasses.is_dataclass(x) and not isinstance(x, type):      # e.g. the potentials of the 3D solver
        cls = type(x)
        return {"class": f"{cls.__module__}.{cls.__qualname__}", "fields": _canon({f.name: getattr(x, f.name) for f in dataclasses.fields(x)})}
    raise TypeError(f"{type(x).__name__} cannot enter a response key")


def medium_spec(medium) -> dict:
    """The class and the parameters of a medium (a dataclass, or an object with JSON-able attributes)."""
    cls = type(medium)
    if dataclasses.is_dataclass(medium):
        params = {f.name: getattr(medium, f.name) for f in dataclasses.fields(medium)}
    else:
        params = {k: v for k, v in vars(medium).items() if not k.startswith("_")}
    return {"class": f"{cls.__module__}.{cls.__qualname__}", "params": _canon(params)}


def response_key(medium, E0: float, omega: float, options: Optional[dict] = None) -> str:
    """SHA-256 of the canonical JSON of a response's content: the medium, E0, omega, the options and the library
    version."""
    from .. import __version__
    spec = {"medium": medium_spec(medium), "E0": float(E0), "omega": float(omega), "options": _canon(dict(options or {})),
            "library": __version__}
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class ResponseStore:
    """A directory of responses, ``<key>.npz`` (the arrays) and ``<key>.json`` (the scalars and the specification)."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)

    def files(self, key: str) -> tuple:
        return self.path / f"{key}.npz", self.path / f"{key}.json"

    def has(self, key: str) -> bool:
        return all(f.is_file() for f in self.files(key))

    def put(self, key: str, response: dict, spec: Optional[dict] = None) -> str:
        """Store the kept entries of ``response``; arrays go to the NPZ, scalars and None to the JSON (both atomic)."""
        f_npz, f_json = self.files(key)
        arrays, scalars = {}, {}
        for k in KEPT:
            if k not in response:
                continue
            v = response[k]
            if isinstance(v, np.ndarray):
                arrays[k] = v
            else:
                scalars[k] = None if v is None else float(v)
        tmp = f_npz.with_name(f_npz.name + ".tmp.npz")
        np.savez(tmp, **arrays)
        os.replace(tmp, f_npz)
        tmp = f_json.with_name(f_json.name + ".tmp")
        tmp.write_text(json.dumps({"key": key, "scalars": scalars, "spec": spec or {}}, indent=1) + "\n")
        os.replace(tmp, f_json)
        return key

    def get(self, key: str) -> dict:
        f_npz, f_json = self.files(key)
        if not (f_npz.is_file() and f_json.is_file()):
            raise KeyError(f"no response {key[:12]} in {self.path}")
        with np.load(f_npz, allow_pickle=False) as z:
            out = {k: z[k] for k in z.files}
        out.update(json.loads(f_json.read_text())["scalars"])
        return out

    def keys(self) -> list:
        return sorted(p.stem for p in self.path.glob("*.json"))


class StoredMedium:
    """A medium whose single-shot responses come from a :class:`ResponseStore`.

    Every other attribute is the wrapped medium's, so :func:`~ultrafastq.experiment.run_experiment` treats it as the
    medium itself.  ``compute=True`` computes a missing response and stores it (the jobs of a workflow); otherwise a
    missing response raises ``KeyError`` (the job that assembles an ensemble)."""

    def __init__(self, medium, store, *, compute: bool = False):
        self.__dict__["_medium"] = medium
        self.__dict__["_store"] = store if isinstance(store, ResponseStore) else ResponseStore(store)
        self.__dict__["_compute"] = bool(compute)
        self.__dict__["hits"] = 0
        self.__dict__["computed"] = 0

    def __getattr__(self, name):
        return getattr(self.__dict__["_medium"], name)

    def key(self, E0: float, omega: float, **options) -> str:
        return response_key(self._medium, E0, omega, options)

    def response(self, E0, omega, **options):
        key = self.key(E0, omega, **options)
        if self._store.has(key):
            self.__dict__["hits"] += 1
            return self._store.get(key)
        if not self._compute:
            raise KeyError(f"the response at E0 = {float(E0)!r} is not in the store {self._store.path} (key {key[:12]})")
        out = self._medium.response(E0, omega, **options)
        self._store.put(key, out, spec={"E0": float(E0), "omega": float(omega), "options": _canon(dict(options))})
        self.__dict__["computed"] += 1
        return self._store.get(key)

    def response_batch(self, E0s, omega, **options):
        return [self.response(E, omega, **options) for E in E0s]


class _Requests(Exception):
    pass


class _Recorder:
    """A medium that answers no request: it raises the first one, with its field amplitudes and options."""

    def __init__(self, medium):
        self.__dict__["_medium"] = medium

    def __getattr__(self, name):
        return getattr(self.__dict__["_medium"], name)

    def response_batch(self, E0s, omega, **options):
        raise _Requests([float(E) for E in E0s], _canon(dict(options)))

    def response(self, E0, omega, **options):
        raise _Requests([float(E0)], _canon(dict(options)))


def ensemble_requests(run, medium) -> tuple:
    """The field amplitudes and the options of the responses that ``run(medium)`` (a call of run_experiment) asks the
    medium for first, all at once: the nodes of its ensemble and, for a medium whose shots are independent
    (``independent_batch``), the coherent reference at the mean field in the same batch. A workflow computes them in
    separate jobs."""
    try:
        run(_Recorder(medium))
    except _Requests as r:
        return r.args[0], r.args[1]
    raise RuntimeError("the run asked the medium for no response")


class _AllRecorder:
    """A medium that answers every request with a placeholder response and records it (field amplitude, options):
    which responses an ensemble asks for depends on its driver and mean field, not on the responses."""

    def __init__(self, medium):
        self.__dict__["_medium"] = medium
        self.__dict__["requests"] = []

    def __getattr__(self, name):
        return getattr(self.__dict__["_medium"], name)

    @staticmethod
    def _placeholder():
        q = np.linspace(0.5, 80.0, 160)
        return {"harmonics": q, "spectrum": np.full(q.size, 1e-30), "amplitude": None, "ionization_fraction": 0.0,
                "ground_state_depletion": 0.0}

    def response(self, E0, omega, **options):
        self.__dict__["requests"].append((float(E0), _canon(dict(options))))
        return self._placeholder()

    def response_batch(self, E0s, omega, **options):
        return [self.response(E, omega, **options) for E in E0s]


def all_requests(run, medium) -> list:
    """Every response that ``run(medium)`` (a call of run_experiment) asks the medium for, in order, as (field
    amplitude, options) pairs without repetition."""
    rec = _AllRecorder(medium)
    run(rec)
    out, seen = [], set()
    for E, opts in rec.requests:
        key = (E, json.dumps(opts, sort_keys=True))
        if key not in seen:
            seen.add(key)
            out.append((E, opts))
    return out
