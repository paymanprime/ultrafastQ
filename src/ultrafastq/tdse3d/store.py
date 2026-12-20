# SPDX-License-Identifier: MIT
"""Content-keyed run store of the 3D solver (plan F9 and Section 5.4).

A run is identified by the SHA-256 of its full specification: potential, initial state, pulse (definition, omega, N_c,
CEP), grid and absorber, gauge, time step, sampling, library version and back-end. Each entry is ``<key>.npz`` (time
series: t, acceleration, dipole, norm) and ``<key>.json`` (the specification, the final observables and provenance), so
node sets and repeated scans share runs, as the run directories of the cluster pipeline did.

A run's convergence certificates (``uq.Certificate`` or its ``to_dict``) are stored with it (``put(..., certificates=)``
or :meth:`RunStore.attach_certificate`) and returned with it by :meth:`RunStore.get`, so a run that is reused carries
its certificates.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path as _Path
from typing import Any, Iterable, Optional, Union, cast

import numpy as np

__all__ = ["RunStore", "run_key"]


def _canon(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _canon(v) for k, v in sorted(x.items())}
    if isinstance(x, (list, tuple)):
        return [_canon(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer, int)) and not isinstance(x, bool):
        return int(x)
    return x


def _cert_dict(c: Any) -> dict[str, Any]:
    return cast(dict[str, Any], _canon(dict(c.to_dict() if hasattr(c, "to_dict") else c)))


def run_key(spec: dict[str, Any]) -> str:
    """SHA-256 of the canonical JSON of a run specification."""
    return hashlib.sha256(json.dumps(_canon(spec), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class RunStore:
    def __init__(self, path: str) -> None:
        self.path = str(path)
        os.makedirs(self.path, exist_ok=True)
        self.hits = 0
        self.misses = 0

    def _files(self, key: str) -> tuple[str, str]:
        return os.path.join(self.path, key + ".npz"), os.path.join(self.path, key + ".json")

    def get(self, spec: dict[str, Any]) -> Optional[dict[str, Any]]:
        key = run_key(spec)
        f_npz, f_json = self._files(key)
        if not (os.path.exists(f_npz) and os.path.exists(f_json)):
            self.misses += 1
            return None
        z = np.load(f_npz)
        meta = json.loads(_Path(f_json).read_text())
        self.hits += 1
        return {**{k: z[k] for k in z.files}, **meta["observables"], "key": key, "meta": meta,
                "certificates": list(meta.get("certificates", []))}

    def put(self, spec: dict[str, Any], run: dict[str, Any], observables: dict[str, Any], provenance: Optional[dict[str, Any]] = None,
            certificates: Optional[Iterable[Any]] = None) -> str:
        key = run_key(spec)
        f_npz, f_json = self._files(key)
        np.savez(f_npz + ".tmp.npz", **{k: np.asarray(run[k]) for k in ("t", "acceleration", "dipole", "norm")})  # type: ignore[arg-type]  # mypy matches the ** keys against allow_pickle
        os.replace(f_npz + ".tmp.npz", f_npz)                      # atomic, as the cluster workers wrote
        meta = {"key": key, "spec": _canon(spec), "observables": _canon(observables),
                "provenance": {"created": time.strftime("%Y-%m-%dT%H:%M:%S"), **(provenance or {})},
                "certificates": [_cert_dict(c) for c in (certificates or ())]}
        self._write_meta(f_json, meta)
        return key

    def _write_meta(self, f_json: str, meta: dict[str, Any]) -> None:
        with open(f_json + ".tmp", "w") as fh:
            json.dump(meta, fh, indent=1)
        os.replace(f_json + ".tmp", f_json)

    def attach_certificate(self, spec: Union[str, dict[str, Any]], certificate: Any) -> str:
        """Store a convergence certificate with a run already in the store (``spec`` or its key); a certificate of the
        same parameter and schedule replaces the earlier one.  Returns the key."""
        key = spec if isinstance(spec, str) else run_key(spec)
        _, f_json = self._files(key)
        if not os.path.exists(f_json):
            raise KeyError(f"no run {key[:12]} in the store")
        meta = json.loads(_Path(f_json).read_text())
        c = _cert_dict(certificate)
        kept = [x for x in meta.get("certificates", []) if (x.get("parameter"), x.get("schedule")) != (c.get("parameter"), c.get("schedule"))]
        meta["certificates"] = kept + [c]
        self._write_meta(f_json, meta)
        return key

    def certificates(self, spec: Union[str, dict[str, Any]]) -> list[dict[str, Any]]:
        """The certificates stored with a run (``spec`` or its key); empty when the run or its certificates are absent."""
        key = spec if isinstance(spec, str) else run_key(spec)
        _, f_json = self._files(key)
        return list(json.loads(_Path(f_json).read_text()).get("certificates", [])) if os.path.exists(f_json) else []

    def keys(self) -> list[str]:
        return sorted(f[:-5] for f in os.listdir(self.path) if f.endswith(".json"))
