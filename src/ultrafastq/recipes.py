# SPDX-License-Identifier: MIT
"""Experiment recipes with parameter hashing and provenance.

A recipe is a YAML (or JSON) document::

    driver: {type: BSVDriver, args: {n_modes: 1}}
    medium: {type: GasJet, args: {Ip: 0.5}}
    intensity_wcm2: 1.5e14
    wavelength_nm: 800
    mode: intensity
    n_samples: 12
    response: {n_cycles: 6, pts_per_cycle: 100}

:func:`load_recipe` reads it, :func:`recipe_hash` computes the SHA-256 of
its canonical JSON form, :func:`run_recipe` executes
:func:`ultrafastq.experiment.run_experiment` and attaches a provenance
record (library version, Python and NumPy versions, git commit when the
source is a repository, UTC timestamp, recipe hash, and the preprint
provenance flags of the modules used).  Names resolve through the plugin
registry, so third-party drivers and media are usable from recipes.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np

# YAML 1.2 floats: PyYAML follows YAML 1.1, which reads 1.5e14 (no dot, no exponent sign) as a string
_YAML_FLOAT = re.compile(r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?
    |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
    |\.[0-9_]+(?:[eE][-+]?[0-9]+)?
    |[-+]?\.(?:inf|Inf|INF)
    |\.(?:nan|NaN|NAN))$""", re.X)


def _yaml_loader():
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    Loader.add_implicit_resolver("tag:yaml.org,2002:float", _YAML_FLOAT, list("-+0123456789."))
    return Loader


def load_recipe(path: str) -> dict:
    """A recipe from a YAML (``.yaml``, ``.yml``) or JSON file.

    YAML numbers are read as YAML 1.2 reads them: ``1.5e14`` is the float 1.5e14, as in JSON, so that the YAML and the
    JSON form of a recipe have the same :func:`recipe_hash`."""
    with open(path) as f:
        text = f.read()
    if path.endswith((".yaml", ".yml")):
        try:
            import yaml
        except ImportError as e:
            raise ImportError("PyYAML is needed for YAML recipes; use JSON otherwise") from e
        return yaml.load(text, Loader=_yaml_loader())
    return json.loads(text)


def canonical_json(obj: Any) -> str:
    def default(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        return str(o)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=default)


def recipe_hash(recipe: dict) -> str:
    return hashlib.sha256(canonical_json(recipe).encode()).hexdigest()


def provenance_record(recipe: Optional[dict] = None) -> dict:
    from . import __version__
    rec = {"library": "ultrafastq", "version": __version__, "python": platform.python_version(),
           "numpy": np.__version__, "platform": platform.platform(),
           "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        commit = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        rec["git_commit"] = commit.stdout.strip() if commit.returncode == 0 else None
    except Exception:
        rec["git_commit"] = None
    if recipe is not None:
        rec["recipe_hash"] = recipe_hash(recipe)
    return rec


def _build(kind: str, spec: dict):
    from .plugins import _REGISTRY, register_builtin_plugins
    if not _REGISTRY[kind]:
        register_builtin_plugins()
    cls = _REGISTRY[kind].get(spec["type"])
    if cls is None:
        raise KeyError(f"unknown {kind} {spec['type']!r}; registered: {sorted(_REGISTRY[kind])}")
    if not callable(cls):
        raise TypeError(f"the {kind} {spec['type']!r} is registered as an instance; a recipe builds its object from the "
                        "registered class with the recipe's args: register the class")
    return cls(**spec.get("args", {}))


def run_recipe(recipe: dict, rng: Optional[np.random.Generator] = None) -> dict:
    from .experiment import run_experiment
    from .utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
    driver = _build("driver", recipe["driver"])
    medium = _build("medium", recipe["medium"])
    E0 = intensity_wcm2_to_E0_au(float(recipe["intensity_wcm2"]))
    omega = wavelength_nm_to_omega_au(float(recipe.get("wavelength_nm", 800.0)))
    kw = dict(recipe.get("response", {}))
    out = run_experiment(driver, medium, E0, omega, mode=recipe.get("mode", "intensity"),
                         n_samples=int(recipe.get("n_samples", 12)), rng=rng, **kw)
    out["provenance"] = provenance_record(recipe)
    out["recipe"] = recipe
    return out
