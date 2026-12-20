# SPDX-License-Identifier: MIT
"""Formal plugin interfaces and registry.

Five runtime-checkable protocols define what the library expects from
user-supplied components:

* :class:`DriverProtocol` — ``amplitude_distribution(mean_E0)``,
  ``photon_distribution(nbar, n_max)``, ``gaussian_state(alpha)``,
  ``field_fn(...)``, ``sample_amplitudes(n, mean_E0, rng)``,
  ``field_fn_complex(alpha, mean_E0, omega, T)`` and ``name`` — the
  interface of :class:`ultrafastq.drivers.Driver`;
* :class:`MediumProtocol` — ``response(E0, omega, **kw) -> dict`` with the
  keys ``harmonics``, ``spectrum``, ``amplitude``, ``ionization_fraction``;
* :class:`DetectorProtocol` — ``measured_distribution(pn) -> array`` (photon-
  number statistics to recorded statistics);
* :class:`ObjectiveProtocol` — ``evaluate(result) -> float`` for design and
  optimization;
* :class:`ValidatorProtocol` — ``check() -> ValidationResult``-like object
  with ``passed``, ``measured``, ``kind``.

:func:`register_plugin` / :func:`get_plugin` provide a name registry, and
:func:`discover_entry_points` loads third-party plugins declared under the
``ultrafastq.plugins`` entry-point group.  :func:`check_plugin` verifies
that an object satisfies a protocol and reports the missing members.

Plugin API 1.0 (:data:`PLUGIN_API`, ``docs/plugin_api.md``) has fifteen kinds of plugin (:data:`PROTOCOLS`): the
drivers, media, detectors, objectives, validators, sources, representations and observables of the cores, and the
response model, the route, the scaling law, the question, the measured dataset, the reproduction protocol and the
independent code.  A plugin declares a
manifest (:class:`PluginManifest`; ``[tool.ultrafastq.plugin]`` of its pyproject.toml, or ``PLUGIN_MANIFEST`` of its
module): its kind, its place in the model hierarchy, its approximations and capabilities, and its evidence (records of
the validation suite or of the plugin, identities, tests).  :func:`contract_check` is the contract harness: the
manifest validated, the protocol's members, the behaviour the kind promises, and the plugin's evidence run (its records
with their evidence classes).  :func:`plugin_catalogue` lists the registered plugins with their manifests and evidence,
:func:`builtin_catalogue` the library's own implementations of each kind, and :func:`new_plugin` writes a new plugin
from the template (``ultrafastq plugin list|check|new``).  An entry point may name a ``register`` function, which
registers what the plugin provides itself (a medium and its validation record, say).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Protocol, runtime_checkable


@runtime_checkable
class DriverProtocol(Protocol):
    name: str

    def amplitude_distribution(self, mean_E0: float, n_points: int = 800) -> Any: ...
    def photon_distribution(self, nbar: float, n_max: int) -> Any: ...
    def gaussian_state(self, alpha: complex) -> Any: ...
    def field_fn(self, *args, **kwargs) -> Callable: ...
    def sample_amplitudes(self, n: int, mean_E0: float, rng) -> Any: ...
    def field_fn_complex(self, alpha: complex, mean_E0: float, omega: float, T: float) -> Callable: ...


@runtime_checkable
class MediumProtocol(Protocol):
    name: str

    def response(self, E0: float, omega: float, **kwargs) -> dict: ...


@runtime_checkable
class DetectorProtocol(Protocol):
    def measured_distribution(self, pn: Any) -> Any: ...


@runtime_checkable
class ObjectiveProtocol(Protocol):
    def evaluate(self, result: dict) -> float: ...


@runtime_checkable
class ValidatorProtocol(Protocol):
    def check(self) -> Any: ...


@runtime_checkable
class SourceProtocol(Protocol):
    """An EmissionSource (correlations.EmissionSource): cumulants(order) and capability()."""

    def cumulants(self, order: int = 2) -> Any: ...

    def capability(self) -> Any: ...


@runtime_checkable
class RepresentationProtocol(Protocol):
    """A state representation: ``moments(order)``, the member the contract checks (the moment record of
    ``states.protocol.Moments``, or a declared refusal). The library's Gaussian and hybrid states implement the whole of
    ``states.protocol.StateProtocol`` (reduction, channels, measurement, conversion)."""

    def moments(self, order: int = 2) -> Any: ...


@runtime_checkable
class ObservableProtocol(Protocol):
    """An observable with declared requirements (observables.Observable)."""

    name: str
    requires: Any

    def evaluate(self, state: Any, **kw: Any) -> Any: ...


PROTOCOLS = {"driver": DriverProtocol, "medium": MediumProtocol, "detector": DetectorProtocol,
             "objective": ObjectiveProtocol, "validator": ValidatorProtocol, "source": SourceProtocol,
             "representation": RepresentationProtocol, "observable": ObservableProtocol}
REQUIRED_RESPONSE_KEYS = ("harmonics", "spectrum", "amplitude", "ionization_fraction")

_REGISTRY: Dict[str, Dict[str, Any]] = {k: {} for k in PROTOCOLS}


def check_plugin(obj: Any, kind: str) -> dict:
    """Whether ``obj`` has the members of the protocol of ``kind`` (:func:`protocol_members`), and which it misses.

    A class is judged by what its instances have: a member that the class itself lacks (``name`` set in ``__init__``,
    say) is looked for on an instance built with no arguments.  A class that cannot be built without arguments is
    judged by its class attributes alone, so such a class gives the members it would set in ``__init__`` as class
    attributes (or is registered as an instance)."""
    proto = PROTOCOLS[kind]
    missing = [m for m in protocol_members(kind) if not hasattr(obj, m)]
    if missing and isinstance(obj, type):
        try:
            instance = obj()
        except Exception:                                      # noqa: BLE001  (not buildable without arguments)
            instance = None
        if instance is not None:
            missing = [m for m in missing if not hasattr(instance, m)]
            return {"kind": kind, "satisfies": isinstance(instance, proto) and not missing, "missing": missing}
    return {"kind": kind, "satisfies": isinstance(obj, proto) and not missing, "missing": missing}


def register_plugin(kind: str, name: str, obj: Any, strict: bool = True) -> None:
    if kind not in PROTOCOLS:
        raise ValueError(f"unknown plugin kind {kind!r}; choose from {sorted(PROTOCOLS)}")
    rep = check_plugin(obj, kind)
    if strict and not rep["satisfies"]:
        raise TypeError(f"{name!r} does not satisfy {kind} protocol; missing {rep['missing']}")
    _REGISTRY[kind][name] = obj
    from .citation import note  # plugins are credited by ultrafastq.cite
    note("plugin", f"{kind}/{name}")


def get_plugin(kind: str, name: str) -> Any:
    return _REGISTRY[kind][name]


def list_plugins(kind: str) -> list:
    return sorted(_REGISTRY[kind])


#: The kinds whose registry holds classes: a recipe builds the object from the class with its ``args``
#: (``recipes.run_recipe``), as it does for the library's own drivers and media.
_CLASS_KINDS = ("driver", "medium")
#: What an entry point that failed is reported as, before its reason (:func:`discover_entry_points`).
_FAILED = "failed: "


def discover_entry_points(group: str = "ultrafastq.plugins") -> dict:
    """Load plugins declared as ``[project.entry-points."ultrafastq.plugins"]``
    ``name = "module:object"``: an object that exposes ``plugin_kind`` is registered under its kind; a function (plugin
    API 1.0: ``register``) is called and registers what it provides itself.  A class with ``plugin_kind`` is
    registered as the class for a driver or a medium (a recipe builds it with its ``args``) and
    as an instance built with no arguments for the other kinds.

    Returns ``{name: kind}`` (the kind of a registering function is its module's manifest's, else ``"registered"``).
    An entry point that cannot be loaded, whose function raises, or that names neither is not skipped in silence: it
    is returned as ``"failed: <reason>"``, with a ``RuntimeWarning``."""
    import warnings
    found = {}
    try:
        from importlib.metadata import entry_points
        eps = entry_points(group=group)
    except Exception:
        return found
    for ep in eps:
        try:
            obj = ep.load()
            kind = getattr(obj, "plugin_kind", None)
            if kind in PROTOCOLS:
                is_class = isinstance(obj, type)
                register_plugin(kind, ep.name, obj if (is_class and kind in _CLASS_KINDS) else (obj() if is_class else obj),
                                strict=False)
                found[ep.name] = kind
            elif callable(obj) and not isinstance(obj, type):
                obj()
                import sys as _sys
                mod = _sys.modules.get(getattr(obj, "__module__", ""))
                found[ep.name] = getattr(mod, "PLUGIN_MANIFEST", {}).get("kind", "registered")
            else:
                raise TypeError(f"{ep.value} is neither an object with plugin_kind (one of {', '.join(sorted(PROTOCOLS))}) "
                                "nor a function that registers the plugin")
        except Exception as exc:                               # noqa: BLE001  (reported, not raised: the others load)
            found[ep.name] = f"{_FAILED}{type(exc).__name__}: {exc}"
            warnings.warn(f"the plugin entry point {ep.name!r} ({getattr(ep, 'value', '?')}) was not loaded: "
                          f"{type(exc).__name__}: {exc}", RuntimeWarning, stacklevel=2)
    return found


_BUILTIN_DRIVERS = ("CoherentDriver", "ThermalDriver", "BSVDriver", "SqueezedDriver", "AmplitudeSqueezedDriver",
                    "PhaseSqueezedDriver", "PumpProbeDriver")
_BUILTIN_MEDIA = ("GasJet", "BlochSolid", "SemiconductorMedium", "MottInsulator", "PlasmaMirror", "TDSEAtom1D", "SBEMedium")


def register_builtin_plugins() -> dict:
    """Register the library's own drivers and media so that recipes can
    refer to them by name."""
    from . import drivers as D
    from . import media as M
    for name in _BUILTIN_DRIVERS:
        if hasattr(D, name):
            _REGISTRY["driver"][name] = getattr(D, name)
    for name in _BUILTIN_MEDIA:
        if hasattr(M, name):
            _REGISTRY["medium"][name] = getattr(M, name)
    return {k: sorted(v) for k, v in _REGISTRY.items() if v}


@runtime_checkable
class ResponseModelProtocol(Protocol):
    """An electron model as a response model (``qo_core.ResponseModel``): ``name``, ``capabilities`` and
    ``response(fields, observables) -> ResponseBatch``.  A registered response model is usable by every route of
    ``qhhg.routes`` whose needs its capabilities cover."""
    name: str
    capabilities: frozenset

    def response(self, fields, observables): ...


@runtime_checkable
class RouteProtocol(Protocol):
    """A route (``qo_core.registry``): a callable returning a ``qo_core.RouteResult`` with a stated ordering."""
    def __call__(self, *args, **kwargs): ...


# ----------------------------------------------------------------------------------------- plugin API 1.0
#: The version of the plugin API (semantic versioning, separate from the library's): within a major version the
#: protocols only grow; a removal is announced one minor version ahead (``docs/plugin_api.md``).
PLUGIN_API = "1.0"


@runtime_checkable
class LawProtocol(Protocol):
    """A scaling law (``theory.laws.ScalingLaw``): its parameters, its domain, where it is derived, and its value."""
    name: str
    parameters: Any
    derived_in: str

    def domain(self, **kw: Any) -> bool: ...
    def evaluate(self, **kw: Any) -> float: ...


@runtime_checkable
class QuestionProtocol(Protocol):
    """A question of the question layer (``questions.Question``): its direction, routes, evidence and answer."""
    name: str
    direction: str
    summary: str
    routes: Any
    evidence: Any

    def answer(self, *args: Any, **kwargs: Any) -> Any: ...


@runtime_checkable
class DatasetProtocol(Protocol):
    """Measured data in uqdata 1.0 (``expdata.uqdata.Dataset``): the experiment, the detector, the data, the licence and
    the provenance, with ``validate()`` listing its schema errors."""
    key: str
    experiment: Any
    detector: Any
    data: Any
    licence: Any
    provenance: Any

    def validate(self) -> list: ...


@runtime_checkable
class ReproductionProtocolProtocol(Protocol):
    """A registered reproduction protocol (``benchmarks.protocols.ReproductionProtocol``): the record and dataset it
    governs, its statistic and criteria."""
    name: str
    record: str
    dataset: str
    statistic: str
    criteria: Any

    def criterion(self, check: str) -> Any: ...


@runtime_checkable
class ExternalCodeProtocol(Protocol):
    """An independent code (``benchmarks.independent_codes.ExternalCode``): an installed package or stored outputs,
    with its reference and whether it was written independently of the library."""
    key: str
    name: str
    kind: str
    reference: str
    independent: bool


PROTOCOLS.update({"response_model": ResponseModelProtocol, "route": RouteProtocol, "law": LawProtocol,
                  "question": QuestionProtocol, "dataset": DatasetProtocol,
                  "reproduction_protocol": ReproductionProtocolProtocol, "external_code": ExternalCodeProtocol})
for _k in PROTOCOLS:
    _REGISTRY.setdefault(_k, {})
#: The part of the library each kind of plugin extends.
PROTOCOL_ORIGINS = {"driver": "drivers", "medium": "media", "detector": "detectors", "objective": "inverse design",
                    "validator": "the validation suite", "source": "the cores (correlations.EmissionSource)",
                    "representation": "the cores (states.StateProtocol)", "observable": "the cores (observables.Observable)",
                    "response_model": "the theory core", "route": "the theory core", "law": "the theory core",
                    "question": "the questions", "dataset": "the evidence", "reproduction_protocol": "the evidence",
                    "external_code": "the evidence"}
#: The keys of a manifest, ``[tool.ultrafastq.plugin]`` of the plugin's pyproject.toml (or ``PLUGIN_MANIFEST``).
MANIFEST_KEYS = ("name", "api", "kind", "level", "approximations", "capabilities", "evidence")
#: What a manifest's evidence names: a record of the validation suite or of the plugin, an identity, or a test.
EVIDENCE_PREFIXES = ("records/", "identities/", "tests/")
#: The plugin template of ``ultrafastq plugin new`` (package data of the library).
TEMPLATE_DIR = Path(__file__).resolve().parent / "plugin_template"


def protocol_members(kind: str) -> tuple:
    """The members a plugin of ``kind`` must have (the same on every supported Python: the protocol's annotated
    attributes and its methods)."""
    proto = PROTOCOLS[kind]
    attrs = getattr(proto, "__protocol_attrs__", None)
    if attrs is None:                                         # Python < 3.12
        attrs = set(getattr(proto, "__annotations__", {}))
        attrs |= {k for k, v in vars(proto).items() if callable(v) and (not k.startswith("_") or k == "__call__")}
    return tuple(sorted(attrs))


@dataclass(frozen=True)
class PluginManifest:
    """What a plugin declares beside its entry point: its name, the API it implements, its kind (a key of
    :data:`PROTOCOLS`), its place in the model hierarchy, its approximations and capabilities, and its evidence."""
    name: str
    api: str
    kind: str
    level: str = ""
    approximations: tuple = ()
    capabilities: tuple = ()
    evidence: tuple = ()

    def problems(self) -> list:
        """What is wrong with the manifest (an empty list when it is valid for this library)."""
        out = []
        if not self.name:
            out.append("no name")
        m = re.fullmatch(r"(\d+)\.(\d+)", str(self.api))
        ours = tuple(int(x) for x in PLUGIN_API.split("."))
        if not m:
            out.append(f"api {self.api!r} is not MAJOR.MINOR")
        elif int(m.group(1)) != ours[0]:
            out.append(f"api {self.api} has another major version than this library's plugin API ({PLUGIN_API})")
        elif int(m.group(2)) > ours[1]:
            out.append(f"api {self.api} is newer than this library's plugin API ({PLUGIN_API})")
        if self.kind not in PROTOCOLS:
            out.append(f"kind {self.kind!r} is not one of {', '.join(sorted(PROTOCOLS))}")
        for k in ("approximations", "capabilities", "evidence"):
            if not all(isinstance(x, str) and x for x in getattr(self, k)):
                out.append(f"{k} must be a list of names")
        if not self.evidence:
            out.append("no evidence: name at least one record, identity or test")
        out += [f"evidence {e!r} names no record, identity or test (prefixes {', '.join(EVIDENCE_PREFIXES)})"
                for e in self.evidence if not str(e).startswith(EVIDENCE_PREFIXES)]
        return out

    def as_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in ((k, getattr(self, k)) for k in MANIFEST_KEYS)}


def read_manifest(source: Any) -> PluginManifest:
    """A plugin's manifest from a ``pyproject.toml`` (its ``[tool.ultrafastq.plugin]`` table), a mapping, or a module or
    object with ``PLUGIN_MANIFEST``."""
    if isinstance(source, (str, os.PathLike)):
        try:
            import tomllib
        except ImportError:                                   # Python 3.10
            import tomli as tomllib
        with open(source, "rb") as fh:
            data = tomllib.load(fh)
        table = data.get("tool", {}).get("ultrafastq", {}).get("plugin")
        if table is None:
            raise KeyError(f"{source} has no [tool.ultrafastq.plugin] table")
    elif isinstance(source, dict):
        table = source
    else:
        table = getattr(source, "PLUGIN_MANIFEST", None)
        if table is None:
            raise KeyError(f"{source!r} has no PLUGIN_MANIFEST")
    unknown = set(table) - set(MANIFEST_KEYS)
    if unknown:
        raise KeyError(f"unknown manifest keys {sorted(unknown)} (the keys are {', '.join(MANIFEST_KEYS)})")
    return PluginManifest(name=str(table.get("name", "")), api=str(table.get("api", "")), kind=str(table.get("kind", "")),
                          level=str(table.get("level", "")), approximations=tuple(table.get("approximations", ())),
                          capabilities=tuple(table.get("capabilities", ())), evidence=tuple(table.get("evidence", ())))


def _result(name: str, passed: bool, detail: str = "") -> dict:
    return {"test": name, "passed": bool(passed), "detail": detail}


def _finite(x) -> bool:
    import numpy as np
    try:
        return bool(np.all(np.isfinite(np.asarray(x, dtype=complex))))
    except (TypeError, ValueError):
        return False


def _equal(a, b) -> bool:
    import numpy as np
    try:
        return bool(np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True))
    except TypeError:
        return bool(np.array_equal(np.asarray(a), np.asarray(b)))


def _refusal(fn):
    """``(value, None)``, or ``(None, reason)`` when the plugin refuses (NotImplementedError, ValueError, or a
    refusal of the capability layer): a declared refusal is not a failure; a wrong value is."""
    try:
        return fn(), None
    except (NotImplementedError, ValueError) as exc:
        return None, f"refused: {exc}"
    except Exception as exc:                                   # noqa: BLE001
        if type(exc).__name__ in ("UnsupportedCapability", "RegimeViolation", "BudgetExceeded"):
            return None, f"refused: {exc}"
        raise


#: Where the contract probes a medium, in atomic units: the field amplitudes of the single response and of the second
#: element of a batch (0.03 a.u. is about 3 × 10¹³ W/cm²) and the frequency (0.057 a.u. is 800 nm).  A medium of
#: another regime names its own point in the attribute ``contract_probe`` (a mapping with ``E0``, ``omega`` and,
#: optionally, ``E0_second``, two thirds of ``E0`` by default).
_MEDIUM_PROBE = {"E0": 0.03, "E0_second": 0.02, "omega": 0.057}


def _medium_probe(obj) -> tuple:
    """``(E0, E0_second, omega)`` of the contract's probe of a medium: the object's ``contract_probe`` where it gives
    one, the library's point otherwise."""
    own = dict(getattr(obj, "contract_probe", None) or {})
    unknown = set(own) - set(_MEDIUM_PROBE)
    if unknown:
        raise KeyError(f"contract_probe names {sorted(unknown)}; its keys are {', '.join(_MEDIUM_PROBE)}")
    e0 = float(own.get("E0", _MEDIUM_PROBE["E0"]))
    second = float(own.get("E0_second", 2.0 * e0 / 3.0 if "E0" in own else _MEDIUM_PROBE["E0_second"]))
    return e0, second, float(own.get("omega", _MEDIUM_PROBE["omega"]))


def _contract_medium(obj) -> list:
    import numpy as np
    out = []
    e0, e0_second, omega = _medium_probe(obj)

    def respond():
        kw = dict(n_cycles=2, pts_per_cycle=60)
        try:
            return obj.response(e0, omega, **kw), kw
        except TypeError:                                      # a medium without the pulse keywords
            return obj.response(e0, omega), {}

    got, why = _refusal(respond)
    if got is None:                                            # the medium refuses this point: recorded, not failed
        return [_result("response at the probe point, or a declared refusal", True,
                        f"{why} (E0 = {e0:g} a.u., omega = {omega:g} a.u.; the behaviour is not checked there: a "
                        "medium of another regime names a point of its own in contract_probe)")]
    a, kw = got
    b = obj.response(e0, omega, **kw)
    missing = [k for k in REQUIRED_RESPONSE_KEYS if k not in a]
    out.append(_result("response keys", not missing, f"missing {missing}" if missing else ""))
    if missing:
        return out
    h, s = np.asarray(a["harmonics"]), np.asarray(a["spectrum"])
    out.append(_result("harmonics and spectrum on one axis", h.shape == s.shape and h.ndim == 1, f"{h.shape} {s.shape}"))
    out.append(_result("spectrum finite and non-negative", _finite(s) and bool(np.all(np.real(s) >= 0))))
    ion = a["ionization_fraction"]
    out.append(_result("ionization fraction in [0, 1]", ion is not None and 0.0 <= float(ion) <= 1.0, f"{ion}"))
    same = all(_equal(a[k], b[k]) if a[k] is not None else b[k] is None for k in REQUIRED_RESPONSE_KEYS)
    out.append(_result("deterministic (two calls equal)", same))
    if hasattr(obj, "response_batch"):
        c = obj.response_batch([e0, e0_second], omega, **kw)
        d = obj.response(e0_second, omega, **kw)
        ok = len(c) == 2 and all(np.allclose(np.asarray(c[i]["spectrum"]), np.asarray(r["spectrum"]), rtol=1e-12, atol=0)
                                 for i, r in ((0, a), (1, d)))
        out.append(_result("its batch equals its single responses", ok))
    return out


def _contract_driver(obj) -> list:
    import numpy as np
    out = []
    d, why = _refusal(lambda: obj.amplitude_distribution(0.05))
    if d is None:
        out.append(_result("amplitude distribution", True, why))
    else:
        amps, w = d[:2]
        norm = float(np.trapezoid(np.asarray(w, float), np.asarray(amps, float)))
        out.append(_result("amplitude distribution normalized (its integral is one)", _finite(w) and abs(norm - 1.0) < 1e-3,
                           f"integral {norm:.6g}"))
    s1, why = _refusal(lambda: obj.sample_amplitudes(16, 0.05, np.random.default_rng(7)))
    if s1 is None:
        out.append(_result("samples", True, why))
    else:
        s2 = obj.sample_amplitudes(16, 0.05, np.random.default_rng(7))
        out.append(_result("samples reproducible with a seeded generator", _equal(s1, s2)))
        out.append(_result("sixteen samples", np.asarray(s1).shape[0] == 16, f"{np.asarray(s1).shape}"))
    if d is None and s1 is None:
        out.append(_result("an amplitude distribution or samples", False, "the driver refuses both"))
    pn, why = _refusal(lambda: np.asarray(obj.photon_distribution(1.0, 30)))
    out.append(_result("photon distribution non-negative, at most one in total", True, why) if pn is None else
               _result("photon distribution non-negative, at most one in total",
                       bool(np.all(pn >= -1e-15)) and float(pn.sum()) <= 1 + 1e-9))
    return out


#: The observables the contract of a response model tries, in this order (the first one the model gives is checked).
_RESPONSE_OBSERVABLES = ("harmonic_intensities", "spectrum", "harmonic_amplitudes", "photoelectron_spectrum", "ionization")


def _contract_response_model(obj) -> list:
    import numpy as np
    caps = getattr(obj, "capabilities", None)
    out = [_result("capabilities: a set of names", isinstance(caps, (set, frozenset)) and all(isinstance(c, str) for c in caps),
                   ", ".join(sorted(map(str, caps or ()))))]
    omega = 0.057
    fields = [lambda t, a=a: a * np.cos(omega * np.asarray(t, float)) for a in (0.03, 0.02)]
    for o in _RESPONSE_OBSERVABLES:
        r, _ = _refusal(lambda o=o: obj.response(fields, (o,)))
        if r is None:
            continue
        rows = r[o]
        out.append(_result(f"{o}: one row per field", len(rows) == 2, f"{len(rows)} rows"))
        out.append(_result(f"{o}: finite", _finite(rows)))
        again = obj.response(fields, (o,))[o]
        out.append(_result("deterministic (two calls equal)", all(_equal(x, y) for x, y in zip(rows, again))))
        return out
    out.append(_result("an observable", False, f"refuses every observable of {', '.join(_RESPONSE_OBSERVABLES)}"))
    return out


def _contract_law(obj) -> list:
    out = []
    checks = getattr(obj, "checks", ()) or ()
    out.append(_result("names the checks that test it", bool(checks), f"{len(checks)} checks"))
    out.append(_result("names where it is derived", bool(getattr(obj, "derived_in", ""))))
    return out


def _contract_dataset(obj) -> list:
    err = obj.validate()
    return [_result("uqdata 1.0 schema", not err, "; ".join(map(str, err[:3])))]


def _contract_reproduction_protocol(obj) -> list:
    crit = list(getattr(obj, "criteria", ()))
    ok = bool(crit) and all(obj.criterion(c.id) is c for c in crit if not str(c.id).endswith("*"))
    return [_result("criteria, each found by its check", ok, f"{len(crit)} criteria")]


def _contract_external_code(obj) -> list:
    return [_result("an installed package or stored outputs", obj.kind in ("installed package", "stored outputs"), obj.kind),
            _result("names its reference", bool(obj.reference))]


def _contract_question(obj) -> list:
    return [_result("names its routes and evidence", bool(obj.routes) and bool(obj.evidence),
                    f"{len(obj.routes)} routes, {len(obj.evidence)} records")]


def _contract_representation(obj) -> list:
    import numpy as np
    m, why = _refusal(lambda: obj.moments(2))
    if m is None:
        return [_result("second moments, or a declared refusal", True, why)]
    if all(hasattr(m, k) for k in ("alpha", "normal", "pair")):
        a, n, p = (np.asarray(getattr(m, k)) for k in ("alpha", "normal", "pair"))
        k = a.size
        out = [_result("moments: alpha (M), normal and pair (M x M)", n.shape == (k, k) and p.shape == (k, k),
                       f"{a.shape} {n.shape} {p.shape}"),
               _result("moments finite", _finite(a) and _finite(n) and _finite(p))]
        m2 = obj.moments(2)
        out.append(_result("deterministic (two calls equal)", all(_equal(getattr(m, x), getattr(m2, x))
                                                                  for x in ("alpha", "normal", "pair"))))
        return out
    return [_result("second moments", m is not None, type(m).__name__)]


_CONTRACTS = {"medium": _contract_medium, "driver": _contract_driver, "response_model": _contract_response_model,
              "law": _contract_law, "dataset": _contract_dataset, "reproduction_protocol": _contract_reproduction_protocol,
              "external_code": _contract_external_code, "question": _contract_question,
              "representation": _contract_representation}


def record_results(name: str):
    """The results of a validation record named by a plugin's evidence: a record of the validation suite, or a validator
    registered by a plugin (kind ``validator``; its ``check()`` returns validation results).  ``(results, known
    failures, where)``, or ``(None, None, why)`` when no record has the name."""
    from .benchmarks.validation import _VALIDATORS
    if name in _VALIDATORS:
        from .benchmarks import run_validation_suite
        s = run_validation_suite([name])
        return s["results"], s["known_failures"], "a record of the validation suite"
    if name in _REGISTRY["validator"]:
        r = _REGISTRY["validator"][name].check()
        return (list(r) if isinstance(r, (list, tuple)) else [r]), [], "a record of the plugin"
    return None, None, "not a record of the validation suite nor a validator registered by a plugin"


#: Set by the contract harness in the process that runs a plugin's test file (to the file's name): a contract check
#: inside that run does not start another one (a plugin's own test may check the plugin against its manifest).
_EVIDENCE_RUN_ENV = "ULTRAFASTQ_EVIDENCE_RUN"
#: How long the harness waits for one test file of a plugin, in seconds.
_EVIDENCE_TEST_TIMEOUT_S = 600
#: How many directories above the module of a manifest or an object the harness looks into for a test it names.
_TEST_SEARCH_DEPTH = 6


def _module_of(obj: Any) -> Optional[types.ModuleType]:
    if isinstance(obj, types.ModuleType):
        return obj
    return sys.modules.get(getattr(obj, "__module__", None) or "")


def _module_file(obj: Any) -> Optional[Path]:
    """The source file of a module, or of the module that defines an object (or its class); None without one."""
    f = getattr(_module_of(obj), "__file__", None)
    return Path(f).resolve() if f else None


def _import_root(obj: Any) -> Optional[Path]:
    """The ``sys.path`` directory a module (or the module of an object) was imported from."""
    mod, f = _module_of(obj), _module_file(obj)
    if mod is None or f is None:
        return None
    root = f.parent
    for _ in range(mod.__name__.count(".") + (f.name == "__init__.py")):
        root = root.parent
    return root


def _locate_test(rel: str, base: Optional[Path], anchors) -> tuple:
    """Where a test file named by a manifest is: beside the pyproject.toml of a manifest given as a file (``base``);
    otherwise in the directory of the module that holds the manifest or defines the object, or in one above it, up to
    the first directory with a pyproject.toml (at most ``_TEST_SEARCH_DEPTH``).  ``(path, project directory, the
    directories looked into)``; the path is None when it is not found."""
    if base is not None:
        return ((base / rel, base, [str(base)]) if (base / rel).is_file() else (None, None, [str(base)]))
    looked: list = []
    for anchor in anchors:
        f = _module_file(anchor)
        if f is None:
            continue
        d = f.parent
        for _ in range(_TEST_SEARCH_DEPTH):
            if str(d) not in looked:
                looked.append(str(d))
            if (d / rel).is_file():
                return d / rel, d, looked
            if (d / "pyproject.toml").is_file() or d.parent == d:
                break
            d = d.parent
    return None, None, looked


def _pytest_counts(out: str) -> str:
    """The outcome counts of pytest's summary line, without its duration (a report is the same at every run)."""
    for line in reversed([ln for ln in out.splitlines() if ln.strip()]):
        hits = re.findall(r"(\d+) (passed|failed|errors?|skipped|xfailed|xpassed)\b", line)
        if hits:
            n = {("error" if k.startswith("error") else k): int(v) for v, k in hits}
            return ", ".join(f"{n[k]} {k}{'s' if k == 'error' and n[k] != 1 else ''}"
                             for k in ("passed", "failed", "error", "skipped", "xfailed", "xpassed") if k in n)
    return ""


def _run_test(rel: str, path: Path, cwd: Path, roots) -> tuple:
    """One test file of a plugin run with pytest in a new interpreter (the plugin's import root, then the library's,
    on PYTHONPATH): ``(passed, detail)``.  A test that collects nothing, fails, errs or does not finish within
    ``_EVIDENCE_TEST_TIMEOUT_S`` fails; so does one that cannot be run (no pytest)."""
    running = os.environ.get(_EVIDENCE_RUN_ENV)
    if running:
        return True, (f"not run again inside the harness's run of {running}: the harness runs every test a manifest "
                      "names, each in its own process")
    env = dict(os.environ)
    paths = [str(r) for r in roots if r is not None] + [x for x in env.get("PYTHONPATH", "").split(os.pathsep) if x]
    env.update({_EVIDENCE_RUN_ENV: rel, "PYTHONPATH": os.pathsep.join(dict.fromkeys(paths)), "PYTHONDONTWRITEBYTECODE": "1"})
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rfE", str(path)], cwd=str(cwd),
                           env=env, capture_output=True, text=True, timeout=_EVIDENCE_TEST_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return False, f"run with pytest: no result within {_EVIDENCE_TEST_TIMEOUT_S} s"
    if r.returncode != 0 and "No module named pytest" in r.stdout + r.stderr:
        return False, "not run: pytest is not installed"
    if r.returncode == 5:
        return False, "run with pytest: it collects no test"
    failures = [ln.split(" ", 1)[1].split(" - ")[0] for ln in r.stdout.splitlines() if ln.startswith(("FAILED ", "ERROR "))]
    detail = "run with pytest: " + (_pytest_counts(r.stdout) or f"exit status {r.returncode}")
    return r.returncode == 0, detail + (f"; first failure {failures[0]}" if failures else "")


#: The library's own machinery, which every plugin imports and every record runs through: no sign that a record
#: tests what a plugin uses.
_MACHINERY = ("ultrafastq.benchmarks", "ultrafastq.plugins", "ultrafastq.capability", "ultrafastq.citation")


def _plugin_packages(anchors) -> set:
    """The top-level packages of the plugin: those of the module that holds its manifest and of the object checked."""
    out = set()
    for a in anchors:
        mod = _module_of(a)
        if mod is not None and mod.__name__ not in ("builtins", "__main__"):
            out.add(mod.__name__.partition(".")[0])
    return out - {"ultrafastq"}


def _validator_modules(name: str) -> set:
    """The modules a record's validator imports (the ``from ... import`` statements of its source)."""
    import ast
    import inspect
    import textwrap

    from .benchmarks.validation import _VALIDATORS
    fn = _VALIDATORS[name]
    package = (fn.__module__ or "").rpartition(".")[0].split(".")
    out = set()
    for node in ast.walk(ast.parse(textwrap.dedent(inspect.getsource(fn)))):
        if isinstance(node, ast.ImportFrom):
            base = package[: len(package) - (node.level - 1)] if node.level else []
            out.add(".".join(base + ([node.module] if node.module else [])))
    return out


def _record_relation(name: str, anchors) -> tuple:
    """Whether a record of the validation suite bears on a plugin: ``(related, note)``.  It does when the record's
    validator calls a function of the plugin's packages, or when a module of the plugin uses a library module that
    the record tests (a plugin that wraps a library engine may name the records of that engine).  The modules a
    record tests are the dependencies of the stored suite, or, without a stored suite, the imports of its validator.
    A record that does neither still runs and counts as passed, since the manifest named it; the note says that it
    tests nothing of the plugin, and the report marks the line.  ``(None, "")`` when the record's modules are not
    known."""
    def physics(mods):
        return {m for m in mods if m and not m.startswith(_MACHINERY)}

    deps: set = set()
    try:
        from .benchmarks import runner
        deps = {d[1].partition(":")[0] for d in runner.load_stored().get(name, {}).get("deps", ()) if d[0] == "def"}
    except Exception:                                          # noqa: BLE001  (no stored suite to read)
        deps = set()
    packages = _plugin_packages(anchors)
    if any(d.partition(".")[0] in packages for d in deps):
        return True, ""
    try:
        tested = physics(deps) or physics(_validator_modules(name))
    except Exception:                                          # noqa: BLE001  (a validator without a source)
        tested = set()
    if not tested:
        return None, ""
    used = set()
    for mod_name, mod in list(sys.modules.items()):
        if mod is not None and mod_name.partition(".")[0] in packages:
            for v in list(vars(mod).values()):
                m = v.__name__ if isinstance(v, types.ModuleType) else getattr(v, "__module__", None)
                if isinstance(m, str) and m.startswith("ultrafastq."):
                    used.add(m)
    used = physics(used)
    if any(u == t or u.startswith(t + ".") or t.startswith(u + ".") for u in used for t in tested):
        return True, ""
    return False, ("; it calls no function of the plugin" + (f" ({', '.join(sorted(packages))})" if packages else "")
                   + " and tests no library module the plugin uses: it is not evidence for the plugin")


def _evidence(manifest: PluginManifest, base: Optional[Path] = None, anchors=()) -> list:
    """Run the evidence a manifest names. Records and identities run in this process. A test file (``tests/<file>``) is
    located (:func:`_locate_test`: beside the pyproject.toml of a manifest given as a file, otherwise near the source of
    the ``anchors``, the module that holds the manifest and the object checked) and run with pytest in a new
    interpreter; one that is not found fails."""
    from .benchmarks.dashboard import evidence_class
    out = []
    lib_root = _import_root(sys.modules[__name__.rpartition(".")[0]])
    if lib_root is not None and lib_root.name in ("site-packages", "dist-packages"):
        lib_root = None                                       # an installed library is found without help
    for e in manifest.evidence:
        kind, _, name = e.partition("/")
        try:
            if kind == "records":
                res, known, where = record_results(name)
                if res is None:
                    out.append({**_result(e, False, where), "classes": {}})
                    continue
                classes: Dict[str, int] = {}
                for r in res:
                    c = evidence_class(r)
                    classes[c] = classes.get(c, 0) + 1
                n_pass = sum(bool(r.passed) for r in res)
                row = {**_result(e, bool(res) and n_pass + len(known) == len(res),
                                 f"{where}: {n_pass} of {len(res)} checks"), "classes": dict(sorted(classes.items()))}
                if where == "a record of the validation suite":
                    row["related"], note = _record_relation(name, anchors)
                    row["detail"] += note
                out.append(row)
            elif kind == "identities":
                from .benchmarks.identities import IDENTITIES, run_identity_checks
                found = [i for i in IDENTITIES if i.key == name]
                if not found:
                    out.append({**_result(e, False, "not an identity of the registry"), "classes": {}})
                    continue
                r = run_identity_checks(found, static=False)[0]
                out.append({**_result(e, bool(r["agree"]) and not r["error"], str(r["error"] or r["note"] or "")),
                            "classes": {"identity": 1}})
            elif kind == "tests":
                path, project, looked = _locate_test(e, base, anchors)
                if path is None:
                    where = (f"beside {base / 'pyproject.toml'}" if base is not None else
                             f"in {looked[0]}" if len(looked) == 1 else
                             f"in {looked[0]} or the {len(looked) - 1} directories above it, up to {looked[-1]}" if looked
                             else "anywhere: neither the manifest nor the object has a source file to look beside")
                    out.append({**_result(e, False, f"not found {where}"), "classes": {}})
                    continue
                roots = [*(_import_root(a) for a in anchors), project / "src" if (project / "src").is_dir() else project,
                         lib_root]
                passed, detail = _run_test(e, path, project, roots)
                out.append({**_result(e, passed, detail), "classes": {}})
            else:
                out.append({**_result(e, False, "names no record, identity or test"), "classes": {}})
        except Exception as exc:                               # noqa: BLE001  (reported, not raised)
            out.append({**_result(e, False, f"{type(exc).__name__}: {exc}"), "classes": {}})
    return out


def contract_check(obj: Any, kind: Optional[str] = None, *, manifest: Any = None, evidence: bool = True) -> dict:
    """The contract harness of plugin API 1.0: the manifest validated (when given: a path to a pyproject.toml, a
    mapping, or a module with ``PLUGIN_MANIFEST``), the members of the kind's protocol present, the behaviour its kind
    promises (a medium: the response keys, one axis, a finite non-negative spectrum, an ionization fraction in [0, 1],
    two calls equal, a batch equal to its single responses; a driver: a normalized amplitude distribution, samples
    reproducible with a seeded generator; a response model: one finite row per field, two calls equal; a representation:
    second moments of consistent shapes, or a declared refusal; a dataset: the uqdata schema; ...), and the plugin's
    evidence (its records, of the validation suite or registered by the plugin, and its identities, run; its tests
    located beside the pyproject.toml, or near the module that holds the manifest or defines the object, and run with
    pytest in a new interpreter, a test not found failing: :func:`_evidence`). A declared refusal (NotImplementedError,
    ValueError, a refusal of the capability layer) is not a failure, for every kind: a medium that refuses the probe
    point (800 nm at about 3 × 10¹³ W/cm²; a medium of another regime names its own in ``contract_probe``) passes with the reason
    recorded. A record of the validation suite that neither calls the plugin nor tests a library module the plugin
    uses runs and passes, with ``related`` False and a note in its detail. ``passed`` is the conjunction. Without a
    manifest, ``manifest`` lists no problem, ``manifest_given`` is False and the verdict comes from the protocol and
    the contract."""
    m = read_manifest(manifest) if manifest is not None else None
    base = Path(manifest).resolve().parent if isinstance(manifest, (str, os.PathLike)) else None
    anchors = ([manifest] if m is not None and base is None and not isinstance(manifest, dict) else []) + [obj]
    kind = kind or (m.kind if m else None) or getattr(obj, "plugin_kind", None)
    if kind not in PROTOCOLS:
        raise ValueError(f"unknown plugin kind {kind!r}; choose from {sorted(PROTOCOLS)}")
    report = {"kind": kind, "api": PLUGIN_API, "manifest": m.problems() if m else [], "manifest_given": m is not None,
              "conformance": check_plugin(obj, kind), "contract": [], "evidence": []}
    if m and m.kind != kind:
        report["manifest"].append(f"the manifest declares kind {m.kind!r}, the object is checked as {kind!r}")
    if report["conformance"]["satisfies"] and kind in _CONTRACTS:
        try:
            report["contract"] = _CONTRACTS[kind](obj)
        except Exception as exc:                               # noqa: BLE001  (a contract that raises fails)
            report["contract"] = [_result("the contract runs", False, f"{type(exc).__name__}: {exc}")]
    if m and evidence:
        report["evidence"] = _evidence(m, base, anchors)
    report["passed"] = (not report["manifest"] and report["conformance"]["satisfies"]
                        and all(r["passed"] for r in report["contract"] + report["evidence"]))
    return report


def contract_text(report: dict) -> str:
    """A contract report as lines of text (``ultrafastq plugin check``)."""
    lines = [f"plugin API {report['api']}, kind {report['kind']}",
             "  manifest: " + ("not given" if not report.get("manifest_given", True) else
                               "valid" if not report["manifest"] else "; ".join(report["manifest"])),
             "  protocol: " + ("satisfied" if report["conformance"]["satisfies"] else
                               "missing " + (", ".join(report["conformance"]["missing"]) or "its members"))]
    for part in ("contract", "evidence"):
        for r in report[part]:
            cls = ", ".join(f"{k} {v}" for k, v in r.get("classes", {}).items())
            mark = "FAIL" if not r["passed"] else ("NOTE" if r.get("related") is False else "PASS")
            lines.append(f"  [{mark}] {part}: {r['test']}" + (f" ({r['detail']})" if r["detail"] else "")
                         + (f" [{cls}]" if cls else ""))
    lines.append("contract: " + ("passed" if report["passed"] else "failed"))
    return "\n".join(lines)


def load_object(target: str, kind: Optional[str] = None) -> Any:
    """The object a plugin target names, ``module:attribute`` (``ultrafastq plugin check``): a class is made with no
    arguments; a function that does not itself satisfy the protocol of ``kind`` is called with no arguments (an
    example of a representation that needs data); anything else is the plugin."""
    import importlib
    mod, _, attr = target.partition(":")
    obj = importlib.import_module(mod)
    for a in filter(None, attr.split(".")):
        obj = getattr(obj, a)
    if isinstance(obj, type):
        return obj()
    if callable(obj) and not hasattr(obj, "plugin_kind") and not (kind in PROTOCOLS and check_plugin(obj, kind)["satisfies"]):
        return obj()
    return obj


def new_plugin(name: str, outdir: Any = ".", *, package: Optional[str] = None, overwrite: bool = False) -> list:
    """A new plugin from the template (``ultrafastq plugin new NAME``) in ``outdir/NAME``: the distribution ``NAME``
    with the module ``package`` (default: ``NAME`` in lower case, ``-`` as ``_``): a medium, its validation record, its
    tests against the contract, its manifest, CI against the latest and the development version of the library, and
    packaging.  Returns the files written."""
    from . import __version__
    package = package or re.sub(r"\W", "_", name.strip()).lower()
    if not package.isidentifier():
        raise ValueError(f"{package!r} is not a module name; pass package=")
    root = Path(outdir) / name
    if root.exists() and any(root.iterdir()) and not overwrite:
        raise FileExistsError(f"{root} exists and is not empty")
    subs = {"{{name}}": name, "{{package}}": package, "{{api}}": PLUGIN_API, "{{library_version}}": __version__}
    written = []
    for src in sorted(TEMPLATE_DIR.rglob("*.tmpl")):
        rel = src.relative_to(TEMPLATE_DIR).as_posix()[:-len(".tmpl")]
        rel = ("." + rel) if rel.startswith("github/") else rel.replace("src/package/", f"src/{package}/")
        text = src.read_text(encoding="utf-8")
        for k, v in subs.items():
            text = text.replace(k, v)
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text, encoding="utf-8")
        written.append(dst)
    return written


def builtin_catalogue() -> dict:
    """The library's own implementations of the kinds that have a registry, by name: the built-in models next to which
    the plugins are listed (``ultrafastq plugin list``, ``docs/plugins.md``)."""
    from . import drivers as D
    from . import media as M
    from .benchmarks.independent_codes import CODES
    from .benchmarks.protocols import PROTOCOLS as REPRO
    from .benchmarks.validation import _VALIDATORS
    from .expdata.uqdata import list_datasets
    from .qhhg import routes as _routes  # noqa: F401  (registers the routes)
    from .qo_core import adapters as A
    from .qo_core.registry import list_routes
    from .questions import core as Q
    from .states.convert import CONVERSIONS
    from .theory.laws import list_laws
    return {"driver": [n for n in _BUILTIN_DRIVERS if hasattr(D, n)], "medium": [n for n in _BUILTIN_MEDIA if hasattr(M, n)],
            "validator": sorted(_VALIDATORS),
            "representation": sorted({x for edge, fn in CONVERSIONS.items()               # the nodes of the library's own
                                      if (getattr(fn, "__module__", "") or "").startswith("ultrafastq.") for x in edge}),
            "response_model": [n for n in ("MediumResponse", "SFAResponse", "QEDSemiclassicalResponse") if hasattr(A, n)],
            "route": sorted(list_routes()), "law": sorted(list_laws()), "question": sorted(Q._QUESTIONS),
            "dataset": sorted(list_datasets()), "reproduction_protocol": sorted(REPRO), "external_code": sorted(CODES)}


def _manifest_of(obj: Any) -> Optional[PluginManifest]:
    """The manifest of a registered object: its own ``PLUGIN_MANIFEST``, or that of its module or of a package holding
    the module (``None`` for the library's own objects)."""
    import sys as _sys
    if hasattr(obj, "PLUGIN_MANIFEST"):
        return read_manifest(obj)
    name = getattr(obj, "__module__", "") or ""
    while name:
        mod = _sys.modules.get(name)
        if mod is not None and hasattr(mod, "PLUGIN_MANIFEST"):
            return read_manifest(mod)
        name = name.rpartition(".")[0]
    return None


def plugin_catalogue(entries: Optional[dict] = None, *, evidence: bool = False) -> list:
    """The plugins of the registry with their manifests (``PLUGIN_MANIFEST`` of the object, of its module or of a package
    holding it): kind, name, level, approximations, capabilities and evidence.  An object registered under another kind
    than its manifest's (a plugin's validation record, say) is ``part_of`` that plugin.  With ``evidence=True`` the
    evidence of every plugin is run, and its row carries the evidence classes of its records (CF, MP, IC, RD, MI, ...)
    and whether all of it passed."""
    rows = []
    for kind, reg in (entries or _REGISTRY).items():
        for name, obj in sorted(reg.items()):
            try:
                m = _manifest_of(obj)
            except (KeyError, TypeError):
                m = None
            row = {"kind": kind, "name": name, "module": getattr(obj, "__module__", "") or "",
                   "manifest": None if m is None else m.as_dict()}
            if m is not None and m.kind != kind:
                row["part_of"] = m.name
            elif evidence and m is not None:
                ev = _evidence(m, anchors=[obj])
                classes: Dict[str, int] = {}
                for r in ev:
                    for c, n in r.get("classes", {}).items():
                        classes[c] = classes.get(c, 0) + n
                row.update({"evidence": ev, "classes": dict(sorted(classes.items())), "evidence_passed": all(r["passed"] for r in ev)})
            rows.append(row)
    return rows


def protocols_markdown() -> str:
    """The table of the protocols of plugin API 1.0 (the generated section of ``docs/plugin_api.md``)."""
    lines = ["| Kind | Protocol | Members | Extends | Contract beyond the members |", "|---|---|---|---|---|"]
    for kind, proto in PROTOCOLS.items():
        doc = (_CONTRACTS[kind].__name__ if kind in _CONTRACTS else "")
        lines.append(f"| `{kind}` | `{proto.__name__}` | {', '.join(f'`{m}`' for m in protocol_members(kind))} | "
                     f"{PROTOCOL_ORIGINS.get(kind, '')} | {_CONTRACT_SUMMARY.get(kind, '—') if doc else '—'} |")
    return "\n".join(lines) + "\n"


_CONTRACT_SUMMARY = {
    "medium": "the response keys; harmonics and spectrum on one axis; a finite non-negative spectrum; an ionization fraction "
              "in [0, 1]; two calls equal; a batch equal to its single responses",
    "driver": "a normalized amplitude distribution; samples reproducible with a seeded generator; a photon distribution "
              "non-negative and at most one in total (each may be refused)",
    "response_model": "capabilities a set of names; one finite row per field for the first observable it gives; two calls equal",
    "representation": "second moments of consistent shapes, finite and deterministic, or a declared refusal",
    "law": "names the checks that test it and where it is derived",
    "question": "names its routes and its evidence",
    "dataset": "the uqdata 1.0 schema",
    "reproduction_protocol": "criteria, each found by its check",
    "external_code": "an installed package or stored outputs; names its reference",
}


def draws_text(draws: Optional[dict]) -> str:
    """How the visual layer draws a plugin's object, in words (``viz.adapters.drawing_of``): its own card and who
    registered it, a protocol's generic card, a view, or no figure with the reason."""
    how = (draws or {}).get("how")
    if not how:
        return "—"
    by, reason = draws.get("by", ""), draws.get("reason", "")      # type: ignore[union-attr]
    if how == "own card":
        return f"own card (registered by `{by}`)"
    if how == "protocol fallback":
        return f"protocol fallback (`{by}`)"
    if how == "no":
        return f"no: {reason}"
    return f"{how} (`{by}`)" if by else how


def catalogue_markdown(rows: list) -> str:
    """The plugins of a catalogue (:func:`plugin_catalogue`) as a Markdown table: manifest, evidence classes, contract,
    and how the visual layer draws the plugin's object."""
    out = ["| Plugin | Kind | Level | Approximations | Capabilities | Evidence | Classes | Contract | Draws |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        m = r.get("manifest") or {}
        if not m or r.get("part_of"):
            continue
        cls = ", ".join(f"{k} {v}" for k, v in (r.get("classes") or {}).items()) or "—"
        con = r.get("contract")
        verdict = "—" if con is None else ("passed" if con else "failed")
        out.append(f"| `{r['name']}` ({m.get('name', '')}) | {r['kind']} | {m.get('level') or '—'} | "
                   f"{'; '.join(m.get('approximations') or []) or '—'} | {', '.join(m.get('capabilities') or []) or '—'} | "
                   f"{', '.join(f'`{e}`' for e in m.get('evidence') or []) or '—'} | {cls} | {verdict} | "
                   f"{draws_text(r.get('draws'))} |")
    return "\n".join(out) + "\n"


def builtin_markdown(builtin: dict, shown: int = 12) -> str:
    """The library's own implementations of each kind (:func:`builtin_catalogue`) as a Markdown table."""
    lines = ["| Kind | Number | Names |", "|---|---|---|"]
    for kind, names in builtin.items():
        text = ", ".join(f"`{n}`" for n in names[:shown]) + (f", ... ({len(names) - shown} more)" if len(names) > shown else "")
        lines.append(f"| `{kind}` | {len(names)} | {text or '—'} |")
    return "\n".join(lines) + "\n"
