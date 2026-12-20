# SPDX-License-Identifier: MIT
"""HDF5/NeXus-style serialization.

Gaussian states and experiment results are written in a NeXus-like
layout — ``/entry`` with ``@NX_class = NXentry``, ``/entry/definition``,
``/entry/instrument`` (parameters), ``/entry/data`` (arrays with ``@units``
attributes) and ``/entry/provenance`` — using ``h5py`` when installed and an
``npz`` container with the same keys otherwise (the reader accepts both).
Conventions (ħ = 1, vacuum variance ½, ``xpxp`` ordering, atomic units)
are recorded as attributes so that files are self-describing.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Optional

import numpy as np

from .gaussian_multimode import MultimodeGaussianState

__all__ = ["save_state", "load_state", "save_result", "read_provenance", "describe_element", "element_from_description",
           "plain", "CONVENTION_ATTRS"]

CONVENTION_ATTRS = {"hbar": 1.0, "vacuum_variance": 0.5, "quadrature_ordering": "xpxp", "units": "atomic (a.u.)"}


def _have_h5py() -> bool:
    try:
        import h5py  # noqa: F401
        return True
    except ImportError:
        return False


def save_state(state: MultimodeGaussianState, path: str, provenance: Optional[dict] = None) -> str:
    data = {"entry/data/mean": np.asarray(state.mean, float), "entry/data/covariance": np.asarray(state.cov, float),
            "entry/data/n_modes": np.asarray(state.n_modes)}
    attrs = {"entry": {"NX_class": "NXentry", "definition": "ultrafastq:GaussianState"}, "entry/data": {**CONVENTION_ATTRS, "NX_class": "NXdata"}}
    return _write(path, data, attrs, provenance)


def load_state(path: str) -> MultimodeGaussianState:
    d = _read(path)
    return MultimodeGaussianState(d["entry/data/mean"], d["entry/data/covariance"])


def save_result(result: dict, path: str, provenance: Optional[dict] = None, keys=("harmonics", "spectrum", "amplitude_nodes", "weights")) -> str:
    data = {}
    for k in keys:
        if k in result and result[k] is not None:
            data[f"entry/data/{k}"] = np.asarray(result[k])
    params = {k: v for k, v in result.items() if isinstance(v, (int, float, str, bool)) and not isinstance(v, np.ndarray)}
    data["entry/instrument/parameters_json"] = np.asarray(json.dumps(params, default=str))
    attrs = {"entry": {"NX_class": "NXentry", "definition": "ultrafastq:ExperimentResult"}, "entry/data": {**CONVENTION_ATTRS, "NX_class": "NXdata", "signal": "spectrum", "axes": "harmonics"}}
    return _write(path, data, attrs, provenance or result.get("provenance"))


def _write(path: str, data: dict, attrs: dict, provenance: Optional[dict]) -> str:
    if provenance is not None:
        data["entry/provenance/record_json"] = np.asarray(json.dumps(provenance, default=str))
    if path.endswith(".h5") and _have_h5py():
        import h5py
        with h5py.File(path, "w") as f:
            for k, v in data.items():
                arr = np.asarray(v)
                if arr.dtype.kind in ("U", "S", "O"):            # h5py has no conversion for NumPy unicode arrays
                    f.create_dataset(k, data=np.asarray(arr.astype(str).tolist(), dtype=h5py.string_dtype()))
                else:
                    f.create_dataset(k, data=arr)
            for g, a in attrs.items():
                grp = f.require_group(g)
                for ak, av in a.items():
                    grp.attrs[ak] = av
        return path
    if path.endswith(".h5"):
        path = path[:-3] + ".npz"
    if not path.endswith(".npz"):                                      # np.savez appends it; return the file written
        path = path + ".npz"
    np.savez(path, **{k.replace("/", "__"): v for k, v in data.items()}, __attrs__=np.asarray(json.dumps(attrs)))
    return path


def _read(path: str) -> dict:
    if path.endswith(".h5"):
        import h5py
        out = {}
        with h5py.File(path, "r") as f:
            def visit(name, obj):
                if isinstance(obj, h5py.Dataset):
                    val = obj[()]
                    out[name] = val.decode() if isinstance(val, bytes) else val
            f.visititems(visit)
        return out
    if not Path(path).exists() and Path(path + ".npz").exists():     # a path as given to save, without np.savez's suffix
        path = path + ".npz"
    d = np.load(path, allow_pickle=False)
    return {k.replace("__", "/"): d[k] for k in d.files if k != "__attrs__"}


def read_provenance(path: str) -> Optional[dict]:
    d = _read(path)
    rec = d.get("entry/provenance/record_json")
    return json.loads(str(rec)) if rec is not None else None


# ---------------------------------------------------------------------------------------------------------------------
# values that keep their types through JSON
# ---------------------------------------------------------------------------------------------------------------------

#: the keys that mark an encoded value (a mapping that uses one of them as a key is stored as a list of pairs)
_TAGS = ("__ndarray__", "__complex__", "__tuple__", "__dict__", "__scalar__")


def _encode(value, where: str = "value", numpy_scalars: bool = False):
    """``value`` as JSON data from which :func:`_decode` rebuilds it.

    ``None``, booleans, integers, floats and strings are themselves; a complex number is ``{"__complex__": [re,
    im]}``; an array of numbers, booleans or strings is ``{"__ndarray__": {"dtype", "shape", "data"}}`` and comes back
    an array of that dtype and shape; a tuple is ``{"__tuple__": [...]}`` and a list a list; a mapping with string
    keys is a JSON object, and one with other keys (integers, tuples) is ``{"__dict__": [[key, value], ...]}``, so
    that its keys keep their types. A NumPy scalar becomes the Python scalar of the same value, or, with
    ``numpy_scalars=True``, ``{"__scalar__": {"dtype", "value"}}``, which comes back a NumPy scalar of that dtype. A
    dataclass instance and an object with ``to_dict()`` are stored as their mappings. Any other value raises
    ``TypeError`` naming ``where`` it sits: nothing is stored as its ``str()``."""
    import dataclasses
    v = value
    if v is None or isinstance(v, (bool, str)) and not isinstance(v, np.generic):
        return v
    if isinstance(v, np.generic):
        if v.dtype.kind not in "biufcU":
            raise TypeError(f"{where}: a NumPy scalar of dtype {v.dtype} cannot be stored")
        if numpy_scalars:
            return {"__scalar__": {"dtype": str(v.dtype), "value": _encode(v.item(), where)}}
        return _encode(v.item(), where)
    if isinstance(v, (int, float)):
        return v
    if isinstance(v, complex):
        return {"__complex__": [v.real, v.imag]}
    if isinstance(v, np.ndarray):
        kind = v.dtype.kind
        if kind not in "biufcU":
            raise TypeError(f"{where}: an array of dtype {v.dtype} cannot be stored")
        flat = v.ravel()
        data = {"re": flat.real.tolist(), "im": flat.imag.tolist()} if kind == "c" else flat.tolist()
        return {"__ndarray__": {"dtype": str(v.dtype), "shape": list(v.shape), "data": data}}
    if isinstance(v, tuple):
        return {"__tuple__": [_encode(x, f"{where}[{i}]", numpy_scalars) for i, x in enumerate(v)]}
    if isinstance(v, list):
        return [_encode(x, f"{where}[{i}]", numpy_scalars) for i, x in enumerate(v)]
    if isinstance(v, Mapping):
        items = [(k, v[k]) for k in v.keys()]
        if all(type(k) is str and k not in _TAGS for k, _ in items):
            return {k: _encode(x, f"{where}[{k!r}]", numpy_scalars) for k, x in items}
        return {"__dict__": [[_encode(k, f"{where}: the key {k!r}", numpy_scalars), _encode(x, f"{where}[{k!r}]", numpy_scalars)]
                             for k, x in items]}
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return _encode(v.to_dict() if callable(getattr(v, "to_dict", None)) else dataclasses.asdict(v), where, numpy_scalars)
    if callable(getattr(v, "to_dict", None)) and not isinstance(v, type):
        return _encode(v.to_dict(), where, numpy_scalars)
    raise TypeError(f"{where}: a value of type {type(v).__name__} cannot be stored; convert it to numbers, strings, arrays, "
                    f"tuples, lists or mappings of these")


def _decode(value):
    """The value :func:`_encode` stored."""
    v = value
    if isinstance(v, list):
        return [_decode(x) for x in v]
    if isinstance(v, dict):
        if len(v) == 1:
            (tag, body), = v.items()
            if tag == "__complex__":
                return complex(body[0], body[1])
            if tag == "__tuple__":
                return tuple(_decode(x) for x in body)
            if tag == "__dict__":
                return {_hashable(_decode(k)): _decode(x) for k, x in body}
            if tag == "__scalar__":
                return np.dtype(body["dtype"]).type(_decode(body["value"]))
            if tag == "__ndarray__":
                data = body["data"]
                if isinstance(data, dict):
                    data = np.asarray(data["re"], float) + 1j * np.asarray(data["im"], float)
                return np.asarray(data, dtype=np.dtype(body["dtype"])).reshape(tuple(body["shape"]))
        return {k: _decode(x) for k, x in v.items()}
    return v


def _hashable(key):
    return tuple(_hashable(k) for k in key) if isinstance(key, list) else key


# ---------------------------------------------------------------------------------------------------------------------
# describing and rebuilding an element
# ---------------------------------------------------------------------------------------------------------------------

#: arrays larger than this are opaque in a description: a description stays small
MAX_ARRAY = 10_000

#: constructor parameters a class keeps under another attribute
ALIASES: dict = {
    "ultrafastq.media.tdse3d.TDSEAtom3D": {"grid": "grid_spec"},
    "ultrafastq.strong_field.nondipole.PlaneWavePulse": {"frequencies": "w", "coefficients": "a"},
    "ultrafastq.strong_field.ionization_rates.RateTable": {"ionization_potential": "ip"},
    "ultrafastq.dynamics.engines.QPinemInteraction": {"n_electron": "n_e", "n_photon": "n_ph"},
    "ultrafastq.dynamics.advanced.FreeElectronCatGenerator": {"n_electron": "n_e", "n_photon": "n_ph"},
    "ultrafastq.xray_qo.nuclear.NuclearCavity": {"n_nuclei": "N"},
    "ultrafastq.media.sbe_multiband.SBEMedium": {"dk_deriv": "dk"},
}


class _Opaque(Exception):
    """A value that plain data cannot hold."""


def _class_path(obj: object) -> str:
    return f"{type(obj).__module__}.{type(obj).__qualname__}"


def _rate_table_grid(obj, defaults: dict) -> Optional[dict]:
    """The grid of a ``RateTable`` (it keeps ``log_i``, not ``i_min``, ``i_max``, ``n``): ``{}`` when it is the
    default grid (the defaults apply), else the three values read from the grid."""
    li = np.asarray(getattr(obj, "log_i", None), float)
    if li.ndim != 1 or li.size < 2:
        return None
    if np.array_equal(li, np.linspace(np.log(defaults["i_min"]), np.log(defaults["i_max"]), int(defaults["n"]))):
        return {}
    return {"i_min": float(np.exp(li[0])), "i_max": float(np.exp(li[-1])), "n": int(li.size)}


#: constructor parameters a class does not keep but that its kept state gives (``{}``: all at their defaults)
DERIVED: dict = {
    "ultrafastq.strong_field.ionization_rates.RateTable": (("i_min", "i_max", "n"), _rate_table_grid),
}


def _routine(v) -> bool:
    import functools
    import inspect
    return inspect.isroutine(v) or isinstance(v, (functools.partial, type))


def plain(value):
    """``value`` as plain data, for JSON: numbers, strings, booleans and ``None``; tuples and lists of these; numpy
    arrays up to 10⁴ elements in the array encoding of the visual layer (``{"dtype", "shape", "data"}``); mappings
    with string keys; and the description of an element-valued value (:func:`describe_element`). Anything else is
    opaque: ``{"opaque": "<type>"}``."""
    try:
        return _plain(value)
    except _Opaque as exc:
        return {"opaque": str(exc)}


def _plain(v):
    if v is None or isinstance(v, (bool, str)):
        return v
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v)
    if isinstance(v, (complex, np.complexfloating)):
        return {"complex": [float(np.real(v)), float(np.imag(v))]}
    if isinstance(v, np.ndarray):
        if v.size > MAX_ARRAY or v.dtype.kind not in "biufc":
            raise _Opaque(f"ndarray{v.shape}")
        from .viz.scene import _array_to_dict
        return {"array": _array_to_dict(v)}
    if isinstance(v, (list, tuple)):
        return {"tuple": [_plain(x) for x in v]} if isinstance(v, tuple) else [_plain(x) for x in v]
    if isinstance(v, dict):
        if not all(isinstance(k, str) for k in v):
            raise _Opaque("dict with non-string keys")
        return {"mapping": {k: _plain(x) for k, x in v.items()}}
    if str(type(v).__module__).startswith("ultrafastq.") and not _routine(v):
        d = describe_element(v)
        if d["opaque"]:
            raise _Opaque(f"{type(v).__name__} with opaque {', '.join(d['opaque'])}")
        return {"element": d}
    raise _Opaque(type(v).__name__)


def _unplain(v):
    if isinstance(v, list):
        return [_unplain(x) for x in v]
    if isinstance(v, dict):
        if set(v) == {"tuple"}:
            return tuple(_unplain(x) for x in v["tuple"])
        if set(v) == {"complex"}:
            return complex(v["complex"][0], v["complex"][1])
        if set(v) == {"array"}:
            from .viz.scene import _array_from_dict
            return _array_from_dict(v["array"])
        if set(v) == {"mapping"}:
            return {k: _unplain(x) for k, x in v["mapping"].items()}
        if set(v) == {"element"}:
            return _rebuild(v["element"], nested=True)
        if set(v) == {"opaque"}:
            raise ValueError(f"an opaque value ({v['opaque']}) cannot be rebuilt")
    return v


_MISSING = object()


def _kept(obj: object, attr: str):
    """The value the object keeps under ``attr`` (an instance attribute, a property or a slot), or ``_MISSING``: a
    method or a class attribute of the same name is not a kept value."""
    import inspect
    state = getattr(obj, "__dict__", None) or {}
    if attr in state:
        return state[attr]
    static = inspect.getattr_static(type(obj), attr, _MISSING)
    if isinstance(static, property) or type(static).__name__ in ("member_descriptor", "getset_descriptor"):
        try:
            return getattr(obj, attr)
        except Exception:                    # noqa: BLE001 - a property that fails is no kept value
            return _MISSING
    return _MISSING


def _state(obj: object) -> dict:
    return dict(getattr(obj, "__dict__", {}) or {})


def _same_state(a: object, b: object) -> bool:
    sa, sb = _state(a), _state(b)
    if set(sa) != set(sb):
        return False
    for k in sa:
        x, y = sa[k], sb[k]
        try:
            if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
                if not np.array_equal(np.asarray(x), np.asarray(y)):
                    return False
            elif x is not y and x != y:
                return False
        except Exception:                    # noqa: BLE001 - values that do not compare: not the same
            return False
    return True


def describe_element(obj: object) -> dict:
    """An element as plain data: ``{"class": dotted path, "params": {name: plain value}, "opaque": [names]}``.

    The parameters are those of the class's constructor, read from the object (under the attribute the class keeps
    them in) and made plain (:func:`plain`). A parameter left out of ``params`` is at its default: a function-valued
    parameter that is its default, or a parameter the object does not keep when an object rebuilt with its default has
    the same state. A parameter that plain data cannot hold (a callable Hamiltonian, a large array), or that the object
    does not keep at a value other than its default, is opaque. Private parameters (``_sign``) are left to their
    defaults."""
    import inspect
    cls = type(obj)
    path = _class_path(obj)
    try:
        sig = inspect.signature(cls)
    except (TypeError, ValueError):
        return {"class": path, "params": {}, "opaque": ["(no signature)"]}
    alias = ALIASES.get(path, {})
    derived_names, derive = DERIVED.get(path, ((), None))
    params, opaque, unkept = {}, [], []
    for name, p in sig.parameters.items():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) or name.startswith("_"):
            continue
        if name in derived_names:
            continue
        value = _kept(obj, alias.get(name, name))
        if value is _MISSING:
            unkept.append(name)
            continue
        if _routine(value) or (callable(value) and not str(type(value).__module__).startswith("ultrafastq.")):
            if p.default is not inspect.Parameter.empty and value is p.default:
                continue                     # a function at its default: the default applies
            opaque.append(name)
            continue
        try:
            params[name] = _plain(value)
        except _Opaque:
            opaque.append(name)
    if derive is not None:
        got = derive(obj, {n: sig.parameters[n].default for n in derived_names})
        if got is None:
            opaque += list(derived_names)
        else:
            params.update({k: _plain(v) for k, v in got.items()})
    if unkept and not opaque:
        # parameters the object does not keep: at their defaults, if an object rebuilt with them is the same object
        if all(sig.parameters[n].default is not inspect.Parameter.empty for n in unkept):
            try:
                again = cls(**{k: _unplain(v) for k, v in params.items()})
            except Exception:                # noqa: BLE001 - not rebuildable from what it keeps
                again = None
            if again is not None and _same_state(obj, again):
                unkept = []
    opaque += unkept
    return {"class": path, "params": params, "opaque": sorted(opaque)}


def _check_path(path: str, nested: bool) -> None:
    """Refuse a class path before anything is imported: a description names a library class with a card of the
    visual layer, or a helper class printed on such a card; a nested value may also name a class of a physics
    namespace of the library (layers 0–3; the visual layer excluded), such as the potential of a 3D atom."""
    from .viz.adapters.coverage import rebuildable_paths
    if path in rebuildable_paths():
        return
    if nested:
        from .api_stability import LAYERS
        parts = path.split(".")
        physics = {ns for k in (0, 1, 2, 3) for ns in LAYERS[k]} - {"viz"}
        if (len(parts) >= 3 and parts[0] == "ultrafastq" and parts[1] in physics
                and all(x.isidentifier() and not x.startswith("_") for x in parts)):
            return
    raise ValueError(f"refusing to rebuild {path!r}: a description names one of the library's classes with a card, "
                     f"or a helper class printed on one (ultrafastq.viz.coverage()); a nested value may also name a "
                     f"class of a physics namespace of the library")


def _rebuild(d: dict, nested: bool) -> object:
    import importlib
    import inspect
    path = str(d.get("class", ""))
    _check_path(path, nested)
    opaque = list(d.get("opaque", []))
    if opaque:
        raise ValueError(f"cannot rebuild {path.rpartition('.')[2]}: its parameters {', '.join(opaque)} are opaque "
                         f"(not plain data)")
    module, _, name = path.rpartition(".")
    cls = getattr(importlib.import_module(module), name, None)
    if not (inspect.isclass(cls) and cls.__module__ == module and cls.__qualname__ == name):
        raise ValueError(f"refusing to rebuild {path!r}: it names no class defined in {module}")
    return cls(**{k: _unplain(v) for k, v in dict(d.get("params", {})).items()})


def element_from_description(d: dict) -> object:
    """The object a description (:func:`describe_element`) stands for, rebuilt.

    Only the library's classes with a card of the visual layer, and the helper classes printed on those cards
    (``viz.coverage()``: ``printed``), are rebuilt; a nested value may also be a class of a physics namespace of the
    library (layers 0–3). The class path is checked against these rules before its module is imported, and must name
    a class defined in that module. A description with opaque parameters is refused, naming them."""
    return _rebuild(d, nested=False)
