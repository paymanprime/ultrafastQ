# SPDX-License-Identifier: MIT
"""Scenarios: one description of a strong-field quantum-optics situation.

A :class:`Scenario` states what is driven, by what, in which medium and how it is recorded:

* :class:`DriverSpec`: the driving field. Kind (coherent, BSV, thermal, squeezed, ...), mean intensity, carrier
  frequency, duration, carrier-envelope phase and kind-specific parameters.
* :class:`TargetSpec`: the emitter and its model. An atom with the SFA, the 1D or the 3D TDSE; materials, molecules
  and emitter ensembles register later kinds.
* :class:`MediumSpec`: the macroscopic geometry (a gas jet in a focus, a film), or ``None`` for one emitter.
* :class:`DetectorSpec`: the detector, as a POVM of :mod:`ultrafastq.povm` (PNR, clicks, homodyne, electron counter,
  spectrometer, ...), or ``None`` for the ideal observable.
* ``conditions``: anything else that defines the situation (named scalars).

**Kinds and schemas.** Every kind is registered with a parameter schema: types, defaults, bounds and allowed values.
Specs are normalized on construction: defaults are filled (including defaults that depend on the species), types
are cast, and unknown or out-of-range parameters raise. Two specs that describe the same physics are therefore equal
and have the same :meth:`Scenario.fingerprint`, the SHA-256 of the canonical JSON of the normalized scenario
(:func:`ultrafastq.recipes.canonical_json`, with a schema version). The fingerprint keys the run store and the
prediction registry. The ``label`` is not part of it.

**Units and conventions** (those of the library's drivers and media):

* The intensity is the cycle-averaged peak intensity of the mean field, I = E0² · 3.50944758e16 W/cm² (linear
  polarization; for BSV the shot-averaged ⟨E0²⟩). A ``two_colour`` driver states the first colour's intensity (the
  second has ``field_ratio``² times it); a ``bicircular`` driver the total of its two circular components, each of
  amplitude E carrying 2 E² · 3.50944758e16 W/cm².
* The carrier is stored as ω in atomic units. Specs built from a wavelength convert exactly (ħω = hc/λ); the
  library's standard runs use ω = 0.057 a.u. (799.36 nm), and presets of those runs state that value.
* The duration is the total length of the sin² field envelope in optical cycles (``n_cycles``, as in
  :func:`ultrafastq.experiment.run_experiment`). The intensity FWHM of that envelope is T_FWHM = (1 − (2/π)
  arcsin 2^(−1/4)) · n_cycles · T0 = 0.364057 · n_cycles · T0 (:meth:`DriverSpec.from_fwhm` inverts it).

**Builders** turn the specs into library objects: :meth:`Scenario.build` returns the driver (a
:class:`ultrafastq.drivers.Driver`), the medium (``GasJet``, ``TDSEAtom1D`` or ``TDSEAtom3D``), the detector POVM,
the field amplitude and carrier in atomic units, and the medium's geometry in SI units. Kinds are added with
:func:`register_kind`. Named scenarios of published experiments are registered with :func:`register_preset` and read
with :meth:`Scenario.preset`.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

from ..recipes import canonical_json
from ..units import AU_ENERGY_EV, AU_INTENSITY_W_PER_CM2, AU_TIME_S

__all__ = ["SCHEMA_VERSION", "UNSTATED", "Param", "Kind", "register_kind", "get_kind", "list_kinds", "DriverSpec", "TargetSpec",
           "MediumSpec", "DetectorSpec", "Scenario", "BuiltScenario", "register_preset", "list_presets", "preset_notes", "SPECIES",
           "FWHM_PER_DURATION_SIN2", "omega_from_wavelength_nm", "wavelength_nm_from_omega", "kind_table"]

SCHEMA_VERSION = 1


class _Unstated:
    """Marker of a value the described experiment does not state (presets of published experiments)."""
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self):
        return "UNSTATED"


UNSTATED = _Unstated()
HC_EV_NM = 1239.841984                                      # hc in eV nm (as units.wavelength_to_omega_au)
FWHM_PER_DURATION_SIN2 = 1.0 - (2.0 / math.pi) * math.asin(2.0 ** -0.25)   # intensity FWHM / total sin^2 duration
_REQUIRED = object()


def omega_from_wavelength_nm(wavelength_nm: float) -> float:
    """Carrier angular frequency in atomic units for a vacuum wavelength in nm (ħω = hc/λ)."""
    return HC_EV_NM / float(wavelength_nm) / AU_ENERGY_EV


def wavelength_nm_from_omega(omega_au: float) -> float:
    return HC_EV_NM / (float(omega_au) * AU_ENERGY_EV)


# --------------------------------------------------------------------------------------------- species
# ionization potential (a.u.), valence shell and the default models of the library for each atom
SPECIES = {
    "H": {"Ip": 0.5, "shell": "s", "Z": 1, "rate_model": "adk", "tdse3d_potential": "coulomb", "tdse3d_radial": "numerov",
          "tdse3d_shell": "m0"},
    "He": {"Ip": 0.9036, "shell": "s", "Z": 2, "rate_model": "adk", "tdse3d_potential": "tong_lin", "tdse3d_radial": "fedvr",
           "tdse3d_shell": "m0"},
    "Ne": {"Ip": 0.7925, "shell": "p", "Z": 10, "rate_model": "ppt_p", "tdse3d_potential": "tong_lin", "tdse3d_radial": "fedvr",
           "tdse3d_shell": "closed"},
    "Ar": {"Ip": 0.5792, "shell": "p", "Z": 18, "rate_model": "ppt_p", "tdse3d_potential": "tong_lin", "tdse3d_radial": "fedvr",
           "tdse3d_shell": "closed"},
    "Kr": {"Ip": 0.5145, "shell": "p", "Z": 36, "rate_model": "ppt_p", "tdse3d_potential": None, "tdse3d_radial": None,
           "tdse3d_shell": None},
    "Xe": {"Ip": 0.4458, "shell": "p", "Z": 54, "rate_model": "ppt_p", "tdse3d_potential": "tong_lin", "tdse3d_radial": "fedvr",
           "tdse3d_shell": "closed"},
}
_HYDROGEN_ONLY_RATES = ("exact_static", "ppt_exact")
_RATE_MODELS = ("adk", "exact_static", "ppt_exact", "adk_p", "ppt_p", "adk_p1", "ppt_p1")


# --------------------------------------------------------------------------------------------- schemas
@dataclass(frozen=True)
class Param:
    """One parameter of a kind: its type (``float``, ``int``, ``str``, ``bool``), default (required when omitted),
    inclusive bounds, allowed values, and whether ``None`` is allowed."""
    type: type
    default: Any = _REQUIRED
    bounds: Optional[tuple] = None
    choices: Optional[tuple] = None
    optional: bool = False
    unit: str = ""
    doc: str = ""
    unstated: bool = False               # None means "not stated by the experiment" (a template), not "absent"

    def coerce(self, name: str, value: Any) -> Any:
        if value is UNSTATED:
            if self.unstated:
                return None
            raise ValueError(f"parameter {name!r} cannot be left unstated")
        if hasattr(value, "item") and type(value).__module__ == "numpy" and getattr(value, "ndim", 1) == 0:
            value = value.item()                              # numpy scalars behave like the Python ones
        if value is None:
            if self.optional or self.unstated:
                return None
            raise ValueError(f"parameter {name!r} may not be None")
        if self.type is bool:
            if not isinstance(value, bool):
                raise TypeError(f"parameter {name!r} must be a bool, not {type(value).__name__}")
            v = value
        elif self.type is int:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not float(value).is_integer():
                raise TypeError(f"parameter {name!r} must be an integer, not {value!r}")
            v = int(value)
        elif self.type is float:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"parameter {name!r} must be a number, not {value!r}")
            v = float(value)
            if not math.isfinite(v):
                raise ValueError(f"parameter {name!r} must be finite")
        elif self.type is str:
            if not isinstance(value, str):
                raise TypeError(f"parameter {name!r} must be a string, not {value!r}")
            v = value
        else:
            raise TypeError(f"unsupported parameter type {self.type!r}")
        if self.choices is not None and v not in self.choices and not (self.type is str and self._choice_prefix_ok(v)):
            raise ValueError(f"parameter {name!r} must be one of {self.choices}, not {v!r}")
        if self.bounds is not None:
            lo, hi = self.bounds
            if (lo is not None and v < lo) or (hi is not None and v > hi):
                raise ValueError(f"parameter {name!r} = {v!r} is outside [{lo}, {hi}]")
        return v

    def _choice_prefix_ok(self, v: str) -> bool:
        # choices ending with ':' admit any suffix (e.g. 'calibrated:<name>')
        return any(c.endswith(":") and v.startswith(c) and len(v) > len(c) for c in self.choices)


@dataclass(frozen=True)
class Kind:
    """A registered kind of a scenario part: its category (driver, target, medium, detector), name, parameter schema,
    builder, an optional ``resolve`` hook that fills defaults depending on the rest of the spec (for instance the
    species), an optional ``check`` hook for cross-field validity, a description, and whether the library implements
    it (``implemented=False``: the scenario layer describes the kind, and its builder raises ``NotImplementedError``)."""
    category: str
    name: str
    params: Mapping[str, Param]
    builder: Optional[Callable] = None
    resolve: Optional[Callable] = None
    check: Optional[Callable] = None
    doc: str = ""
    implemented: bool = True                 # False: the scenario describes it; its builder raises NotImplementedError


_KINDS: dict = {}
_CATEGORIES = ("driver", "target", "medium", "detector")


def register_kind(kind: Kind, *, replace: bool = False) -> Kind:
    if kind.category not in _CATEGORIES:
        raise ValueError(f"category must be one of {_CATEGORIES}")
    key = (kind.category, kind.name)
    if key in _KINDS and not replace:
        raise ValueError(f"{kind.category} kind {kind.name!r} is already registered (replace=True to override)")
    _KINDS[key] = kind
    return kind


def get_kind(category: str, name: str) -> Kind:
    try:
        return _KINDS[(category, name)]
    except KeyError:
        known = sorted(n for c, n in _KINDS if c == category)
        raise ValueError(f"unknown {category} kind {name!r}; registered: {known}") from None


def list_kinds(category: Optional[str] = None) -> list:
    return sorted((c, n) for c, n in _KINDS if category is None or c == category)


def _normalize_params(kind: Kind, params: Any, context: Mapping[str, Any]) -> tuple:
    """Validate and complete ``params`` against the kind's schema: a sorted tuple of (name, value) pairs."""
    given = dict(params or ())
    unknown = sorted(set(given) - set(kind.params))
    if unknown:
        raise ValueError(f"{kind.category} kind {kind.name!r} has no parameter(s) {unknown}; allowed: {sorted(kind.params)}")
    if kind.resolve is not None:
        given = dict(kind.resolve(dict(given), context))
    out = {}
    for name, p in kind.params.items():
        if name in given:
            out[name] = p.coerce(name, given[name])
        elif p.default is _REQUIRED:
            raise ValueError(f"{kind.category} kind {kind.name!r} needs parameter {name!r}")
        else:
            out[name] = p.coerce(name, p.default) if p.default is not None else (None if p.optional else p.coerce(name, p.default))
    if kind.check is not None:
        kind.check(out, context)
    return tuple(sorted(out.items()))


def _param_unstated(category: str, kind: str, name: str) -> bool:
    try:
        return bool(get_kind(category, kind).params[name].unstated)
    except (ValueError, KeyError):
        return False


def _scalar_tuple(items: Any, what: str) -> tuple:
    """A mapping or pairs of named JSON scalars (or tuples of them), as a sorted tuple."""
    d = dict(items or ())
    for k, v in d.items():
        if not isinstance(k, str):
            raise TypeError(f"{what} keys must be strings")
        _check_scalar(v, f"{what}[{k!r}]")
    return tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in d.items()))


def _check_scalar(v: Any, where: str) -> None:
    if isinstance(v, (list, tuple)):
        for x in v:
            _check_scalar(x, where)
        return
    if v is None or isinstance(v, (bool, int, str)):
        return
    if isinstance(v, float):
        if not math.isfinite(v):
            raise ValueError(f"{where} must be finite")
        return
    raise TypeError(f"{where} must be a JSON scalar (bool, int, float, str, None) or a tuple of them, not {type(v).__name__}")


# --------------------------------------------------------------------------------------------- specs
@dataclass(frozen=True)
class DriverSpec:
    """The driving field: ``kind`` (a registered driver kind), the mean intensity (W/cm², cycle-averaged peak of the
    mean), the carrier ``omega_au``, the sin² duration ``n_cycles``, the CEP and kind-specific ``params``. Use
    ``wavelength_nm=`` instead of ``omega_au`` to convert a wavelength exactly."""
    kind: str
    mean_intensity_wcm2: float
    omega_au: Optional[float] = None
    n_cycles: float = 8.0
    cep: float = 0.0
    params: tuple = ()
    wavelength_nm: dataclasses.InitVar[Optional[float]] = None

    def __post_init__(self, wavelength_nm):
        if self.omega_au is UNSTATED:
            if wavelength_nm is not None:
                raise ValueError("give the carrier as UNSTATED or as a wavelength, not both")
            om = None
        else:
            if (self.omega_au is None) == (wavelength_nm is None):
                raise ValueError("give exactly one of omega_au and wavelength_nm (or omega_au=UNSTATED)")
            om = omega_from_wavelength_nm(wavelength_nm) if wavelength_nm is not None else float(self.omega_au)
            if not (om > 0 and math.isfinite(om)):
                raise ValueError("the carrier frequency must be positive")
        I = None if self.mean_intensity_wcm2 is UNSTATED else float(self.mean_intensity_wcm2)
        if I is not None and not (I > 0 and math.isfinite(I)):
            raise ValueError("the mean intensity must be positive (or UNSTATED)")
        nc = None if self.n_cycles is UNSTATED else float(self.n_cycles)
        if nc is not None and not (nc > 0 and math.isfinite(nc)):
            raise ValueError("n_cycles must be positive (or UNSTATED)")
        object.__setattr__(self, "omega_au", om)
        object.__setattr__(self, "mean_intensity_wcm2", I)
        object.__setattr__(self, "n_cycles", nc)
        object.__setattr__(self, "cep", float(self.cep))
        k = get_kind("driver", self.kind)
        object.__setattr__(self, "params", _normalize_params(k, self.params, {"driver": self}))

    # -- derived quantities
    def _need(self, name: str):
        v = getattr(self, name)
        if v is None:
            raise ValueError(f"the driver's {name} is not stated (a preset template); set it with Scenario.with_({name}=...)")
        return v

    @property
    def wavelength(self) -> float:
        """Vacuum wavelength in nm."""
        return wavelength_nm_from_omega(self._need("omega_au"))

    @property
    def E0_au(self) -> float:
        """Peak field amplitude of the mean, sqrt(I / 3.50944758e16 W/cm²), in atomic units."""
        return math.sqrt(self._need("mean_intensity_wcm2") / AU_INTENSITY_W_PER_CM2)

    @property
    def photon_energy_ev(self) -> float:
        return self._need("omega_au") * AU_ENERGY_EV

    @property
    def period_fs(self) -> float:
        return 2 * math.pi / self._need("omega_au") * AU_TIME_S * 1e15

    @property
    def duration_fs(self) -> float:
        """Total length of the sin² envelope."""
        return self._need("n_cycles") * self.period_fs

    @property
    def intensity_fwhm_fs(self) -> float:
        return FWHM_PER_DURATION_SIN2 * self.duration_fs

    @property
    def ponderomotive_au(self) -> float:
        """U_p = E0² / (4 ω²) of the mean field."""
        return self.E0_au**2 / (4 * self._need("omega_au") ** 2)

    def param(self, name: str) -> Any:
        return dict(self.params)[name]

    @classmethod
    def from_fwhm(cls, kind: str, mean_intensity_wcm2: float, fwhm_fs: float, *, omega_au: Optional[float] = None,
                  wavelength_nm: Optional[float] = None, cep: float = 0.0, **params) -> "DriverSpec":
        """A driver whose sin² envelope has the intensity FWHM ``fwhm_fs``."""
        om = omega_from_wavelength_nm(wavelength_nm) if wavelength_nm is not None else omega_au
        if om is None:
            raise ValueError("give omega_au or wavelength_nm")
        T0_fs = 2 * math.pi / om * AU_TIME_S * 1e15
        return cls(kind, mean_intensity_wcm2, omega_au=om, n_cycles=float(fwhm_fs) / (FWHM_PER_DURATION_SIN2 * T0_fs), cep=cep,
                   params=params)

    def build(self):
        """The library driver object."""
        return get_kind("driver", self.kind).builder(self)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "mean_intensity_wcm2": self.mean_intensity_wcm2, "omega_au": self.omega_au,
                "n_cycles": self.n_cycles, "cep": self.cep, "params": dict(self.params)}

    @classmethod
    def from_dict(cls, d: Mapping) -> "DriverSpec":
        def u(v):
            return UNSTATED if v is None else v
        return cls(d["kind"], u(d["mean_intensity_wcm2"]), omega_au=u(d["omega_au"]), n_cycles=u(d.get("n_cycles", 8.0)),
                   cep=d.get("cep", 0.0), params={k: (UNSTATED if v is None and _param_unstated("driver", d["kind"], k) else v)
                                                  for k, v in d.get("params", {}).items()})


@dataclass(frozen=True)
class TargetSpec:
    """The emitter: ``kind`` (``atom``; later materials, molecules, ensembles), ``species`` and the electron or
    material ``model`` (for atoms: ``sfa``, ``tdse1d``, ``tdse3d``), with model parameters in ``params``."""
    kind: str
    species: str
    model: str = "sfa"
    params: tuple = ()

    def __post_init__(self):
        k = get_kind("target", f"{self.kind}/{self.model}")
        object.__setattr__(self, "params", _normalize_params(k, self.params, {"target": self}))

    @property
    def ionization_potential(self) -> float:
        """Ionization potential (a.u.) of the species (atoms)."""
        if self.kind != "atom":
            raise AttributeError("ionization_potential is defined for atoms")
        return float(SPECIES[self.species]["Ip"])

    def param(self, name: str) -> Any:
        return dict(self.params)[name]

    def build(self):
        """The library medium for one emitter (GasJet, TDSEAtom1D, TDSEAtom3D, ...)."""
        return get_kind("target", f"{self.kind}/{self.model}").builder(self)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "species": self.species, "model": self.model, "params": dict(self.params)}

    @classmethod
    def from_dict(cls, d: Mapping) -> "TargetSpec":
        key = f"{d['kind']}/{d.get('model', 'sfa')}"
        return cls(d["kind"], d["species"], d.get("model", "sfa"),
                   {k: (UNSTATED if v is None and _param_unstated("target", key, k) else v) for k, v in d.get("params", {}).items()})


@dataclass(frozen=True)
class MediumSpec:
    """Macroscopic geometry: ``kind`` (``gas_jet``, ``film``) with its parameters."""
    kind: str
    params: tuple = ()

    def __post_init__(self):
        k = get_kind("medium", self.kind)
        object.__setattr__(self, "params", _normalize_params(k, self.params, {"medium": self}))

    def param(self, name: str) -> Any:
        return dict(self.params)[name]

    def si(self, driver: DriverSpec) -> dict:
        """The geometry in SI units, with the Rayleigh length of the driver's focus where a waist is given."""
        return get_kind("medium", self.kind).builder(self, driver)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "params": dict(self.params)}

    @classmethod
    def from_dict(cls, d: Mapping) -> "MediumSpec":
        return cls(d["kind"], d.get("params", {}))


@dataclass(frozen=True)
class DetectorSpec:
    """The detector: ``kind`` (``pnr``, ``click``, ``homodyne``, ``electron_counter``, ``spectrometer``, ...) and its
    parameters; :meth:`build` gives the POVM of :mod:`ultrafastq.povm`."""
    kind: str
    params: tuple = ()

    def __post_init__(self):
        k = get_kind("detector", self.kind)
        object.__setattr__(self, "params", _normalize_params(k, self.params, {"detector": self}))

    def param(self, name: str) -> Any:
        return dict(self.params)[name]

    def build(self, driver: Optional[DriverSpec] = None):
        return get_kind("detector", self.kind).builder(self, driver)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "params": dict(self.params)}

    @classmethod
    def from_dict(cls, d: Mapping) -> "DetectorSpec":
        return cls(d["kind"], d.get("params", {}))


@dataclass(frozen=True)
class BuiltScenario:
    """The library objects of a scenario: driver, single-emitter medium, detector POVM (or None), the mean field
    amplitude and the carrier (a.u.), the duration in cycles, the macroscopic geometry in SI units (or None)."""
    driver: Any
    medium: Any
    detector: Any
    E0_au: float
    omega_au: float
    n_cycles: float
    geometry: Optional[dict]


class _PresetField:
    """``Scenario.preset(name)`` builds a named scenario of a published experiment; ``scenario.preset`` is the name
    of the preset a scenario came from (``None`` otherwise). The name is kept by ``with_`` and is no part of
    ``to_dict()``, of the fingerprint or of equality: it only tells a drawing where the scenario's notes are."""

    def __get__(self, obj: Any, objtype: Any = None) -> Any:
        if obj is None:
            cls = objtype

            def preset(name: str) -> "Scenario":
                """A named scenario of a published experiment (:func:`register_preset`)."""
                _ensure_presets()
                try:
                    factory = _PRESETS[name]["factory"]
                except KeyError:
                    raise ValueError(f"unknown preset {name!r}; registered: {sorted(_PRESETS)}") from None
                sc = factory()
                if not isinstance(sc, cls):
                    raise TypeError(f"preset {name!r} did not return a Scenario")
                return dataclasses.replace(sc, preset=name)

            return preset
        return obj.__dict__.get("_preset")

    def __set__(self, obj: Any, value: Any) -> None:
        if callable(value):                     # the dataclass's default: no preset
            value = None
        if value is not None and not isinstance(value, str):
            raise TypeError(f"a scenario's preset is the name of a preset, not {value!r}")
        obj.__dict__["_preset"] = value


@dataclass(frozen=True)
class Scenario:
    """Driver, target, macroscopic medium, detector and conditions; :meth:`fingerprint` is the content hash of the
    normalized scenario (the ``label`` is not part of it). ``preset`` is the name of the preset it came from
    (``Scenario.preset(name)``; kept by :meth:`with_`, no part of the fingerprint or of equality)."""
    driver: DriverSpec
    target: TargetSpec
    medium: Optional[MediumSpec] = None
    detector: Optional[DetectorSpec] = None
    conditions: tuple = ()
    label: str = ""
    preset: Optional[str] = _PresetField()  # type: ignore[assignment]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Scenario):
            return NotImplemented
        return (self.driver, self.target, self.medium, self.detector, self.conditions, self.label) == \
            (other.driver, other.target, other.medium, other.detector, other.conditions, other.label)

    def __hash__(self) -> int:
        return hash((self.driver, self.target, self.medium, self.detector, self.conditions, self.label))

    def __post_init__(self):
        if not isinstance(self.driver, DriverSpec) or not isinstance(self.target, TargetSpec):
            raise TypeError("driver must be a DriverSpec and target a TargetSpec")
        if self.medium is not None and not isinstance(self.medium, MediumSpec):
            raise TypeError("medium must be a MediumSpec or None")
        if self.detector is not None and not isinstance(self.detector, DetectorSpec):
            raise TypeError("detector must be a DetectorSpec or None")
        object.__setattr__(self, "conditions", _scalar_tuple(self.conditions, "conditions"))
        if self.medium is not None:
            mk = get_kind("medium", self.medium.kind)
            if mk.check is not None:
                mk.check(dict(self.medium.params), {"scenario": self})

    def condition(self, name: str, default: Any = None) -> Any:
        return dict(self.conditions).get(name, default)

    def unstated(self) -> list:
        """The values this scenario leaves unstated (a template of a published experiment), as dotted names."""
        out = [f"driver.{f}" for f in ("mean_intensity_wcm2", "omega_au", "n_cycles") if getattr(self.driver, f) is None]
        parts = [("driver", "driver", self.driver.kind, self.driver.params),
                 ("target", "target", f"{self.target.kind}/{self.target.model}", self.target.params)]
        if self.medium is not None:
            parts.append(("medium", "medium", self.medium.kind, self.medium.params))
        if self.detector is not None:
            parts.append(("detector", "detector", self.detector.kind, self.detector.params))
        for label, cat, kind, params in parts:
            for k, v in params:
                if v is None and _param_unstated(cat, kind, k):
                    out.append(f"{label}.params.{k}")
        return out

    def to_dict(self, *, with_label: bool = True) -> dict:
        d = {"schema": SCHEMA_VERSION, "driver": self.driver.to_dict(), "target": self.target.to_dict(),
             "medium": None if self.medium is None else self.medium.to_dict(),
             "detector": None if self.detector is None else self.detector.to_dict(),
             "conditions": {k: list(v) if isinstance(v, tuple) else v for k, v in self.conditions}}
        if with_label:
            d["label"] = self.label
        return d

    @classmethod
    def from_dict(cls, d: Mapping) -> "Scenario":
        if int(d.get("schema", SCHEMA_VERSION)) != SCHEMA_VERSION:
            raise ValueError(f"scenario schema {d.get('schema')} is not {SCHEMA_VERSION}")
        return cls(DriverSpec.from_dict(d["driver"]), TargetSpec.from_dict(d["target"]),
                   None if d.get("medium") is None else MediumSpec.from_dict(d["medium"]),
                   None if d.get("detector") is None else DetectorSpec.from_dict(d["detector"]),
                   d.get("conditions", {}), d.get("label", ""))

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_json(cls, s: str) -> "Scenario":
        return cls.from_dict(json.loads(s))

    def fingerprint(self) -> str:
        """SHA-256 (hex) of the canonical JSON of the normalized scenario without its label."""
        return hashlib.sha256(canonical_json(self.to_dict(with_label=False)).encode()).hexdigest()

    def with_(self, **changes) -> "Scenario":
        """A copy with parts replaced: ``driver=``, ``target=``, ``medium=``, ``detector=``, ``conditions=``,
        ``label=``; or driver fields directly (``mean_intensity_wcm2=``, ``n_cycles=``, ``omega_au=``, ``cep=``,
        ``driver_params=``)."""
        dfields = {k: changes.pop(k) for k in ("mean_intensity_wcm2", "n_cycles", "omega_au", "cep") if k in changes}
        if "driver_params" in changes:
            dfields["params"] = {**dict(self.driver.params), **dict(changes.pop("driver_params"))}
        if dfields:
            if "driver" in changes:
                raise ValueError("give either driver= or driver fields, not both")
            d = self.driver.to_dict()
            d.update({k: (dict(v) if k == "params" else v) for k, v in dfields.items()})
            changes["driver"] = DriverSpec.from_dict(d)
        unknown = set(changes) - {"driver", "target", "medium", "detector", "conditions", "label"}
        if unknown:
            raise ValueError(f"unknown scenario fields {sorted(unknown)}")
        return dataclasses.replace(self, **changes)

    def build(self) -> BuiltScenario:
        """The library objects of the scenario (see :class:`BuiltScenario`)."""
        drv = self.driver.build()
        med = self.target.build()
        det = None if self.detector is None else self.detector.build(self.driver)
        geo = None if self.medium is None else self.medium.si(self.driver)
        return BuiltScenario(drv, med, det, self.driver.E0_au, self.driver.omega_au, self.driver.n_cycles, geo)

    # -- drawing
    def draw(self, ax: Any = None, *, theme: Optional[str] = None, notes: Any = "numbered", conditions: bool = True):
        """Draw the scenario (``ultrafastq.viz``): driver, target in its medium, detector (a placeholder where it is
        unstated) and conditions, each value marked stated, assumed, derived, unstated, set or default from the
        scenario's own records. ``notes="numbered"`` lists the notes as footnotes, ``"marks"`` draws the marks alone,
        and a mapping gives notes of your own. A preset's notes hold only for the fields still equal to the preset's
        (a field changed with :meth:`with_` is marked set). It never builds the scenario. Returns the axes."""
        from ..viz import draw
        out = draw(self.scene(notes=notes, conditions=conditions), ax, theme=theme)
        rec = getattr(out.figure, "viz_record", None) if ax is None else None
        if isinstance(rec, dict) and rec:                  # the figure's record names the scenario
            out.figure.viz_record = {**rec, "kind": "scenario",  # type: ignore[union-attr]
                                     "name": self.drawing_title(by="preset") or "scenario",
                                     "object": f"{type(self).__module__}.{type(self).__qualname__}"}
        return out

    def scene(self, *, notes: Any = "numbered", conditions: bool = True) -> Any:
        """The drawing's scene (:func:`ultrafastq.viz.scenario_scene`) from the scenario's plain data."""
        from ..viz import scenario_scene
        if isinstance(notes, Mapping):
            mine, mode = dict(notes), "numbered"
        else:
            mine, mode = self.drawing_notes(), str(notes)
        return scenario_scene(self.to_dict(), unstated=self.unstated(), notes=mine, kinds=kind_table(),
                              notes_mode=mode, conditions=conditions, title=self.drawing_title() or None)

    def mechanism_inputs(self, needs: Mapping[str, str]) -> dict:
        """The inputs a mechanism view needs (``ultrafastq.viz.mechanism``), resolved from the scenario's plain data
        without building it. ``needs`` maps each parameter to the field it comes from: a field of :meth:`to_dict`
        (``"driver.omega_au"``, ``"driver.params.n_modes"``, ``"target.species"``) or a quantity the scenario derives
        from its fields (``"target.Ip"``, the species' ionization potential; ``"driver.E0_au"``;
        ``"driver.wavelength_nm"``; ``"driver.photon_energy_ev"``; ``"driver.ponderomotive_au"``).

        Returns, for each parameter, ``{"value", "provenance", "source", "note", "fix"}``: the provenance is the mark
        the scenario's drawing gives the field (stated, assumed, derived, unstated, or set), a derived quantity is
        ``derived`` (``unstated`` when a field it needs is), ``absent`` for a field the scenario's kinds do not have
        (the view keeps its default), ``source`` is the field, and ``fix`` says how to state an unstated value
        (``Scenario.with_(driver_params={'n_modes': ...})``). The view refuses an unstated value with that fix."""
        from ..viz.scenario import provenance_of
        notes = self.drawing_notes()
        unstated = set(self.unstated())
        data = self.to_dict()
        derived = {
            "target.Ip": (("target.species",), lambda: self.target.ionization_potential),
            "driver.E0_au": (("driver.mean_intensity_wcm2",), lambda: self.driver.E0_au),
            "driver.wavelength_nm": (("driver.omega_au",), lambda: self.driver.wavelength),
            "driver.photon_energy_ev": (("driver.omega_au",), lambda: self.driver.photon_energy_ev),
            "driver.ponderomotive_au": (("driver.mean_intensity_wcm2", "driver.omega_au"),
                                        lambda: self.driver.ponderomotive_au),
        }

        def fix(field: str) -> str:
            head, _, rest = field.partition(".")
            if head == "driver" and rest.startswith("params."):
                return f"Scenario.with_(driver_params={{{rest[len('params.'):]!r}: ...}})"
            if head == "driver" and "." not in rest:
                return f"Scenario.with_({rest}=...)"
            return f"Scenario.with_({head}=...)"

        def raw(field: str) -> dict:
            value = _at(data, field)
            if value is _MISSING_AT:                     # a field the scenario's kinds do not have
                return {"value": None, "provenance": "absent", "source": field, "note": None, "fix": None}
            if value is None and field not in unstated and field not in notes:
                return {"value": None, "provenance": "absent", "source": field, "note": None, "fix": None}
            prov = provenance_of(notes.get(field), field in unstated, value, None, False)
            return {"value": value, "provenance": "unstated" if value is None else prov, "source": field,
                    "note": notes.get(field), "fix": fix(field)}

        out: dict = {}
        for name, field in needs.items():
            if field in derived:
                fields_, fn = derived[field]
                parts = [raw(f) for f in fields_]
                missing = next((r for r in parts if r["provenance"] == "unstated"), None)
                if missing is not None:
                    out[name] = {**missing, "source": missing["source"]}
                    continue
                try:
                    value = fn()
                except (AttributeError, KeyError, ValueError) as exc:
                    out[name] = {"value": None, "provenance": "unstated", "source": field, "note": str(exc),
                                 "fix": fix(fields_[0])}
                    continue
                out[name] = {"value": value, "provenance": "derived", "source": field,
                             "note": "derived from " + ", ".join(f"{r['source']} ({r['provenance']})" for r in parts),
                             "fix": None}
            else:
                out[name] = raw(field)
        return out

    def drawing_notes(self) -> dict:
        """The notes a drawing marks: a preset's notes for the fields whose value still equals the preset's (compared
        field by field on ``to_dict()``), and none on a part whose kind changed (a coherent driver in place of the
        preset's BSV is another driver: the BSV driver's notes, "BSV has no defined phase" on its CEP, do not hold for
        it); none for a scenario not made from a preset."""
        if self.preset is None:
            return {}
        base = Scenario.preset(self.preset).to_dict()
        mine = self.to_dict()
        gone = {part for part, keys in _PART_KINDS if any(_at(mine, f"{part}.{k}") != _at(base, f"{part}.{k}")
                                                           for k in keys)}
        return {k: v for k, v in preset_notes(self.preset).items()
                if k.split(".", 1)[0] not in gone and _at(mine, k) == _at(base, k)}

    def changed_parts(self) -> tuple:
        """The parts of the scenario (driver, target, medium, detector, conditions) that differ from its preset's;
        none for a scenario not made from a preset."""
        if self.preset is None:
            return ()
        base = Scenario.preset(self.preset).to_dict(with_label=False)
        mine = self.to_dict(with_label=False)
        return tuple(p for p in ("driver", "target", "medium", "detector", "conditions") if mine.get(p) != base.get(p))

    def drawing_title(self, *, by: str = "label") -> str:
        """The name a drawing gives the scenario: its label (else its preset's name; ``by="preset"``, the preset's
        name first, as a figure's record and an explanation name it); a scenario made from a preset and changed,
        still under the preset's label, says which parts changed ("argon-bsv, driver changed"):
        :meth:`with_` keeps the label, and the drawing of a changed scenario must not pass for the preset's. A label of your own is printed as it is; ``by="preset"`` names the changed parts under any
        label, since it prints the preset's name."""
        if by not in ("label", "preset"):
            raise ValueError(f"by is 'label' or 'preset', not {by!r}")
        name = str((self.preset or self.label) if by == "preset" else (self.label or self.preset) or "")
        if self.preset is not None and (by == "preset" or not self.label
                                        or self.label == Scenario.preset(self.preset).label):
            changed = self.changed_parts()
            if changed:
                name = f"{name}, {' and '.join(changed) if len(changed) < 3 else ', '.join(changed)} changed"
        return name


_PRESETS: dict = {}


def register_preset(name: str, factory: Callable[[], Scenario], *, reference: str, notes: Mapping[str, str] = None,
                    replace: bool = False) -> None:
    """Register a named scenario: ``factory()`` builds it, ``reference`` cites the experiment and ``notes`` give the
    source of each field (stated in the paper, taken from a record, or a stated assumption)."""
    if name in _PRESETS and not replace:
        raise ValueError(f"preset {name!r} is already registered")
    _PRESETS[name] = {"factory": factory, "reference": reference, "notes": dict(notes or {})}


def list_presets() -> list:
    """Registered presets with their references and field notes."""
    _ensure_presets()
    return [{"name": n, "reference": v["reference"], "notes": v["notes"]} for n, v in sorted(_PRESETS.items())]


def preset_notes(name: str) -> dict:
    """The source of every field of a preset: ``stated: …``, ``derived: …``, ``assumption: …`` or ``unstated``."""
    _ensure_presets()
    return dict(_PRESETS[name]["notes"])


def _ensure_presets() -> None:
    from . import presets  # noqa: F401  (registers the presets of the published experiments)


_MISSING_AT = object()
#: the fields that make a part of a scenario the part it is: when one changes, the part is another one and none of a
#: preset's notes on it hold (``Scenario.drawing_notes``)
_PART_KINDS = (("driver", ("kind",)), ("target", ("kind", "model")), ("medium", ("kind",)), ("detector", ("kind",)))


def _at(d: Any, dotted: str) -> Any:
    """The value at a dotted path of a scenario's ``to_dict()`` (``"driver.params.n_modes"``)."""
    for part in dotted.split("."):
        if not isinstance(d, Mapping) or part not in d:
            return _MISSING_AT
        d = d[part]
    return d


def kind_table() -> dict:
    """The kinds as plain data, for drawings: ``{"driver/bsv": {"params": {name: {"unit", "default", "has_default",
    "doc"}}, "implemented": bool, "doc": str}, …}``."""
    out = {}
    for cat, name in list_kinds():
        k = get_kind(cat, name)
        params = {}
        for pname, p in k.params.items():
            has = p.default is not _REQUIRED
            params[pname] = {"unit": p.unit, "default": p.default if has else None, "has_default": has, "doc": p.doc}
        out[f"{cat}/{name}"] = {"params": params, "implemented": bool(k.implemented), "doc": k.doc}
    return out


# =============================================================================================== built-in kinds
# ---------------------------------------------------------------------------------------------- drivers
def _driver_builder(cls_name: str, **fixed):
    def build(spec: DriverSpec):
        from ..drivers import sources as S
        return getattr(S, cls_name)(**fixed, **dict(spec.params))
    return build


register_kind(Kind("driver", "coherent", {}, _driver_builder("CoherentDriver"), doc="a coherent state (classical field)"))
register_kind(Kind("driver", "bsv", {
    "n_modes": Param(int, 1, bounds=(1, None), unstated=True, doc="Schmidt modes"),
    "statistics": Param(str, "degenerate", choices=("degenerate", "twin_beam"),
                        doc="degenerate single-beam BSV (intensity gamma law k = M/2) or one arm of a twin beam (k = M)")},
    _driver_builder("BSVDriver"), doc="bright squeezed vacuum (BSVDriver)"))
register_kind(Kind("driver", "thermal", {}, _driver_builder("ThermalDriver"), doc="single-mode thermal light"))
register_kind(Kind("driver", "amplitude_squeezed", {
    "r": Param(float, 0.5, bounds=(0.0, None), doc="squeezing parameter"),
    "nbar": Param(float, 1.0e4, bounds=(0.0, None), doc="mean photon number of the pulse")},
    _driver_builder("AmplitudeSqueezedDriver"), doc="amplitude-squeezed coherent light"))
register_kind(Kind("driver", "phase_squeezed", {
    "r": Param(float, 0.5, bounds=(0.0, None), doc="squeezing parameter"),
    "nbar": Param(float, 1.0e4, bounds=(0.0, None), doc="mean photon number of the pulse")},
    _driver_builder("PhaseSqueezedDriver"), doc="phase-squeezed coherent light"))
register_kind(Kind("driver", "heavy_tail", {
    "exponent": Param(float, 1.31, bounds=(0.0, None), doc="power-law exponent of the intensity tail"),
    "dynamic_range": Param(float, 1.0e6, bounds=(1.0, None), doc="ratio of the largest to the smallest intensity")},
    _driver_builder("HeavyTailDriver"), doc="power-law intensity distribution (HeavyTailDriver)"))


# ---------------------------------------------------------------------------------------------- targets
def _atom_resolve(model: str):
    def resolve(given: dict, ctx: Mapping) -> dict:
        t = ctx["target"]
        if t.species not in SPECIES:
            raise ValueError(f"unknown species {t.species!r}; known: {sorted(SPECIES)}")
        sp = SPECIES[t.species]
        if model == "sfa":
            given.setdefault("rate_model", sp["rate_model"])
        elif model == "tdse3d":
            if sp["tdse3d_potential"] is None:
                raise ValueError(f"no 3D model potential for {t.species} in the library (He, Ne, Ar and Xe; krypton's "
                                 "runs use Hartree-Fock and TDCIS)")
            given.setdefault("potential", sp["tdse3d_potential"])
            given.setdefault("radial", sp["tdse3d_radial"])
            given.setdefault("shell", sp["tdse3d_shell"])
        return given
    return resolve


def _atom_sfa_check(p: dict, ctx: Mapping) -> None:
    t = ctx["target"]
    rm = p["rate_model"]
    if rm in _HYDROGEN_ONLY_RATES and t.species != "H":
        raise ValueError(f"rate model {rm!r} is tabulated for hydrogen only")
    if rm in ("adk_p", "ppt_p", "adk_p1", "ppt_p1") and SPECIES[t.species]["shell"] != "p":
        raise ValueError(f"rate model {rm!r} is for p shells; {t.species} has an s valence shell")


def _atom_tdse1d_check(p: dict, ctx: Mapping) -> None:
    if ctx["target"].species != "H" and p.get("soft_core_a") is None:
        raise ValueError("the 1D soft-core atom is parametrized for hydrogen (a = sqrt 2, Ip = 0.5); give soft_core_a for "
                         "other species and check the ionization potential it gives")


def _atom_tdse3d_check(p: dict, ctx: Mapping) -> None:
    t = ctx["target"]
    if p["potential"] == "coulomb" and t.species != "H":
        raise ValueError("the Coulomb potential is the hydrogen atom; other species use tong_lin")
    if p["potential"] == "tong_lin" and t.species == "H":
        raise ValueError("hydrogen uses the Coulomb potential")
    if p["gauge"] == "velocity" and p["potential"] == "tong_lin" and not p["velocity_checked"]:
        raise ValueError("the velocity gauge with a deep model core needs time-step convergence checks (the Qprop noble-gas runs of 2026-10-03); "
                         "use the length gauge or set velocity_checked=True after checking")
    if p["gauge"] == "velocity" and p["radial"] == "fedvr":
        raise ValueError("the FE-DVR solver has the length gauge only")
    if p["shell"] == "closed" and SPECIES[t.species]["shell"] != "p":
        raise ValueError("shell='closed' combines the m = 0 and m = +-1 channels of a p shell")


def _build_atom_sfa(t: TargetSpec):
    from ..media import GasJet
    return GasJet(Ip=t.ionization_potential, depletion=t.param("depletion"), rate_model=t.param("rate_model"))


def _build_atom_tdse1d(t: TargetSpec):
    from ..media import TDSEAtom1D
    kw = {k: v for k, v in t.params if v is not None}
    return TDSEAtom1D(**kw)


def _build_atom_tdse3d(t: TargetSpec):
    from ..media.tdse3d import TDSEAtom3D
    from ..tdse3d import Coulomb, TongLin
    pot = Coulomb(1.0) if t.param("potential") == "coulomb" else TongLin(t.species)
    return TDSEAtom3D(pot, gauge=t.param("gauge"), radial=t.param("radial"), shell=t.param("shell"),
                      pts_per_cycle=t.param("pts_per_cycle"))


register_kind(Kind("target", "atom/sfa", {
    "rate_model": Param(str, choices=_RATE_MODELS + ("calibrated:",), doc="ionization rate of the depletion (species default)"),
    "depletion": Param(bool, True, doc="ground-state depletion in the response")},
    _build_atom_sfa, resolve=_atom_resolve("sfa"), check=_atom_sfa_check, doc="an atom in the strong-field approximation (GasJet)"))
register_kind(Kind("target", "atom/tdse1d", {
    "soft_core_a": Param(float, None, optional=True, bounds=(0.0, None), doc="soft-core parameter (hydrogen: sqrt 2)"),
    "x_max": Param(float, 200.0, bounds=(10.0, None), unit="a.u."),
    "n_x": Param(int, 2048, bounds=(64, None)),
    "dt": Param(float, 0.05, bounds=(1e-4, 1.0), unit="a.u.")},
    _build_atom_tdse1d, resolve=_atom_resolve("tdse1d"), check=_atom_tdse1d_check, doc="the 1D soft-core TDSE atom (TDSEAtom1D)"))
register_kind(Kind("target", "atom/tdse3d", {
    "potential": Param(str, choices=("coulomb", "tong_lin"), doc="species default"),
    "gauge": Param(str, "length", choices=("length", "velocity")),
    "radial": Param(str, choices=("numerov", "fedvr"), doc="species default: numerov for hydrogen, fedvr for model atoms"),
    "shell": Param(str, choices=("m0", "closed"), doc="m = 0 orbital, or the closed p shell 1 - P0^2 P1^4"),
    "pts_per_cycle": Param(int, 400, bounds=(40, None)),
    "velocity_checked": Param(bool, False, doc="the velocity gauge of a model atom was checked for time-step convergence")},
    _build_atom_tdse3d, resolve=_atom_resolve("tdse3d"), check=_atom_tdse3d_check, doc="the native 3D TDSE atom (TDSEAtom3D)"))


# ---------------------------------------------------------------------------------------------- media (macroscopic)
def _gas_jet_si(m: MediumSpec, driver: DriverSpec) -> dict:
    w0 = m.param("waist_um") * 1e-6
    lam = driver.wavelength * 1e-9
    zR = math.pi * w0**2 / lam
    return {"pressure_bar": m.param("pressure_mbar") * 1e-3, "jet_length_m": m.param("length_mm") * 1e-3,
            "jet_position_m": m.param("position_zR") * zR, "w0_m": w0, "z_R_m": zR}


def _gas_jet_check(p: dict, ctx: Mapping) -> None:
    sc = ctx.get("scenario")
    if sc is not None and sc.target.kind != "atom":
        raise ValueError("a gas jet needs an atomic target")


def _film_si(m: MediumSpec, driver: DriverSpec) -> dict:
    return {"thickness_m": m.param("thickness_um") * 1e-6}


def _film_check(p: dict, ctx: Mapping) -> None:
    sc = ctx.get("scenario")
    if sc is not None and sc.target.kind != "material":
        raise ValueError("a film needs a material target")


register_kind(Kind("medium", "gas_jet", {
    "pressure_mbar": Param(float, bounds=(0.0, None), unit="mbar"),
    "length_mm": Param(float, bounds=(0.0, None), unit="mm"),
    "position_zR": Param(float, 0.0, unit="z_R", doc="jet centre relative to the focus, in Rayleigh lengths (positive after the focus)"),
    "waist_um": Param(float, bounds=(0.0, None), unit="um", doc="1/e^2 intensity radius of the driver's focus")},
    _gas_jet_si, check=_gas_jet_check, doc="a gas jet in a Gaussian focus"))
register_kind(Kind("medium", "film", {
    "thickness_um": Param(float, bounds=(0.0, None), unit="um")},
    _film_si, check=_film_check, doc="a solid film at normal incidence"))


# ---------------------------------------------------------------------------------------------- detectors
def _build_pnr(d: DetectorSpec, driver):
    from ..measure.detectors import PNRDetector
    from ..povm.adapters import from_pnr
    return from_pnr(PNRDetector(efficiency=d.param("efficiency"), resolution_sigma=d.param("resolution_sigma")), d.param("n_max"),
                    crosstalk=d.param("crosstalk"), saturation=d.param("saturation"))


def _build_click(d: DetectorSpec, driver):
    from ..measure.detectors import ClickDetector
    from ..povm.adapters import from_click_detector
    det = ClickDetector(efficiency=d.param("efficiency"), dark_count_prob=d.param("dark_count_prob"),
                        afterpulse_prob=d.param("afterpulse_prob"), dead_gates=d.param("dead_gates"))
    return from_click_detector(det, d.param("n_detectors"))


def _build_homodyne(d: DetectorSpec, driver):
    from ..povm.adapters import from_homodyne
    return from_homodyne(d.param("theta"), efficiency=d.param("efficiency"), mode_overlap=d.param("mode_overlap"),
                         excess_noise=d.param("excess_noise"))


def _build_electron_counter(d: DetectorSpec, driver):
    from ..povm.counting import from_electron_counter
    return from_electron_counter(d.param("n_max"), efficiency=d.param("efficiency"), multi_hit=d.param("multi_hit"),
                                 dark_mean=d.param("dark_mean"))


def _build_spectrometer(d: DetectorSpec, driver):
    from ..povm.spectrometer import from_spectrometer
    if driver is None:
        raise ValueError("a spectrometer needs the driver's photon energy (build it through the Scenario)")
    return from_spectrometer(driver.photon_energy_ev, resolution_orders=d.param("resolution_orders"),
                             dynamic_range_db=d.param("dynamic_range_db"), saturation=d.param("saturation"), q_min=d.param("q_min"))


_EFF = Param(float, 1.0, bounds=(0.0, 1.0), doc="detection efficiency")
register_kind(Kind("detector", "pnr", {
    "efficiency": Param(float, 0.9, bounds=(0.0, 1.0)), "resolution_sigma": Param(float, 0.3, bounds=(0.0, None)),
    "n_max": Param(int, 60, bounds=(1, None)),
    "crosstalk": Param(float, 0.0, bounds=(0.0, 0.999), doc="prompt crosstalk probability per detected photon"),
    "saturation": Param(int, None, optional=True, bounds=(1, None), doc="counts at or above are reported at this value")},
    _build_pnr, doc="photon-number-resolving detector (measure.PNRDetector; povm.from_pnr)"))
register_kind(Kind("detector", "click", {
    "efficiency": Param(float, 0.5, bounds=(0.0, 1.0)), "dark_count_prob": Param(float, 0.0, bounds=(0.0, 1.0)),
    "afterpulse_prob": Param(float, 0.0, bounds=(0.0, 1.0)), "dead_gates": Param(int, 0, bounds=(0, None)),
    "n_detectors": Param(int, 1, bounds=(1, None))}, _build_click, doc="(multiplexed) click detectors (measure.ClickDetector)"))
register_kind(Kind("detector", "homodyne", {
    "theta": Param(float, 0.0, unit="rad", doc="local-oscillator phase"), "efficiency": _EFF,
    "mode_overlap": Param(float, 1.0, bounds=(0.0, 1.0), doc="amplitude overlap of signal and local oscillator"),
    "excess_noise": Param(float, 0.0, bounds=(0.0, None), doc="electronic noise in vacuum units")},
    _build_homodyne, doc="balanced homodyne detection (povm.from_homodyne): mismatch is loss eta xi^2 plus vacuum"))
register_kind(Kind("detector", "electron_counter", {
    "n_max": Param(int, 400, bounds=(1, None)), "efficiency": _EFF,
    "multi_hit": Param(float, None, optional=True, bounds=(0.0, None), doc="pile-up parameter (None: no pile-up)"),
    "dark_mean": Param(float, 0.0, bounds=(0.0, None))}, _build_electron_counter, doc="electron counter (povm.counting)"))
register_kind(Kind("detector", "spectrometer", {
    "resolution_orders": Param(float, 0.0, bounds=(0.0, None)), "dynamic_range_db": Param(float, 30.0, bounds=(0.0, None)),
    "saturation": Param(float, None, optional=True, bounds=(0.0, None)), "q_min": Param(float, 11.0, bounds=(0.0, None))},
    _build_spectrometer, doc="XUV spectrometer (povm.spectrometer); the photon energy per order comes from the driver"))


# ---------------------------------------------------------------------------------------------- kinds of the presets
def _build_no_medium(t: TargetSpec):
    """No single-emitter library medium for this kind (band models: ``solids``; the measured driver itself: none)."""
    return None


def _build_tip(t: TargetSpec):
    from ..applications.nanotip import NanotipMedium
    wf, en = t.param("work_function_ev"), t.param("enhancement")
    if wf is None or en is None:
        raise ValueError("the tip's work function and field enhancement must be stated to build the tip model")
    return NanotipMedium(work_function_ev=wf, enhancement=en)


register_kind(Kind("target", "material/phenomenological", {
    "thickness_um": Param(float, None, bounds=(0.0, None), unstated=True, unit="um"),
    "band_gap_ev": Param(float, None, bounds=(0.0, None), unstated=True, unit="eV")},
    _build_no_medium, doc="a solid with a phenomenological (power-law or fitted) response; band models arrive with.1"))
register_kind(Kind("target", "material/perturbative", {
    "thickness_um": Param(float, None, bounds=(0.0, None), unstated=True, unit="um")},
    _build_no_medium, doc="a nonlinear crystal in the perturbative regime (low-order harmonic generation)"))
register_kind(Kind("target", "tip/multiphoton", {
    "work_function_ev": Param(float, None, bounds=(0.0, None), unstated=True, unit="eV"),
    "enhancement": Param(float, None, bounds=(0.0, None), unstated=True, doc="field enhancement at the apex"),
    "nonlinearity_order": Param(int, None, bounds=(1, None), unstated=True, doc="effective multiphoton order")},
    _build_tip, doc="a metal needle tip (applications.nanotip); the first-principles tip model arrives with.4"))
def _build_tip_metal(spec):
    """The first-principles tip of: the parameters of strong_field.metal_emission and tip_statistics."""
    return dict(spec.params)


register_kind(Kind("target", "tip/metal_emission", {
    "work_function_ev": Param(float, None, bounds=(0.0, None), unstated=True, unit="eV"),
    "fermi_energy_ev": Param(float, None, bounds=(0.0, None), unstated=True, unit="eV"),
    "local_field_vnm": Param(float, None, bounds=(0.0, None), unstated=True, doc="local peak field at the mean intensity (V/nm)"),
    "rel_bandwidth_fwhm": Param(float, 0.0, bounds=(0.0, 1.0), doc="relative spectral FWHM for the bandwidth-smoothed yield")},
    _build_tip_metal, doc="a metal tip in the first-principles emission model (strong_field.metal_emission, tip_statistics)"))
register_kind(Kind("target", "free_field/none", {}, _build_no_medium, doc="no emitter: the experiment measures the driving field itself"))

_MOLECULE_CHARGES = {"H2+": (1.0, 1.0)}


def _build_molecule_tdse3d(spec):
    """The point charges of a collinear molecule for ``tdse3d.molecular``."""
    if spec.species not in _MOLECULE_CHARGES:
        raise ValueError(f"no single-active-electron model of {spec.species!r}: one-electron molecules only ({sorted(_MOLECULE_CHARGES)}); "
                         "many-electron molecules need a screened potential (tdse3d.molecular_structure)")
    prm = dict(spec.params)
    R = float(prm["R_bohr"])
    z1, z2 = _MOLECULE_CHARGES[spec.species]
    return {"centres": [(R / 2, z1), (-R / 2, z2)], "l_max": int(prm.get("l_max", 50)), "alignment": prm.get("alignment", "parallel")}


def _build_material_sbe(spec):
    """A crystal in the band-model Bloch equations: ``solids.materials.material(species)``."""
    from ..solids.materials import material
    return material(spec.species)


register_kind(Kind("target", "material/sbe", {}, _build_material_sbe,
                   doc="a crystal in the moving-frame Bloch equations of solids.sbe_bands (species: a material name, e.g. 'ZnO:Gamma-M')"))
register_kind(Kind("target", "molecule/tdse3d", {
    "R_bohr": Param(float, bounds=(0.1, None), unit="bohr", doc="internuclear distance"),
    "alignment": Param(str, "parallel", choices=("parallel",), doc="molecular axis along the field (m = 0); tilted axes need m coupling"),
    "l_max": Param(int, 50, bounds=(10, None))},
    _build_molecule_tdse3d, doc="a one-electron linear molecule in the 3D partial-wave solver (tdse3d.molecular)"))


def _build_bsv_schmidt(spec: DriverSpec):
    """BSV with the Schmidt weights of ``bsv_source.kern2026_preset`` fitted for the stated statistics: the driver's
    mode number is the weights' participation number 1/Σλ² (1.08 for single-beam BSV, 1.52 for one arm of a twin beam),
    which sets its intensity law, and the weights themselves are ``schmidt_weights``, which the trajectory-level
    samplers read (``drivers.sources.temporal_mode_layout``)."""
    import numpy as np

    from ..bsv_source import kern2026_preset
    from ..drivers.sources import BSVDriver
    stats = spec.param("statistics")
    nk = np.asarray(kern2026_preset(stats)["n_k"], float)
    w = nk / nk.sum()
    d = BSVDriver(n_modes=float(1.0 / np.sum(w ** 2)), statistics=stats)
    d.schmidt_weights = w                        # the trajectory level's temporal modes (temporal_mode_layout)
    return d


def _build_pump_seed(spec: DriverSpec):
    raise NotImplementedError("a coherent pump with a BSV seed (two colours) is not a library driver yet; the scenario describes it "
                              "(the driver kind 'two_colour' carries the statistics on the first colour, with a classical second "
                              "colour)")


register_kind(Kind("driver", "bsv_schmidt", {
    "weights_preset": Param(str, "kern2026", choices=("kern2026",), doc="Schmidt-mode weights (bsv_source)"),
    "statistics": Param(str, "degenerate", choices=("degenerate", "twin_beam"))},
    _build_bsv_schmidt, doc="BSV with unequal Schmidt-mode weights: the participation number as its mode number, the weights as "
                            "schmidt_weights (trajectory level)"))
register_kind(Kind("driver", "pump_plus_bsv_seed", {
    "seed_n_modes": Param(int, None, bounds=(1, None), unstated=True),
    "seed_to_pump_ratio": Param(float, None, bounds=(0.0, None), unstated=True, doc="seed to pump intensity ratio"),
    "seed_omega_ratio": Param(float, None, bounds=(0.0, None), unstated=True, doc="seed carrier over pump carrier")},
    _build_pump_seed, doc="a strong coherent pump perturbed by a weak BSV seed (two colours)", implemented=False))


# ---------------------------------------------------------------------------------------------- two-colour and bicircular drivers
_BASES = ("coherent", "bsv", "thermal")


def _two_colour_check(p: dict, ctx: Mapping) -> None:
    if p["base"] != "bsv" and (p["n_modes"] != 1 or p["statistics"] != "degenerate"):
        raise ValueError("n_modes and statistics describe a BSV first colour (base='bsv')")


def _build_two_colour(spec: DriverSpec):
    """``drivers.PumpProbeDriver``: E(t) = E0 [f(t) cos(w t) + r f(t - delay) cos(q w t + phi)], with the amplitude
    statistics of the first colour (``base``) and a classical second colour."""
    from ..drivers import sources as S
    base = {"coherent": lambda: S.CoherentDriver(), "thermal": lambda: S.ThermalDriver(),
            "bsv": lambda: S.BSVDriver(n_modes=spec.param("n_modes"), statistics=spec.param("statistics"))}[spec.param("base")]()
    d = S.PumpProbeDriver(ratio=spec.param("field_ratio"), harmonic_of_pump=spec.param("frequency_ratio"),
                          delay_cycles=spec.param("delay_cycles"), rel_phase=spec.param("relative_phase"), base=base)
    d.name = f"two-colour ({spec.param('base')} + classical {spec.param('frequency_ratio'):g} omega)"
    return d


register_kind(Kind("driver", "two_colour", {
    "field_ratio": Param(float, 0.1, bounds=(0.0, None), doc="peak field of the second colour over the first's"),
    "frequency_ratio": Param(float, 2.0, bounds=(0.0, None), doc="carrier of the second colour over the first's (2: omega-2omega)"),
    "relative_phase": Param(float, 0.0, unit="rad", doc="phase of the second colour's carrier"),
    "delay_cycles": Param(float, 0.0, unit="cycles", doc="delay of the second colour's envelope, in cycles of the first"),
    "base": Param(str, "coherent", choices=_BASES, doc="statistics of the first colour; the second colour is classical"),
    "n_modes": Param(int, 1, bounds=(1, None), doc="Schmidt modes of a BSV first colour"),
    "statistics": Param(str, "degenerate", choices=("degenerate", "twin_beam"), doc="of a BSV first colour")},
    _build_two_colour, check=_two_colour_check,
    doc="two colours (drivers.PumpProbeDriver); the mean intensity and the carrier are the first colour's, and its shots "
        "scale both colours together, so the shot-to-shot fluctuation of the two-colour phase and of the field ratio is "
        "not represented (the trajectory level keeps the first colour's quantum phase)"))


def _bicircular_check(p: dict, ctx: Mapping) -> None:
    if p["quantum_frequency"] is None and (p["sigma_max"] > 0 or p["sigma_min"] > 0):
        raise ValueError("sigma_max and sigma_min describe the quantum mode: give its quantum_frequency (1 or 2)")
    if p["sigma_min"] > p["sigma_max"]:
        raise ValueError("sigma_min is the squeezed quadrature's width: at most sigma_max")


def bicircular_component_fields(spec: DriverSpec) -> tuple:
    """in a.u.: the amplitudes of the circular omega and 2 omega components whose total cycle-averaged intensity is the
    spec's mean intensity (a circular component of amplitude E carries twice the intensity of a linear field of peak E),
    with E2 / E1 = ``field_ratio``."""
    r = float(spec.param("field_ratio"))
    E1 = math.sqrt(spec._need("mean_intensity_wcm2") / (2.0 * AU_INTENSITY_W_PER_CM2 * (1.0 + r * r)))
    return E1, r * E1


def _build_bicircular(spec: DriverSpec):
    """``media.BicircularDriver``: counter-rotating omega (helicity +) and 2 omega (helicity -) components with an
    optional quantum mode; the vector field drives the 2D media (``media.SBEMedium``, ``applications``)."""
    from ..media import BicircularDriver
    E1, E2 = bicircular_component_fields(spec)
    q = spec.param("quantum_frequency")
    return BicircularDriver(E1, E2, spec._need("omega_au"), phi_rel=spec.param("relative_phase"),
                            quantum_frequency=None if q is None else int(q), quantum_polarization=spec.param("quantum_polarization"),
                            state=spec.param("quantum_state"), sigma_max=spec.param("sigma_max"), sigma_min=spec.param("sigma_min"),
                            theta=spec.param("squeeze_angle"), envelope=spec.param("envelope"), ramp_cycles=spec.param("ramp_cycles"))


register_kind(Kind("driver", "bicircular", {
    "field_ratio": Param(float, 1.0, bounds=(0.0, None), doc="amplitude of the 2 omega component over the omega component's"),
    "relative_phase": Param(float, 0.0, unit="rad", doc="phase of the 2 omega component (orientation of the trefoil)"),
    "quantum_frequency": Param(int, None, optional=True, choices=(1, 2), doc="harmonic of omega carried by a quantum mode (None: classical)"),
    "quantum_polarization": Param(str, "linear_x", choices=("linear_x", "linear_y", "circular+", "circular-"),
                                  doc="polarization of the quantum mode: a different profile from the classical component of its "
                                      "frequency breaks the dynamical symmetry (circular+ is the helicity of the classical omega "
                                      "component and circular- that of the 2 omega component, at either frequency)"),
    "quantum_state": Param(str, "squeezed_vacuum", choices=("squeezed_vacuum", "coherent"), doc="state of the quantum mode"),
    "sigma_max": Param(float, 0.0, bounds=(0.0, None), unit="a.u.", doc="rms field of the anti-squeezed quadrature (Husimi width)"),
    "sigma_min": Param(float, 0.0, bounds=(0.0, None), unit="a.u.", doc="rms field of the squeezed quadrature"),
    "squeeze_angle": Param(float, 0.0, unit="rad", doc="orientation of the squeezing axis"),
    "envelope": Param(str, "flat", choices=("flat", "sin2"), doc="flat top with sin^2 ramps, or sin^2"),
    "ramp_cycles": Param(float, 2.0, bounds=(0.0, None), unit="cycles")},
    _build_bicircular, check=_bicircular_check,
    doc="counter-rotating omega and 2 omega circular components with an optional quantum mode (media.BicircularDriver); the mean "
        "intensity is the total of both components"))

