# SPDX-License-Identifier: MIT
"""The view registry: what each mechanism view applies to, the library functions it computes with, its parameters, the
validity it states, its anchor test and the version that added it.

Views name classes, functions and builders by dotted path, so that registering a view imports nothing: the area
modules of this package (``a00_fundamentals`` to ``a10_atoms``) hold the views of their tutorial chapter and are
imported on the first call that needs the registry, and a view's functions are imported when it is drawn. Three
views compute with packages of layer 4 (``hierarchy``, ``benchmarks`` and ``expdata``), which the visual layer may not
import: those packages register their views when they are imported, and :data:`CATALOGUE` lists every view with its
provider, so that the catalogue is complete whatever has been imported.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal, Mapping, Optional

__all__ = ["ViewParam", "MechanismView", "CATALOGUE", "AREAS", "DEFAULT_VIEWS", "CLASS_VIEWS", "ELEMENT_VIEWS",
           "register_mechanism", "registered",
           "get_view", "list_mechanisms", "resolve_path", "catalogue_entry", "AREA_MODULES"]

Release = Literal["2.32.0", "2.33.0"]


@dataclass(frozen=True)
class ViewParam:
    """A parameter of a view: its name, the view's default, the display unit (the printed value is the value times
    ``factor``, in ``unit``), the bounds a property test draws it from, where to read it (``sources``: an attribute of
    the object, ``"Ip"`` or ``"medium.Ip"``, or a scenario's field, ``"scenario:target.Ip"``), its printed ``symbol``
    (the name by default), its number format and, for a categorical parameter, its ``choices``. ``optional``: a scenario
    that does not hold the field leaves the view at its default without asking for it (a count the experiment may state,
    drawn only when stated)."""

    name: str
    default: Any
    unit: Optional[str] = None
    bounds: Optional[tuple[float, float]] = None
    sources: tuple[str, ...] = ()
    doc: str = ""
    symbol: Optional[str] = None
    factor: float = 1.0
    fmt: str = ".4g"
    choices: tuple[Any, ...] = ()
    optional: bool = False

    @property
    def printed(self) -> str:
        return self.symbol or self.name


@dataclass(frozen=True)
class MechanismView:
    """A registered mechanism view.

    ``applies_to`` names classes by dotted path (``"states.GaussianState"``, below ``ultrafastq``) and scenario kinds
    (``"scenario:driver/bsv"``, ``"scenario:target/atom/*"``); ``computes_with`` the library functions, methods and
    classes the view calls (``test_views_call_only_their_functions`` holds it to them); ``builder`` the function that
    builds its scene (``"ultrafastq.viz.mechanisms.a00_fundamentals:phase_space"``); ``validity`` the sources of the
    validity it states (``"capability:<engine>"``, ``"function:<dotted>"``, ``"model:<statement>"``); ``anchor`` its
    anchor test; ``release`` the version that added it; ``requires`` the optional packages it needs; ``slow_options`` the options beyond the budget with their
    measured seconds (never run by default); ``cold_ms`` the measured cost of a first call in a fresh process (numba
    compilation, per-process caches); ``notebooks`` where the notebooks draw it; ``example`` the code that draws it in
    the gallery and its baseline."""

    name: str
    area: int
    title: str
    applies_to: tuple[str, ...]
    computes_with: tuple[str, ...]
    builder: str
    params: tuple[ViewParam, ...]
    validity: tuple[str, ...]
    equations: tuple[str, ...] = ()
    anchor: str = ""
    release: Release = "2.32.0"
    provider: str = "ultrafastq.viz"
    requires: tuple[str, ...] = ()
    slow_options: Mapping[str, float] = field(default_factory=dict)
    notebooks: tuple[str, ...] = ()
    cold_ms: Optional[float] = None
    description: str = ""
    example: str = ""

    @property
    def code(self) -> str:
        """The code that draws the view in the gallery and its baseline: :attr:`example`, else the view at its defaults
        (``viz.mechanism(name="three_step")``). A view another package provides is registered when that package is
        imported, so its code imports it first."""
        code = self.example or f'viz.mechanism(name="{self.name}")'
        if self.provider != "ultrafastq.viz" and f"import {self.provider}" not in code:
            code = f"import {self.provider}  # registers the view {self.name}\n\n{code}"
        return code

    def param(self, name: str) -> ViewParam:
        for p in self.params:
            if p.name == name:
                return p
        raise KeyError(f"view {self.name!r} has no parameter {name!r}; its parameters are "
                       f"{', '.join(p.name for p in self.params) or 'none'}")


#: the eleven areas, one per tutorial chapter
AREAS: Mapping[int, str] = MappingProxyType({
    0: "fundamentals", 1: "bright squeezed vacuum", 2: "quantum HHG", 3: "attosecond quantum optics",
    4: "solids and quantum materials", 5: "propagation and decoherence", 6: "strong-field quantum optics",
    7: "detection, inference and evidence", 8: "free electrons and X-rays", 9: "structured and chiral fields",
    10: "atoms and molecules"})

#: every mechanism view: name → (area, the version that added it, provider, title); a view provided by a package of
#: layer 4 is listed here whether or not that package has been imported, so that a call names the package to import.
CATALOGUE: Mapping[str, tuple[int, str, str, str]] = MappingProxyType({
    "phase_space": (0, "2.32.0", "ultrafastq.viz", "the Wigner function of a state"),
    "photon_ladder": (0, "2.32.0", "ultrafastq.viz", "the photon-number distribution"),
    "mode_shapes": (0, "2.32.0", "ultrafastq.viz", "spectral and temporal mode functions"),
    "field_object": (0, "2.32.0", "ultrafastq.viz", "a field object: mean, variance and shots"),
    "level_scheme": (0, "2.32.0", "ultrafastq.viz", "levels and transitions"),
    "hierarchy_graph": (0, "2.32.0", "ultrafastq.hierarchy", "the model hierarchy"),
    "schmidt_modes": (1, "2.32.0", "ultrafastq.viz", "Schmidt weights and modes against gain"),
    "intensity_law": (1, "2.32.0", "ultrafastq.viz", "the intensity law of a driver"),
    "single_shots": (1, "2.32.0", "ultrafastq.viz", "single-shot pulses of bright squeezed vacuum"),
    "kerr_husimi": (1, "2.32.0", "ultrafastq.viz", "the Husimi function before and after a Kerr medium"),
    "floquet_tongue": (1, "2.32.0", "ultrafastq.viz", "the instability tongue of a photonic time crystal"),
    "intensity_ensemble": (2, "2.32.0", "ultrafastq.viz", "the intensity ensemble of quantum-driven HHG"),
    "conditioning": (2, "2.32.0", "ultrafastq.viz", "the driver after HHG: displaced and conditioned"),
    "mode_chain": (2, "2.32.0", "ultrafastq.viz", "star-coupled modes and their chain"),
    "comb_graph": (2, "2.32.0", "ultrafastq.viz", "a Gaussian comb as a graph"),
    "click_statistics": (2, "2.32.0", "ultrafastq.viz", "clicks of multiplexed detectors"),
    "resonant_entangler": (2, "2.32.0", "ultrafastq.viz", "a resonantly driven entangler of harmonics"),
    "pair_generation": (2, "2.32.0", "ultrafastq.viz", "strong-field pair generation"),
    "squeeze_buildup": (2, "2.32.0", "ultrafastq.viz", "the squeezing of a harmonic mode in time"),
    "rabbitt_paths": (3, "2.32.0", "ultrafastq.viz", "RABBITT: harmonics, sidebands and their paths"),
    "attosecond_train": (3, "2.32.0", "ultrafastq.viz", "an attosecond pulse train"),
    "streaking_map": (3, "2.32.0", "ultrafastq.viz", "quantum streaking: the spectrogram"),
    "timing_jitter": (3, "2.32.0", "ultrafastq.viz", "the timing of attosecond trains over shots"),
    "band_transitions": (4, "2.32.0", "ultrafastq.viz", "bands along the driven path"),
    "brillouin_zone": (4, "2.32.0", "ultrafastq.viz", "the Brillouin zone and its path"),
    "lattice": (4, "2.32.0", "ultrafastq.viz", "a lattice: sites, bonds and topology"),
    "hubbard_doublon": (4, "2.32.0", "ultrafastq.viz", "a Hubbard ring and its doublons"),
    "exciton_levels": (4, "2.32.0", "ultrafastq.viz", "exciton levels below the gap"),
    "selection_rules": (4, "2.32.0", "ultrafastq.viz", "harmonic selection rules of a dynamical symmetry"),
    "dielectric": (4, "2.32.0", "ultrafastq.viz", "a dielectric function"),
    "phase_matching": (5, "2.32.0", "ultrafastq.viz", "phase matching of gas HHG"),
    "buildup": (5, "2.32.0", "ultrafastq.viz", "the harmonic yield along the medium"),
    "lindblad_channels": (5, "2.32.0", "ultrafastq.viz", "the channels of a Lindblad generator"),
    "dicke_ladder": (5, "2.32.0", "ultrafastq.viz", "the Dicke ladder of collective emission"),
    "maxwell_bloch": (5, "2.32.0", "ultrafastq.viz", "emitters on a chiral mode: cascade and stochastic flux"),
    "three_step": (6, "2.33.0", "ultrafastq.viz", "the three-step model"),
    "quantum_orbits": (6, "2.33.0", "ultrafastq.viz", "short and long quantum orbits"),
    "coulomb_orbits": (6, "2.33.0", "ultrafastq.viz", "final momenta with and without the Coulomb tail"),
    "depletion": (6, "2.33.0", "ultrafastq.viz", "ground-state depletion in a pulse"),
    "electron_counting": (6, "2.33.0", "ultrafastq.viz", "electron counting at a metal tip"),
    "povm_elements": (7, "2.33.0", "ultrafastq.viz", "the elements of a detector's POVM"),
    "inference_chain": (7, "2.33.0", "ultrafastq.expdata", "from data to a certificate"),
    "evidence_graph": (7, "2.33.0", "ultrafastq.benchmarks", "the evidence graph of the validation suite"),
    "pinem_ladder": (8, "2.33.0", "ultrafastq.viz", "the PINEM energy ladder"),
    "electron_bunching": (8, "2.33.0", "ultrafastq.viz", "attosecond electron bunching"),
    "nuclear_lambda": (8, "2.33.0", "ultrafastq.viz", "nuclear EIT in a thin-film cavity"),
    "bicircular_rosette": (9, "2.33.0", "ultrafastq.viz", "the bicircular rosette and its harmonics"),
    "oam_conservation": (9, "2.33.0", "ultrafastq.viz", "orbital angular momentum of harmonics"),
    "polarization_map": (9, "2.33.0", "ultrafastq.viz", "the polarization across a vector beam"),
    "orbitals": (10, "2.33.0", "ultrafastq.viz", "radial orbitals and partial waves"),
    "tdcis_channels": (10, "2.33.0", "ultrafastq.viz", "holes and ionization channels"),
    "two_centre": (10, "2.33.0", "ultrafastq.viz", "two-centre interference"),
    "vibronic_surfaces": (10, "2.33.0", "ultrafastq.viz", "vibronic surfaces and their intersection"),
    "nondipole_momentum": (10, "2.33.0", "ultrafastq.viz", "nondipole photoelectron momentum"),
    "hf_orbitals": (10, "2.33.0", "ultrafastq.viz", "Hartree-Fock orbitals"),
})

#: the classes drawn by a view: ``viz.draw`` draws them by their default view
CLASS_VIEWS: Mapping[str, str] = MappingProxyType({
    "gaussian_multimode.MultimodeGaussianState": "phase_space",
    "gaussian_multimode.GaussianMixture": "phase_space",
    "nongaussian.EdgeworthState": "phase_space",
    "nongaussian.MultimodeLCoG": "phase_space",
    "nongaussian.PolyGaussianState": "phase_space",
    "nongaussian.SumOfGaussians": "phase_space",
    "phasespace.GaussianState": "phase_space",
    "qo_core.PhaseSpaceState": "phase_space",
    "fields.NonGaussianPart": "phase_space",
    "qhhg.HarmonicState": "phase_space",
    "hybrid.HybridState": "phase_space",
    "gaussian_multimode.StructuredCovariance": "mode_shapes",
    "hybrid.LowRankHybridState": "schmidt_modes",
    "modes.SchmidtResult": "schmidt_modes",
    "hybrid.HybridGenerator": "level_scheme",
    "hybrid.MatterSpec": "level_scheme",
    "hybrid.MatterLevel": "level_scheme",
    "atto_interferometry.HeliumModel": "level_scheme",
    "structured_light.ChiralWavePacketModel": "level_scheme",
    "open_systems.LindbladGenerator": "lindblad_channels",
    "solids.Material": "band_transitions",
    "solids.TightBinding": "band_transitions",
    "solids.BandModel": "band_transitions",
    "solids.ParabolicTwoBand": "band_transitions",
    "solids.Supercell": "band_transitions",
    "solids.BandShifted": "band_transitions",
    "solids.WannierGrid": "brillouin_zone",
    "solids.Interaction": "exciton_levels",
    "solids.LatticeKernel": "exciton_levels",
    "solids.BoxKernel": "exciton_levels",
    "solids.LorentzPoles": "dielectric",
    "solids.Sellmeier": "dielectric",
    "solids.TaucLorentz": "dielectric",
    "symmetry.FieldComponent": "selection_rules",
    "symmetry.FieldSymmetry": "selection_rules",
    "ensembles.Ensemble": "intensity_ensemble",
    "correlations.Cumulants": "comb_graph",
})

#: the default views of setup elements: ``viz.draw`` keeps their card, ``viz.mechanism(obj)`` draws the view
ELEMENT_VIEWS: Mapping[str, str] = MappingProxyType({
    "drivers.CoherentDriver": "intensity_law",
    "drivers.ThermalDriver": "intensity_law",
    "drivers.BSVDriver": "intensity_law",
    "drivers.HeavyTailDriver": "intensity_law",
    "drivers.AmplitudeSqueezedDriver": "phase_space",
    "drivers.PhaseSqueezedDriver": "phase_space",
    "fields.FieldObject": "field_object",
    "states.GaussianState": "phase_space",
    "qed.CoherentSuperposition": "phase_space",
    "media.BlochSolid": "band_transitions",
    "media.SSHChain": "lattice",
    "qhhg.PairSource": "pair_generation",
    "qhhg.SFPGSource": "pair_generation",
    "sources.KernelSource": "comb_graph",
    "hybrid.JaynesCummingsSource": "level_scheme",
    "hybrid.TwoLevelEmitterSource": "level_scheme",
    "media.GasJet": "three_step",
    "media.TDSEAtom1D": "three_step",
    "media.TDSEAtom3D": "orbitals",
    "applications.NanotipMedium": "electron_counting",
    "dynamics.QPinemInteraction": "pinem_ladder",
    "hybrid.PINEMSource": "pinem_ladder",
    "xray_qo.NuclearCavity": "nuclear_lambda",
    "povm.POVM": "povm_elements",
    "measure.ClickDetector": "povm_elements",
    "measure.PNRDetector": "povm_elements",
    "media.BicircularDriver": "bicircular_rosette",
    # exported for their views; elements of a setup with cards
    "qedhhg.MultimodeQEDChain": "mode_chain",
    "propagation.MaxwellBlochMedium": "maxwell_bloch",
})

#: the default view of each class: :data:`CLASS_VIEWS` and :data:`ELEMENT_VIEWS`
DEFAULT_VIEWS: Mapping[str, str] = MappingProxyType({**CLASS_VIEWS, **ELEMENT_VIEWS})

#: the area modules of this package, imported on first use
AREA_MODULES: tuple[str, ...] = ("a00_fundamentals", "a01_bsv", "a02_quantum_hhg", "a03_attosecond", "a04_solids",
                                 "a05_propagation", "a06_strong_field", "a07_detection", "a08_free_electrons",
                                 "a09_structured", "a10_atoms")

_REGISTRY: dict[str, MechanismView] = {}
_LOADED: list[bool] = []


def _load() -> None:
    if not _LOADED:
        _LOADED.append(True)
        for m in AREA_MODULES:
            importlib.import_module(f"{__package__}.{m}")


def register_mechanism(view: MechanismView) -> None:
    """Register a view (a later registration of the same name replaces the earlier one). A package of layer 4
    registers the views it provides when it is imported; their provider is that package."""
    if not isinstance(view, MechanismView):
        raise TypeError(f"register_mechanism takes a MechanismView, not {type(view).__name__}")
    if view.area not in AREAS:
        raise ValueError(f"view {view.name!r}: area {view.area} is not one of {sorted(AREAS)}")
    if ":" not in view.builder:
        raise ValueError(f"view {view.name!r}: the builder is a path \"package.module:function\", not "
                         f"{view.builder!r}")
    _REGISTRY[view.name] = view


def registered() -> Mapping[str, MechanismView]:
    """The registered views, read-only, after the area modules are loaded."""
    _load()
    return MappingProxyType(_REGISTRY)


def catalogue_entry(name: str) -> Optional[tuple[int, str, str, str]]:
    return CATALOGUE.get(name)


def get_view(name: str) -> MechanismView:
    """The registered view ``name``; ``NotDrawable`` naming the provider to import."""
    from ..adapters import NotDrawable
    if not isinstance(name, str):
        # an object passed as the name (mechanism_scene(name, obj)) failed inside the suggestions
        raise TypeError(f"a mechanism view is named by a string, not by a {type(name).__name__}: "
                        "viz.mechanism_scene(obj, name) takes the object first")
    reg = registered()
    if name in reg:
        return reg[name]
    entry = CATALOGUE.get(name)
    if entry is None:
        near = sorted(reg, key=lambda n: _distance(n, name))[:3]
        raise NotDrawable(f"no mechanism view {name!r}; views near it: {', '.join(near)} (viz.list_mechanisms())")
    provider = entry[2]
    if provider != "ultrafastq.viz":
        raise NotDrawable(f"the view {name!r} is provided by {provider}: import {provider} to register it")
    raise NotDrawable(f"the view {name!r} is not registered")                  # pragma: no cover


def _distance(a: str, b: str) -> int:
    """Levenshtein distance, for suggestions."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def resolve_path(path: str) -> Any:
    """The object of a dotted path below ``ultrafastq`` (``"states.coherent_pn"``, ``"states.GaussianState.wigner"``)
    or a full path. Each part is looked up as an attribute first and imported as a submodule only when the attribute
    does not lead to the rest of the path, so that a package's exported function wins over a submodule of the same name
    (``open_systems.evolve`` is the function) while a submodule is still reached through a name its package also
    exports (``atto_interferometry.transient_absorption.HELIUM_IP_EV``). The one path outside the library is
    QuTiP's state class (``qutip.Qobj``), which a view may take when QuTiP is installed."""
    full = path if path.startswith(("ultrafastq.", "qutip.")) else f"ultrafastq.{path}"
    parts = full.split(".")

    def walk(obj: Any, name: str, rest: list[str]) -> Any:
        if not rest:
            return obj
        part, tail = rest[0], rest[1:]
        sub = f"{name}.{part}"
        if hasattr(obj, part):
            try:
                return walk(getattr(obj, part), sub, tail)
            except ImportError:
                pass
        if isinstance(obj, type(importlib)):
            try:
                mod = importlib.import_module(sub)
            except ImportError:
                mod = None
            if mod is not None:
                return walk(mod, sub, tail)
        raise ImportError(f"cannot resolve {path!r}: {sub} does not exist")

    return walk(importlib.import_module(parts[0]), parts[0], parts[1:])


def _applies(view: MechanismView, obj: Any) -> bool:
    import fnmatch
    if obj is None:
        return True
    if hasattr(obj, "mechanism_inputs") and hasattr(obj, "to_dict"):           # a scenario, duck-typed
        kinds = scenario_kinds(obj)
        return any(a.startswith("scenario:") and any(fnmatch.fnmatch(k, a[len("scenario:"):]) for k in kinds)
                   for a in view.applies_to)
    for a in view.applies_to:
        if a.startswith("scenario:"):
            continue
        try:
            cls = resolve_path(a)
        except (ImportError, AttributeError):
            continue
        if isinstance(cls, type) and isinstance(obj, cls):
            return True
    return False


def scenario_kinds(sc: Any) -> tuple[str, ...]:
    """The kinds of a scenario, as the views name them: ``driver/<kind>``, ``target/<kind>/<model>``,
    ``medium/<kind>`` and ``detector/<kind>``."""
    d = sc.to_dict()
    out = []
    drv = d.get("driver") or {}
    if drv.get("kind"):
        out.append(f"driver/{drv['kind']}")
    tgt = d.get("target") or {}
    if tgt.get("kind"):
        out.append(f"target/{tgt['kind']}/{tgt.get('model') or ''}")
    for part in ("medium", "detector"):
        x = d.get(part) or {}
        if isinstance(x, dict) and x.get("kind"):
            out.append(f"{part}/{x['kind']}")
    return tuple(out)


def list_mechanisms(obj: Any = None, *, area: Optional[int] = None, release: Optional[str] = None) -> list[MechanismView]:
    """The registered views, in catalogue order: those that apply to ``obj`` (a library object or a scenario), of
    ``area`` or added by version ``release``. Views provided by a package of layer 4 are listed once that package is imported
    (:data:`CATALOGUE` lists them all)."""
    reg = registered()
    order = {n: i for i, n in enumerate(CATALOGUE)}
    out = sorted(reg.values(), key=lambda v: (order.get(v.name, 10_000), v.name))
    if area is not None:
        out = [v for v in out if v.area == area]
    if release is not None:
        out = [v for v in out if v.release == release]
    if obj is not None:
        out = [v for v in out if _applies(v, obj)]
    return out


def _ensemble_default(obj: Any) -> Optional[str]:
    """The default view of an ``ensembles.Ensemble`` by what its members are: an ensemble of states draws their
    mixture's Wigner function (``phase_space``); any other ensemble (of intensities, channels or other parameters) its
    weights (``intensity_ensemble``'s ensemble panel, which draws no spectra for it)."""
    kind = getattr(obj, "kind", None)
    members = tuple(getattr(obj, "members", ()) or ())
    if kind == "state" and members and all(hasattr(m, "wigner") or hasattr(m, "reduced_single") for m in members):
        return "phase_space"
    return "intensity_ensemble"


def default_view_name(obj: Any) -> Optional[str]:
    """The default view of an object along its class hierarchy (:data:`DEFAULT_VIEWS`), or ``None``; an ensemble's
    by its members (:func:`_ensemble_default`)."""
    if type(obj).__name__ == "Ensemble" and type(obj).__module__.startswith("ultrafastq.ensembles"):
        return _ensemble_default(obj)
    table = _default_classes()
    for c in type(obj).__mro__:
        name = table.get(f"{c.__module__}.{c.__qualname__}")
        if name is not None:
            return name
    return None


_DEFAULT_CLASSES: dict[str, str] = {}


def _default_classes() -> Mapping[str, str]:
    """:data:`DEFAULT_VIEWS` by the classes' own module paths (resolved once; a class that cannot be imported is
    left out)."""
    if not _DEFAULT_CLASSES:
        for public, view in DEFAULT_VIEWS.items():
            try:
                cls = resolve_path(public)
            except (ImportError, AttributeError):
                continue
            if isinstance(cls, type):
                _DEFAULT_CLASSES.setdefault(f"{cls.__module__}.{cls.__qualname__}", view)
    return _DEFAULT_CLASSES
