# SPDX-License-Identifier: MIT
"""The coverage map: every class exported by a namespace of layers 1–3, and the layer-0 classes the tutorials construct,
and how the visual layer draws each.

A class is drawn by its adapter (``adapter``, with the family), drawn by its default mechanism view (``view``, with the
view), drawn by a result view (``result``, with the view), drawn through a plugin protocol (``fallback``, with
the protocol), printed on the card of the class that holds it (``printed``), or not drawn (``not_drawn``, with the
reason). The ``adapter`` decisions are read from the adapter registry, the ``view`` decisions from the default views of
the mechanism registry (``ultrafastq.viz.mechanisms.CLASS_VIEWS``) and the ``result`` decisions from the result-view
registry (``ultrafastq.viz.result_views.RESULT_VIEWS``), so a class that gets one moves there by itself; every other
decision is stated below. A class exported later with no decision is ``undecided`` until it gets one:
``tests/test_viz_coverage.py`` fails while any class is undecided.

The map imports the namespaces of layers 1–3 when it is first asked for, never when the visual layer is imported.
"""

from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass
from typing import Literal, Mapping, Optional

__all__ = ["Decision", "coverage_map", "decision_for", "exported_classes", "STATED", "DECISIONS", "rebuildable_paths"]

DecisionKind = Literal["adapter", "view", "result", "fallback", "printed", "not_drawn", "undecided"]

#: the decisions, in the order the documentation lists them
DECISIONS: tuple[str, ...] = ("adapter", "view", "result", "fallback", "printed", "not_drawn")


@dataclass(frozen=True)
class Decision:
    """How the visual layer draws one exported class: its public name (the first namespace that exports it), its
    class path, the decision, its detail (the family, the default mechanism view, the result view, the protocol, the
    class whose card prints it, or the reason) and the other public names of the same class."""

    name: str
    path: str
    decision: DecisionKind
    detail: str
    also: tuple[str, ...] = ()


#: every decision other than ``adapter``, by public name: (decision, detail)
STATED: Mapping[str, tuple[str, str]] = {
    # drawn through a plugin protocol (the generic cards of the fallback)
    "drivers.Driver": ("fallback", "DriverProtocol"),
    "media.Medium": ("fallback", "MediumProtocol"),
    "correlations.EmissionSource": ("fallback", "SourceProtocol"),
    # printed on the card of the class that holds them
    "measure.CalibrationRequirement": ("printed", "the response and camera cards (SPADResponse, SNSPDResponse, "
                                                  "TESResponse, the pixel-array models)"),
    "measure.ReadoutNoise": ("printed", "EMCCDModel"),
    "channels.ChannelClass": ("printed", "GaussianChannel"),
    "povm.OutcomeSpec": ("printed", "POVM"),
    "qedhhg.ElectronGrid": ("printed", "ModelAtom"),
    "hybrid.FieldSpec": ("printed", "the hybrid sources' cards (TwoLevelEmitterSource, JaynesCummingsSource, "
                                    "PINEMSource, IonizationBackActionSource), which print its Fock cutoff n_fock"),
    "hybrid.MatterImport": ("printed", "the drawing of the MatterSpec that holds it (its imports: the provenance of "
                                       "matter data computed outside the library; MatterSpec is drawn by the view "
                                       "level_scheme)"),
    # exported, printed on the cards of what holds them
    "ensembles.GammaIntensityLaw": ("printed", "the BSV driver's card, whose inset is this intensity law of M-mode "
                                               "BSV (shape M/2, scale 2⟨I⟩/M)"),
    "qedhhg.CylindricalGrid": ("printed", "CylindricalAtom, whose card prints the grid's extent, spacing and "
                                          "absorber and draws its mask"),
    # not drawn, with the reason
    "observables.Observable": ("not_drawn", "a definition of what is computed, not a thing in a setup"),
    "observables.Requirements": ("not_drawn", "a definition of what is computed, not a thing in a setup"),
    "qo_core.FieldMap": ("not_drawn", "an internal map"),
    "qo_core.RouteSpec": ("not_drawn", "a route definition"),
    "qo_core.ResponseModel": ("not_drawn", "an abstract base that satisfies no protocol; its subclasses register "
                                           "their own adapters"),
    "hybrid.Frame": ("not_drawn", "frame bookkeeping (an enumeration)"),
    "hybrid.FrameTransform": ("not_drawn", "frame bookkeeping"),
    "open_systems.UnitScaling": ("not_drawn", "a unit convention"),
    "propagation.QDHT": ("not_drawn", "a numerical transform"),
    "qutip_bridge.displaced_frame": ("not_drawn", "a context manager"),
}

_CACHE: dict[str, object] = {}


def exported_classes() -> Mapping[str, tuple[str, ...]]:
    """Every class exported by a namespace of layers 1–3 (the visual layer excluded): its class path and its public
    names (``namespace.Name``), in the order of the layers. Imports those namespaces."""
    if "exported" in _CACHE:
        return _CACHE["exported"]  # type: ignore[return-value]
    from ...api_stability import LAYERS
    out: dict[str, list[str]] = {}
    for layer in (1, 2, 3):
        for ns in LAYERS[layer]:
            if ns == "viz":
                continue
            mod = importlib.import_module(f"ultrafastq.{ns}")
            names = getattr(mod, "__all__", None)
            if names is None:
                names = [n for n in dir(mod) if not n.startswith("_")]
            for n in names:
                obj = getattr(mod, n, None)
                if inspect.isclass(obj) and str(obj.__module__ or "").startswith("ultrafastq"):
                    out.setdefault(f"{obj.__module__}.{obj.__qualname__}", []).append(f"{ns}.{n}")
    frozen = {k: tuple(v) for k, v in out.items()}
    _CACHE["exported"] = frozen
    return frozen


def coverage_map() -> Mapping[str, Decision]:
    """The decision for every exported class of layers 1–3, by public name (computed on each call, so an adapter or
    a view registered later counts)."""
    from ..mechanisms.registry import CLASS_VIEWS
    from ..result_views.registry import registered as result_views
    from . import registry
    reg = registry()
    results = {p: v.name for v in result_views().values() for p in v.classes}
    out: dict[str, Decision] = {}
    for path, names in exported_classes().items():
        stated = next((STATED[n] for n in names if n in STATED), None)
        view = next((CLASS_VIEWS[n] for n in names if n in CLASS_VIEWS), None)
        result = next((results[n] for n in names if n in results), None)
        if path in reg:
            d = Decision(names[0], path, "adapter", reg[path].family or "other", names[1:])
        elif view is not None:
            d = Decision(names[0], path, "view", view, names[1:])
        elif result is not None:
            d = Decision(names[0], path, "result", result, names[1:])
        elif stated is not None:
            d = Decision(names[0], path, stated[0], stated[1], names[1:])  # type: ignore[arg-type]
        else:
            d = Decision(names[0], path, "undecided", "no adapter and no stated decision: register an adapter, or "
                         "state a decision in ultrafastq/viz/adapters/coverage.py", names[1:])
        out[d.name] = d
    # the layer-0 classes the tutorials construct, from the layer-0 section
    from .layer0 import LAYER0
    for path, (decision, detail) in LAYER0.items():
        name = _public_name(path)
        if path in reg:
            d = Decision(name, path, "adapter", reg[path].family or "other")
        else:
            d = Decision(name, path, decision, detail)  # type: ignore[arg-type]
        out.setdefault(d.name, d)
    return out


def _public_name(path: str) -> str:
    """The public name of a layer-0 class: ``namespace.Name`` when its top-level namespace exports it, else its
    module path within the library (``tdse3d.polarized.PolarizedPulse``)."""
    module, _, name = path.rpartition(".")
    rel = module[len("ultrafastq."):] if module.startswith("ultrafastq.") else module
    top = rel.split(".")[0]
    try:
        mod = importlib.import_module(f"ultrafastq.{top}")
        if name in (getattr(mod, "__all__", None) or ()) or getattr(mod, name, None) is not None and \
                f"{getattr(mod, name).__module__}.{getattr(mod, name).__qualname__}" == path:
            return f"{top}.{name}"
    except ImportError:
        pass
    return f"{rel}.{name}"


def decision_for(cls: type) -> Optional[Decision]:
    """The decision for a class (``None`` for a class no namespace of layers 1–3 exports)."""
    path = f"{cls.__module__}.{cls.__qualname__}"
    from .layer0 import LAYER0
    if path not in exported_classes() and path not in LAYER0:
        return None
    return next(d for d in coverage_map().values() if d.path == path)


def rebuildable_paths() -> frozenset[str]:
    """The class paths a description may name (``serialization.element_from_description``): the library classes
    with an adapter, and the helper classes printed on another class's card (which a description holds as nested
    values: the readout noise of an EMCCD model, the electron grid of a model atom)."""
    from . import registry
    lib = {p for p in registry() if p.startswith("ultrafastq.") and not p.startswith("ultrafastq.viz.")}
    printed = {d.path for d in coverage_map().values() if d.decision == "printed"}
    return frozenset(lib | printed)
