# SPDX-License-Identifier: MIT
"""One entry point, :func:`draw`, and the adapter registry.

An adapter turns an object into a :class:`~ultrafastq.viz.Scene`, reading its attributes; ``draw`` finds the adapter
along the object's class hierarchy (the first registered class wins, so a subclass inherits its parent's card unless
it registers its own), validates the scene, lays it out and renders it.

The registry names classes by dotted path (``"ultrafastq.media.targets.GasJet"``), so that registering a card imports
nothing and the modules of the visual layer import no other library namespace when they load (the module-level import
graph gains no edge): an adapter imports what it calls when it runs. :func:`register_adapter` takes a class
or its dotted path. A plugin registers its adapters in the ``register`` function its entry point already names; viz
never discovers plugins itself.

The setup elements of the library are registered in five families (:mod:`.drivers`, :mod:`.media`,
:mod:`.detectors`, :mod:`.channels`, :mod:`.sources`), most as declarative specs (:class:`~.spec.AdapterSpec`, registered by
:func:`register_spec`), each adapter with its :class:`Roles`: what the element takes and gives in a setup.
:func:`coverage` gives the decision for every class of layers 1–3: drawn by an adapter, a mechanism view or a
result view, drawn through a protocol, printed on another class's card, or not drawn, with the reason.

Objects no adapter claims are tried against the protocols of :mod:`ultrafastq.plugins` (driver, medium, detector,
source) and drawn as generic cards; anything else raises :class:`NotDrawable`, naming the drawable classes nearest to
it, or the stage that will draw it.
"""

from __future__ import annotations

import re
import sys
import time
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, TypeVar, Union

from ..scene import Scene

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["draw", "register_adapter", "adapter_for", "NotDrawable", "registry", "scene_of", "AdapterEntry",
           "Adapter", "Roles", "roles_of", "coverage", "register_spec", "AdapterSpec", "main_card", "PHOTONS", "drawing_of"]

Adapter = Callable[..., Scene]
A = TypeVar("A", bound=Callable[..., Scene])

_DOTTED = re.compile(r"^[A-Za-z_]\w*(\.[A-Za-z_]\w*)+$")

#: the roles that are light: what a photon detector detects
PHOTONS: tuple[str, ...] = ("driver", "field2", "harmonic", "quantum")


class NotDrawable(TypeError):
    """The object has no adapter, along its class hierarchy, and satisfies no plugin protocol."""


@dataclass(frozen=True)
class Roles:
    """How an element sits in a setup: the beam roles it takes and gives, its number of outputs (2: a splitter or a pair
    source), whether it may stand in a beam path (``False``: a card only, such as a rate table), and its short name in a
    setup.

    ``takes`` names roles of :data:`~ultrafastq.viz.scene.CARRIES`, or ``"photons"`` (any light) or ``"any"``; ``gives``
    names roles, or ``"same"``: the roles it receives, passed on (a channel, an optic, a medium that keeps the driver).
    ``split``, for an element with two outputs that gives different roles at each (a free-electron cat generator: the
    electron at the first, the photonic state at the second; a gas jet: the driver and the harmonics it passes on at
    the first, its photoelectrons at the second), names the roles of each output, ``"same"`` standing for the roles
    it passes on; without it both outputs give every role of ``gives``. ``reflects``: the element works in reflection
    (a plasma mirror, a grazing-incidence thin film), so its output leaves the face its input arrives at, drawn
    turning up from that face."""

    takes: tuple[str, ...] = ()
    gives: tuple[str, ...] = ()
    outputs: int = 1
    placeable: bool = True
    name: Optional[str] = None
    split: Optional[tuple[tuple[str, ...], tuple[str, ...]]] = None
    reflects: bool = False

    def __post_init__(self) -> None:
        if self.split is not None:
            if self.outputs != 2 or len(self.split) != 2:
                raise ValueError(f"Roles.split names the roles of two outputs; this element has {self.outputs}")
            extra = [r for part in self.split for r in part if r not in self.gives]
            if extra:
                raise ValueError(f"Roles.split: {', '.join(extra)} not among the roles the element gives "
                                 f"({', '.join(self.gives)})")


RolesLike = Union[Roles, Callable[[Any], Roles]]


@dataclass(frozen=True)
class AdapterEntry:
    """A registered adapter: the class it draws (dotted path), the adapter, the module that registered it, a
    constructor expression that builds an example object (``"drivers.BSVDriver(n_modes=2)"``), and
    the element's :class:`Roles` (or a function of the object that gives them), its family and its spec."""

    target: str
    adapter: Callable[..., Scene]
    registered_by: str
    example: Optional[str] = None
    roles: RolesLike = Roles()
    family: Optional[str] = None
    spec: Any = None


_REGISTRY: dict[str, AdapterEntry] = {}


def _key(cls: Union[type, str]) -> str:
    if isinstance(cls, str):
        if not _DOTTED.match(cls):
            raise ValueError(f"register_adapter takes a class or its dotted path (\"package.module.Class\"), "
                             f"not {cls!r}")
        return cls
    if not isinstance(cls, type):
        raise TypeError(f"register_adapter takes a class or its dotted path, not {cls!r}")
    return f"{cls.__module__}.{cls.__qualname__}"


def register_adapter(cls: Union[type, str], *, example: Optional[str] = None, roles: Optional[RolesLike] = None,
                     family: Optional[str] = None) -> Callable[[A], A]:
    """Register the decorated function as the adapter of ``cls`` (a class or its dotted path): ``adapter(obj, **opts) ->
    Scene``. A later registration for the same class replaces the earlier one. ``roles`` says how the element sits in a
    setup; without it, the element is a card only."""
    key = _key(cls)

    def decorate(fn: A) -> A:
        if not callable(fn):
            raise TypeError(f"an adapter must be callable, not {fn!r}")
        _REGISTRY[key] = AdapterEntry(key, fn, getattr(fn, "__module__", "?"), example,
                                      roles if roles is not None else Roles(placeable=False), family)
        return fn

    return decorate


def registry() -> Mapping[str, AdapterEntry]:
    """The adapter registry, read-only: ``{dotted class path: entry}``."""
    return MappingProxyType(_REGISTRY)


def _entry_for(obj: Any) -> Optional[AdapterEntry]:
    for c in type(obj).__mro__:
        entry = _REGISTRY.get(f"{c.__module__}.{c.__qualname__}")
        if entry is not None:
            return entry
    return None


def adapter_for(obj: Any) -> Optional[Adapter]:
    """The adapter of the first class along ``type(obj).__mro__`` that has one, or ``None``."""
    entry = _entry_for(obj)
    return None if entry is None else entry.adapter


def _fallback(obj: Any) -> Optional[tuple[Adapter, Roles]]:
    from ... import plugins as P
    from . import generic
    if isinstance(obj, P.DriverProtocol):
        return generic.generic_driver_card, generic.DRIVER_ROLES
    if isinstance(obj, P.MediumProtocol):
        return generic.generic_medium_card, generic.MEDIUM_ROLES
    if isinstance(obj, P.DetectorProtocol):
        return generic.generic_detector_card, generic.DETECTOR_ROLES
    if isinstance(obj, P.SourceProtocol):
        return generic.generic_source_card, generic.SOURCE_ROLES
    return None


def roles_of(obj: Any) -> Roles:
    """How an object sits in a setup: the :class:`Roles` of its adapter, or of the protocol it satisfies."""
    entry = _entry_for(obj)
    if entry is not None:
        r = entry.roles
        return r(obj) if callable(r) else r
    fb = _fallback(obj)
    if fb is not None:
        return fb[1]
    raise NotDrawable(_not_drawable_message(obj))


def _neighbours(obj: Any, n: int = 3) -> list[str]:
    """Up to ``n`` registered classes near the object's class: in its module first, then with the most shared bases,
    then in its package."""
    cls = type(obj)
    bases = set(cls.__mro__[1:-1])
    scored = []
    for key in _REGISTRY:
        module, _, qual = key.rpartition(".")
        if module.startswith("ultrafastq.viz"):          # the visual layer's own elements are no neighbours
            continue
        same = module == cls.__module__
        shared = 0
        mod = sys.modules.get(module)
        target = getattr(mod, qual, None) if mod is not None else None
        if isinstance(target, type):
            shared = len(bases & set(target.__mro__[1:-1]))
        prefix = 0
        for a, b in zip(module.split("."), cls.__module__.split(".")):
            if a != b:
                break
            prefix += 1
        scored.append(((same, shared, prefix), qual))
    scored.sort(key=lambda t: (-t[0][0], -t[0][1], -t[0][2], t[1]))
    return [q for _, q in scored[:n]]


def _not_drawable_message(obj: Any) -> str:
    from .coverage import decision_for
    d = decision_for(type(obj))
    name = type(obj).__name__
    if d is not None and d.decision == "printed":
        return f"cannot draw {name} alone: it is printed on the card of {d.detail}"
    if d is not None and d.decision == "not_drawn":
        return f"{name} is not drawn: {d.detail}"
    near = _neighbours(obj)
    return (f"cannot draw {name}: no adapter is registered for it or its bases, and it satisfies no plugin "
            f"protocol; drawable classes near it: {', '.join(near) or 'none'}")


def drawing_of(obj: Any) -> dict[str, str]:
    """How the visual layer draws ``obj``: ``{"how": ..., "by": ..., "reason": ...}``. ``how`` is ``"own card"`` (an
    adapter registered outside the library; ``by`` names the module that registered it), ``"library card"``, ``"result
    view"`` or ``"mechanism view"`` (``by`` names the view), ``"state card"`` (a state drawn as a source), ``"protocol
    fallback"`` (``by`` names the plugin protocol whose generic card draws it), or ``"no"``, with the reason."""
    entry = _entry_for(obj)
    if entry is not None:
        own = not entry.registered_by.startswith("ultrafastq.")
        return {"how": "own card" if own else "library card", "by": entry.registered_by, "reason": ""}
    from ..result_views.dispatch import result_view_for
    try:
        rv = result_view_for(obj)
    except (TypeError, ValueError):                          # an array, or a dict several views take
        rv = None
    if rv is not None:
        return {"how": "result view", "by": str(getattr(rv, "name", rv)), "reason": ""}
    view = _class_view(obj)
    if view is not None:
        return {"how": "mechanism view", "by": view, "reason": ""}
    from ..sources import is_state
    if is_state(obj):
        return {"how": "state card", "by": "viz.sources.state", "reason": ""}
    fb = _fallback(obj)
    if fb is not None:
        from . import generic
        proto = {generic.generic_driver_card: "DriverProtocol", generic.generic_medium_card: "MediumProtocol",
                 generic.generic_detector_card: "DetectorProtocol",
                 generic.generic_source_card: "SourceProtocol"}.get(fb[0], "a plugin protocol")
        return {"how": "protocol fallback", "by": proto, "reason": ""}
    from ... import plugins as P
    if isinstance(obj, P.RepresentationProtocol):
        return {"how": "no", "by": "", "reason": "a state representation, which no setup element's card fits "
                "(viz.sources.state(cov=..., mean=...) draws a state from the second moments a representation gives)"}
    return {"how": "no", "by": "", "reason": _not_drawable_message(obj)}


def scene_of(obj: Any, **opts: Any) -> Scene:
    """The scene of an object: the object itself if it is a scene, else its adapter's, else its result view's (a result,
    a report, a function's dict), else its default mechanism view's, else a protocol card."""
    if isinstance(obj, Scene):
        if opts:
            raise TypeError(f"a scene is drawn as it is; options {sorted(opts)} apply to objects only")
        return obj
    ad = adapter_for(obj)
    if ad is None:
        from ..result_views.dispatch import result_view_for
        if result_view_for(obj) is not None:          # an array, or a dict no view or several views take, raise here
            from ..result_views import result_scene
            return result_scene(obj, **opts)
        view = _class_view(obj)
        if view is not None:                         # a class drawn by its default mechanism view
            from ..mechanisms import mechanism_scene
            return mechanism_scene(obj, view, **opts)
        from ..sources import is_state, state, state_card
        if is_state(obj) and not opts:               # a state with no card or view of its own: its card as a source
            return state_card(state(obj))
        fb = _fallback(obj)
        ad = fb[0] if fb is not None else None
    if ad is None:
        raise NotDrawable(_not_drawable_message(obj))
    return ad(obj, **opts)


def _class_view(obj: Any) -> Optional[str]:
    """The default mechanism view of an object whose class the coverage map gives to a view (not a setup element,
    whose card ``draw`` keeps)."""
    from ..mechanisms.registry import CLASS_VIEWS, default_view_name
    name = default_view_name(obj)
    return name if name is not None and name in set(CLASS_VIEWS.values()) and _is_class_view(obj) else None


def _is_class_view(obj: Any) -> bool:
    from ..mechanisms.registry import CLASS_VIEWS, resolve_path
    for public in CLASS_VIEWS:
        try:
            cls = resolve_path(public)
        except (ImportError, AttributeError):
            continue
        if isinstance(cls, type) and isinstance(obj, cls):
            return True
    return False


def main_card(scene: Scene) -> Scene:
    """The card of a scene: the scene itself, or the first panel of a card with nested cards."""
    while scene.layout == "grid" and scene.panels:
        scene = scene.panels[0]
    return scene


def draw(obj: Any, ax: Optional["Axes"] = None, *, theme: Optional[str] = None, **opts: Any) -> "Axes":
    """Draw an object (or a scene): its adapter builds the scene, which is validated, laid out and rendered.

    With ``ax``, into that axes, the figure left alone; without it, into a new figure sized by the theme. Returns the
    axes. ``opts`` go to the adapter (``viz.draw(state, wigner=True)``)."""
    from ..render import _record, render
    t0 = time.perf_counter()
    scene = scene_of(obj, **opts)
    scene.validate()
    out = render(scene, ax, theme=theme)
    if ax is None and out.figure is not None:
        out.figure.viz_record = _record(scene, (time.perf_counter() - t0) * 1e3,  # type: ignore[union-attr]
                                        None if isinstance(obj, Scene) else obj)
    return out


def coverage() -> Mapping[str, Any]:
    """The coverage map: for every class exported by a namespace of layers 1–3, its decision (``adapter``, ``view``,
    ``result``, ``fallback``, ``printed`` or ``not_drawn``) and its detail (the family, the default mechanism view, the
    result view, the protocol, the class whose card prints it, or the reason)."""
    from .coverage import coverage_map
    return coverage_map()


# the families register their adapters on import; they import no library namespace at module level
from . import channels as channels  # noqa: E402,F401
from . import detectors as detectors  # noqa: E402,F401
from . import drivers as drivers  # noqa: E402,F401
from . import layer0 as layer0  # noqa: E402,F401
from . import media as media  # noqa: E402,F401
from . import sources as sources  # noqa: E402,F401
from . import states as states  # noqa: E402,F401
from .spec import AdapterSpec, register_spec  # noqa: E402
