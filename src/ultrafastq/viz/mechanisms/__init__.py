# SPDX-License-Identifier: MIT
"""Mechanism views: small computed figures of the physics, each computed by the library function the physics already
uses, costing milliseconds, and stating its model and validity on the figure.

>>> from ultrafastq import viz
>>> from ultrafastq.states import GaussianState
>>> ax = viz.mechanism(GaussianState.squeezed(r=0.6))            # doctest: +SKIP
>>> ax = viz.mechanism(name="photon_ladder", kind="thermal", nbar=2.0)   # doctest: +SKIP

:func:`mechanism` draws a view of an object (its default view, or the one named), of a scenario (whose inputs it
resolves through ``Scenario.mechanism_inputs``), or of parameters alone; :func:`mechanism_scene` gives its scene, plain
data that tests read and JSON round-trips; :func:`list_mechanisms` lists the views (of an object, an area or a
release); :func:`register_mechanism` registers a view (packages of layer 4 provide theirs). Every drawn number names
its source; every figure carries a badge with its validity (✓ valid, ! caution near a bound, ✕ outside validity, ?
unknown), the parameters with their provenance and, as its caption, the functions it computed with.

The catalogue (:data:`CATALOGUE`) holds 55 views in eleven areas: the 35 of areas 0 to 5 and the 20 of areas 6 to 10.
Three are provided by packages of layer 4, which the visual layer may not import: ``hierarchy_graph`` by
``ultrafastq.hierarchy``, ``inference_chain`` by ``ultrafastq.expdata`` and ``evidence_graph`` by
``ultrafastq.benchmarks``; each registers its view when it is imported.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any, Optional

from ..scene import MechanismScene
from .registry import (
    AREAS,
    CATALOGUE,
    CLASS_VIEWS,
    DEFAULT_VIEWS,
    ELEMENT_VIEWS,
    MechanismView,
    ViewParam,
    default_view_name,
    get_view,
    list_mechanisms,
    register_mechanism,
)
from .resolve import Context, Drawn, build

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["mechanism", "mechanism_scene", "list_mechanisms", "register_mechanism", "MechanismView", "ViewParam", "Context",
           "Drawn", "CATALOGUE", "AREAS", "DEFAULT_VIEWS", "CLASS_VIEWS", "ELEMENT_VIEWS", "select_view"]


def select_view(obj: Any = None, name: Optional[str] = None) -> MechanismView:
    """The view to draw: ``name`` (which must apply to ``obj``), or the object's default view."""
    from ..adapters import NotDrawable
    from .registry import _applies
    from .resolve import is_scenario
    if name is None:
        if obj is None:
            raise TypeError("viz.mechanism draws an object's default view, or the view you name: give an object, a "
                            "name, or both")
        vname = None if is_scenario(obj) else default_view_name(obj)
        if vname is None:
            views = [v.name for v in list_mechanisms(obj)]
            what = "the scenario" if is_scenario(obj) else type(obj).__name__
            raise NotDrawable(f"{what} has no default view; name one of the views that apply to it: "
                              f"{', '.join(views) or 'none'} (viz.list_mechanisms(obj))")
        return get_view(vname)
    view = get_view(name)
    if obj is not None and not _applies(view, obj):
        what = "a scenario of these kinds" if is_scenario(obj) else type(obj).__name__
        raise NotDrawable(f"the view {name!r} does not apply to {what}; it applies to "
                          f"{', '.join(view.applies_to) or 'parameters only'}")
    return view


def mechanism_scene(obj: Any = None, name: Optional[str] = None, **params: Any) -> MechanismScene:
    """The scene of a mechanism view (validated): the view ``name`` of ``obj`` (or the object's default view, or
    the view on its parameters alone), with ``params`` set by you."""
    view = select_view(obj, name)
    scene = build(view, obj, params)
    scene.validate()
    return scene


def mechanism(obj: Any = None, name: Optional[str] = None, *, ax: Optional["Axes"] = None,
              theme: Optional[str] = None, show_equations: bool = False, **params: Any) -> "Axes":
    """Draw a mechanism view: of an object (its default view, or ``name``), of a scenario, or of parameters alone
    (``viz.mechanism(name="photon_ladder", nbar=2.0)``). With ``ax``, into that axes (the panels as its inset axes);
    without it, into a new figure of the theme's width. ``show_equations`` prints the view's equations under the
    panels. Returns the axes, whose figure records the view, its badge and each parameter's provenance."""
    from ..render import _record, render
    t0 = time.perf_counter()
    scene = mechanism_scene(obj, name, **params)
    out = render(scene, ax, theme=theme, show_equations=show_equations)
    if ax is None and out.figure is not None:
        out.figure.viz_record = _record(scene, (time.perf_counter() - t0) * 1e3,  # type: ignore[union-attr]
                                        obj if obj is not None and not hasattr(obj, "mechanism_inputs") else None)
    return out
