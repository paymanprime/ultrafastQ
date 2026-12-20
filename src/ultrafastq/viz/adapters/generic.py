# SPDX-License-Identifier: MIT
"""Generic cards of the plugin protocols (driver, medium, detector and source).

An object no adapter claims is drawn through the first protocol of :mod:`ultrafastq.plugins` it satisfies: a driver
card like a coherent driver's, a medium card of its constructor's parameters, a detector card of its response to a
Poisson input, or a source card of its ``capability()``. Each card says that it is drawn through the protocol. A
source card never calls ``cumulants()``, whose cost depends on the source.
"""

from __future__ import annotations

import inspect
import math
from typing import Any

import numpy as np

from ..cards import RUN_TIME_NOTE, card_scene
from ..scene import Inset, Label, Scene
from . import PHOTONS, Roles
from .spec import format_value

__all__ = ["generic_driver_card", "generic_medium_card", "generic_detector_card", "generic_source_card",
           "DRIVER_ROLES", "MEDIUM_ROLES", "DETECTOR_ROLES", "SOURCE_ROLES"]

DRIVER_ROLES = Roles(gives=("driver",), name="driver")
MEDIUM_ROLES = Roles(takes=("driver",), gives=("same", "harmonic"), name="medium")
DETECTOR_ROLES = Roles(takes=PHOTONS, gives=("signal",), name="detector")
SOURCE_ROLES = Roles(gives=("harmonic",), name="source")


def _constructor_fields(obj: Any) -> list[str]:
    """The constructor parameters the object holds as plain (non-callable) attributes."""
    try:
        params = inspect.signature(type(obj)).parameters
    except (TypeError, ValueError):
        return []
    out = []
    for name, p in params.items():
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) or not hasattr(obj, name):
            continue
        v = getattr(obj, name)
        if callable(v) or not isinstance(v, (int, float, str, bool, type(None), np.number)):
            continue
        out.append(name)
    return out


def _protocol_note(obj: Any, proto: str) -> str:
    return f"drawn through {proto}: no adapter is registered for {type(obj).__name__}"


def generic_driver_card(obj: Any) -> Scene:
    """The card of an object that satisfies ``plugins.DriverProtocol``: like a coherent driver's."""
    from .drivers import driver_card
    fields = ["name"] + [f for f in _constructor_fields(obj) if f != "name"]
    return driver_card(obj, ("laser_pulse",), fields, [RUN_TIME_NOTE, _protocol_note(obj, "DriverProtocol")],
                       reference=False, x_max=6.0)


def generic_medium_card(obj: Any) -> Scene:
    """The card of an object that satisfies ``plugins.MediumProtocol``: its constructor's parameters; its response
    needs a field and is computed at run time."""
    notes = [_protocol_note(obj, "MediumProtocol"), "response(E0, omega): computed at run time"]
    return card_scene(obj, glyph="atom", fields=_constructor_fields(obj), notes=notes)


def generic_detector_card(obj: Any) -> Scene:
    """The card of an object that satisfies ``plugins.DetectorProtocol``: its response (``measured_distribution``) to
    a Poisson photon-number input of mean 5, the input dashed."""
    n = np.arange(26)
    pn = np.exp(-5.0 + n * math.log(5.0) - np.array([math.lgamma(k + 1) for k in n]))
    out = np.asarray(obj.measured_distribution(pn), float).ravel()
    m = np.arange(len(out))
    inset = Inset(kind="bars", data={"x": m.astype(float), "y": out}, xlabel="recorded count", ylabel="probability",
                  source=f"{type(obj).__name__}.measured_distribution(Poisson, mean 5)",
                  references={"Poisson input": np.vstack([n.astype(float), pn])}, role="quantum")
    return card_scene(obj, glyph="photodiode", fields=_constructor_fields(obj), inset=inset,
                notes=[_protocol_note(obj, "DetectorProtocol")])


def capability_labels(obj: Any, anchor: str = "") -> list[Label]:
    """The engine, what it provides and the regime of ``obj.capability()``: computed labels (the regime, printed
    long, as a note)."""
    cap = obj.capability()
    cls = type(obj).__name__
    out = [Label(text=f"engine = {cap.engine}", value=str(cap.engine), unit=None, source=f"{cls}.capability().engine",
                 provenance="computed", anchor=anchor, role="param")]
    provides = ", ".join(sorted(cap.provides)) if getattr(cap, "provides", None) else "none"
    out.append(Label(text=f"provides: {provides}", value=provides, unit=None, source=f"{cls}.capability().provides",
                     provenance="computed", anchor=anchor, role="note"))
    regime = format_value(dict(getattr(cap, "regime", {}) or {}), ".3g")[1]
    out.append(Label(text=f"regime: {regime}", value=regime, unit=None, source=f"{cls}.capability().regime",
                     provenance="computed", anchor=anchor, role="note"))
    return out


def generic_source_card(obj: Any) -> Scene:
    """The card of an object that satisfies ``plugins.SourceProtocol``: its constructor's parameters and its
    ``capability()``: the engine, what it provides and the regime where its model holds. ``cumulants()`` is never
    called: its cost depends on the source."""
    import dataclasses
    labs = capability_labels(obj)
    scene = card_scene(obj, glyph="atom", fields=_constructor_fields(obj),
                 labels=[lab for lab in labs if lab.role == "param"],
                 notes=[_protocol_note(obj, "SourceProtocol"), "cumulants(order): computed at run time"])
    main = scene.elements[0]
    notes = tuple(dataclasses.replace(lab, anchor=main.id) for lab in labs if lab.role == "note")
    return dataclasses.replace(scene, elements=(dataclasses.replace(main, labels=main.labels + notes),)
                               + scene.elements[1:])
