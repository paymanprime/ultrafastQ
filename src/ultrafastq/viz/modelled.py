# SPDX-License-Identifier: MIT
"""Elements the library models with functions: ``viz.modelled``.

Many elements of the tutorials' experiments have no class: the library computes them with a function. A Kerr medium
is ``kerr_bsv.kerr_map_ensemble``, a photonic time crystal ``photonic_time_crystal.floquet_tongue``, an SU(1,1)
amplifier ``su11_interferometer.su11_output``. ``viz.optics.element`` would draw them grey and mark them "not
modelled", which they are not. ``viz.modelled`` draws them in colour, names the function that computes them on the
card, and prints the values the notebook passes to it, marked ``set``:

>>> from ultrafastq import viz
>>> kerr = viz.modelled("Kerr medium", by="ultrafastq.kerr_bsv.kerr_map_ensemble", glyph="kerr_crystal",
...                     takes=("driver",), gives=("same",), kerr_gamma=0.1807)
>>> ax = viz.draw(kerr)                                      # doctest: +SKIP

``by`` must be a public function of the library (its dotted path is resolved when the element is made); ``glyph`` any
glyph of the library; ``takes`` and ``gives`` the beam roles, as for ``viz.optics.element``. Like every setup, the
drawing runs nothing: the function is named, never called.
"""

from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .adapters import Roles, register_adapter
from .cards import card_scene
from .scene import CARRIES, Label, Scene

__all__ = ["ModelledElement", "modelled"]


@dataclass(frozen=True, eq=False)
class ModelledElement:
    """An element the library models with a function: its name, the function's dotted path, its glyph, its beam roles
    and outputs, the values the notebook passes (``(name, value)``, printed ``set``) and the drawing parameters of
    its glyph (``drawn``)."""

    label: str
    by: str
    glyph: str
    takes: tuple[str, ...] = ()
    gives: tuple[str, ...] = ()
    outputs: int = 1
    values: tuple[tuple[str, Any], ...] = ()
    split: Optional[tuple[tuple[str, ...], tuple[str, ...]]] = None
    drawn: tuple[tuple[str, Any], ...] = ()

    @property
    def roles(self) -> Roles:
        return Roles(takes=self.takes, gives=self.gives, outputs=self.outputs, name=self.label, split=self.split)

    @property
    def function(self) -> str:
        """The function's name without the package (``kerr_bsv.kerr_map_ensemble``)."""
        return self.by.replace("ultrafastq.", "", 1)

    def labels(self) -> list[Label]:
        """The values the notebook passes, each ``set``, its source the function's argument (``kerr_map_ensemble.
        kerr_gamma``), or ``modelled.<name>`` for a value that is not one of its arguments."""
        fn = self.by.rpartition(".")[2]
        try:
            args = set(inspect.signature(_resolve(self.by)).parameters)
        except (TypeError, ValueError):
            args = set()
        out = []
        for name, v in self.values:
            if isinstance(v, (bool, np.bool_)):
                text, value = str(bool(v)), str(bool(v))
            elif isinstance(v, (int, float, np.integer, np.floating)):
                text, value = f"{float(v):.4g}" if isinstance(v, (float, np.floating)) else str(int(v)), float(v)
            else:
                text, value = str(v), str(v)
            # an argument of the function names it; any other value is the element's own (``modelled.R``)
            out.append(Label(text=f"{name} = {text}", value=value, unit=None,
                             source=f"{fn}.{name}" if name in args else f"modelled.{name}", provenance="set",
                             anchor="", role="param"))
        return out


def _resolve(dotted: str) -> Any:
    """What a dotted path names: a module's function, or a method of a module's class
    (``ultrafastq.dynamics.QPinemInteraction.electron_zero``)."""
    parts = dotted.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        try:
            obj: Any = importlib.import_module(".".join(parts[:cut]))
        except ImportError:
            continue
        for name in parts[cut:]:
            obj = getattr(obj, name)
        return obj
    raise ImportError(f"no module of the library in {dotted}")


def _roles_tuple(roles: Sequence[str], what: str, extra: tuple[str, ...] = ()) -> tuple[str, ...]:
    if isinstance(roles, str):
        raise ValueError(f"{what}: a tuple of roles, such as ({roles!r},), not the string {roles!r}")
    out = tuple(roles)
    bad = [r for r in out if r not in CARRIES and r not in extra]
    if bad:
        raise ValueError(f"{what}: unknown beam roles {bad}; the roles are {', '.join(CARRIES)}"
                         + (f", or {' or '.join(repr(x) for x in extra)}" if extra else ""))
    return out


def modelled(label: str, *, by: str, glyph: str, takes: Sequence[str] = (), gives: Sequence[str] = (),
             outputs: int = 1, split: Optional[Sequence[Sequence[str]]] = None,
             drawn: Optional[Mapping[str, Any]] = None, **values: Any) -> ModelledElement:
    """An element the library models with the function ``by`` (its dotted path, ``"ultrafastq.kerr_bsv.
    kerr_map_ensemble"``), drawn in colour with ``glyph``, taking and giving the beam roles named, its ``values``
    printed ``set``. The function is resolved now (a path that names no public function of the library is refused) and
    never called. ``split``, for two outputs that give different roles, names the roles of each: ``split=(("electron",),
    ("quantum",))``. ``drawn`` sets drawing parameters of the glyph, which print nothing: a second field's pulse is
    ``glyph="laser_pulse", drawn={"role": "field2", "cycles": 12}``. A molecule given the value
    ``alignment="parallel"`` is drawn in a setup with its axis along the field, across the beam, as a scenario's
    aligned molecule is."""
    if not isinstance(by, str) or not by.startswith("ultrafastq.") or by.startswith("ultrafastq.viz."):
        raise ValueError(f"modelled({label!r}): by is the dotted path of a library function "
                         f"('ultrafastq.kerr_bsv.kerr_map_ensemble'), not {by!r}")
    if any(part.startswith("_") for part in by.split(".")):
        raise ValueError(f"modelled({label!r}): {by} is private; name a public function of the library")
    try:
        fn = _resolve(by)
    except (ImportError, AttributeError, ValueError) as exc:
        raise ValueError(f"modelled({label!r}): {by} names no function of the library ({exc})") from None
    if not callable(fn) or inspect.isclass(fn):
        raise ValueError(f"modelled({label!r}): {by} is not a function (a class draws as its own card: viz.draw)")
    if outputs not in (1, 2):
        raise ValueError(f"modelled({label!r}): one or two outputs, not {outputs}")
    from .glyphs import glyph_info
    known = dict(glyph_info(glyph).params)
    unknown = sorted(set(drawn or {}) - set(known))
    if unknown:
        raise ValueError(f"modelled({label!r}, drawn=…): the glyph {glyph!r} has no drawing parameter "
                         f"{', '.join(map(repr, unknown))}; it has {', '.join(sorted(known)) or 'none'}")
    t = _roles_tuple(takes, f"modelled({label!r}, takes=…)", extra=("photons", "any"))
    g = _roles_tuple(gives, f"modelled({label!r}, gives=…)", extra=("same",))
    if "same" in g and not t:
        raise ValueError(f"modelled({label!r}) gives 'same' (what it receives), so it takes something: "
                         f"takes=('driver',)")
    if not t and not g:
        raise ValueError(f"modelled({label!r}) takes and gives nothing: name what it gives (gives=('quantum',)) or "
                         f"takes (takes=('signal',))")
    sp: Optional[tuple[tuple[str, ...], tuple[str, ...]]] = None
    if split is not None:
        if outputs != 2 or len(split) != 2:
            raise ValueError(f"modelled({label!r}): split names the roles of two outputs (outputs=2)")
        parts = tuple(_roles_tuple(part, f"modelled({label!r}, split=…)", extra=("same",)) for part in split)
        extra = [r for part in parts for r in part if r not in g]
        if extra:
            raise ValueError(f"modelled({label!r}, split=…): {', '.join(extra)} not among the roles it gives")
        sp = (parts[0], parts[1])
    vals = []
    for k, v in values.items():
        if isinstance(v, (list, tuple, np.ndarray)) and not isinstance(v, str):
            arr = np.asarray(v)
            v = ", ".join(f"{float(x):.4g}" for x in arr.ravel()[:6]) + (" …" if arr.size > 6 else "") \
                if arr.dtype.kind in "iuf" else str(tuple(v))
        vals.append((str(k), v))
    return ModelledElement(str(label), by, glyph, t, g, int(outputs), tuple(vals), sp, tuple((drawn or {}).items()))


def modelled_card(el: ModelledElement) -> Scene:
    """A modelled element alone: its glyph in colour, its values ``set``, and the function that computes it."""
    labels = el.labels()
    carries = next((r for r in el.gives if r in CARRIES), next((r for r in el.takes if r in CARRIES), "driver"))
    return card_scene(el, glyph=el.glyph, fields=(), labels=labels, params=dict(el.drawn), title=f"viz.modelled: {el.label}",
                notes=[f"modelled by {el.function} (the library computes it; the drawing calls nothing)"],
                carries=carries,
                description=f"{el.label}, modelled by {el.function}: "
                            + ("; ".join(lab.text for lab in labels) or "no values given") + ".")


register_adapter("ultrafastq.viz.modelled.ModelledElement",
                 example='viz.modelled("Kerr medium", by="ultrafastq.kerr_bsv.kerr_map_ensemble", '
                         'glyph="kerr_crystal", takes=("driver",), gives=("same",), kerr_gamma=0.18)',
                 roles=lambda el: el.roles, family="optics")(lambda el, **opts: modelled_card(el))
