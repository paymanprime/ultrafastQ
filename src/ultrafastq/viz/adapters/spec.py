# SPDX-License-Identifier: MIT
"""Declarative adapters: a :class:`AdapterSpec` says what a card shows, as data.

Most setup elements need nothing beyond the standard card with the right glyph, fields, computed values and inset, so
their adapters are specs:

* **fields** are read with ``getattr`` and marked ``set`` or ``default`` against the class signature, with
  ``FieldSpec.param`` for an attribute stored under another name and ``UnitSpec.convert`` for display units that are
  not factors;
* **computed values** come only from the object's own properties, parameter-free methods and methods with literal
  arguments, named by a call of the grammar ``name``, ``name()`` or ``name(literals)``, followed by any ``.attr`` or
  ``["key"]``. The call is parsed with :mod:`ast`, never evaluated as code, and each label's source is the call;
* **run-time methods** (``run``, ``propagate``, a response that needs a field) are listed by name, never called;
* **insets** keep at most 400 points per curve and 64 × 64 cells per image; larger images (and bar charts of more
  than 400 bars) are block-averaged, and the card says so;
* **nested** attributes that are drawable objects are drawn as their own cards, under the parent's.

A spec also records how its element sits in a setup (its :class:`~ultrafastq.viz.adapters.Roles`): the roles it
takes and gives, its outputs, and whether it may stand in a beam path at all. Registering a spec imports nothing: it
names its class by dotted path, and a unit conversion by the dotted path of a library function.
"""

from __future__ import annotations

import ast
import dataclasses
import math
import sys
from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Union

import numpy as np

from ..cards import MAX_POINTS, RUN_TIME_NOTE, FieldSpec, UnitSpec, card_scene, decimate
from ..scene import CARRIES, Inset, Label, Scene

__all__ = ["AdapterSpec", "Computed", "InsetSpec", "register_spec", "spec_card", "parse_call", "evaluate_call",
           "format_value", "block_average", "block_average_1d", "MAX_CELLS", "Family", "FAMILIES", "auto_name",
           "nested_cards", "regime_notes"]

Family = Literal["drivers", "media", "detectors", "channels", "sources", "states"]
FAMILIES: tuple[str, ...] = ("drivers", "media", "detectors", "channels", "sources", "states")
MAX_CELLS = 64                 # cells per image side: an adapter block-averages, never the renderer
LONG = 44                      # a computed value printed longer than this goes under the table, as a note
_TAKES = set(CARRIES) | {"photons", "any"}
_GIVES = set(CARRIES) | {"same"}


@dataclass(frozen=True)
class Computed:
    """A computed value: its printed name, the call that computes it (``"g2()"``, ``"capability().regime"``,
    ``'edge_states()["n_edge"]'``), the number format and unit. With ``when`` (a call), the value is shown only when
    that call returns true (``HeavyTailDriver``: g2 only while ``moments_finite``); ``brief`` shows it on the element
    in a setup."""

    label: str
    call: str
    fmt: str = ".4g"
    unit: Optional[UnitSpec] = None
    when: Optional[str] = None
    brief: bool = False


@dataclass(frozen=True)
class InsetSpec:
    """An inset: its kind, a function of the object that returns its arrays (made with the object's own calls; it
    may also return ``references``, ``xlim``, ``ylim`` and ``notes``, or ``None`` for no inset), the call named on
    the inset, the axis labels and scales, and the colour role of the curve."""

    kind: Literal["line", "bars", "ellipse", "image"]
    data: Callable[[Any], Optional[Mapping[str, Any]]]
    source: str
    xlabel: str
    ylabel: str
    xscale: Literal["linear", "log"] = "linear"
    yscale: Literal["linear", "log"] = "linear"
    role: Optional[str] = None


GlyphChoice = Union[str, tuple[str, ...], Callable[[Any], Union[str, tuple[str, ...], None]], None]


@dataclass(frozen=True)
class AdapterSpec:
    """A declarative adapter.

    ``cls`` is where the class is defined (``"ultrafastq.measure.detectors.ClickDetector"``); ``glyph`` a glyph, a
    row of glyphs joined by a beam, a choice by the object, or ``None`` (a labelled box); ``fields`` the attributes
    printed; ``computed`` the values computed with the object's own calls; ``inset`` its small plot; ``takes``,
    ``gives`` and ``outputs`` its beam roles in a setup; ``nested`` the attributes drawn as their own cards;
    ``run_time`` the methods listed, never called; ``notes`` what the card says besides; ``placeable=False`` makes it
    a card only. ``name`` is its short name in a setup, ``badge`` a word shown with its glyph, ``beside`` small glyphs
    next to it, ``example`` a constructor expression for the docs and the tests, ``run_time_note`` adds the drivers'
    note that wavelength, intensity and cycles are set at run time, and ``brief`` the fields shown on the element in a
    setup (by default, those the user set)."""

    cls: str
    family: Family
    glyph: GlyphChoice
    fields: tuple[Union[str, FieldSpec], ...]
    computed: tuple[Computed, ...] = ()
    inset: Optional[InsetSpec] = None
    takes: tuple[str, ...] = ()
    gives: tuple[str, ...] = ()
    outputs: int = 1
    nested: tuple[str, ...] = ()
    run_time: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    placeable: bool = True
    name: Optional[str] = None
    badge: Union[str, Callable[[Any], Optional[str]], None] = None
    beside: tuple[str, ...] = ()
    example: Optional[str] = None
    run_time_note: bool = False
    brief: Optional[tuple[str, ...]] = None
    reflects: bool = False

    @property
    def short(self) -> str:
        """The class name."""
        return self.cls.rpartition(".")[2]


# ---------------------------------------------------------------------------------------------------------------------
# the call grammar
# ---------------------------------------------------------------------------------------------------------------------

Step = tuple[Any, ...]


def _refuse(text: str, why: str) -> ValueError:
    return ValueError(f"{text!r} is not a call of the grammar (name, name(), name(literals), then any .attr or "
                      f"[\"key\"]): {why}")


def _literal(node: ast.AST, text: str) -> Any:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, complex, str, bool, type(None))):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)) \
            and isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)):
        v = node.operand.value
        return -v if isinstance(node.op, ast.USub) else v
    if isinstance(node, ast.Tuple):
        return tuple(_literal(e, text) for e in node.elts)
    raise _refuse(text, f"{ast.unparse(node)} is not a literal")


def _name(name: str, text: str) -> str:
    if name.startswith("_"):
        raise _refuse(text, f"{name} is private")
    return name


def parse_call(text: str) -> tuple[Step, ...]:
    """The steps of a call of the grammar: ``("attr", name)``, ``("call", args, kwargs)`` and ``("item", key)``.

    The grammar is ``name``, ``name()`` or ``name(literals)``, followed by any ``.attr``, ``(literals)`` or
    ``["key"]``; literals are numbers, strings, booleans, ``None`` and tuples of them. Anything else (an operator, a
    name as an argument, a private name, a lambda) is refused: a call is parsed, never evaluated as code."""
    if not isinstance(text, str) or not text.strip():
        raise _refuse(str(text), "it is empty")
    try:
        node = ast.parse(text.strip(), mode="eval").body
    except SyntaxError as exc:
        raise _refuse(text, f"it does not parse ({exc.msg})") from None
    steps: list[Step] = []

    def walk(n: ast.AST) -> None:
        if isinstance(n, ast.Name):
            steps.append(("attr", _name(n.id, text)))
        elif isinstance(n, ast.Attribute):
            walk(n.value)
            steps.append(("attr", _name(n.attr, text)))
        elif isinstance(n, ast.Call):
            if not isinstance(n.func, (ast.Name, ast.Attribute)):
                raise _refuse(text, "only a named method may be called")
            walk(n.func)
            if any(k.arg is None for k in n.keywords) or any(isinstance(a, ast.Starred) for a in n.args):
                raise _refuse(text, "no * or ** arguments")
            steps.append(("call", tuple(_literal(a, text) for a in n.args),
                          {str(k.arg): _literal(k.value, text) for k in n.keywords}))
        elif isinstance(n, ast.Subscript):
            walk(n.value)
            key = _literal(n.slice, text)
            if not isinstance(key, (str, int)) or isinstance(key, bool):
                raise _refuse(text, "an index is a string or an integer")
            steps.append(("item", key))
        else:
            raise _refuse(text, f"{type(n).__name__} is not allowed")

    walk(node)
    if steps[0][0] != "attr":
        raise _refuse(text, "it starts with a name")
    return tuple(steps)


def evaluate_call(obj: Any, call: Union[str, Sequence[Step]]) -> Any:
    """The value of a call of the grammar on ``obj``: its steps applied in turn (``getattr``, a call with the
    literal arguments, an index)."""
    steps = parse_call(call) if isinstance(call, str) else call
    v = obj
    for st in steps:
        if st[0] == "attr":
            v = getattr(v, st[1])
        elif st[0] == "call":
            v = v(*st[1], **st[2])
        else:
            v = v[st[1]]
    return v


# ---------------------------------------------------------------------------------------------------------------------
# values
# ---------------------------------------------------------------------------------------------------------------------

def _num(v: Any, fmt: str) -> str:
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)) and fmt == ".4g":
        return str(int(v))
    return format(float(v), fmt)


def format_value(v: Any, fmt: str = ".4g", unit: Optional[UnitSpec] = None) -> tuple[Any, str, Optional[str]]:
    """A computed value as a card prints it: ``(value, text, unit)``. Numbers take the format and unit; booleans
    print True or False; a mapping prints its entries (a range as ``k ∈ [a, b]``); a sequence of more than eight
    numbers prints as its count and range; a complex number in polar form."""
    if v is None:
        return None, "none", None
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v)), str(bool(v)), None
    if isinstance(v, str):
        return v, v, None
    if isinstance(v, (complex, np.complexfloating)):
        z = complex(v)
        if z.imag == 0.0:
            v = z.real
        else:
            mod, arg = abs(z), math.atan2(z.imag, z.real)
            return (mod, arg), f"{_num(mod, fmt)} ∠ {_num(arg, '.3g')} rad", None
    if isinstance(v, Mapping):
        parts = []
        for k, x in v.items():
            if isinstance(x, (tuple, list)) and len(x) == 2 and all(isinstance(t, (int, float, np.number)) for t in x):
                parts.append(f"{k} ∈ [{_num(x[0], '.3g')}, {_num(x[1], '.3g')}]")
            else:
                parts.append(f"{k}: {format_value(x, '.3g')[1]}")
        text = "; ".join(parts) if parts else "none"
        return text, text, None
    if isinstance(v, (int, float, np.integer, np.floating)):
        if unit is not None:
            shown = unit.apply(v)
            return shown, f"{_num(shown, fmt)} {unit.name}", unit.name
        return (int(v) if isinstance(v, (int, np.integer)) else float(v)), _num(v, fmt), None
    arr = None
    if isinstance(v, (np.ndarray, list, tuple)):
        try:
            a = np.asarray(v)
            if a.dtype.kind in "iuf":
                arr = a.astype(float).ravel()
        except Exception:                    # noqa: BLE001 - ragged
            arr = None
    if arr is not None:
        if unit is not None:
            arr = np.array([unit.apply(x) for x in arr])
        suffix = f" {unit.name}" if unit is not None else ""
        if len(arr) > 8:
            lo, hi = float(arr.min()), float(arr.max())
            return (lo, hi), f"{len(arr)} values, {_num(lo, fmt)} to {_num(hi, fmt)}{suffix}", \
                (unit.name if unit else None)
        return tuple(float(x) for x in arr), "(" + ", ".join(_num(x, fmt) for x in arr) + ")" + suffix, \
            (unit.name if unit else None)
    if isinstance(v, (list, tuple)):
        parts = [format_value(x, fmt)[1] for x in v]
        text = "; ".join(parts)
        return text, text, None
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        parts = [f"{f.name} = {format_value(getattr(v, f.name), '.3g')[1]}" for f in dataclasses.fields(v)]
        text = ", ".join(parts)
        return text, text, None
    name = getattr(v, "name", None)
    text = name if isinstance(name, str) else type(v).__name__
    return text, text, None


def _computed(obj: Any, c: Computed, anchor: str) -> tuple[Optional[Label], Optional[str]]:
    """The label of a computed value (or, printed long, a note label), or a note saying why there is none."""
    cls = type(obj).__name__
    if c.when is not None and not evaluate_call(obj, c.when):
        return None, None
    try:
        v = evaluate_call(obj, c.call)
    except Exception as exc:                 # noqa: BLE001 - the object's own call refuses: the card says so
        return None, f"{c.label}: {cls}.{c.call} refuses ({type(exc).__name__}: {exc})"
    value, text, unit = format_value(v, c.fmt, c.unit)
    source = f"{cls}.{c.call}"
    if len(text) > LONG:
        return Label(text=f"{c.label}: {text}", value=value, unit=unit, source=source, provenance="computed",
                     anchor=anchor, role="note"), None
    return Label(text=f"{c.label} = {text}", value=value, unit=unit, source=source, provenance="computed",
                 anchor=anchor, role="param"), None


def regime_notes(obj: Any, anchor: str = "") -> list[Label]:
    """A caution for each parameter of the object that lies outside the regime its ``capability()`` states (the
    domain where its model holds): a computed note, its source the regime."""
    cap = getattr(obj, "capability", None)
    if not callable(cap):
        return []
    try:
        regime = dict(getattr(cap(), "regime", {}) or {})
    except Exception:                        # noqa: BLE001 - no capability to check against
        return []
    cls = type(obj).__name__
    out = []
    for key, rng in regime.items():
        v = getattr(obj, key, None)
        if callable(v) or isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
            continue
        if not (isinstance(rng, (tuple, list)) and len(rng) == 2):
            continue
        lo, hi = float(rng[0]), float(rng[1])
        if not lo <= float(v) <= hi:
            out.append(Label(text=f"caution: {key} = {_num(v, '.4g')} lies outside the regime of the model "
                                  f"[{_num(lo, '.3g')}, {_num(hi, '.3g')}]", value=float(v), unit=None,
                             source=f"{cls}.capability().regime", provenance="computed", anchor=anchor, role="note"))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# insets
# ---------------------------------------------------------------------------------------------------------------------

def block_average_1d(a: np.ndarray, factor: int) -> np.ndarray:
    """Means over consecutive blocks of ``factor`` values (the last block may be shorter)."""
    a = np.asarray(a, float).ravel()
    if factor <= 1:
        return a
    n = math.ceil(len(a) / factor) * factor
    pad = np.full(n, np.nan)
    pad[:len(a)] = a
    return np.nanmean(pad.reshape(-1, factor), axis=1)


def block_average(z: np.ndarray, max_cells: int = MAX_CELLS) -> tuple[np.ndarray, int, int]:
    """An image block-averaged to at most ``max_cells`` cells a side: ``(image, row factor, column factor)``."""
    z = np.asarray(z, float)
    ny, nx = z.shape
    fy, fx = max(1, math.ceil(ny / max_cells)), max(1, math.ceil(nx / max_cells))
    if fy == fx == 1:
        return z, 1, 1
    py, px = math.ceil(ny / fy) * fy, math.ceil(nx / fx) * fx
    pad = np.full((py, px), np.nan)
    pad[:ny, :nx] = z
    return np.nanmean(pad.reshape(py // fy, fy, px // fx, fx), axis=(1, 3)), fy, fx


def _inset(obj: Any, spec: InsetSpec) -> tuple[Optional[Inset], list[str]]:
    raw = spec.data(obj)
    if raw is None:
        return None, []
    raw = dict(raw)
    notes = [str(n) for n in raw.pop("notes", ())]
    refs = {k: np.asarray(v, float) for k, v in dict(raw.pop("references", {}) or {}).items()}
    xlim = raw.pop("xlim", None)
    ylim = raw.pop("ylim", None)
    top_label = raw.pop("top_label", None)
    aspect = raw.pop("aspect", None)
    data = {k: np.asarray(v) for k, v in raw.items()}
    if spec.kind == "line" and "x" in data:
        n = len(data["x"])
        same = [k for k, v in data.items() if v.ndim == 1 and len(v) == n and not k.startswith("top_")]
        if n > MAX_POINTS:
            kept = decimate(*[data[k] for k in same])
            data.update(dict(zip(same, kept)))
    elif spec.kind == "bars" and "x" in data and len(data["x"]) > MAX_POINTS:
        f = math.ceil(len(data["x"]) / MAX_POINTS)
        data["x"] = block_average_1d(data["x"], f)
        data["y"] = block_average_1d(data["y"], f)
        notes.append(f"inset: {len(raw['x'])} bars block-averaged in groups of {f}")
    elif spec.kind == "image" and "z" in data:
        z = data["z"]
        zb, fy, fx = block_average(np.abs(z) if np.iscomplexobj(z) else z)
        if (fy, fx) != (1, 1):
            data["z"] = zb
            data["y"] = block_average_1d(data["y"], fy)
            data["x"] = block_average_1d(data["x"], fx)
            notes.append(f"inset: the {z.shape[0]} × {z.shape[1]} image block-averaged to {zb.shape[0]} × "
                         f"{zb.shape[1]}")
        elif np.iscomplexobj(z):
            data["z"] = np.abs(z)
    return Inset(kind=spec.kind, data=data, xlabel=spec.xlabel, ylabel=spec.ylabel, source=spec.source,
                 xscale=spec.xscale, yscale=spec.yscale, references=refs, role=spec.role, xlim=xlim, ylim=ylim,
                 top_label=top_label, aspect=aspect), notes


# ---------------------------------------------------------------------------------------------------------------------
# the card of a spec
# ---------------------------------------------------------------------------------------------------------------------

def nested_cards(obj: Any, attrs: Sequence[str], at_most: int = 4) -> tuple[list[Scene], list[str]]:
    """The cards of the drawable objects an object holds in ``attrs`` (each a value, or a sequence of them), titled
    by the attribute; at most ``at_most`` per attribute, the rest counted in a note."""
    from . import _entry_for, _fallback, scene_of
    cls = type(obj).__name__
    panels: list[Scene] = []
    notes: list[str] = []
    for attr in attrs:
        value = getattr(obj, attr, None)
        if value is None:
            continue
        items = list(value.values()) if isinstance(value, Mapping) else (
            list(value) if isinstance(value, (list, tuple)) else [value])
        shown = 0
        for i, item in enumerate(items):
            if _entry_for(item) is None and _fallback(item) is None:
                notes.append(f"{attr}: a {type(item).__name__}, which has no card")
                continue
            if shown >= at_most:
                notes.append(f"{attr}: {len(items) - at_most} more not drawn")
                break
            sub = scene_of(item)
            idx = f"[{i}]" if len(items) > 1 else ""
            title = f"{cls}.{attr}{idx}: {type(item).__name__}"
            if sub.layout == "grid":
                sub = dataclasses.replace(sub, panels=(dataclasses.replace(sub.panels[0], title=title),)
                                          + sub.panels[1:])
            else:
                sub = dataclasses.replace(sub, title=title)
            panels.append(sub)
            shown += 1
    return panels, notes


def _glyphs(obj: Any, spec: AdapterSpec) -> tuple[str, ...]:
    g = spec.glyph(obj) if callable(spec.glyph) else spec.glyph
    if g is None:
        return ("box",)
    return (g,) if isinstance(g, str) else tuple(g)


def spec_card(obj: Any, spec: AdapterSpec) -> Scene:
    """The card of ``obj`` drawn from its spec: the glyph, the fields, the computed values (each with its call), the
    inset, the run-time methods listed, the notes, and the nested objects' cards under it."""
    glyphs = _glyphs(obj, spec)
    anchor = glyphs[0]
    labels: list[Label] = []
    notes: list[str] = []
    note_labels: list[Label] = []
    for c in spec.computed:
        lab, why = _computed(obj, c, anchor)
        if lab is not None:
            (note_labels if lab.role == "note" else labels).append(lab)
        if why is not None:
            notes.append(why)
    inset, inset_notes = _inset(obj, spec.inset) if spec.inset is not None else (None, [])
    pre = [RUN_TIME_NOTE] if spec.run_time_note else []
    run = [f"available at run time, not computed here: {', '.join(m + '()' for m in spec.run_time)}"] \
        if spec.run_time else []
    badge = spec.badge(obj) if callable(spec.badge) else spec.badge
    carries = next((g for g in spec.gives if g in CARRIES), "driver")
    scene = card_scene(obj, glyph=glyphs, fields=spec.fields, inset=inset, labels=labels, beside=spec.beside,
                 notes=pre + list(spec.notes) + notes + inset_notes + run, carries=carries, badge=badge)
    if any(c.call.startswith("capability()") for c in spec.computed):
        note_labels += regime_notes(obj)
    if note_labels:                          # long computed values, under the table with their calls
        main = scene.elements[0]
        main = dataclasses.replace(main, labels=main.labels + tuple(dataclasses.replace(lab, anchor=main.id)
                                                                    for lab in note_labels))
        scene = dataclasses.replace(scene, elements=(main,) + scene.elements[1:])
    if spec.nested:
        panels, more = nested_cards(obj, spec.nested)
        if more:
            main = scene.elements[0]
            extra = tuple(Label(text=t, value=None, unit=None, source=type(obj).__name__, provenance="stated",
                                anchor=main.id, role="note") for t in more)
            scene = dataclasses.replace(scene, elements=(dataclasses.replace(main, labels=main.labels + extra),)
                                        + scene.elements[1:])
        if panels:
            names = ", ".join(p.title or "" for p in panels)
            return Scene(elements=(), layout="grid", panels=(scene,) + tuple(panels), ncols=1,
                         description=f"{scene.description} Nested: {names}.")
    return scene


# ---------------------------------------------------------------------------------------------------------------------
# registration
# ---------------------------------------------------------------------------------------------------------------------

_ACRONYMS = ("BSV", "TDSE", "SBE", "SSH", "PNR", "EMCCD", "XUV", "SPAD", "SNSPD", "TES", "QCMOS", "POVM", "QED",
             "HHG", "TLS", "QPG", "SFPG", "PINEM", "FEL", "BEC")


def auto_name(cls_name: str) -> str:
    """A short name from a class name: ``"GasJet"`` → "gas jet", ``"BSVDriver"`` → "BSV driver"."""
    words: list[str] = []
    i = 0
    while i < len(cls_name):
        for acr in sorted(_ACRONYMS, key=len, reverse=True):
            if cls_name.startswith(acr, i):
                words.append(acr)
                i += len(acr)
                break
        else:
            j = i + 1
            while j < len(cls_name) and not cls_name[j].isupper() and not (cls_name[j].isdigit()
                                                                           and not cls_name[j - 1].isdigit()):
                j += 1
            words.append(cls_name[i:j])
            i = j
    return " ".join(w if (w.isupper() or any(ch.isdigit() for ch in w)) else w.lower() for w in words)


def register_spec(spec: AdapterSpec, *, registered_by: Optional[str] = None) -> AdapterSpec:
    """Register a spec as the adapter of its class (by dotted path: nothing is imported). Its calls are parsed now,
    so a spec with a call outside the grammar fails when its family loads, not when it is drawn."""
    from . import _REGISTRY, AdapterEntry, Roles, _key
    key = _key(spec.cls)
    if spec.family not in FAMILIES:
        raise ValueError(f"spec of {spec.short}: unknown family {spec.family!r}; choose from {', '.join(FAMILIES)}")
    for c in spec.computed:
        parse_call(c.call)
        if c.when is not None:
            parse_call(c.when)
    bad = [t for t in spec.takes if t not in _TAKES] + [g for g in spec.gives if g not in _GIVES]
    if bad:
        raise ValueError(f"spec of {spec.short}: unknown roles {bad}")
    if spec.outputs not in (1, 2):
        raise ValueError(f"spec of {spec.short}: an element has one or two outputs, not {spec.outputs}")
    who = registered_by or sys._getframe(1).f_globals.get("__name__", "?")

    def adapter(obj: Any, **opts: Any) -> Scene:
        if opts:
            raise TypeError(f"the card of {type(obj).__name__} takes no options; {sorted(opts)} given")
        return spec_card(obj, spec)

    adapter.__name__ = adapter.__qualname__ = f"{spec.short}_card"
    adapter.__module__ = who
    adapter.__doc__ = f"The card of {spec.short} (a spec of the {spec.family} family)."
    roles = Roles(takes=spec.takes, gives=spec.gives, outputs=spec.outputs, placeable=spec.placeable,
                  name=spec.name or auto_name(spec.short), reflects=spec.reflects)
    _REGISTRY[key] = AdapterEntry(key, adapter, who, spec.example, roles, spec.family, spec)
    return spec
