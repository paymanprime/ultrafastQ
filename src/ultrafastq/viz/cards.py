# SPDX-License-Identifier: MIT
"""The standard card: a glyph, a table of parameters and an inset.

A card shows one object: its glyph, a table of its parameters (name, value, provenance) and an inset of its defining
law. :func:`card_scene` reads each field with ``getattr`` and never calls it; a value is marked ``default`` when it equals
the default of the class's signature and ``set`` otherwise, and its source is ``"Class.attr"``. Everything else an
adapter shows is computed with the object's own methods or a named library call, and labelled ``computed`` with that
call. Notes say what the object does not hold.

:class:`FieldSpec` takes ``param`` (the constructor parameter of an attribute stored under another name) and ``show``
(a summary: a name, a count, a range, a shape, a complex number in polar form), and :class:`UnitSpec` takes
``convert`` (a conversion that is not a factor, such as a field shown as an intensity), named by dotted path so that
defining a card imports nothing. The adapters themselves live in :mod:`ultrafastq.viz.adapters`.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
import math
from dataclasses import dataclass
from typing import Any, Callable, Literal, Mapping, Optional, Sequence, Union

import numpy as np

from .scene import Beam, Element, Inset, Label, Provenance, Scene

__all__ = ["card_scene", "FieldSpec", "UnitSpec", "intensity_law", "g2_of", "decimate", "MAX_POINTS", "field_value",
           "resolve", "derived_field", "EV", "W_CM2", "W_CM2_CIRCULAR", "circular_intensity_wcm2", "NM", "FS", "UM"]

MAX_POINTS = 400              # points per inset curve: the adapter decimates, never the renderer
RUN_TIME_NOTE = "wavelength, intensity, cycles: set at run time (run_experiment, or a Scenario)"
SUMMARY_AT = 8                # a sequence of more numbers than this prints as its count and range


def resolve(path: str) -> Any:
    """The object a dotted path names (``"ultrafastq.utils.HARTREE_EV"``), imported on use."""
    module, _, name = path.rpartition(".")
    if not module.startswith("ultrafastq") and module not in ("math", "numpy"):
        raise ValueError(f"a unit conversion names a function or constant of the library, not {path!r}")
    return getattr(importlib.import_module(module), name)


@dataclass(frozen=True)
class UnitSpec:
    """A display unit: display value = stored value × ``factor`` (``UnitSpec("eV", utils.HARTREE_EV)``), or, with
    ``convert``, the conversion applied to the stored value. ``convert`` is a callable, or the dotted path of a
    library function or constant (a constant is a factor), resolved when a card is drawn, so that defining a card
    imports nothing: ``UnitSpec("W/cm²", convert="ultrafastq.utils.E0_au_to_intensity_wcm2")``."""

    name: str
    factor: float = 1.0
    convert: Union[str, Callable[[float], float], None] = None

    def apply(self, value: Any) -> float:
        """The display value of a stored number."""
        if self.convert is None:
            return float(value) * self.factor
        f = resolve(self.convert) if isinstance(self.convert, str) else self.convert
        if callable(f):
            return float(f(value))
        return float(value) * float(f)


def circular_intensity_wcm2(e0_au: float) -> float:
    """The intensity (W/cm²) of a circularly polarized colour of amplitude ``e0_au`` (a.u.) on each of its two axes, E_x
    = E cos ωt, E_y = E sin ωt: |E|² = E² at every instant, twice the cycle average E²/2 of a linear field of the same
    amplitude, so twice ``utils.E0_au_to_intensity_wcm2``."""
    from ..utils import E0_au_to_intensity_wcm2
    return 2.0 * float(E0_au_to_intensity_wcm2(float(e0_au)))


#: the display units the adapters share: energies in eV, fields as intensities, frequencies as wavelengths, times in fs
EV = UnitSpec("eV", convert="ultrafastq.utils.HARTREE_EV")
W_CM2 = UnitSpec("W/cm²", convert="ultrafastq.utils.E0_au_to_intensity_wcm2")
#: a circular colour's amplitude on each axis, shown as its intensity (the colours of a bicircular field)
W_CM2_CIRCULAR = UnitSpec("W/cm²", convert=circular_intensity_wcm2)
NM = UnitSpec("nm", convert="ultrafastq.utils.omega_au_to_wavelength_nm")
FS = UnitSpec("fs", convert="ultrafastq.utils.units.AU_TIME_FS")
UM = UnitSpec("µm", 1e6)                                 # metres shown in micrometres

Show = Literal["value", "name", "kind", "count", "range", "shape", "polar"]


@dataclass(frozen=True)
class FieldSpec:
    """A field of a card: the attribute, its printed name (the attribute's by default), the number format, the unit,
    and what to print when the value is ``None``.

    ``param`` names the constructor parameter when the attribute is stored under another name (``RateTable`` stores
    ``ionization_potential`` as ``ip``): the default is read under that name. ``show`` prints a summary instead of the
    value: ``name`` (the value's ``name``, else its class), ``kind`` (its class), ``count`` (its length), ``range``
    (count, least and greatest), ``shape`` (an array's shape) or ``polar`` (a complex number's modulus and phase). A
    sequence of more than eight numbers prints as its range. ``default="instance"`` compares the value with the same
    attribute of an instance built with no arguments, for a class that stores a parameter in another form (a
    potential given as ``None`` and stored as the Coulomb potential it stands for)."""

    attr: str
    label: Optional[str] = None
    fmt: str = ".4g"
    unit: Optional[UnitSpec] = None
    none: str = "not set"
    param: Optional[str] = None
    show: Show = "value"
    default: Literal["signature", "instance"] = "signature"


_MISSING = object()


def _default_of(cls: type, attr: str) -> Any:
    """The default of ``attr`` in the signature of ``cls`` (a dataclass field's factory is called), or _MISSING."""
    try:
        params = inspect.signature(cls).parameters
    except (TypeError, ValueError):
        return _MISSING
    p = params.get(attr)
    if p is None or p.default is inspect.Parameter.empty:
        return _MISSING
    if dataclasses.is_dataclass(cls):
        for f in dataclasses.fields(cls):
            if f.name == attr and f.default_factory is not dataclasses.MISSING:
                return f.default_factory()
    return p.default


_INSTANCES: dict[type, Any] = {}


def _instance_default(cls: type, attr: str) -> Any:
    """The attribute ``attr`` of an instance of ``cls`` built with no arguments (cached), or _MISSING."""
    if cls not in _INSTANCES:
        try:
            _INSTANCES[cls] = cls()
        except Exception:                    # noqa: BLE001 - a class with required arguments has no such default
            _INSTANCES[cls] = _MISSING
    inst = _INSTANCES[cls]
    return _MISSING if inst is _MISSING else getattr(inst, attr, _MISSING)


def derived_field(obj: Any, name: str, value: Any, *, attr: str, param: str, fmt: str = ".4g",
                  unit: Optional[UnitSpec] = None, anchor: str = "",
                  default_map: Optional[Callable[[Any], Any]] = None) -> Label:
    """A parameter the object stores only in another form (a grid's extent, read from the grid): printed like a
    field, marked ``set`` or ``default`` against the signature's default of ``param`` (put in the stored form by
    ``default_map``), its source the attribute it is read from (``"TDSEAtom1D.x"``)."""
    cls = type(obj)
    default = _default_of(cls, param)
    if default_map is not None and default is not _MISSING:
        default = default_map(default)
    provenance: Provenance = "set" if default is _MISSING or not _equal(value, default) else "default"
    shown, text = field_value(value, FieldSpec(attr, fmt=fmt, unit=unit))
    return Label(text=f"{name} = {text}", value=shown, unit=unit.name if unit is not None else None,
                 source=f"{cls.__name__}.{attr}", provenance=provenance, anchor=anchor, role="param")


def _equal(a: Any, b: Any) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        try:
            return bool(np.array_equal(np.asarray(a), np.asarray(b)))
        except Exception:                    # noqa: BLE001 - unlike shapes or types
            return False
    try:
        return bool(a == b)
    except Exception:                        # noqa: BLE001 - a comparison that cannot be made
        return False


def _fmt(v: Any, fmt: str) -> str:
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)) and fmt == ".4g":
        return str(int(v))
    if fmt.endswith("d"):
        return format(int(round(float(v))), fmt)
    return format(float(v), fmt)


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))


def _numbers(v: Any) -> Optional[np.ndarray]:
    """``v`` as a flat float array if it is a sequence or array of real numbers, else ``None``."""
    if isinstance(v, (str, bytes)) or not isinstance(v, (np.ndarray, list, tuple)):
        return None
    try:
        arr = np.asarray(v)
    except Exception:                        # noqa: BLE001 - ragged
        return None
    if arr.dtype.kind not in "biuf" or arr.dtype.kind == "b":
        return None
    return arr.astype(float).ravel()


def _name_of(v: Any) -> str:
    """A value's name: its ``name`` attribute if that is a string, a function's or class's own name, else its
    class's."""
    name = getattr(v, "name", None)
    if isinstance(name, str) and name:
        return name
    label = getattr(v, "label", None)                 # a mode is named by its label
    if isinstance(label, str) and label and not callable(v):
        return label
    if _mode_like(v):                                 # a mode with a number for a label (an OAM mode ℓ)
        return f"{v.carrier} {v.label}"
    own = getattr(v, "__name__", None)
    if isinstance(own, str) and (callable(v) or isinstance(v, type)):
        return own
    return type(v).__name__


def _mode_like(v: Any) -> bool:
    """A mode of the library (``modes.Mode``): a carrier and a label, read without importing ``modes``."""
    return (not callable(v) and isinstance(getattr(v, "carrier", None), str) and hasattr(v, "label")
            and hasattr(v, "basis"))


def _modes_text(value: Sequence[Any]) -> tuple[tuple[str, ...], str]:
    """A sequence of modes as a card prints it: their number, carrier and labels (the first and last of more than
    four)."""
    labels = tuple(str(x.label) for x in value)
    carriers = sorted({str(x.carrier) for x in value})
    shown = ", ".join(labels) if len(labels) <= 4 else f"{labels[0]} … {labels[-1]}"
    return labels, f"{len(labels)} {'/'.join(carriers)} mode{'s' if len(labels) != 1 else ''}: {shown}"


def _part(x: Any, fmt: str) -> str:
    """One item of a printed sequence: a string, a number, a sequence (in brackets, its items joined), or a name."""
    if isinstance(x, str):
        return x
    if _is_number(x):
        return _fmt(x, fmt)
    if isinstance(x, (list, tuple)):
        return " ".join(_part(y, fmt) for y in x)
    return _name_of(x)


def field_value(value: Any, spec: FieldSpec, unit: Optional[UnitSpec] = None) -> tuple[Any, str]:
    """What a card shows for a stored value: ``(value shown, text)``, in the display unit. The test of the cards uses
    it to check every label against a fresh read of its attribute."""
    unit = spec.unit or unit
    show = spec.show
    if value is None:
        return None, spec.none
    if show == "name":
        name = value if isinstance(value, str) else _name_of(value)
        return name, name
    if show == "kind":
        return type(value).__name__, type(value).__name__
    if show == "count":
        n = len(value)
        return n, str(n)
    if show == "shape":
        shape = tuple(int(k) for k in np.shape(value))
        return shape, "(" + " × ".join(str(k) for k in shape) + ")" if shape else "scalar"
    if show == "polar" or (isinstance(value, (complex, np.complexfloating)) and complex(value).imag != 0.0):
        z = complex(value)
        mod, arg = abs(z), math.atan2(z.imag, z.real)
        return (mod, arg), f"{_fmt(mod, spec.fmt)} ∠ {_fmt(arg, '.3g')} rad"
    if isinstance(value, (complex, np.complexfloating)):
        value = complex(value).real
    if isinstance(value, str):
        return value, (value if value else "none")
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value)), str(bool(value))
    arr = _numbers(value)
    if arr is not None:
        shown = np.array([unit.apply(x) for x in arr]) if unit is not None else arr
        suffix = f" {unit.name}" if unit is not None else ""
        if show == "range" or len(shown) > SUMMARY_AT:
            if len(shown) == 0:
                return (), "none"
            lo, hi = float(shown.min()), float(shown.max())
            if len(shown) == 1:
                return (lo, hi), f"{_fmt(lo, spec.fmt)}{suffix} (one value)"
            return (lo, hi), f"{len(shown)} values, {_fmt(lo, spec.fmt)} to {_fmt(hi, spec.fmt)}{suffix}"
        if len(shown) == 1:                              # one value: the value itself, not a 1-tuple
            return (float(shown[0]),), _fmt(shown[0], spec.fmt) + suffix
        return tuple(float(v) for v in shown), "(" + ", ".join(_fmt(v, spec.fmt) for v in shown) + ")" + suffix
    if isinstance(value, Mapping) and 0 < len(value) <= 8 and \
            all(isinstance(x, (str, bool, np.bool_)) or _is_number(x) for x in value.values()):
        # a small mapping of plain values by its entries, as computed mappings print
        text = "; ".join(f"{k}: {x if isinstance(x, str) else str(bool(x)) if isinstance(x, (bool, np.bool_)) else _fmt(x, spec.fmt)}"
                         for k, x in value.items())
        return text, text
    if isinstance(value, (list, tuple)) and value and all(_mode_like(x) for x in value):
        return _modes_text(value)
    if isinstance(value, (list, tuple)):
        parts = [_part(x, spec.fmt) for x in value]
        return ", ".join(parts), "(" + ", ".join(parts) + ")"
    if not _is_number(value):
        name = _name_of(value)
        return name, name
    if unit is not None:
        shown_v = unit.apply(value)
        return shown_v, f"{_fmt(shown_v, spec.fmt)} {unit.name}"
    return float(value), _fmt(value, spec.fmt)


def _field_label(obj: Any, spec: FieldSpec, units: Mapping[str, UnitSpec], anchor: str) -> Label:
    cls = type(obj)
    if not hasattr(obj, spec.attr):
        raise AttributeError(f"{cls.__name__} has no attribute {spec.attr!r} for its card")
    value = getattr(obj, spec.attr)
    if callable(value) and not isinstance(value, type) and spec.show not in ("name", "kind"):
        raise TypeError(f"a card reads attributes and never calls them: {cls.__name__}.{spec.attr} is callable; an "
                        f"adapter computes such values and passes them as computed labels, each with its call")
    unit = spec.unit or units.get(spec.attr)
    name = spec.label or spec.attr
    default = _instance_default(cls, spec.attr) if spec.default == "instance" else _default_of(cls, spec.param or
                                                                                                 spec.attr)
    provenance: Provenance = "set" if default is _MISSING or not _equal(value, default) else "default"
    shown, text = field_value(value, spec, unit)
    unit_name = unit.name if unit is not None and value is not None and spec.show in ("value", "range") \
        and isinstance(shown, (float, tuple)) else None
    return Label(text=f"{name} = {text}", value=shown, unit=unit_name, source=f"{cls.__name__}.{spec.attr}",
                 provenance=provenance, anchor=anchor, role="param")


def _inset_words(inset: Inset) -> str:
    """An inset in the card's description: a curve as its quantities ("P(n) against n"); an image by what its colour
    shows, from its source, against its axes."""
    y = str(inset.ylabel or "").strip()
    x = str(inset.xlabel or "").strip()
    if inset.kind == "image":
        what = str(inset.source or "").split(" on ")[0].strip()
        return f" Inset: an image of {what}" + (f", {y} against {x}." if y and x else f" against {x}." if x else ".")
    if not y:
        return f" Inset: against {x}." if x else ""
    return f" Inset: {y} against {x}."


def computed(text: str, value: Union[float, str, None], source: str, anchor: str, unit: Optional[str] = None) -> Label:
    """A computed value of a card: ``source`` names the call that computed it."""
    return Label(text=text, value=value, unit=unit, source=source, provenance="computed", anchor=anchor, role="param")


def card_scene(obj: Any, *, glyph: Union[str, Sequence[str]], fields: Sequence[Union[str, FieldSpec]],
         inset: Optional[Inset] = None, notes: Sequence[str] = (), title: Optional[str] = None,
         units: Optional[Mapping[str, UnitSpec]] = None, labels: Sequence[Label] = (),
         beside: Sequence[str] = (), carries: str = "driver", params: Optional[Mapping[str, Any]] = None,
         description: Optional[str] = None, badge: Optional[str] = None,
         beside_params: Sequence[Mapping[str, Any]] = ()) -> Scene:
    """The card of ``obj``: its glyph (or a row of glyphs joined by beams carrying ``carries``; ``beside`` glyphs sit
    next to the first, unjoined), the table of ``fields`` read from the object, the computed ``labels`` an adapter
    built, the ``notes`` and the ``inset``; ``badge`` is a word shown under the glyph (``"SPAD"``). Returns a scene of
    layout ``"card"``."""
    names = [glyph] if isinstance(glyph, str) else list(glyph)
    if not names:
        raise ValueError("a card needs a glyph")
    ids: list[str] = []
    for n in list(names) + list(beside):
        k, i = n, 2
        while k in ids:
            k, i = f"{n}_{i}", i + 1
        ids.append(k)
    anchor = ids[0]
    cls_name = type(obj).__name__
    table = [_field_label(obj, f if isinstance(f, FieldSpec) else FieldSpec(f), units or {}, anchor) for f in fields]
    table += [dataclasses.replace(lab, anchor=anchor) for lab in labels]
    note_labels = [Label(text=t, value=None, unit=None, source=cls_name, provenance="stated", anchor=anchor,
                         role="note") for t in notes]
    badges = [Label(text=badge, value=None, unit=None, source=cls_name, provenance="stated", anchor=anchor,
                    role="badge")] if badge else []
    els = [Element(id=ids[0], glyph=names[0], params=dict(params or {}), labels=tuple(badges + table + note_labels),
                   inset=inset)]
    els += [Element(id=i, glyph=n) for i, n in zip(ids[1:len(names)], names[1:])]
    bp = list(beside_params) + [{}] * len(beside)          # the glyphs beside drawn with the object's own values
    els += [Element(id=i, glyph=n, size=0.42, params=dict(bp[k])) for k, (i, n) in
            enumerate(zip(ids[len(names):], beside))]
    beams = [Beam(src=(a, "out"), dst=(b, "in"), carries=carries)  # type: ignore[arg-type]
             for a, b in zip(ids[:len(names)], ids[1:len(names)])]
    if description is None:
        shown = "; ".join(lab.text for lab in table).rstrip(".")      # one full stop
        description = f"The {cls_name} card: {shown}." + (_inset_words(inset) if inset is not None else "")
    return Scene(elements=tuple(els), beams=tuple(beams), layout="card", title=title or cls_name,
                 description=description)


# ---------------------------------------------------------------------------------------------------------------------
# helpers of the driver cards
# ---------------------------------------------------------------------------------------------------------------------

def decimate(*arrays: np.ndarray, max_points: int = MAX_POINTS) -> tuple[np.ndarray, ...]:
    """Every ``ceil(n / max_points)``-th point of each array (the first kept), so that a curve has at most
    ``max_points`` points."""
    n = len(arrays[0])
    step = max(1, math.ceil(n / max_points))
    return tuple(np.asarray(a)[::step] for a in arrays)


def g2_of(E: np.ndarray, P: np.ndarray) -> float:
    """g2 = <I²>/<I>² of the intensity law I = E² of an amplitude density P(E): the trapezoid rule over E (the grid
    need not be uniform)."""
    m1 = float(np.trapezoid(E**2 * P, E))
    m2 = float(np.trapezoid(E**4 * P, E))
    return m2 / m1**2


def intensity_law(E: np.ndarray, P: np.ndarray, x_max: Optional[float] = None,
                  max_points: int = MAX_POINTS) -> tuple[np.ndarray, np.ndarray]:
    """The intensity law against I/<I> from an amplitude density P(E): x = E²/<I>, P_x = P(E) <I> / (2E), cropped to
    x ≤ ``x_max`` and decimated to at most ``max_points``."""
    E = np.asarray(E, float)
    P = np.asarray(P, float)
    m = float(np.trapezoid(E**2 * P, E))
    keep = E > 0
    x = E[keep] ** 2 / m
    y = P[keep] * m / (2.0 * E[keep])
    if x_max is not None:
        sel = x <= x_max
        x, y = x[sel], y[sel]
    xd, yd = decimate(x, y, max_points=max_points)
    return xd, yd


def comb_input(centre: float, scale: float, n: int = MAX_POINTS) -> tuple[np.ndarray, np.ndarray]:
    """The spectrometer card's input: ``n`` points spanning ±8 ``scale`` around ``centre``, unit lines on every
    second point within ±3 ``scale`` (so that a kernel truncated at 5σ never reaches the grid's edge)."""
    f = np.linspace(centre - 8 * scale, centre + 8 * scale, n)
    comb = np.zeros(n)
    idx = np.arange(n)
    comb[(idx % 2 == 0) & (np.abs(f - centre) <= 3 * scale)] = 1.0
    return f, comb
