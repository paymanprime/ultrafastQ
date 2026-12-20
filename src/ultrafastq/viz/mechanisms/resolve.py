# SPDX-License-Identifier: MIT
"""Parameters with their provenance, and the context a view is built in.

A view's parameter takes the first value of: one the user passes (``set``); the object's attribute named in its
``sources`` (``set`` or ``default`` against the class's signature, the mark the object's card gives); a scenario's
field (its mark from the scenario's records: ``stated``, ``assumed``, ``derived``, ``set``; a value the scenario
leaves unstated refuses with the field and the way to state it); the view's default (``default``). A value the view
derives is ``computed``, with the call that computed it.

The builder of a view works with a :class:`Context`: the resolved values, :meth:`Context.call`, which runs a library
function the view declares in ``computes_with`` (and refuses any other) and records it for the caption, and
:meth:`Context.computed`, which records a derived value with its source. A view never changes the objects it reads.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional

import numpy as np

from ..scene import Check, Label, MechanismScene
from .registry import MechanismView, ViewParam, resolve_path
from .validity import validity

__all__ = ["Context", "Drawn", "resolve", "build", "format_param", "is_scenario"]

_MISSING = object()


def is_scenario(obj: Any) -> bool:
    """A scenario, detected by its methods (the visual layer imports no scenario)."""
    return obj is not None and hasattr(obj, "mechanism_inputs") and hasattr(obj, "to_dict") \
        and callable(getattr(obj, "mechanism_inputs", None))


@dataclass(frozen=True)
class Drawn:
    """What a builder returns: the panels, the model and checks of its validity, a one-sentence description, an
    optional title (the view's by default), the number of columns and footnotes. ``status`` states the limit of a view
    without checks (``edge`` or ``outside``); ✓ needs a check (:func:`~ultrafastq.viz.mechanisms.validity.validity`:
    a view without checks is ``unknown`` whatever its builder passes)."""

    panels: tuple[Any, ...]
    model: str
    description: str
    checks: tuple[Check, ...] = ()
    status: Optional[str] = None
    title: Optional[str] = None
    ncols: int = 2
    notes: tuple[str, ...] = ()


def _fmt_num(v: float, fmt: str) -> str:
    if v != 0 and (abs(v) >= 1e5 or abs(v) < 1e-3) and fmt == ".4g":
        return format(v, ".3g")
    return format(v, fmt)


def format_param(spec: ViewParam, value: Any) -> tuple[Any, str]:
    """A parameter's value as printed: ``(value shown, text)``; numbers times the spec's factor in its format, short
    sequences in full and long ones by their ends, objects by their class, and an absolute file path by its file name
    (so that a figure names no directory of the machine that drew it)."""
    if value is None:
        return None, "none"
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value)), str(bool(value))
    if isinstance(value, str):
        return value, (os.path.basename(value) if os.path.isabs(value) else value)
    if isinstance(value, (int, np.integer)) and spec.factor == 1.0:
        return int(value), str(int(value))
    if isinstance(value, (int, float, np.integer, np.floating)):
        shown: Any = float(value) * spec.factor
        return shown, _fmt_num(shown, spec.fmt)
    if isinstance(value, complex):
        if value.imag == 0:
            return format_param(spec, value.real)
        return str(value), f"{_fmt_num(value.real, '.3g')}{value.imag:+.3g}i"
    if isinstance(value, (list, tuple)) and value and all(isinstance(v, (list, tuple)) and v for v in value) \
            and len({len(v) for v in value}) == 1 and spec.factor == 1.0:
        # a sequence of tuples, such as subshells (n, l): each tuple as it was given, not one flat list
        try:
            rows = [tuple(float(x) for x in v) for v in value]
        except (TypeError, ValueError):
            rows = None
        if rows is not None:
            items = ["(" + ", ".join(str(int(x)) if x == int(x) else _fmt_num(x, spec.fmt) for x in r) + ")"
                     for r in rows]
            text = ", ".join(items) if len(items) <= 6 else f"{items[0]}, {items[1]}, …, {items[-1]}"
            return text, text
    if isinstance(value, np.ndarray) and value.ndim == 2 and value.size > 6:
        # a matrix (a graph's adjacency) by its shape, not its first and last entries
        text = f"{value.shape[0]}×{value.shape[1]} matrix"
        return text, text
    if isinstance(value, (list, tuple, np.ndarray)) and len(value) and \
            any(isinstance(v, (complex, np.complexfloating)) and complex(v).imag != 0 for v in np.ravel(value)):
        # complex values (a driver's shifts δα) each as a complex number
        items = [format_param(spec, complex(v))[1] for v in np.ravel(value)]
        text = ", ".join(items) if len(items) <= 6 else f"{items[0]}, {items[1]}, …, {items[-1]}"
        return text, text
    if isinstance(value, (list, tuple, np.ndarray)):
        try:
            arr = np.asarray(value, dtype=float).ravel() * spec.factor
        except (TypeError, ValueError):
            text = ", ".join(type(x).__name__ for x in value)
            return text, text
        ints = bool(np.all(arr == np.round(arr)))
        items = [str(int(x)) if ints else _fmt_num(float(x), spec.fmt) for x in arr]
        text = ", ".join(items) if len(items) <= 6 else f"{items[0]}, {items[1]}, …, {items[-1]}"
        shown = tuple(float(x) for x in arr) if len(arr) <= 64 else None
        return shown, text
    if isinstance(value, Mapping):              # a run's record: what it holds, not its repr
        if "n_traj" in value:
            text = " ".join(x for x in (str(value.get("variant") or ""), "run of",
                                        f"{int(value['n_traj'])} trajectories") if x)
        elif value and len(value) <= 6 and all(isinstance(k, str) for k in value):
            text = "; ".join(value)                            # named entries (laws by label) by their names
        else:
            text = f"a record of {len(value)} fields"
        return text, text
    name = getattr(value, "name", None)
    text = name if isinstance(name, str) and name else type(value).__name__
    return text, text


def _label(view: MechanismView, spec: ViewParam, value: Any, provenance: str, source: str) -> Label:
    shown, text = format_param(spec, value)
    unit = spec.unit if isinstance(shown, (int, float)) or isinstance(shown, tuple) else None
    full = f"{spec.printed} = {text}" + (f" {unit}" if unit else "")
    return Label(text=full, value=shown, unit=unit, source=source, provenance=provenance,  # type: ignore[arg-type]
                 anchor="parameters", role="param")


def _attr(obj: Any, path: str) -> Any:
    cur = obj
    for part in path.split("."):
        cur = getattr(cur, part, _MISSING)
        if cur is _MISSING or callable(cur) and not isinstance(cur, (np.ndarray,)) and not hasattr(cur, "__len__"):
            return _MISSING
    return cur


def _attr_provenance(obj: Any, path: str, value: Any) -> str:
    from ..cards import _MISSING as CARD_MISSING
    from ..cards import _default_of, _equal
    if "." in path:
        return "set"
    default = _default_of(type(obj), path)
    if default is CARD_MISSING:
        return "set"
    return "default" if _equal(value, default) else "set"


class Context:
    """What a view's builder works with: its parameters (``ctx["Ip"]``), the object drawn (``ctx.obj``, or ``None``),
    :meth:`call` and :meth:`method`, which run the library functions the view declares and record them for the
    caption, and :meth:`computed`, which records a derived value with the call that computed it."""

    def __init__(self, view: MechanismView, obj: Any, values: Mapping[str, Any], labels: Mapping[str, Label]) -> None:
        self.view = view
        self.obj = obj
        self._values = dict(values)
        self._labels = dict(labels)
        self._computed: list[Label] = []
        self._used: list[str] = []
        self._read: set[str] = set()
        self.from_scenario = False                     # drawn for a scenario (whose values the parameters hold)

    def __getitem__(self, name: str) -> Any:
        try:
            value = self._values[name]
        except KeyError:
            raise KeyError(f"view {self.view.name!r} has no parameter {name!r}") from None
        self._read.add(name)
        return value

    def provenance(self, name: str) -> str:
        return self._labels[name].provenance

    def label(self, name: str) -> Label:
        return self._labels[name]

    def forget(self, name: str) -> None:
        """A parameter the view read but did not use, which is not printed (a default the drawn case overrides,
        such as a light mode beside a mode in the vacuum); one the user set still is."""
        self._read.discard(name)

    def was_given(self, name: str) -> bool:
        """Whether a parameter's value came from the user, the object or a scenario (not the view's default)."""
        return self._labels[name].provenance != "default"

    def computed(self, symbol: str, value: Any, source: str, *, unit: Optional[str] = None, fmt: str = ".4g",
                 factor: float = 1.0, text: Optional[str] = None) -> Label:
        """Record a value the view derives (printed with the parameters, ``computed`` with its source)."""
        spec = ViewParam(symbol, None, unit=unit, fmt=fmt, factor=factor)
        shown, t = format_param(spec, value)
        full = text if text is not None else f"{symbol} = {t}" + (f" {unit}" if unit else "")
        lab = Label(text=full, value=shown, unit=unit, source=source, provenance="computed",
                    anchor="parameters", role="param")
        self._computed.append(lab)
        return lab

    def _declared(self, path: str) -> bool:
        return path in self.view.computes_with

    def use(self, path: str) -> None:
        """Record a declared function as used (for the caption)."""
        if not self._declared(path):
            raise RuntimeError(f"view {self.view.name!r} calls {path}, which it does not declare in computes_with")
        if path not in self._used:
            self._used.append(path)

    def fn(self, path: str) -> Any:
        """The library function, class or constant ``path`` of the view's ``computes_with``, recorded as used."""
        self.use(path)
        return resolve_path(path)

    def call(self, path: str, *args: Any, **kwargs: Any) -> Any:
        """Call the library function (or construct the class) ``path`` that the view declares."""
        return self.fn(path)(*args, **kwargs)

    def method(self, obj: Any, name: str) -> Callable[..., Any]:
        """The bound method ``name`` of ``obj``, which the view declares as ``"<module>.<Class>.<name>"`` for a class
        along the object's hierarchy; recorded as used."""
        for c in type(obj).__mro__:
            for path in self.view.computes_with:
                if path.endswith(f".{c.__name__}.{name}"):
                    self.use(path)
                    return getattr(obj, name)                            # type: ignore[no-any-return]
        raise RuntimeError(f"view {self.view.name!r} calls {type(obj).__name__}.{name}, which it does not declare "
                           f"in computes_with")

    def parameters(self) -> tuple[Label, ...]:
        """Every input the view used, with its provenance (in the view's order; a parameter the user set is always
        listed, a scenario's value only when the view read it), then the computed values."""
        return tuple(self._labels[p.name] for p in self.view.params
                     if p.name in self._read or self._labels[p.name].provenance == "set"
                     or (self._labels[p.name].provenance != "default" and not self.from_scenario)) \
            + tuple(self._computed)

    def caption(self) -> str:
        used = self._used or list(self.view.computes_with)
        return "computed with " + " · ".join(used)


def resolve(view: MechanismView, obj: Any, given: Mapping[str, Any]) -> Context:
    """The context of a view: each parameter's value and its label."""
    from ..adapters import NotDrawable
    names = {p.name for p in view.params}
    unknown = sorted(set(given) - names)
    if unknown:
        raise TypeError(f"view {view.name!r} has no parameter {', '.join(map(repr, unknown))}; its parameters are "
                        f"{', '.join(p.name for p in view.params) or 'none'}")
    scen: Mapping[str, Mapping[str, Any]] = {}
    scenario = is_scenario(obj)
    if scenario:
        needs = {}
        for p in view.params:
            if p.name in given:
                continue
            src = next((s for s in p.sources if s.startswith("scenario:")), None)
            if src is not None:
                needs[p.name] = src[len("scenario:"):]
        if needs:
            scen = obj.mechanism_inputs(needs)
    values: dict[str, Any] = {}
    labels: dict[str, Label] = {}
    for p in view.params:
        from_scenario = False
        if p.name in given:
            value, prov, source = given[p.name], "set", f"{view.name}.{p.name}"
        else:
            value, prov, source = _MISSING, "default", f"{view.name}.{p.name}"
            if obj is not None and not scenario:
                for src in p.sources:
                    if src.startswith("scenario:"):
                        continue
                    v = _attr(obj, src)
                    if v is not _MISSING and v is not None:
                        value, prov, source = v, _attr_provenance(obj, src, v), f"{type(obj).__name__}.{src}"
                        break
            if value is _MISSING and p.name in scen and scen[p.name].get("provenance") != "absent":
                rec = scen[p.name]
                if rec.get("provenance") == "unstated" or rec.get("value") is None:
                    if not p.optional:                 # an optional field left unstated: the view's default
                        who = getattr(obj, "preset", None)
                        who = f"the preset {who}" if isinstance(who, str) else "the scenario"
                        raise NotDrawable(f"{view.name} needs {rec.get('source')}, which {who} leaves unstated; set "
                                          f"it with {rec.get('fix') or 'Scenario.with_(...)'}, or pass {p.name}=...")
                else:
                    value, prov, source = rec["value"], str(rec["provenance"]), str(rec["source"])
                    from_scenario = True
            if value is _MISSING:
                value = p.default
        if p.choices and not isinstance(value, (list, tuple, np.ndarray)) and value not in p.choices:
            if from_scenario or prov not in ("set", "default"):    # a scenario's value the view does not draw
                raise NotDrawable(f"{view.name} draws {p.name} = {', '.join(map(repr, p.choices))}; the scenario's "
                                  f"{source} is {value!r}")
            raise ValueError(f"view {view.name!r}: {p.name} is one of {', '.join(map(repr, p.choices))}, not "
                             f"{value!r}")
        if (p.factor != 1.0 and p.bounds is not None and prov == "set" and isinstance(value, (int, float))
                and not isinstance(value, bool) and not p.bounds[0] <= value <= p.bounds[1]
                and p.bounds[0] <= value / p.factor <= p.bounds[1]):
            raise ValueError(f"view {view.name!r}: {p.name} is in atomic units and printed in {p.unit}; {value:g} looks "
                             f"like {p.unit}: pass {value / p.factor:.4g}")
        values[p.name] = value
        labels[p.name] = _label(view, p, value, prov, source)
    ctx = Context(view, None if scenario else obj, values, labels)
    ctx.from_scenario = scenario
    return ctx


def _builder(view: MechanismView) -> Callable[[Context], Drawn]:
    module, _, fn = view.builder.partition(":")
    return getattr(importlib.import_module(module), fn)                         # type: ignore[no-any-return]


def build(view: MechanismView, obj: Any = None, given: Optional[Mapping[str, Any]] = None) -> MechanismScene:
    """The scene of a view for an object (or a scenario, or nothing) and parameters."""
    from ..adapters import NotDrawable
    missing = [pkg for pkg in view.requires if importlib.util.find_spec(pkg) is None]
    if missing:
        raise NotDrawable(f"the view {view.name!r} needs {', '.join(missing)}, which is not installed "
                          f"(pip install {' '.join(missing)})")
    ctx = resolve(view, obj, dict(given or {}))
    out = _builder(view)(ctx)
    v = validity(out.model, out.checks, out.status)
    scene = MechanismScene(view=view.name, title=out.title or view.title,
                           description=_with_badge(out.description, v),
                           panels=tuple(out.panels), ncols=out.ncols, parameters=ctx.parameters(),
                           validity=v, equations=view.equations, caption=ctx.caption(), footnotes=tuple(out.notes))
    return scene


_BADGE_WORDS = {"edge": "! caution", "outside": "✕ outside validity", "unknown": "? validity unknown"}


def _with_badge(description: str, v: Any) -> str:
    """A description that names its figure's badge when it is not ✓, with the check that sets it."""
    words = _BADGE_WORDS.get(str(getattr(v, "status", "")))
    if words is None or words in description:
        return description
    worst = next((c for c in v.checks if c.status == v.status), None)
    if worst is not None:
        val = worst.value
        why = f"{worst.name} = {val:.3g}" if isinstance(val, float) else f"{worst.name}: {val}"
        words += f" ({why})"
    return f"{description.rstrip()} Badge: {words}."
