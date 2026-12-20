# SPDX-License-Identifier: MIT
"""``viz.interact`` and ``viz.small_multiple``: a setup's values on sliders, or the same figure at a few values side by
side.

What can vary:

* a scenario's driver fields (``mean_intensity_wcm2``, ``n_cycles``, ``omega_au``, ``cep``) and the parameters of
  its driver's and target's kinds (``n_modes``, ``field_ratio``, ``R_bohr``, ...), through ``Scenario.with_``;
* a library element's parameters, through its plain description (``serialization.describe_element``, rebuilt by
  ``element_from_description`` with the parameter changed);
* a mechanism view's parameters (:class:`~ultrafastq.viz.ViewParam`), when ``obj`` is the view's name.

Any other name raises ``TypeError`` listing the names that can vary. A move redraws the setup's labels (the varied
values marked ``set``) and the mechanism; an explanation's observable is not recomputed while sliding: it stays at
the initial values, and the figure says so. With ipywidgets (the ``notebooks`` extra), :func:`interact` returns an
``ipywidgets.interactive`` with one slider per range (logarithmic when hi/lo ≥ 10, ``continuous_update=False``) and
the figure as PNG in its output; ``widget.redraw(**values)`` draws a frame and returns its figure. Without ipywidgets
it returns :func:`small_multiple`: ``n`` values of the first range (3 by default, up to 5: the endpoints and their
geometric or linear midpoints), any other range at its midpoint, each column the setup's strip (its varied values)
above the mechanism. ipywidgets is imported inside the function, never at import.
"""

from __future__ import annotations

import dataclasses
import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence, Union

import numpy as np

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = ["Range", "interact", "small_multiple", "varying_names", "MAX_MULTIPLE"]

#: the most columns a small multiple draws
MAX_MULTIPLE = 5
#: the driver fields of a scenario that vary through ``Scenario.with_``, with their units
SCENARIO_FIELDS: Mapping[str, str] = {"mean_intensity_wcm2": "W/cm²", "n_cycles": "cycles", "omega_au": "a.u.",
                                      "cep": "rad"}


@dataclass(frozen=True)
class Range:
    """A range of values: ``lo`` to ``hi``, logarithmic when ``log`` is True (``None``: when hi/lo ≥ 10), in ``steps``
    slider steps."""

    lo: float
    hi: float
    log: Optional[bool] = None
    steps: int = 50

    def __post_init__(self) -> None:
        lo, hi = float(self.lo), float(self.hi)
        if not (math.isfinite(lo) and math.isfinite(hi)) or not lo < hi:
            raise ValueError(f"a range runs from lo to hi > lo, both finite: not ({self.lo}, {self.hi})")
        if self.log and lo <= 0:
            raise ValueError(f"a logarithmic range starts above zero, not at {lo}")
        if int(self.steps) < 2:
            raise ValueError("a range has at least 2 steps")
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)
        object.__setattr__(self, "steps", int(self.steps))

    @property
    def is_log(self) -> bool:
        return bool(self.log) if self.log is not None else (self.lo > 0 and self.hi / self.lo >= 10.0)

    @property
    def mid(self) -> float:
        """The geometric midpoint of a logarithmic range, the arithmetic one otherwise (to three digits)."""
        return _three(math.sqrt(self.lo * self.hi) if self.is_log else 0.5 * (self.lo + self.hi))

    def values(self, n: int) -> list[float]:
        """``n`` values: the endpoints and geometric (logarithmic range) or linear midpoints, each to the three
        significant digits it is printed with."""
        n = max(2, int(n))
        v = np.geomspace(self.lo, self.hi, n) if self.is_log else np.linspace(self.lo, self.hi, n)
        return [_three(float(x)) for x in v]


Spec = Union[Range, tuple, list, Sequence[Any]]


def _as_range(name: str, spec: Any) -> Union[Range, tuple[Any, ...]]:
    """A range (a :class:`Range` or a pair of numbers) or a tuple of discrete values."""
    if isinstance(spec, Range):
        return spec
    if isinstance(spec, (str, bytes)) or not isinstance(spec, Sequence) and not isinstance(spec, np.ndarray):
        raise TypeError(f"{name}: give a range (lo, hi), a Range(lo, hi, log=..., steps=...) or a list of values, not "
                        f"{spec!r}")
    vals = list(spec)
    if len(vals) == 2 and isinstance(spec, tuple) and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                                          for v in vals):
        return Range(float(vals[0]), float(vals[1]))
    if not vals:
        raise TypeError(f"{name}: give at least one value")
    return tuple(vals)


def _three(v: float) -> float:
    """``v`` to three significant digits (the endpoints of a range kept as given)."""
    return float(f"{v:.3g}") if v and math.isfinite(v) else v


def _values_of(spec: Union[Range, tuple[Any, ...]], n: int, integer: bool) -> list[Any]:
    if isinstance(spec, Range):
        vals = spec.values(n)
        if integer:
            out: list[Any] = []
            for v in vals:
                k = int(round(v))
                if k not in out:
                    out.append(k)
            return out
        return vals
    return list(spec)[:n] if len(spec) > n else list(spec)


def _mid_of(spec: Union[Range, tuple[Any, ...]], integer: bool) -> Any:
    if isinstance(spec, Range):
        return int(round(spec.mid)) if integer else spec.mid
    return spec[len(spec) // 2]


# ---------------------------------------------------------------------------------------------------------------------
# what varies: a scenario, an element, a view
# ---------------------------------------------------------------------------------------------------------------------

class _Varier:
    """The object varied: its names, their initial values and units, and a frame at given values."""

    kind = "view"

    def names(self) -> dict[str, Any]:                    # name -> initial value
        raise NotImplementedError

    def unit(self, name: str) -> str:
        return ""

    def frame(self, values: Mapping[str, Any]) -> Any:
        raise NotImplementedError

    def strip(self, values: Mapping[str, Any]) -> Any:
        return None

    def check(self, names: Sequence[str]) -> None:
        known = self.names()
        bad = [n for n in names if n not in known]
        if bad:
            raise TypeError(f"{', '.join(map(repr, bad))} cannot vary here; the names that can: "
                            f"{', '.join(sorted(known)) or 'none'}")


class _ScenarioVarier(_Varier):
    kind = "scenario"

    def __init__(self, sc: Any, view: Optional[str]) -> None:
        from .explain import _kind_table, _kinds, _mechanism_view
        self.sc, self.view = sc, view
        self.d = sc.to_dict()
        self.kinds = _kind_table(sc)
        drv, target, _, _ = _kinds(self.d)
        self.target_kind = target
        self.view_name = view or _mechanism_view(drv, target)
        self.driver_params = dict(self.d["driver"].get("params") or {})
        self.target_params = dict(self.d["target"].get("params") or {})

    def names(self) -> dict[str, Any]:
        out: dict[str, Any] = {k: self.d["driver"].get(k) for k in SCENARIO_FIELDS}
        for k, v in self.driver_params.items():
            out.setdefault(k, v)
        for k, v in self.target_params.items():
            out.setdefault(k, v)
        return out

    def unit(self, name: str) -> str:
        if name in SCENARIO_FIELDS:
            return SCENARIO_FIELDS[name]
        dk = f"driver/{self.d['driver']['kind']}"
        tk = f"target/{self.target_kind}"
        for key in (dk, tk):
            u = ((self.kinds.get(key) or {}).get("params") or {}).get(name, {}).get("unit")
            if u:
                return str(u)
        return ""

    def source(self, name: str) -> str:
        if name in SCENARIO_FIELDS:
            return f"driver.{name}"
        return f"driver.params.{name}" if name in self.driver_params else f"target.params.{name}"

    def scenario(self, values: Mapping[str, Any]) -> Any:
        sc = self.sc
        fields = {k: v for k, v in values.items() if k in SCENARIO_FIELDS}
        dps = {k: v for k, v in values.items() if k not in SCENARIO_FIELDS and k in self.driver_params}
        tps = {k: v for k, v in values.items() if k not in SCENARIO_FIELDS and k not in self.driver_params}
        if dps:
            fields["driver_params"] = dps
        if fields:
            sc = sc.with_(**fields)
        if tps:
            t = sc.target
            sc = sc.with_(target=type(t)(t.kind, t.species, t.model, {**dict(t.params), **tps}))
        return sc

    def frame(self, values: Mapping[str, Any]) -> Any:
        from .explain import DRIVER_LIGHT_VIEWS, _mechanism, _retag
        sc = self.scenario(values)
        d = sc.to_dict()
        mech, mode = _mechanism(sc, d, self.view_name, list(sc.unstated()), {}, self.kinds)
        return _retag(mech, self.view_name in DRIVER_LIGHT_VIEWS), mode

    def strip(self, values: Mapping[str, Any]) -> Any:
        from .result_views.strip import strip_from_scene
        sc = self.scenario(values)
        full = sc.scene(notes="marks")
        strip = strip_from_scene(full, description=f"The scenario at {_values_text(self, values)}.")
        varied = {self.source(k) for k in values}
        by_id = {e.id: e for e in full.elements}
        els = []
        for e in strip.elements:
            f = by_id.get(e.id)
            want = [dataclasses.replace(lab, note=None) for lab in (f.labels if f is not None else ())
                    if lab.source in varied and lab.role == "param"]
            if want:
                name = [lab for lab in e.labels if lab.role == "name"][:1]
                e = dataclasses.replace(e, labels=tuple(name) + tuple(want[:2]))
            els.append(e)
        return dataclasses.replace(strip, elements=tuple(els))


class _ElementVarier(_Varier):
    kind = "element"

    def __init__(self, obj: Any, view: Optional[str]) -> None:
        from ..serialization import describe_element
        from .mechanisms.registry import default_view_name
        self.obj, self.desc = obj, describe_element(obj)
        if self.desc.get("opaque"):
            raise TypeError(f"a {type(obj).__name__} with opaque parameters ({', '.join(self.desc['opaque'])}) cannot "
                            f"vary: its description does not rebuild it")
        self.view_name = view or default_view_name(obj)
        if self.view_name is None:
            from .adapters import NotDrawable
            raise NotDrawable(f"a {type(obj).__name__} has no default mechanism view: name one (viz.list_mechanisms"
                              f"(obj))")

    def names(self) -> dict[str, Any]:
        return {k: v for k, v in self.desc["params"].items() if isinstance(v, (int, float))}

    def element(self, values: Mapping[str, Any]) -> Any:
        from ..serialization import element_from_description
        d = {**self.desc, "params": {**self.desc["params"], **dict(values)}}
        return element_from_description(d)

    def frame(self, values: Mapping[str, Any]) -> Any:
        from .mechanisms import mechanism_scene
        return mechanism_scene(self.element(values), self.view_name), "computed"

    def strip(self, values: Mapping[str, Any]) -> Any:
        from .result_views.strip import strip_from_scene
        from .setup import setup, setup_scene
        try:
            return strip_from_scene(setup_scene(setup(self.element(values))),
                                    description=f"The element at {_values_text(self, values)}.")
        except Exception:                                # noqa: BLE001 - an element that is not placeable: no strip
            return None


class _ViewVarier(_Varier):
    kind = "view"

    def __init__(self, name: str) -> None:
        from .mechanisms.registry import get_view
        self.view = get_view(name)
        self.view_name = name

    def names(self) -> dict[str, Any]:
        """The view's numeric, true-or-false and categorical parameters (a bool or a category varies by a list)."""
        return {p.name: p.default for p in self.view.params if isinstance(p.default, (int, float)) or p.choices}

    def unit(self, name: str) -> str:
        p = self.view.param(name)
        return p.unit or ""

    def symbol(self, name: str) -> str:
        """The symbol the view prints for ``name`` (``n̄`` for ``nbar``)."""
        p = self.view.param(name)
        return str(getattr(p, "symbol", None) or name)

    def frame(self, values: Mapping[str, Any]) -> Any:
        from .mechanisms import mechanism_scene
        return mechanism_scene(None, self.view_name, **dict(values)), "computed"


def _varier(obj: Any, view: Optional[str]) -> _Varier:
    from .explain import is_scenario
    if isinstance(obj, str):
        if view is not None:
            raise TypeError("give a view's name as obj, or an object and a view: not both names")
        return _ViewVarier(obj)
    if is_scenario(obj):
        return _ScenarioVarier(obj, view)
    return _ElementVarier(obj, view)


def varying_names(obj: Any, view: Optional[str] = None) -> list[str]:
    """The names that can vary for ``obj`` (a scenario, a library element, or a view's name)."""
    return sorted(_varier(obj, view).names())


def _fmt(v: Any) -> str:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, int) or float(v).is_integer() and abs(v) < 1e5:
        return str(int(v))
    return f"{v:.3g}" if 1e-3 <= abs(v) < 1e5 else f"{v:.2e}".replace("e+", "e")


def _values_text(var: _Varier, values: Mapping[str, Any]) -> str:
    return ", ".join(f"{k} = {_fmt(v)}{(' ' + var.unit(k)) if var.unit(k) else ''}" for k, v in values.items())


def _integer(initial: Any) -> bool:
    return isinstance(initial, int) and not isinstance(initial, bool)


def _plan(obj: Any, view: Optional[str], n: int, ranges: Mapping[str, Any]) -> tuple[_Varier, list[dict[str, Any]],
                                                                                    dict[str, Any], str]:
    """The values of each column: ``n`` of the first range, the others at their midpoints."""
    if not ranges:
        raise TypeError("give at least one range to vary (name=(lo, hi)); the names that can vary: "
                        f"{', '.join(varying_names(obj, view))}")
    if not 2 <= int(n) <= MAX_MULTIPLE:
        raise ValueError(f"a small multiple draws 2 to {MAX_MULTIPLE} values, not {n}")
    var = _varier(obj, view)
    var.check(list(ranges))
    initial = var.names()
    specs = {k: _as_range(k, v) for k, v in ranges.items()}
    first = next(iter(specs))
    held = {k: _mid_of(s, _integer(initial.get(k))) for k, s in specs.items() if k != first}
    cols = [{first: v, **held} for v in _values_of(specs[first], int(n), _integer(initial.get(first)))]
    s = specs[first]
    how = ("geometric midpoints" if s.is_log else "linear midpoints") if isinstance(s, Range) else "the values given"
    sym = var.symbol(first) if hasattr(var, "symbol") else first
    note = (f"varied: {sym} ({how})" + (f" · held at the midpoint: {_values_text(var, held)}" if held else ""))
    return var, cols, held, note


# ---------------------------------------------------------------------------------------------------------------------
# the small multiple
# ---------------------------------------------------------------------------------------------------------------------

def small_multiple(obj: Any, view: Optional[str] = None, *, n: int = 3, theme: Optional[str] = None,
                   _note: str = "", **ranges: Any) -> "Figure":
    """The same figure at ``n`` values of the first range (the endpoints and their midpoints), any other range at its
    midpoint: each column the setup's strip with the varied values (a scenario or an element) above the mechanism. The
    columns fill rows at the theme's width (two to a row at the notebook's 6.4 in), their panels lined up. The figure
    keeps its frames (``fig.viz_frames``: the mechanism scenes or cards) and values (``fig.viz_values``)."""
    from .layout import TextMetrics
    from .mechanism_render import WIDE_PAPER_IN, render_mechanism, scene_height
    from .render import _new_figure, _resolve
    from .result_render import card_height, draw_card, draw_strip, strip_geometry
    from .scene import Card
    from .style import style
    t0 = time.perf_counter()
    var, cols, _held, note = _plan(obj, view, n, ranges)
    th = _resolve(theme, None)
    frames, strips = [], []
    for values in cols:
        scene, _mode = var.frame(values)
        frames.append(scene)
        strips.append(var.strip(values))
    first = next(iter(ranges))
    small, lab_size = float(th.sizes["small"]), float(th.sizes["label"])
    pad, gap, row_gap = 0.08, 0.14, 0.14
    full = float(th.width_in) if th.name != "paper" else float(WIDE_PAPER_IN)   # a paper figure spans the page
    col_min = 3.0 if th.name != "paper" else 2.3          # the narrowest column a mechanism's panel reads in
    per_row = max(1, min(len(cols), int((full - 2 * pad + gap) // (col_min + gap))))
    col_w = max(col_min, (full - 2 * pad - (per_row - 1) * gap) / per_row)
    rows = -(-len(cols) // per_row)
    width = 2 * pad + per_row * col_w + (per_row - 1) * gap
    head_h = lab_size / 72.0 * 1.7
    mt = TextMetrics(th, 1.0)
    geoms = [strip_geometry(s, col_w - 0.1, th) if s is not None and s.elements else None for s in strips]
    strip_h = max((g.height_in for g in geoms if g is not None), default=0.0)
    # one badge lift for every column, so that their panels line up
    from .mechanism_render import badge_lift
    lift = max((badge_lift(f, col_w, th) for f in frames if not isinstance(f, Card)), default=0.0)
    heights = []
    for f in frames:
        heights.append(card_height(f, col_w - 0.12, th) + lab_size / 72.0 * 1.6 + 0.1 if isinstance(f, Card)
                       else scene_height(f, col_w, th, lift=lift))
    body = max(heights)
    lines = [note] + ([_note] if _note else [])
    line_h = small / 72.0 * 1.32
    row_h = head_h + (strip_h + 0.08 if strip_h else 0.0) + body
    height = pad + rows * row_h + (rows - 1) * row_gap + 0.06 + len(lines) * line_h + pad
    with style(th.name):
        fig = _new_figure(width, height, th)
        ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
        ax.set_axis_off()
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)

        def rect(x: float, y: float, w: float, h: float) -> tuple[float, float, float, float]:
            return x / width, 1.0 - (y + h) / height, w / width, h / height
        for i, (values, scene, strip, geom) in enumerate(zip(cols, frames, strips, geoms)):
            r, c = divmod(i, per_row)
            x0 = pad + c * (col_w + gap)
            y = pad + r * (row_h + row_gap)
            sym = var.symbol(first) if hasattr(var, "symbol") else first
            head = f"{sym} = {_fmt(values[first])}" + (f" {var.unit(first)}" if var.unit(first) else "")
            ax.text(x0 / width, 1.0 - (y + head_h * 0.62) / height, head, ha="left", va="baseline",
                    fontsize=lab_size, fontweight="bold", color=th.tokens["ink"], transform=ax.transAxes,
                    gid=f"multiple:{i}")
            y += head_h
            if strip_h:
                if geom is not None:
                    sax = ax.inset_axes(rect(x0 + 0.05, y, col_w - 0.1, geom.height_in), transform=ax.transAxes)
                    sax.set_gid(f"strip:{i}")
                    draw_strip(sax, strip, th, geom)
                y += strip_h + 0.08
            cax = ax.inset_axes(rect(x0, y, col_w, heights[i]), transform=ax.transAxes)
            cax.set_gid(f"frame:{i}")
            if isinstance(scene, Card):
                cax.set_axis_off()
                cax.text(0.03, 1.0 - lab_size / 72.0 * 1.25 / heights[i], scene.title, ha="left", va="baseline",
                         fontsize=lab_size, color=th.tokens["ink"], transform=cax.transAxes, gid="panel_title")
                ch = card_height(scene, col_w - 0.12, th)
                pax = cax.inset_axes((0.06 / col_w, 1.0 - (lab_size / 72.0 * 1.6 + ch) / heights[i],
                                      (col_w - 0.12) / col_w, ch / heights[i]), transform=cax.transAxes)
                draw_card(pax, scene, th, ch, col_w - 0.12)
            else:
                render_mechanism(scene, cax, th, lift=lift)
        y = pad + rows * row_h + (rows - 1) * row_gap + 0.06
        for k, text in enumerate(lines):
            ax.text(pad / width, 1.0 - (y + (k + 0.75) * line_h) / height, text, ha="left", va="baseline",
                    fontsize=small, color=th.tokens["quiet"], transform=ax.transAxes, gid="note")
        del mt
    fig.viz_frames = frames                                                    # type: ignore[attr-defined]
    fig.viz_values = cols                                                      # type: ignore[attr-defined]
    vname = getattr(var, "view_name", None)
    plain = obj is None or isinstance(obj, str)                              # a view on its parameters alone
    name = vname or (type(obj).__name__ if not plain else "figure")
    shown = ", ".join(f"{_fmt(c[first])}" for c in cols) + (f" {var.unit(first)}" if var.unit(first) else "")
    badges = [getattr(getattr(f, "validity", None), "status", None) for f in frames]
    fig.viz_record = {"kind": "small_multiple", "name": name,  # type: ignore[attr-defined]
                      "object": None if plain else f"{type(obj).__module__}.{type(obj).__qualname__}",
                      "params": {first: "set", **{k: "set" for k in _held}}, "badge": None,
                      "varied": first, "values": [c[first] for c in cols], "view": vname,
                      "ms": int(round((time.perf_counter() - t0) * 1e3)), "note": note, "badges": badges,
                      "description": f"The {name} at {len(cols)} values of "
                                     f"{var.symbol(first) if hasattr(var, 'symbol') else first} ({shown}), side by "
                                     f"side; {note}."}
    return fig


# ---------------------------------------------------------------------------------------------------------------------
# sliders
# ---------------------------------------------------------------------------------------------------------------------

def _frame_figure(var: _Varier, values: Mapping[str, Any], theme: Optional[str], observable: Any) -> "Figure":
    """One frame as a figure: an explanation of a scenario (its observable at the initial values), else the
    mechanism of the element or the view."""
    from .render import render
    from .scene import Card, ExplainScene
    if isinstance(var, _ScenarioVarier):
        from .explain import _keys, _setup_of_scenario
        sc = var.scenario(values)
        setup, notes = _setup_of_scenario(sc)
        mech, mode = var.frame(values)
        obs, omode, initial = observable
        obs = dataclasses.replace(obs, title=f"{obs.title or 'the observable'} (at the initial values)")
        keys = _keys(setup, (mech, obs), theme or "notebook")
        scene = ExplainScene(title=f"explaining {getattr(sc, 'preset', None) or sc.to_dict().get('label') or 'a scenario'}"
                                   f" at {_values_text(var, values)}",
                             description=f"The scenario at {_values_text(var, values)}: its setup and mechanism; the "
                                         f"observable at the initial values.",
                             setup=setup, mechanism=mech, observable=obs,
                             modes={"setup": "drawn", "mechanism": mode, "observable": omode}, key=keys,
                             notes=notes + (f"The observable is at the initial values ({initial}): interact redraws "
                                            f"the setup and the mechanism.",))
        scene.validate()
        return render(scene, theme=theme).figure  # type: ignore[return-value]
    scene, _mode = var.frame(values)
    if isinstance(scene, Card):
        raise TypeError("a card has no figure of its own")
    return render(scene, theme=theme).figure  # type: ignore[return-value]


def interact(obj: Any, view: Optional[str] = None, *, n: int = 3, theme: Optional[str] = None,
             **ranges: Any) -> Any:
    """Sliders over a scenario's, an element's or a view's values (see the module docstring): an
    ``ipywidgets.interactive`` whose ``redraw(**values)`` draws a frame and returns its figure; without ipywidgets,
    :func:`small_multiple` of ``n`` values."""
    try:
        import ipywidgets as widgets
    except ImportError:
        widgets = None
    if widgets is None:
        return small_multiple(obj, view, n=n, theme=theme, _note="ipywidgets is not installed: a small multiple "
                              "instead (pip install 'ultrafastq[notebooks]' for sliders)", **ranges)
    var, _cols, _held, _note = _plan(obj, view, n, ranges)
    initial = var.names()
    specs = {k: _as_range(k, v) for k, v in ranges.items()}
    start = {k: _mid_of(s, _integer(initial.get(k))) for k, s in specs.items()}
    observable = None
    if isinstance(var, _ScenarioVarier):
        from .explain import _observable, _retag
        d = var.sc.to_dict()
        obs, omode, _secs = _observable(var.sc, d, list(var.sc.unstated()), "auto", var.kinds)
        observable = (_retag(obs, False), omode, _values_text(var, {k: initial.get(k) for k in specs}))
    controls: dict[str, Any] = {}
    for k, s in specs.items():
        integer = _integer(initial.get(k))
        if isinstance(s, tuple):
            controls[k] = widgets.SelectionSlider(options=list(s), value=s[len(s) // 2], description=k,
                                                  continuous_update=False)
        elif s.is_log:
            controls[k] = widgets.FloatLogSlider(value=start[k], base=10, min=math.log10(s.lo), max=math.log10(s.hi),
                                                 step=(math.log10(s.hi) - math.log10(s.lo)) / s.steps, description=k,
                                                 continuous_update=False, readout_format=".3g")
        elif integer:
            controls[k] = widgets.IntSlider(value=int(start[k]), min=int(round(s.lo)), max=int(round(s.hi)),
                                            step=max(1, int(round((s.hi - s.lo) / s.steps))), description=k,
                                            continuous_update=False)
        else:
            controls[k] = widgets.FloatSlider(value=start[k], min=s.lo, max=s.hi, step=(s.hi - s.lo) / s.steps,
                                              description=k, continuous_update=False, readout_format=".4g")
    state: dict[str, Any] = {}

    def redraw(**values: Any) -> "Figure":
        vals = {**start, **{k: v for k, v in values.items() if k in specs}}
        for k, v in vals.items():
            if _integer(initial.get(k)) and not isinstance(specs[k], tuple):
                vals[k] = int(round(float(v)))
        t0 = time.perf_counter()
        fig = _frame_figure(var, vals, theme, observable)
        fig.viz_values = vals                                                  # type: ignore[attr-defined]
        state["figure"], state["ms"] = fig, (time.perf_counter() - t0) * 1e3
        return fig

    def show(**values: Any) -> None:
        from IPython.display import Image, display

        from .render import figure_png
        display(Image(figure_png(redraw(**values))))
    w = widgets.interactive(show, **controls)
    w.redraw = redraw
    w.viz_state = state
    w.viz_values = start
    return w
