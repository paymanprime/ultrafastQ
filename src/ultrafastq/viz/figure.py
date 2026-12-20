# SPDX-License-Identifier: MIT
"""Figures for print: the setup that made a result and the plots of the result, panel by panel, in the paper theme.

A paper figure is a grid of panels, one column of a page (3.4 in) or its full width (7.0 in) wide, each panel
lettered (a), (b), ... with its title after the letter. Its panels are what the visual layer draws:

* :meth:`PaperFigure.setup` draws a setup laid out for print (:func:`print_scene`): the glyphs, their names and the
  few values the result depends on, every other value left to the caption, in type of a nominal 6 pt and more;
* :meth:`PaperFigure.view` draws one plot of a mechanism view, computed by the library function the physics uses,
  without the view's card; :meth:`PaperFigure.result` one plot of a result view;
* :meth:`PaperFigure.plot` draws a :class:`~ultrafastq.viz.scene.Plot` (or a level scheme, a graph, a card) of values
  the figure reads, such as stored results, built with :func:`line`, :func:`points`, :func:`bars`, :func:`band`,
  :func:`errorbars` and the marks :func:`hline`, :func:`vline` and :func:`note`, every series naming its source;
* :meth:`PaperFigure.draw` hands a panel's axes, styled as the layer's plots are, to a function of your own.

>>> from ultrafastq import viz                                                   # doctest: +SKIP
>>> from ultrafastq.scenario import Scenario
>>> fig = viz.paper_figure(ratios=(1.4, 1, 1))
>>> fig.setup(0, Scenario.preset("argon-bsv"), show={"driver.mean_intensity_wcm2": None})
>>> fig.view(1, "intensity_ensemble", plot=0)
>>> fig.plot(2, viz.figure.plot([viz.figure.line(x, y, label="ensemble", source="docs/data/scan.json")],
...                             x="intensity (10¹⁴ W/cm²)", y="yield"))
>>> fig.save("fig.pdf")

**Layout.** The panels are declared first and drawn when the figure is rendered (:meth:`PaperFigure.render`, which
:meth:`PaperFigure.save` calls): each panel is drawn, the room its tick labels, axis labels, colour bar and title take
outside its axes is measured, the axes are placed again so that every panel's outer box fits its share of the row,
and the figure is drawn once more, until nothing moves. The axes of a row share their top and bottom edges; a setup
panel takes the row's full height. Every panel is therefore drawn at its printed size, so its labels and legend are
placed at the size they are read.

**Print.** Every text is set as print sets it (:func:`print_text`): ``I_sat`` with its subscript set upright,
a hyphen before a number as the minus sign.

**Gates.** :meth:`PaperFigure.problems` lists what a printed figure may not have: two texts that overlap, a text
outside the figure, type of a nominal size under :data:`SMALLEST_PT` (the font size of a text; its subscripts and
superscripts are set smaller), a view whose badge is not ✓ without a caption that states it
(:meth:`PaperFigure.caption`; :meth:`PaperFigure.badges` lists them), and a value the setup prints that a view
beside it computes with another value. :meth:`PaperFigure.save` refuses a figure with problems unless
``check=False``. :meth:`PaperFigure.diagnostics` reports, without refusing a figure, what those tests of text against
text do not see: a text or a legend on the drawn data of its axes, and a setup's leader through a label or from
another element. Saved files carry no date, so the same figure gives the same bytes.

:attr:`PaperFigure.record` says what each panel draws: the setup's call and the values it shows, the view and its
parameters, the source of every series, so that a figure's caption and its reproduction can be checked against it.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, Sequence, Union

import numpy as np

from .scene import Axis, Card, Graph, Label, LevelScheme, Mark, Plot, Scene, Series

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from .style import Theme

__all__ = ["WIDTHS", "SMALLEST_PT", "PRINT_SIZES", "PaperFigure", "paper_figure", "print_scene", "draw_panel",
           "print_text", "plot", "line", "points", "bars", "band", "errorbars", "hline", "vline", "note", "label"]

#: the widths of a printed figure (inches): one column of a two-column page, and the page's full width
WIDTHS: Mapping[str, float] = {"column": 3.4, "full": 7.0}
#: the smallest nominal type size a printed figure may have (points): the font size of a text; its numerals and
#: capitals are lower than that size, and its subscripts and superscripts are set smaller
SMALLEST_PT = 6.0
#: the type of a setup panel (points): its parameters and the names of its elements
PRINT_SIZES: Mapping[str, float] = {"label": 6.0, "name": 6.5}
#: the space between two panels' outer boxes, and between two rows (inches)
HGAP = 0.10
VGAP = 0.10
#: the space around the figure (inches)
MARGIN = 0.02
#: the space between a panel's axes and its title (inches)
TITLE_GAP = 0.045
#: a colour bar's width and its distance from its plot (inches)
CBAR_W = 0.07
CBAR_PAD = 0.05
#: the passes the layout takes at most to settle
MAX_PASSES = 8
#: the spacings a setup panel tries when it chooses its own (``PaperFigure.setup`` without ``spacing``)
SPACINGS = (0.3, 0.36, 0.43, 0.52, 0.62, 0.75, 0.9, 1.1)

_SUP = str.maketrans("0123456789-+", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺")
_E_NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)e([+-]?\d+)(?![\w.])")


def _print_number(text: str) -> str:
    """Numbers in e-notation written as powers of ten: "1.5e+14 W/cm²" is "1.5×10¹⁴ W/cm²", "1e-3" is "10⁻³"."""
    def sub(m: "re.Match[str]") -> str:
        mant, exp = m.group(1), int(m.group(2))
        power = "10" + str(exp).translate(_SUP)
        return power if mant in ("1", "1.0") else f"{mant}×{power}"
    return _E_NUMBER.sub(sub, text)


#: Greek letters as mathematics sets them, for a symbol with a subscript
_GREEK = {"α": r"\alpha", "β": r"\beta", "γ": r"\gamma", "δ": r"\delta", "ε": r"\varepsilon", "ζ": r"\zeta",
          "η": r"\eta", "θ": r"\theta", "κ": r"\kappa", "λ": r"\lambda", "μ": r"\mu", "ν": r"\nu", "ξ": r"\xi",
          "π": r"\pi", "ρ": r"\rho", "σ": r"\sigma", "τ": r"\tau", "φ": r"\phi", "χ": r"\chi", "ψ": r"\psi",
          "ω": r"\omega", "Γ": r"\Gamma", "Δ": r"\Delta", "Θ": r"\Theta", "Λ": r"\Lambda", "Π": r"\Pi",
          "Σ": r"\Sigma", "Φ": r"\Phi", "Ψ": r"\Psi", "Ω": r"\Omega"}
_SUB_SYMBOLS = {"⊥": r"\perp", "∥": r"\parallel"}
#: single-letter subscripts that name (electron, ponderomotive, Rayleigh, signal, idler, critical), set upright
_UPRIGHT = set("epRsicu0123456789")
_SUBSCRIPT = re.compile(r"(?<![A-Za-z0-9_" + "".join(_GREEK) + r"])([A-Za-z" + "".join(_GREEK) + r"])_"
                        r"(\{[^}]+\}|[A-Za-z0-9⊥∥" + "".join(_GREEK) + r"]+)")
_HYPHEN_MINUS = re.compile(r"(?<![\w.)\]])-(?=\.?\d)")


def _math_subscript(m: "re.Match[str]") -> str:
    base, sub = _GREEK.get(m.group(1), m.group(1)), m.group(2).strip("{}")
    if sub in _SUB_SYMBOLS:
        body = _SUB_SYMBOLS[sub]
    elif len(sub) == 1 and sub not in _UPRIGHT:
        body = _GREEK.get(sub, sub)
    else:
        body = r"\mathrm{" + "".join(_GREEK.get(c, c) for c in sub) + "}"
    return f"${base}_{{{body}}}$"


def print_text(text: str) -> str:
    """A text as print sets it: a symbol with a subscript written with an underscore (``I_sat``, ``Γ_SR``, ``k_⊥``,
    ``p_z``) as mathematics, the subscript upright when it names (``sat``, ``e``) and italic when it is a variable
    (``z``, ``k``), a number in e-notation as a power of ten (``1.6e-12`` as ``1.6×10⁻¹²``) and a hyphen before a
    number as the minus sign. Names of code (``harmonic_state``) are kept, as is a text that holds mathematics
    already."""
    if not text or "$" in text:
        return text
    return _SUBSCRIPT.sub(_math_subscript, _HYPHEN_MINUS.sub("−", _print_number(text)))


def _print_texts(fig: "Figure") -> None:
    """Every text of a figure as print sets it (:func:`print_text`), the fixed tick labels of its axes included."""
    from matplotlib.text import Text
    from matplotlib.ticker import FixedFormatter, FixedLocator
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for fmt in (axis.get_major_formatter(), axis.get_minor_formatter()):
                if isinstance(fmt, FixedFormatter):
                    fmt.seq = [print_text(str(s)) for s in fmt.seq]
            if isinstance(axis.get_major_locator(), FixedLocator):
                # named ticks, which matplotlib formats from its own list of the names (not a FixedFormatter)
                names = [t.get_text() for t in axis.get_ticklabels()]
                printed = [print_text(t) for t in names]
                if printed != names:
                    axis.set_ticklabels(printed)
    for art in fig.findobj(Text):
        s = art.get_text()
        printed = print_text(s)
        if printed != s:
            art.set_text(printed)


# ---------------------------------------------------------------------------------------------------------------------
# a setup laid out for print
# ---------------------------------------------------------------------------------------------------------------------

def _is_scenario(obj: Any) -> bool:
    """A scenario, known by what it does (the visual layer imports no scenario): it draws its own scene and title."""
    return callable(getattr(obj, "scene", None)) and callable(getattr(obj, "drawing_title", None))


def _scene_of(obj: Any) -> Scene:
    """The scene of what a setup panel draws: a scenario (its marks, without conditions), a setup, a named setup
    (``"pinem"``), a scene, or any drawable object (its card's scene)."""
    from .setup import Setup
    if isinstance(obj, Scene):
        return obj
    if isinstance(obj, Setup):
        return obj.scene()
    if isinstance(obj, str):
        from .schematic_setups import NAMES, schematic_setup
        if obj in NAMES:
            return schematic_setup(obj).scene()
        raise ValueError(f"{obj!r} is not a named setup ({', '.join(sorted(NAMES))}); a preset is drawn from its "
                         f"scenario: Scenario.preset({obj!r})")
    if _is_scenario(obj):
        return obj.scene(notes="marks", conditions=False)  # type: ignore[no-any-return]
    from .adapters import scene_of
    return scene_of(obj)


#: the mark of an element drawn but not modelled (``viz.optics.MARK`` and its space), which a new name keeps
_UNMODELLED = "° "


def print_scene(obj: Any, *, show: Union[Sequence[str], Mapping[str, Optional[str]], None] = None,
                names: Optional[Mapping[str, Optional[str]]] = None, spacing: float = 0.75, vspacing: float = 1.0,
                placeholders: bool = False, legend: bool = False, title: Optional[str] = None,
                short: bool = True) -> Scene:
    """A setup laid out for print: its glyphs and beams, the names of its elements and the values in ``show``, no
    footnotes and no notes.

    ``obj`` is a scenario (``Scenario.preset("argon-bsv")``), a setup, a named setup (``"pinem"``) or a scene.
    ``show`` names the parameters printed, by the field or attribute a label shows (its ``Label.source``:
    ``"driver.mean_intensity_wcm2"`` of a scenario, ``"GasJet.Ip"`` of a setup); as a mapping it gives the printed
    text of each, ``None`` keeping the label's own, and the text may use ``{text}``, ``{value}`` and ``{unit}``.
    ``names`` renames elements by id (``None`` drops the name); with ``short`` the other names drop what follows their
    first comma or colon and a bracketed kind ("carrier |α⟩ (coherent driver)" prints "carrier |α⟩"). Values print as
    written in a paper (``1.5×10¹⁴`` for ``1.5e+14``) and without their provenance words, which the caption states;
    an unstated value keeps its "?". A placeholder (a part the scenario leaves unstated) is left out with its beams
    unless ``placeholders``. ``spacing`` scales the distances between the elements along the beam (a printed panel is
    narrower than a notebook's figure), ``vspacing`` those across it, between arms; ``legend`` keeps the beam roles
    under the drawing; ``title`` titles the drawing itself (a paper figure's panel title is the composer's)."""
    scene = _scene_of(obj)
    from .layout import ensure_layout
    scene = ensure_layout(scene)
    wanted: dict[str, Optional[str]]
    if show is None:
        wanted = {}
    elif isinstance(show, Mapping):
        wanted = {str(k): (None if v is None else str(v)) for k, v in show.items()}
    else:
        wanted = {str(k): None for k in show}
    renames = dict(names or {})
    unknown = set(renames) - {e.id for e in scene.elements}
    if unknown:
        raise KeyError(f"names: no element {', '.join(sorted(map(repr, unknown)))} in the setup; its elements are "
                       f"{', '.join(repr(e.id) for e in scene.elements)}")
    shown_sources = {lab.source for lab in scene.labels() if lab.role == "param"}
    missing = [k for k in wanted if k not in shown_sources]
    if missing:
        raise KeyError(f"show: the setup has no value {', '.join(map(repr, missing))}; its values are "
                       f"{', '.join(sorted(repr(s) for s in shown_sources if s))}")

    def printed(lab: Label, text: Optional[str]) -> Label:
        if text is not None:
            value = lab.value if not isinstance(lab.value, tuple) else ", ".join(f"{v:g}" for v in lab.value)
            if isinstance(value, str):                       # a number the label holds as text formats as a number
                try:
                    value = float(value)
                except ValueError:
                    pass
            text = text.format(text=lab.text, value=value, unit=lab.unit or "")
        else:
            text = lab.text
        prov = "stated" if lab.provenance in ("assumed", "derived", "default") else lab.provenance
        return dataclasses.replace(lab, text=_print_number(text), provenance=prov, note=None)

    dropped = {e.id for e in scene.elements if e.look == "placeholder"} if not placeholders else set()
    elements = []
    for e in scene.elements:
        if e.id in dropped:
            continue
        labs = []
        for lab in e.labels:
            if lab.role == "name":
                if e.id in renames and renames[e.id] is None:
                    continue
                own = renames.get(e.id)
                if own is None and short:
                    own = _short_name(lab.text)
                elif own is not None and str(lab.text).startswith(_UNMODELLED) and not own.startswith(_UNMODELLED):
                    own = _UNMODELLED + own                 # drawn but not modelled under any name
                labs.append(printed(lab, own))
            elif lab.role == "badge":
                labs.append(lab)
            elif lab.role == "param" and lab.source in wanted:
                labs.append(printed(lab, wanted[str(lab.source)]))
        at = None if e.at is None else (e.at[0] * spacing, e.at[1] * vspacing)
        elements.append(dataclasses.replace(e, labels=tuple(labs), at=at))
    beams = tuple(dataclasses.replace(b, label=None if b.label is None else
                                      printed(b.label, _short_name(b.label.text) if short else None))
                  for b in scene.beams if b.src[0] not in dropped and b.dst[0] not in dropped)
    groups = tuple(dataclasses.replace(g, label=None if g.label is None else
                                       printed(g.label, _short_name(g.label.text) if short else None))
                   for g in scene.groups if not set(g.members) & dropped)
    roles = tuple(x for x in scene.legend if x in ("driver", "field2", "harmonic", "electron", "quantum", "signal"))
    return dataclasses.replace(scene, elements=tuple(elements), beams=beams, groups=groups, footnotes=(),
                               legend=roles if legend else (), title=title)


def _short_name(text: str) -> str:
    """A name for print: up to its first comma or colon, without a bracketed kind at its end."""
    s = re.split(r"[,:]\s", text, maxsplit=1)[0]
    s = re.sub(r"\s*\([^()]*\)\s*$", "", s)
    return s.strip() or text


def _print_theme(th: "Theme") -> "Theme":
    sizes = dict(th.sizes)
    sizes.update(PRINT_SIZES)
    return dataclasses.replace(th, sizes=sizes)


# ---------------------------------------------------------------------------------------------------------------------
# one panel of a view, drawn into an axes
# ---------------------------------------------------------------------------------------------------------------------

def draw_panel(ax: "Axes", panel: Any, *, theme: Optional[str] = None, cax: Optional["Axes"] = None) -> "Axes":
    """Draw one panel of a mechanism or result scene (a :class:`Plot`, :class:`LevelScheme`, :class:`Graph`,
    :class:`Card` or a scene) into ``ax``, at the size of ``ax``, without the view's card: the plot of
    ``viz.mechanism_scene(name="depletion").panels[2]`` as a panel of your own figure. ``cax`` takes the colour bar
    of an image or a contour. Returns ``ax``."""
    from .mechanism_render import _draw_panel
    from .render import _resolve
    from .style import style
    th = _resolve(theme, ax)
    fig = ax.figure
    pos = ax.get_position()
    w_in = pos.width * fig.get_figwidth()                           # type: ignore[union-attr]
    h_in = pos.height * fig.get_figheight()                         # type: ignore[union-attr]
    with style(th.name):
        _draw_panel(ax, panel, th, cax, h_in, w_in)
    return ax


# ---------------------------------------------------------------------------------------------------------------------
# plots of values the figure reads
# ---------------------------------------------------------------------------------------------------------------------

def label(text: str, *, source: str, provenance: str = "computed", value: Any = None, unit: Optional[str] = None,
          anchor: str = "plot") -> Label:
    """A legend entry or a mark's text, with the source of what it labels (``"docs/data/scan.json"``, a record's
    check, a certificate) and its provenance (``computed``: a value a library call computed, printed italic as the
    layer prints computed values; ``stated``: a measured or published value; ``"closed form: ..."`` as the source of a
    reference curve prints upright)."""
    return Label(text=text, value=value, unit=unit, source=source, provenance=provenance,  # type: ignore[arg-type]
                 anchor=anchor, role="param")


def _series(kind: str, data: Mapping[str, Any], *, label_text: Optional[str], source: str, role: str,
            provenance: str, style: str = "solid", weight: str = "thin", element: Optional[str] = None,
            **extra: Any) -> Series:
    lab = None if label_text is None else label(label_text, source=source, provenance=provenance)
    return Series(kind=kind, data=dict(data), role=role, source=source, label=lab,  # type: ignore[arg-type]
                  style=style, weight=weight, element=element, **extra)  # type: ignore[arg-type]


def line(x: Any, y: Any, *, source: str, label: Optional[str] = None, role: str = "ink", style: str = "solid",
         weight: str = "thin", provenance: str = "computed", element: Optional[str] = None) -> Series:
    """A curve of values the figure reads: ``line(I, end, label="ensemble", source="docs/data/scan.json")``. ``role``
    is its colour token (``driver``, ``harmonic``, ``electron``, ``quantum``, ``ink``, ``quiet``, ...); a dashed or
    dotted ``style`` marks a reference."""
    return _series("line", {"x": np.asarray(x, float), "y": np.asarray(y, float)}, label_text=label, source=source,
                   role=role, provenance=provenance, style=style, weight=weight, element=element)


def points(x: Any, y: Any, *, source: str, label: Optional[str] = None, role: str = "ink", style: str = "solid",
           provenance: str = "computed", c: Any = None, cmap: Optional[str] = None) -> Series:
    """Points: filled for computed values, open (a dashed or dotted ``style``) for a reference set drawn over them;
    ``c`` colours them by a value with ``cmap``."""
    data = {"x": np.asarray(x, float), "y": np.asarray(y, float)}
    extra: dict[str, Any] = {}
    if c is not None:
        data["c"] = np.asarray(c, float)
        extra["cmap"] = cmap or "sequential"
    return _series("scatter", data, label_text=label, source=source, role=role, provenance=provenance, style=style,
                   **extra)


def bars(x: Any, y: Any, *, source: str, label: Optional[str] = None, role: str = "ink", style: str = "solid",
         width: Any = None, provenance: str = "computed") -> Series:
    """Bars at ``x`` (numbers; name them with ``plot(..., xticks=...)``): solid for computed values, light (a dashed
    ``style``) for a reference."""
    data = {"x": np.asarray(x, float), "y": np.asarray(y, float)}
    if width is not None:
        data["width"] = np.broadcast_to(np.asarray(width, float), data["x"].shape).copy()
    return _series("bars", data, label_text=label, source=source, role=role, provenance=provenance, style=style)


def band(x: Any, lower: Any, upper: Any, *, source: str, label: Optional[str] = None, role: str = "ink",
         provenance: str = "computed") -> Series:
    """A band between two curves (an uncertainty, a range of models)."""
    return _series("fill", {"x": np.asarray(x, float), "lower": np.asarray(lower, float),
                            "upper": np.asarray(upper, float)}, label_text=label, source=source, role=role,
                   provenance=provenance)


def errorbars(x: Any, y: Any, err: Any, *, source: str, role: str = "ink", horizontal: bool = False,
              provenance: str = "computed") -> Series:
    """Error bars: ``err`` is a half-width, or a pair (below, above), of each value; ``horizontal`` draws them
    along x."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    e = np.asarray(err, float)
    lo, hi = (e[0], e[1]) if e.ndim == 2 else (e, e)
    if horizontal:
        data = {"x0": x - lo, "y0": y, "x1": x + hi, "y1": y}
    else:
        data = {"x0": x, "y0": y - lo, "x1": x, "y1": y + hi}
    return _series("segments", data, label_text=None, source=source, role=role, provenance=provenance)


def _mark(kind: str, at: Sequence[float], text: str, source: str, role: str, style: str, provenance: str) -> Mark:
    return Mark(kind=kind, at=tuple(float(v) for v in at), label=label(text, source=source,  # type: ignore[arg-type]
                                                                        provenance=provenance),
                role=role, style=style)  # type: ignore[arg-type]


def hline(y: float, text: str = "", *, source: str, role: str = "quiet", style: str = "dashed",
          provenance: str = "stated") -> Mark:
    """A horizontal line at ``y`` with its text (a bound, a reference value)."""
    return _mark("hline", (y,), text, source, role, style, provenance)


def vline(x: float, text: str = "", *, source: str, role: str = "quiet", style: str = "dashed",
          provenance: str = "stated") -> Mark:
    """A vertical line at ``x`` with its text."""
    return _mark("vline", (x,), text, source, role, style, provenance)


def note(x: float, y: float, text: str, *, source: str, provenance: str = "stated") -> Mark:
    """A text at (x, y) in data coordinates."""
    return _mark("text", (x, y), text, source, "ink", "solid", provenance)


def _axis(a: Union[str, Axis, None], scale: str, limits: Optional[tuple[float, float]],
          ticks: Optional[Sequence[tuple[float, str]]]) -> Axis:
    if isinstance(a, Axis):
        return a
    return Axis(label=str(a or ""), scale=scale, limits=limits, ticks=tuple(ticks or ()))  # type: ignore[arg-type]


def plot(series: Sequence[Series], *, x: Union[str, Axis, None] = None, y: Union[str, Axis, None] = None,
         marks: Sequence[Mark] = (), xscale: str = "linear", yscale: str = "linear",
         xlim: Optional[tuple[float, float]] = None, ylim: Optional[tuple[float, float]] = None,
         xticks: Optional[Sequence[tuple[float, str]]] = None, yticks: Optional[Sequence[tuple[float, str]]] = None,
         legend: bool = True, aspect: str = "auto", colorbar: Optional[str] = None, title: Optional[str] = None,
         id: str = "plot") -> Plot:
    """A plot of the series, drawn as the layer draws its views' plots (its legend and its marks' texts placed clear
    of the data). ``x`` and ``y`` are the axes' labels with their units ("intensity (W/cm²)"), or :class:`Axis`."""
    return Plot(id=id, series=tuple(series), x=_axis(x, xscale, xlim, xticks), y=_axis(y, yscale, ylim, yticks),
                marks=tuple(marks), legend=legend, aspect=aspect, colorbar=colorbar,  # type: ignore[arg-type]
                title=title)


# ---------------------------------------------------------------------------------------------------------------------
# the composer
# ---------------------------------------------------------------------------------------------------------------------


def _drawn_data(ax: Any) -> list[tuple[str, Any]]:
    """The data an axes draws, in display coordinates: ``("curve", points)`` for the samples of a line (its segments
    sampled, a reference line across the axes too), ``("marker", (points, radius))`` for markers, ``("bar", box)``,
    ``("band", box)`` and ``("map", box)``. Leaders and the glyphs of a setup are left out."""
    import matplotlib.collections as mc
    import matplotlib.image as mi
    out: list[tuple[str, Any]] = []
    px = ax.figure.dpi / 72.0

    def sampled(pts: np.ndarray) -> np.ndarray:
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        if len(pts) < 2:
            return pts
        seg = np.hypot(*(pts[1:] - pts[:-1]).T)
        n = np.maximum(1, np.ceil(seg / 2.0).astype(int))            # a sample every 2 px at most
        return np.concatenate([pts[i] + (pts[i + 1] - pts[i]) * np.linspace(0.0, 1.0, int(n[i]) + 1)[:, None]
                               for i in range(len(pts) - 1)])

    for line in ax.get_lines():
        gid = str(line.get_gid() or "")
        if not line.get_visible() or gid.startswith(("leader", "element", "beam", "group", "placeholder")):
            continue
        xy = np.column_stack([np.asarray(line.get_xdata(orig=False), float), np.asarray(line.get_ydata(orig=False), float)])
        if not len(xy):
            continue
        pts = np.asarray(line.get_transform().transform(xy), float)
        if line.get_linestyle() not in ("None", "none", " ", ""):
            out.append(("curve", sampled(pts)))
        if line.get_marker() not in (None, "None", "none", " ", ""):
            out.append(("marker", (pts[np.all(np.isfinite(pts), axis=1)], 0.5 * float(line.get_markersize()) * px)))
    for col in ax.collections:
        if not col.get_visible() or str(col.get_gid() or "").startswith(("element", "beam", "group")):
            continue
        if isinstance(col, mc.PathCollection):
            offs = np.asarray(col.get_offset_transform().transform(np.asarray(col.get_offsets(), float)), float)
            sizes = np.asarray(col.get_sizes(), float)
            rad = 0.5 * np.sqrt(float(sizes.max()) if sizes.size else 20.0) * px
            if len(offs):
                out.append(("marker", (offs[np.all(np.isfinite(offs), axis=1)], rad)))
        elif isinstance(col, mc.LineCollection):
            tr = col.get_transform()
            for seg in col.get_segments():
                if len(seg) >= 2:
                    out.append(("curve", sampled(np.asarray(tr.transform(np.asarray(seg, float)), float))))
        elif isinstance(col, (mc.PolyCollection, mc.QuadMesh)):
            try:
                box = col.get_window_extent()
            except Exception:                                  # noqa: BLE001 - a collection without an extent
                continue
            out.append(("map" if isinstance(col, mc.QuadMesh) else "band", box))
    for cont in ax.containers:
        for patch in getattr(cont, "patches", ()):
            if patch.get_visible() and abs(patch.get_height()) > 0 and abs(patch.get_width()) > 0:
                out.append(("bar", patch.get_window_extent()))
    for im in ax.images:
        if isinstance(im, mi.AxesImage) and im.get_visible():
            out.append(("map", im.get_window_extent()))
    return out


def _axes_diagnostics(ax: Any, r: Any) -> list[str]:
    """The lines of :meth:`PaperFigure.diagnostics` for one axes."""
    out: list[str] = []
    data = _drawn_data(ax)
    view = ax.get_window_extent(r)

    def lies_on(box: Any, kinds: tuple[str, ...], shrink: float = 1.0) -> Optional[str]:
        x0, y0, x1, y1 = box.x0 + shrink, box.y0 + shrink, box.x1 - shrink, box.y1 - shrink
        if x1 <= x0 or y1 <= y0:
            return None
        for kind, what in data:
            if kind not in kinds:
                continue
            if kind == "curve":
                pts = what
                if len(pts) and bool(np.any((pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1))):
                    return "a curve"
            elif kind == "marker":
                pts, rad = what
                if len(pts) and bool(np.any((pts[:, 0] > x0 - rad) & (pts[:, 0] < x1 + rad) & (pts[:, 1] > y0 - rad)
                                            & (pts[:, 1] < y1 + rad))):
                    return "a marker"
            else:
                bx0, by0 = max(what.x0, view.x0), max(what.y0, view.y0)       # the part of it inside the axes
                bx1, by1 = min(what.x1, view.x1), min(what.y1, view.y1)
                if min(x1, bx1) - max(x0, bx0) > 0.5 and min(y1, by1) - max(y0, by0) > 0.5:
                    return {"bar": "a bar", "band": "a band", "map": "the map"}[kind]
        return None

    texts = [t for t in ax.texts if t.get_visible() and t.get_text().strip()]
    for t in texts:
        hit = lies_on(t.get_window_extent(r), ("curve", "marker", "bar"))
        if hit:
            out.append(f"the text {t.get_text()!r} lies on {hit}")
    leg = ax.get_legend()
    if leg is not None and leg.get_visible():
        hit = lies_on(leg.get_window_extent(r), ("curve", "marker", "bar", "band", "map"))
        if hit:
            out.append(f"the legend lies on {hit}")
    # a setup's leaders: each runs from its own element to its label, through no other text
    boxes = [(t, t.get_window_extent(r)) for t in texts]
    extents: dict[str, list[Any]] = {}
    for art in list(ax.patches) + list(ax.lines) + list(ax.collections):
        gid = str(art.get_gid() or "")
        if gid.startswith("element:") and art.get_visible():
            try:
                extents.setdefault(gid.split(":", 1)[1], []).append(art.get_window_extent(r))
            except Exception:                                  # noqa: BLE001 - an artist without an extent
                pass
    for line in ax.get_lines():
        gid = str(line.get_gid() or "")
        if not gid.startswith("leader:") or not line.get_visible():
            continue
        own = gid.split(":")[1]
        pts = np.asarray(line.get_transform().transform(np.column_stack([line.get_xdata(), line.get_ydata()])), float)
        if len(pts) < 2:
            continue
        foot, head = pts[0], pts[-1]
        f = np.linspace(0.0, 1.0, 41)[:, None]
        along = foot + (head - foot) * f
        label = min(boxes, key=lambda tb: max(tb[1].x0 - head[0], head[0] - tb[1].x1, 0.0)
                    + max(tb[1].y0 - head[1], head[1] - tb[1].y1, 0.0), default=None)
        for t, b in boxes:
            if label is not None and t is label[0]:
                continue
            if bool(np.any((along[:, 0] > b.x0) & (along[:, 0] < b.x1) & (along[:, 1] > b.y0) & (along[:, 1] < b.y1))):
                out.append(f"the leader of {label[0].get_text()!r} runs through the text {t.get_text()!r}"
                           if label is not None else f"a leader runs through the text {t.get_text()!r}")

        def inside(bs: list[Any], pad: float = 1.5) -> bool:
            return any(b.x0 - pad <= foot[0] <= b.x1 + pad and b.y0 - pad <= foot[1] <= b.y1 + pad for b in bs)

        others = [eid for eid, bs in extents.items() if eid != own and inside(bs)]
        if others and not inside(extents.get(own, [])):
            out.append(f"the leader of {label[0].get_text()!r} starts on the element {others[0]!r}, not on its own "
                       f"({own!r})" if label is not None else f"a leader of {own!r} starts on the element {others[0]!r}")
    return out

@dataclass
class _Panel:
    kind: str                                  # setup, view, result, plot, draw, empty
    content: Any
    title: Optional[str]
    record: dict[str, Any] = field(default_factory=dict)
    lettered: bool = True
    anchor: str = "C"
    objects: dict[str, Any] = field(default_factory=dict)      # a setup's objects by class name; a view's object


def _parts(obj: Any) -> list[Any]:
    """The objects of a setup, its arms' included."""
    from .setup import Arm, Setup
    out: list[Any] = []
    stack = list(obj.parts) if isinstance(obj, Setup) else []
    while stack:
        p = stack.pop(0)
        if isinstance(p, Arm):
            stack[:0] = list(p.parts)
        elif isinstance(p, (list, tuple)):
            stack[:0] = list(p)
        else:
            out.append(p)
    return out


def _panel_title(panel: Any) -> Optional[str]:
    t = getattr(panel, "title", None)
    return str(t) if t else None


def _call_text(obj: Any) -> str:
    if isinstance(obj, str):
        return repr(obj)
    if _is_scenario(obj):
        name = obj.drawing_title(by="preset")
        return f"Scenario.preset({name!r})" if name else "Scenario(...)"
    return type(obj).__name__


class PaperFigure:
    """A figure for print: panels in rows, lettered, in the paper theme (see the module's documentation).

    ``rows`` holds the width ratios of each row's panels; the panels are numbered row by row from 0. ``width`` is
    ``"column"`` (3.4 in), ``"full"`` (7.0 in) or inches, ``height`` the figure's height in inches and ``heights``
    the rows' height ratios."""

    def __init__(self, rows: Sequence[Sequence[float]], *, width: Union[str, float] = "full", height: float = 2.3,
                 heights: Optional[Sequence[float]] = None, theme: str = "paper", hgap: float = HGAP,
                 vgap: float = VGAP) -> None:
        self.rows = [tuple(float(r) for r in row) for row in rows]
        if not self.rows or any(not row or min(row) <= 0 for row in self.rows):
            raise ValueError("rows: each row holds the positive width ratios of its panels")
        self.width = float(WIDTHS[width]) if isinstance(width, str) else float(width)
        self.height = float(height)
        self.heights = tuple(float(h) for h in (heights or [1.0] * len(self.rows)))
        if len(self.heights) != len(self.rows):
            raise ValueError(f"heights: one ratio for each of the {len(self.rows)} rows")
        self.theme = theme
        self.hgap = float(hgap)
        self.vgap = float(vgap)
        self.n = sum(len(r) for r in self.rows)
        self._panels: list[Optional[_Panel]] = [None] * self.n
        self._fig: Optional["Figure"] = None
        self._axes: list["Axes"] = []
        self._caxes: list[Optional["Axes"]] = []
        self._deco: list[float] = [0.0] * self.n
        self.caption_text = ""

    # -- declaring the panels -----------------------------------------------------------------------------------------

    def _put(self, i: int, panel: _Panel) -> None:
        if not 0 <= i < self.n:
            raise IndexError(f"panel {i}: the figure has panels 0 to {self.n - 1}")
        self._panels[i] = panel
        self._fig = None

    def setup(self, i: int, obj: Any, *, show: Union[Sequence[str], Mapping[str, Optional[str]], None] = None,
              names: Optional[Mapping[str, Optional[str]]] = None, spacing: Optional[float] = None,
              vspacing: float = 1.0, placeholders: bool = False, legend: bool = False, title: Optional[str] = None,
              anchor: str = "C", short: bool = True) -> Scene:
        """Panel ``i`` draws a setup laid out for print (:func:`print_scene`; ``show``, ``names``, ``spacing``,
        ``vspacing``, ``placeholders`` and ``legend`` as there). Without ``spacing`` the composer chooses it at the
        panel's printed size: the spacing that draws the glyphs largest with no two texts overlapping. ``anchor``
        places the drawing in its panel (``"C"``, ``"W"``, ``"N"``, ... as matplotlib's). Returns the scene drawn
        at the default spacing."""
        def make(s: float) -> Scene:
            return print_scene(obj, show=show, names=names, spacing=s, vspacing=vspacing,
                               placeholders=placeholders, legend=legend, short=short)
        scene = make(0.75 if spacing is None else float(spacing))
        shown = [lab for lab in scene.labels() if lab.role == "param"]
        self._put(i, _Panel("setup", scene, title, {"setup": _call_text(obj), "shows": [lab.text for lab in shown],
                                                    "values": {str(lab.source): lab.value for lab in shown
                                                               if lab.source},
                                                    "scenario": _is_scenario(obj),
                                                    "elements": [e.id for e in scene.elements]}, anchor=anchor,
                            objects={**{type(o).__name__: o for o in _parts(obj)},
                                     "_make": None if spacing is not None else make}))
        return scene

    def view(self, i: int, name: str, *, plot: Union[int, str] = 0, obj: Any = None, title: Optional[str] = None,
             marks: Sequence[Mark] = (), xlim: Optional[tuple[float, float]] = None,
             ylim: Optional[tuple[float, float]] = None, **params: Any) -> Any:
        """Panel ``i`` draws one plot of the mechanism view ``name`` (its ``plot``-th panel, or the panel of that id)
        of ``obj`` with ``params``, computed now by the view's library functions; ``marks`` adds marks of your own
        to a plot (a stored result on the view's axes: ``viz.figure.vline(q, "certified", source=...)``), and
        ``xlim`` and ``ylim`` zoom its axes (the view computes on its own grid; an equal-aspect plot still widens its
        shorter range to the panel's shape). Returns the view's scene."""
        from .mechanism_render import badge_text
        from .mechanisms import mechanism_scene
        ms = mechanism_scene(obj, name=name, **params)
        panel = ms.panels[plot] if isinstance(plot, int) else ms.panel(plot)
        if marks or xlim is not None or ylim is not None:
            if not isinstance(panel, Plot):
                raise TypeError(f"marks and limits go on a plot; panel {getattr(panel, 'id', plot)!r} of view "
                                f"{name!r} is a {type(panel).__name__}")
            panel = dataclasses.replace(panel, marks=tuple(panel.marks) + tuple(marks))
            for attr, lim in (("x", xlim), ("y", ylim)):
                if lim is not None:
                    lo, hi = (float(v) for v in lim)
                    panel = dataclasses.replace(panel, **{attr: dataclasses.replace(getattr(panel, attr),
                                                                                    limits=(lo, hi))})
        badge = badge_text(ms.validity) if ms.validity is not None else ""
        self._put(i, _Panel("view", panel, title if title is not None else _panel_title(panel),
                            {"view": name, "plot": getattr(panel, "id", plot), "badge": badge,
                             "status": ms.validity.status if ms.validity is not None else "unknown",
                             "marks": [m.label.source for m in marks],
                             "limits": {k: v for k, v in (("x", xlim), ("y", ylim)) if v is not None},
                             "valid": bool(ms.validity is not None and ms.validity.status == "inside"
                                           and badge.startswith("✓")),
                             "object": None if obj is None else _call_text(obj),
                             "params": {lab.source: lab.text for lab in ms.parameters if lab.provenance == "set"},
                             "defaults": {lab.source: lab.text for lab in ms.parameters if lab.provenance != "set"},
                             "values": {str(lab.source): lab.value for lab in ms.parameters if lab.source},
                             "computes_with": ms.caption}, objects={"view": name, "obj": obj}))
        return ms

    def result(self, i: int, result: Any, *, plot: Union[int, str] = 0, view: Optional[str] = None,
               title: Optional[str] = None, **params: Any) -> Any:
        """Panel ``i`` draws one plot of the result view of ``result`` (``view`` names one), without its strip."""
        from .mechanism_render import badge_text
        from .result_views import result_scene
        rs = result_scene(result, strip=False, view=view, **params)
        panel = rs.panels[plot] if isinstance(plot, int) else _by_id(rs.panels, plot)
        validity = getattr(rs, "validity", None)
        badge = badge_text(validity) if validity is not None else ""
        self._put(i, _Panel("result", panel, title if title is not None else _panel_title(panel),
                            {"result": type(result).__name__, "view": getattr(rs, "view", view),
                             "plot": getattr(panel, "id", plot), "badge": badge,
                             "status": validity.status if validity is not None else "unknown",
                             "valid": badge.startswith("✓")}))
        return rs

    def plot(self, i: int, panel: Union[Plot, LevelScheme, Graph, Card, Scene], *, title: Optional[str] = None,
             reads: Sequence[str] = ()) -> None:
        """Panel ``i`` draws a plot of values the figure reads (:func:`plot`), or a level scheme, a graph or a card.
        ``reads`` names the files it reads, beyond its series' sources."""
        sources = sorted({s.source for s in getattr(panel, "series", ())} | set(reads))
        self._put(i, _Panel("plot", panel, title if title is not None else _panel_title(panel),
                            {"plot": getattr(panel, "id", "plot"), "sources": sources}))

    def draw(self, i: int, fn: Callable[["Axes"], Any], *, title: Optional[str] = None,
             reads: Sequence[str] = ()) -> None:
        """Panel ``i`` is drawn by ``fn(ax)``, into axes styled as the layer's plots, in the figure's theme; ``reads``
        names what it reads."""
        self._put(i, _Panel("draw", fn, title, {"draw": getattr(fn, "__name__", "function"),
                                                "sources": sorted(set(reads))}))

    def empty(self, i: int) -> None:
        """Panel ``i`` is left empty (no letter)."""
        self._put(i, _Panel("empty", None, None, {}, lettered=False))

    # -- the layout ---------------------------------------------------------------------------------------------------

    def _row_of(self) -> list[tuple[int, int]]:
        out = []
        for r, row in enumerate(self.rows):
            for c in range(len(row)):
                out.append((r, c))
        return out

    def _boxes(self, over: list[tuple[float, float, float, float]]) -> list[tuple[float, float, float, float]]:
        """Each panel's axes box (x0, y0, w, h in inches) from the overhangs (left, right, bottom, top) of its texts
        and colour bar."""
        W, H = self.width, self.height
        avail_h = H - 2 * MARGIN - self.vgap * (len(self.rows) - 1)
        row_h = [avail_h * h / sum(self.heights) for h in self.heights]
        boxes: list[tuple[float, float, float, float]] = []
        idx = 0
        top = H - MARGIN
        for r, row in enumerate(self.rows):
            n = len(row)
            ids = list(range(idx, idx + n))
            kinds = [self._panels[k].kind if self._panels[k] is not None else "empty" for k in ids]
            plotted = [k for k, kd in zip(ids, kinds) if kd not in ("setup", "empty")]
            b_row = max((over[k][2] for k in plotted), default=0.0)
            # the titles of a row stand on one baseline, above the highest decoration of its axes
            t_row = max((self._deco[k] for k in ids), default=0.0) + max((over[k][3] - self._deco[k] for k in ids),
                                                                         default=0.0)
            fixed = sum(over[k][0] + over[k][1] for k in ids)
            avail_w = W - 2 * MARGIN - self.hgap * (n - 1) - fixed
            if avail_w <= 0.2 * n:
                room = ", ".join(f"panel {k}: {over[k][0]:.2f} + {over[k][1]:.2f} in" for k in ids)
                raise ValueError(f"row {r}: its panels' labels leave no room for their axes ({room} beside the axes); "
                                 f"widen the figure, shorten the labels or give fewer panels")
            x = MARGIN
            bottom = top - row_h[r]
            for k, ratio in zip(ids, row):
                w = avail_w * ratio / sum(row)
                if kinds[ids.index(k)] in ("setup", "empty"):
                    y0, h = bottom, row_h[r] - t_row
                else:
                    y0, h = bottom + b_row, row_h[r] - b_row - t_row
                boxes.append((x + over[k][0], y0, w, max(h, 0.2)))
                x += over[k][0] + w + over[k][1] + self.hgap
            top = bottom - self.vgap
            idx += n
        return boxes

    def _draw_pass(self, boxes: list[tuple[float, float, float, float]], th: "Theme",
                   over: list[tuple[float, float, float, float]]) -> tuple["Figure", list["Axes"],
                                                                           list[Optional["Axes"]]]:
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        from .mechanism_render import _draw_panel, _has_colorbar, _style_axes
        from .render import _render_scene, _viz_figure_class
        fig = _viz_figure_class()(figsize=(self.width, self.height), dpi=100)
        FigureCanvasAgg(fig)
        fig.viz_theme = th.name
        fig.patch.set_facecolor(th.tokens["paper"])
        W, H = self.width, self.height
        pth = _print_theme(th)
        axes: list["Axes"] = []
        caxes: list[Optional["Axes"]] = []
        for k, (x0, y0, w, h) in enumerate(boxes):
            p = self._panels[k]
            ax = fig.add_axes((x0 / W, y0 / H, w / W, h / H))
            cax = None
            if p is None or p.kind == "empty":
                ax.set_axis_off()
            elif p.kind == "setup":
                from .layout import ensure_layout
                if p.objects.get("_make") is not None:
                    p.content = self._fit_setup(p, w, h, pth)
                _render_scene(ensure_layout(p.content), ax, pth)
                ax.set_anchor(p.anchor)
            elif p.kind in ("view", "result", "plot"):
                if _has_colorbar(p.content):
                    cax = fig.add_axes(((x0 + w + CBAR_PAD) / W, y0 / H, CBAR_W / W, h / H))
                _draw_panel(ax, p.content, th, cax, h, w)
            elif p.kind == "draw":
                _style_axes(ax, th)
                p.content(ax)
            axes.append(ax)
            caxes.append(cax)
        self._titles(fig, axes, boxes, over, th)
        _print_texts(fig)
        return fig, axes, caxes

    def _fit_setup(self, p: _Panel, w: float, h: float, th: "Theme") -> Scene:
        """The setup at the spacing that draws it largest in a panel of ``w`` × ``h`` inches with no two of its texts
        overlapping (the fewest overlaps if every spacing has some), its texts inside the panel."""
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        from .layout import ensure_layout
        from .render import _render_scene, _viz_figure_class
        from .testing import _text_artists
        key = (round(w, 3), round(h, 3))
        cache = p.objects.setdefault("_fits", {})
        if key in cache:
            return cache[key]  # type: ignore[no-any-return]
        best: Optional[tuple[tuple[int, float], Scene]] = None
        from .glyphs import element_box, glyph_info
        for s in SPACINGS:
            scene = ensure_layout(p.objects["_make"](s))
            # two glyphs that overlap count as two texts that do
            ebox = [element_box(glyph_info(e.glyph), e.at, e.size, e.angle, e.mirror) for e in scene.elements
                    if e.at is not None]
            clash = sum(1 for i in range(len(ebox)) for j in range(i + 1, len(ebox))
                        if min(ebox[i][2], ebox[j][2]) - max(ebox[i][0], ebox[j][0]) > 0.04
                        and min(ebox[i][3], ebox[j][3]) - max(ebox[i][1], ebox[j][1]) > 0.04)
            fig = _viz_figure_class()(figsize=(w, h), dpi=100)
            FigureCanvasAgg(fig)
            ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
            _render_scene(scene, ax, th)
            _print_texts(fig)
            r = fig.canvas.get_renderer()  # type: ignore[attr-defined]
            boxes = [a.get_window_extent(r) for _, a, _ in _text_artists(ax, deep=True)]
            fb = fig.bbox
            bad = clash + sum(1 for b in boxes if b.x0 < fb.x0 - 0.5 or b.y0 < fb.y0 - 0.5 or b.x1 > fb.x1 + 0.5
                              or b.y1 > fb.y1 + 0.5)
            for i in range(len(boxes)):
                for j in range(i + 1, len(boxes)):
                    a, b = boxes[i], boxes[j]
                    if min(a.x1, b.x1) - max(a.x0, b.x0) > 0.5 and min(a.y1, b.y1) - max(a.y0, b.y0) > 0.5:
                        bad += 1
            (x0, _), (x1, _) = ax.transData.transform([(0.0, 0.0), (1.0, 0.0)])
            scale = float(x1 - x0)                          # pixels per scene unit: how large the glyphs print
            plt.close(fig)
            score = (bad, -scale)
            if best is None or score < best[0]:
                best = (score, scene)
        assert best is not None
        cache[key] = best[1]
        return best[1]

    def _letters(self) -> list[Optional[str]]:
        out: list[Optional[str]] = []
        n = 0
        for p in self._panels:
            if p is not None and p.lettered:
                out.append("abcdefghijklmnopqrstuvwxyz"[n])
                n += 1
            else:
                out.append(None)
        return out

    def _titles(self, fig: "Figure", axes: list["Axes"], boxes: list[tuple[float, float, float, float]],
                over: list[tuple[float, float, float, float]], th: "Theme") -> None:
        """The letter, bold, and the title after it, above each panel at the left of its outer box, on one baseline
        across the row (above the highest tick labels or colour-bar label that stand above an axes); a title wider
        than its panel wraps onto a second line."""
        size = float(th.sizes["label"])
        ink = th.tokens["ink"]
        r = fig.canvas.get_renderer()  # type: ignore[attr-defined]
        letters = self._letters()
        rows = self._row_of()
        base = fig.dpi_scale_trans
        for k, ax in enumerate(axes):
            p = self._panels[k]
            if p is None or letters[k] is None:
                continue
            x0, y0, w, h = boxes[k]
            left = x0 - over[k][0]
            row = rows[k][0]
            same = [j for j in range(len(axes)) if rows[j][0] == row]
            deco = max(self._deco[j] for j in same)
            # the room to the next panel's outer box in the row, or to the figure's edge
            nxt = k + 1 if k + 1 < len(axes) and rows[k + 1][0] == row else None
            right = (boxes[nxt][0] - over[nxt][0] - self.hgap) if nxt is not None else self.width - MARGIN
            y = y0 + h + deco + TITLE_GAP
            lt = ax.text(left, y, f"({letters[k]})", transform=base, fontsize=size, fontweight="bold", color=ink,
                         ha="left", va="bottom", gid="panel-letter", clip_on=False)
            lw = lt.get_window_extent(r).width / fig.dpi
            title = p.title or ""
            if title:
                avail = max(right - left - lw - 0.04, 0.3)
                text = _wrap_title(title, avail, size, r, fig.dpi, th)
                ax.text(left + lw + 0.04, y, text, transform=base, fontsize=size, color=ink, ha="left", va="bottom",
                        gid="panel-title", clip_on=False, linespacing=1.05)

    def _measure(self, fig: "Figure", axes: list["Axes"], caxes: list[Optional["Axes"]],
                 boxes: list[tuple[float, float, float, float]]) -> list[tuple[float, float, float, float]]:
        r = fig.canvas.get_renderer()  # type: ignore[attr-defined]
        dpi = fig.dpi
        out = []
        for k, ax in enumerate(axes):
            p = self._panels[k]
            x0, y0, w, h = boxes[k]
            if p is None or p.kind == "empty":
                out.append((0.0, 0.0, 0.0, 0.0))
                continue
            texts = [t for t in ax.texts if t.get_gid() in ("panel-letter", "panel-title")]
            heights = [t.get_window_extent(r).height / dpi for t in texts]
            title_h = (max(heights) + TITLE_GAP) if heights else 0.0
            if p.kind == "setup":
                self._deco[k] = 0.0
                out.append((0.0, 0.0, 0.0, title_h))
                continue
            if not ax.axison:
                # a drawing without axes (a graph, a card) widens its own limits to hold its labels: the room it takes
                # beside its box is measured, but never more than a third of its box, so that a drawing too large for
                # its panel shows as a problem of the figure (problems()) instead of squeezing the row without end
                bb = ax.get_tightbbox(r, bbox_extra_artists=[t for t in ax.texts if t not in texts])
                cap = w / 3.0
                self._deco[k] = 0.0
                out.append((min(cap, max(0.0, x0 - bb.x0 / dpi)), min(cap, max(0.0, bb.x1 / dpi - (x0 + w))),
                            0.0, title_h))
                continue
            for t in texts:
                t.set_visible(False)
            bb = ax.get_tightbbox(r)
            for t in texts:
                t.set_visible(True)
            ext = [bb.x0 / dpi, bb.y0 / dpi, bb.x1 / dpi, bb.y1 / dpi]
            cax = caxes[k]
            if cax is not None:
                cb = cax.get_tightbbox(r)
                ext = [min(ext[0], cb.x0 / dpi), min(ext[1], cb.y0 / dpi), max(ext[2], cb.x1 / dpi),
                       max(ext[3], cb.y1 / dpi)]
            deco = max(0.0, ext[3] - (y0 + h))
            self._deco[k] = deco
            out.append((max(0.0, x0 - ext[0]), max(0.0, ext[2] - (x0 + w)), max(0.0, y0 - ext[1]), deco + title_h))
        return out

    def render(self) -> "Figure":
        """Draw the figure: the layout settled (see the module's documentation), every panel drawn at its printed
        size. Returns the matplotlib figure (also :attr:`figure`)."""
        import matplotlib.pyplot as plt

        from .style import get_theme, style
        missing = [k for k, p in enumerate(self._panels) if p is None]
        if missing:
            raise ValueError(f"panels {missing} are not declared; give each a setup, view, result, plot or draw "
                             f"(or empty())")
        th = get_theme(self.theme)
        over = [(0.0, 0.0, 0.0, 0.16) if p is not None and p.kind == "setup" else (0.42, 0.04, 0.32, 0.16)
                for p in self._panels]
        self._deco = [0.0] * self.n
        with style(th.name):
            fig = None
            for _ in range(MAX_PASSES):
                boxes = self._boxes(over)
                if fig is not None:
                    plt.close(fig)
                fig, axes, caxes = self._draw_pass(boxes, th, over)
                fig.draw_without_rendering()
                new = self._measure(fig, axes, caxes, boxes)
                grown = [tuple(max(a, b) for a, b in zip(o, nw)) for o, nw in zip(over, new)]
                if all(abs(a - b) < 0.006 for o, g in zip(over, grown) for a, b in zip(o, g)):
                    break
                over = grown  # type: ignore[assignment]
        assert fig is not None
        self._fig, self._axes, self._caxes = fig, axes, caxes
        self._boxes_drawn = boxes
        fig.viz_record = self.record  # type: ignore[attr-defined]
        return fig

    # -- what was drawn -----------------------------------------------------------------------------------------------

    @property
    def figure(self) -> "Figure":
        """The rendered matplotlib figure (rendered on first use)."""
        return self._fig if self._fig is not None else self.render()

    @property
    def axes(self) -> list["Axes"]:
        """The panels' axes, in order (the figure rendered on first use)."""
        if self._fig is None:
            self.render()
        return list(self._axes)

    @property
    def record(self) -> dict[str, Any]:
        """What the figure draws: its size, and for each panel its letter, kind, title and what it shows (the setup's
        call and printed values, the view, its plot, badge and parameters, the sources a plot reads)."""
        letters = self._letters()
        panels = []
        for k, p in enumerate(self._panels):
            if p is None or p.kind == "empty":
                continue
            panels.append({"letter": letters[k], "kind": p.kind, "title": p.title, **p.record})
        parts = "; ".join(f"({q['letter']}) " + (q["title"] or q["kind"]) for q in panels)
        return {"kind": "paper_figure", "width_in": self.width, "height_in": self.height, "rows": self.rows,
                "description": f"A figure for print of {len(panels)} panels: {parts}.", "panels": panels}

    def badges(self) -> dict[str, str]:
        """The badges that are not ✓, by panel letter: the caption states each (:meth:`caption`)."""
        out = {}
        for k, p in enumerate(self._panels):
            if p is not None and p.kind in ("view", "result") and not p.record.get("valid", True):
                out[str(self._letters()[k])] = str(p.record.get("badge", ""))
        return out

    def badge_words(self) -> dict[str, str]:
        """The word a caption states each badge that is not ✓ with, by panel letter (:meth:`caption`): ``caution``
        for !, ``outside`` for ✕ and ``validity`` for ?."""
        letters = self._letters()
        statuses = {str(letters[k]): str(p.record.get("status", "unknown")) for k, p in enumerate(self._panels)
                    if p is not None and letters[k] is not None}
        return {letter: _STATUS_WORD.get(statuses.get(letter, "unknown"), "validity") for letter in self.badges()}

    def caption(self, text: str) -> None:
        """The caption printed with the figure. :meth:`problems` checks that it states the badge of each panel whose
        badge is not ✓, in the words of the badge's status, where it describes that panel (between the panel's letter,
        ``(c)``, ``(b, c)`` or ``(b)–(d)``, and the next letter): ``caution`` for !, ``outside`` for ✕ and ``validity``
        for ? (a view without a validity statement)."""
        self.caption_text = " ".join(str(text).split())

    def reads(self) -> list[str]:
        """Every source the figure's plots read, sorted."""
        out: set[str] = set()
        for p in self._panels:
            if p is not None:
                out |= set(p.record.get("sources", ()))
        return sorted(out)

    def problems(self) -> list[str]:
        """What a printed figure may not have: overlapping texts (within a panel or across panels), a text outside the
        figure, type of a nominal size under :data:`SMALLEST_PT`, a badge that is not ✓ that the caption does not state
        (:meth:`caption`), and a value that the setup prints and that a view beside it computes with another value
        (a setup that shows ``M = 4`` beside a view of ``n_modes = 2``)."""
        from .testing import _renderer, _text_artists
        fig = self.figure
        r = _renderer(self._axes[0]) if self._axes else fig.canvas.get_renderer()  # type: ignore[attr-defined]
        letters = self._letters()
        items: list[tuple[str, Any, int, int]] = []
        out: list[str] = []
        for k, ax in enumerate(self._axes):
            name = f"({letters[k]})" if letters[k] else f"panel {k}"
            arts = _text_artists(ax, deep=True)
            cax = self._caxes[k]
            if cax is not None:
                arts += [(n, a, g + 10_000) for n, a, g in _text_artists(cax, deep=False)]
            for txt, art, g in arts:
                items.append((f"{name} {txt}", art, k, g))
                if hasattr(art, "get_fontsize") and float(art.get_fontsize()) < SMALLEST_PT - 1e-9:
                    out.append(f"{name}: {txt!r} is {float(art.get_fontsize()):.1f} pt, under {SMALLEST_PT:g} pt")
        fb = fig.bbox
        boxes = []
        for txt, art, k, g in items:
            b = art.get_window_extent(r)
            boxes.append(b)
            if b.x0 < fb.x0 - 0.5 or b.y0 < fb.y0 - 0.5 or b.x1 > fb.x1 + 0.5 or b.y1 > fb.y1 + 0.5:
                out.append(f"{txt!r} leaves the figure")
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                _, _, ki, gi = items[i]
                _, _, kj, gj = items[j]
                if ki == kj and (gi < 0 and gj == -gi or gj < 0 and gi == -gj):
                    continue                                      # a legend's frame and its own entries
                a, b = boxes[i], boxes[j]
                dx = min(a.x1, b.x1) - max(a.x0, b.x0)
                dy = min(a.y1, b.y1) - max(a.y0, b.y0)
                if dx > 0.5 and dy > 0.5:
                    out.append(f"{items[i][0]!r} overlaps {items[j][0]!r}")
        words = self.badge_words()
        for letter, badge in self.badges().items():
            word = words[letter]
            if not caption_states(self.caption_text, letter, word):
                out.append(f"({letter}): its badge is {badge!r} and the caption does not state it (the word "
                           f"{word!r} where the caption describes ({letter}))")
        out += self._disagreements()
        return out

    def diagnostics(self) -> list[str]:
        """What :meth:`problems` does not test and a reader of the printed figure may stumble on: a text that lies on
        the data of its axes (a drawn curve, a marker or a bar), a legend frame that covers data (also a band or a
        map), and, in a setup, a leader that runs through a label or starts on another element than its own. It
        reports and refuses nothing: :meth:`save` does not consult it. Each line names the panel, the text and what
        it lies on."""
        from .testing import _renderer
        fig = self.figure
        r = _renderer(self._axes[0]) if self._axes else fig.canvas.get_renderer()  # type: ignore[attr-defined]
        letters = self._letters()
        out: list[str] = []
        for k, ax in enumerate(self._axes):
            name = f"({letters[k]})" if letters[k] else f"panel {k}"
            stack = [ax]
            while stack:
                a = stack.pop()
                stack += list(getattr(a, "child_axes", ()))
                out += [f"{name}: {line}" for line in _axes_diagnostics(a, r)]
        return out

    def _disagreements(self) -> list[str]:
        """The values a setup prints that a view of the same figure computes with another value: a scenario's field
        that the view's parameter reads (its ``sources``), or an attribute of a drawn object that a view applying to
        that object reads, the view computed from its own parameters rather than from the object."""
        from .mechanisms.registry import _applies, get_view
        letters = self._letters()
        setups = [(str(letters[k]), p) for k, p in enumerate(self._panels) if p is not None and p.kind == "setup"]
        out = []
        for k, p in enumerate(self._panels):
            if p is None or p.kind != "view" or p.objects.get("obj") is not None:
                continue
            view = get_view(str(p.objects["view"]))
            reads = {prm.name: tuple(prm.sources) for prm in view.params}
            values = {src.rsplit(".", 1)[-1]: v for src, v in p.record.get("values", {}).items()}
            for at, s in setups:
                for src, shown in s.record.get("values", {}).items():
                    if s.record.get("scenario"):
                        names = [n for n, srcs in reads.items() if f"scenario:{src}" in srcs]
                    else:
                        cls, _, attr = src.partition(".")
                        o = s.objects.get(cls)
                        names = ([n for n, srcs in reads.items() if n == attr or attr in srcs]
                                 if o is not None and attr and _applies(view, o) else [])
                    for n in names:
                        if n in values and not _same_value(shown, values[n]):
                            out.append(f"({at}) prints {src.rsplit('.', 1)[-1]} = {shown!r} and ({letters[k]}) "
                                       f"computes with {n} = {values[n]!r}")
        return out

    def save(self, path: Union[str, Path], *, check: bool = True, dpi: int = 600) -> Path:
        """Write the figure (PDF, SVG or PNG by the suffix) without a date, so that the same figure gives the same
        bytes; with ``check``, refuse a figure that has :meth:`problems`. Returns the path."""
        path = Path(path)
        fig = self.figure
        if check:
            found = self.problems()
            if found:
                raise ValueError("the figure has problems:\n  " + "\n  ".join(found))
        fmt = path.suffix.lstrip(".").lower() or "pdf"
        meta: dict[str, Any] = {"pdf": {"CreationDate": None, "ModDate": None, "Producer": None,
                                        "Creator": "ultrafastq.viz"},
                                "svg": {"Date": None, "Creator": "ultrafastq.viz"},
                                "png": {"Software": "ultrafastq.viz"}}.get(fmt, {})
        path.parent.mkdir(parents=True, exist_ok=True)
        kw: dict[str, Any] = {"format": fmt, "metadata": meta, "facecolor": fig.get_facecolor()}
        if fmt == "png":
            kw["dpi"] = dpi
        if fmt == "svg":
            import matplotlib as mpl
            with mpl.rc_context({"svg.hashsalt": "ultrafastq"}):
                fig.savefig(path, **kw)
        else:
            fig.savefig(path, **kw)
        return path


#: the word a caption states a badge with, by the status of the view's validity
_STATUS_WORD = {"edge": "caution", "outside": "outside", "unknown": "validity"}
_PANEL_REF = re.compile(r"(?<![\w)])\(([a-z](?:\s*[,–-]\s*[a-z])*)\)")


def _ref_letters(group: str) -> set[str]:
    out: set[str] = set()
    for part in re.split(r"\s*,\s*", group):
        ends = re.split(r"\s*[–-]\s*", part)
        if len(ends) == 2:
            out |= {chr(c) for c in range(ord(ends[0]), ord(ends[1]) + 1)}
        else:
            out.add(part)
    return out


def caption_states(caption: str, letter: str, word: str) -> bool:
    """Whether ``caption`` holds ``word`` (case aside) where it describes panel ``letter``: between a reference to the
    panel (``(c)``, ``(b, c)``, ``(b–d)``, ``(b)–(d)``, ``(b) and (c)``) and the next reference to a panel."""
    refs = list(_PANEL_REF.finditer(caption))
    i = 0
    while i < len(refs):
        start, letters, end = refs[i].start(), _ref_letters(refs[i].group(1)), refs[i].end()
        while i + 1 < len(refs) and re.fullmatch(r"\s*(?:–|-|to|and|,)\s*", caption[end:refs[i + 1].start()]):
            sep = caption[end:refs[i + 1].start()].strip()
            nxt = _ref_letters(refs[i + 1].group(1))
            if sep in ("–", "-", "to"):
                letters |= {chr(c) for c in range(ord(max(letters)), ord(min(nxt)) + 1)}
            letters |= nxt
            i += 1
            end = refs[i].end()
        stop = refs[i + 1].start() if i + 1 < len(refs) else len(caption)
        if letter in letters and word.lower() in caption[start:stop].lower():
            return True
        i += 1
    return False


def _same_value(a: Any, b: Any) -> bool:
    try:
        x, y = float(a), float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)
    return bool(np.isclose(x, y, rtol=1e-6, atol=0.0))


def _by_id(panels: Sequence[Any], pid: str) -> Any:
    for p in panels:
        if getattr(p, "id", None) == pid:
            return p
    raise KeyError(f"no panel {pid!r}; the panels are {', '.join(repr(getattr(p, 'id', '?')) for p in panels)}")


def _wrap_title(title: str, avail_in: float, size: float, renderer: Any, dpi: float, th: "Theme") -> str:
    """The title, wrapped at a space onto a second line when it is wider than ``avail_in`` inches."""
    from matplotlib.font_manager import FontProperties
    prop = FontProperties(family=list(th.fonts), size=size)

    def width(s: str) -> float:
        w, _, _ = renderer.get_text_width_height_descent(s, prop, ismath=False)
        return float(w) / dpi

    if width(title) <= avail_in or " " not in title:
        return title
    words = title.split(" ")
    best = title
    for cut in range(len(words) - 1, 0, -1):
        first = " ".join(words[:cut])
        if width(first) <= avail_in:
            best = first + "\n" + " ".join(words[cut:])
            break
    return best


def paper_figure(ratios: Optional[Sequence[float]] = None, *, rows: Optional[Sequence[Sequence[float]]] = None,
                 width: Union[str, float] = "full", height: float = 2.3, heights: Optional[Sequence[float]] = None,
                 theme: str = "paper") -> PaperFigure:
    """A figure for print (:class:`PaperFigure`): one row of panels with width ``ratios``, or several ``rows`` of
    them; ``width`` ``"full"`` (7.0 in) or ``"column"`` (3.4 in) or inches, ``height`` in inches."""
    if (ratios is None) == (rows is None):
        raise ValueError("give the width ratios of one row (ratios=) or of several (rows=)")
    return PaperFigure([tuple(ratios)] if ratios is not None else rows, width=width,  # type: ignore[list-item]
                       height=height, heights=heights, theme=theme)
