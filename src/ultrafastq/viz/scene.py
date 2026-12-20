# SPDX-License-Identifier: MIT
"""The scene model: what a figure says, kept apart from how it is drawn.

A :class:`Scene` is plain, frozen data: elements (placed glyphs with their labels and insets), the beams between their
ports, a layout and a one-sentence description. Every number a scene prints is a :class:`Label` that keeps the value,
its unit, its source (the attribute it was read from, or the library call that computed it) and its provenance. Tests
read scenes directly, and ``Scene.from_dict(json.loads(json.dumps(scene.to_dict())))`` gives the same scene back,
arrays included.

A scene may also carry, each with a default: a label's footnote number (``Label.note``) and the
scene's ``footnotes``; badges (a word shown with a glyph, ``role="badge"``); an element's ``look`` (``"not_modelled"``:
drawn grey and marked, for what the library does not model; ``"placeholder"``: a part a scenario leaves unstated) and
its extra ``ports`` (a pair source's second output, the signal output of a detector); and :class:`Group`, a frame drawn
around elements (a cavity's mirrors around what it holds, a composite medium's members).

The computed panels of the mechanism views are :class:`Plot` (its :class:`Series` of data, its
:class:`Axis` pair and its :class:`Mark` values), :class:`LevelScheme` (:class:`EnergyLevel` and :class:`Transition`),
:class:`Graph` (:class:`Node` and :class:`Edge`), the validity a view states (:class:`Validity` and its
:class:`Check` values) and :class:`MechanismScene`, the scene of a view: its panels, every input with its provenance,
its validity, its equations and its caption (the library functions it computes with). Every series and mark names
the call that computed it.

The scenes of results and explanations are :class:`ResultScene` (a result's panels under the strip of the
setup that made it, with the validity its producer states), :class:`Card` (a panel that states instead of drawing:
the values a scenario leaves unstated, an observable outlined with its call and cost, a refusal, what the library
does not model yet), :class:`ElementKey` and :class:`ExplainScene` (setup, mechanism and observable, one colour per
element across them: a series or a mark that depicts or derives from an element carries its id in ``element``) and
:class:`FrameSet` (the frames of an animation, one mechanism scene each). A validity may name its badge's ``word``
("certified at 95 %", "assumed") where the statement has its own.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal, Mapping, Optional, Union, get_args

import numpy as np

__all__ = ["Provenance", "Carries", "Layout", "Label", "Port", "Inset", "Element", "Beam", "Scene", "Group",
           "PROVENANCES", "CARRIES", "LAYOUTS", "LOOKS",
           "Series", "Mark", "Axis", "Plot", "EnergyLevel", "Transition", "LevelScheme", "Node", "Edge", "Graph", "Check",
           "Validity", "MechanismScene", "SERIES_KINDS", "SERIES_DATA", "MARK_KINDS", "TRANSITION_KINDS", "STATUSES",
           "worst_status", "check_status", "looks_computed",
           "Card", "ElementKey", "ResultScene", "ExplainScene", "FrameSet", "CARD_KINDS", "EXPLAIN_MODES",
           "MAX_FRAMES"]

Provenance = Literal["set", "default", "stated", "assumed", "unstated", "computed", "derived"]
Carries = Literal["driver", "field2", "harmonic", "electron", "quantum", "signal"]
Layout = Literal["beamline", "grid", "card", "free", "mechanism", "result", "explain"]
LabelRole = Literal["name", "param", "note", "beam", "badge"]
InsetKind = Literal["line", "bars", "ellipse", "image"]
Look = Literal["normal", "not_modelled", "placeholder"]
GroupKind = Literal["cavity", "container"]

PROVENANCES: tuple[str, ...] = get_args(Provenance)
CARRIES: tuple[str, ...] = get_args(Carries)
LAYOUTS: tuple[str, ...] = get_args(Layout)
LABEL_ROLES: tuple[str, ...] = get_args(LabelRole)
INSET_KINDS: tuple[str, ...] = get_args(InsetKind)
LOOKS: tuple[str, ...] = get_args(Look)
GROUP_KINDS: tuple[str, ...] = get_args(GroupKind)

_ATTR_SOURCE = re.compile(r"^[A-Za-z_]\w*(\.[A-Za-z_]\w*)+$")


def _plain(v: Any) -> Any:
    """A parameter or label value as plain data: numpy scalars to Python scalars, lists to tuples."""
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, (list, tuple)):
        return tuple(_plain(x) for x in v)
    return v


@dataclass(frozen=True)
class Label:
    """A printed text that keeps what it shows.

    ``text`` is what is printed ("Ip = 15.76 eV"); ``value`` the value shown, in the display unit; ``unit`` that unit;
    ``source`` the attribute (``"GasJet.Ip"``) or, for computed values, the call; ``provenance`` where the value comes
    from; ``anchor`` the id of the element it belongs to; ``role`` whether it names the element, shows a parameter, is
    a note, labels a beam, or is a badge (a word shown with the glyph); ``note`` the number of its footnote in
    ``Scene.footnotes`` (1 for the first), if it has one."""

    text: str
    value: Union[float, str, tuple[float, ...], None]
    unit: Optional[str]
    source: Optional[str]
    provenance: Provenance
    anchor: str
    role: LabelRole = "param"
    note: Optional[int] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _plain(self.value))


@dataclass(frozen=True)
class Port:
    """A beam port of a glyph: its name, its position in glyph coordinates (the glyph's box centred at the origin, at
    size 1) and the direction of the beam there, in degrees (0 = +x)."""

    name: str
    at: tuple[float, float]
    angle: float


def _arrays_equal(a: Mapping[str, np.ndarray], b: Mapping[str, np.ndarray]) -> bool:
    if set(a) != set(b):
        return False
    for k in a:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        if x.dtype != y.dtype or x.shape != y.shape or not np.array_equal(x, y, equal_nan=x.dtype.kind in "fc"):
            return False
    return True


@dataclass(frozen=True, eq=False)
class Inset:
    """A small computed plot attached to an element.

    ``data`` holds the arrays: ``x`` and ``y`` (``line``, ``bars``); ``centre``, ``width``, ``height`` and ``angle``
    (``ellipse``, the full axes and the angle in degrees; ``center``, the earlier key, is read too); ``z`` with ``x``
    and ``y`` (``image``). ``references`` are comparison curves, each in its own dash and each an array of shape
    (2, n): its x and y rows. A secondary top axis has its label in ``top_label`` and its ticks in
    ``data["top_x"]`` (positions on the x axis) and ``data["top_text"]``. ``source`` names the library call that
    computed the data; ``role`` the colour role of the curve; ``xlim`` and ``ylim`` the drawn ranges;
    ``aspect="equal"`` draws x and y to the same scale (a rosette, a phase-space curve); ``marks`` are points marked
    with open circles (an SSH chain's edge states), each an array of shape (2, n). Curves hold at most 400 points: an
    adapter decimates, never the renderer, so that a test sees what is drawn."""

    kind: InsetKind
    data: Mapping[str, np.ndarray]
    xlabel: str
    ylabel: str
    source: str
    xscale: Literal["linear", "log"] = "linear"
    yscale: Literal["linear", "log"] = "linear"
    references: Mapping[str, np.ndarray] = field(default_factory=dict)
    top_label: Optional[str] = None
    role: Optional[str] = None
    xlim: Optional[tuple[float, float]] = None
    ylim: Optional[tuple[float, float]] = None
    aspect: Optional[Literal["equal"]] = None
    marks: Mapping[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "data", {k: np.asarray(v) for k, v in self.data.items()})
        object.__setattr__(self, "references", {k: np.asarray(v) for k, v in self.references.items()})
        object.__setattr__(self, "marks", {k: np.asarray(v) for k, v in self.marks.items()})
        for name in ("xlim", "ylim"):
            lim = getattr(self, name)
            if lim is not None:
                object.__setattr__(self, name, (float(lim[0]), float(lim[1])))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Inset):
            return NotImplemented
        return (self.kind, self.xlabel, self.ylabel, self.source, self.xscale, self.yscale, self.top_label,
                self.role, self.xlim, self.ylim, self.aspect) == \
            (other.kind, other.xlabel, other.ylabel, other.source, other.xscale, other.yscale, other.top_label,
             other.role, other.xlim, other.ylim, other.aspect) \
            and _arrays_equal(self.data, other.data) and _arrays_equal(self.references, other.references) \
            and _arrays_equal(self.marks, other.marks)

    __hash__ = None  # type: ignore[assignment]


@dataclass(frozen=True)
class Element:
    """A glyph placed in a scene, with its drawn parameters, labels and inset.

    ``params`` holds drawn parameters only (the cycles shown in a pulse, a film's drawn thickness), never a physical
    value. ``at`` is set by the layout, in scene units; ``mirror`` reflects the glyph across its own x axis (a beam
    splitter whose reflected port points down). ``look`` is ``"not_modelled"`` for what the library does not model
    (drawn grey and marked °) and ``"placeholder"`` for a part left unstated (a dashed grey box with "?"). ``ports``
    adds ports to the glyph's own, or moves them (glyph coordinates, as :class:`Port`)."""

    id: str
    glyph: str
    params: Mapping[str, Any] = field(default_factory=dict)
    labels: tuple[Label, ...] = ()
    inset: Optional[Inset] = None
    at: Optional[tuple[float, float]] = None
    angle: float = 0.0
    size: float = 1.0
    mirror: bool = False
    look: Look = "normal"
    ports: Mapping[str, Port] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "params", {k: _plain(v) for k, v in dict(self.params).items()})
        object.__setattr__(self, "labels", tuple(self.labels))
        object.__setattr__(self, "ports", {k: (v if isinstance(v, Port) else Port(k, (float(v[0][0]), float(v[0][1])),
                                                                                    float(v[1])))
                                           for k, v in dict(self.ports).items()})
        if self.at is not None:
            object.__setattr__(self, "at", (float(self.at[0]), float(self.at[1])))

    __hash__ = None  # type: ignore[assignment]


@dataclass(frozen=True)
class Beam:
    """A beam from a port of one element to a port of another: ``(element id, port name)`` each, and what it carries."""

    src: tuple[str, str]
    dst: tuple[str, str]
    carries: Carries
    label: Optional[Label] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "src", (str(self.src[0]), str(self.src[1])))
        object.__setattr__(self, "dst", (str(self.dst[0]), str(self.dst[1])))


@dataclass(frozen=True)
class Group:
    """A frame drawn around elements: ``"cavity"`` (a cavity's mirrors around what it holds) or ``"container"`` (a
    composite medium's members), with an optional label."""

    id: str
    members: tuple[str, ...]
    kind: GroupKind = "container"
    label: Optional[Label] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "members", tuple(str(m) for m in self.members))


@dataclass(frozen=True)
class Scene:
    """What a figure says: elements, beams, a layout, a title and a one-sentence description (the alt text in the
    docs, the accessible name in a notebook). A ``grid`` scene holds ``panels``, each a scene with its own layout,
    in ``ncols`` columns. ``footnotes`` are the numbered notes listed under the drawing (labels point at them with
    ``Label.note``); ``groups`` frame elements; ``legend`` lists under the drawing the beam roles it draws (each with
    a sample of its line) and lines of text (the not-modelled mark, a caption)."""

    elements: tuple[Element, ...]
    beams: tuple[Beam, ...] = ()
    layout: Layout = "beamline"
    title: Optional[str] = None
    description: str = ""
    panels: tuple["Scene", ...] = ()
    ncols: int = 3
    footnotes: tuple[str, ...] = ()
    groups: tuple[Group, ...] = ()
    legend: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "elements", tuple(self.elements))
        object.__setattr__(self, "beams", tuple(self.beams))
        object.__setattr__(self, "panels", tuple(self.panels))
        object.__setattr__(self, "footnotes", tuple(str(f) for f in self.footnotes))
        object.__setattr__(self, "groups", tuple(self.groups))
        object.__setattr__(self, "legend", tuple(str(x) for x in self.legend))

    __hash__ = None  # type: ignore[assignment]

    # -- queries ------------------------------------------------------------------------------------------------------

    def find(self, element_id: str) -> Element:
        """The element of id ``element_id`` (``KeyError`` if there is none)."""
        for e in self.elements:
            if e.id == element_id:
                return e
        raise KeyError(f"no element {element_id!r} in the scene; its elements are "
                       f"{', '.join(repr(e.id) for e in self.elements) or 'none'}")

    def labels(self) -> tuple[Label, ...]:
        """Every label of the scene: the elements' labels in element order, then the beams' and the groups'
        labels."""
        out = [lab for e in self.elements for lab in e.labels]
        out += [b.label for b in self.beams if b.label is not None]
        out += [g.label for g in self.groups if g.label is not None]
        return tuple(out)

    def placed(self) -> bool:
        """Whether every element has a position."""
        return all(e.at is not None for e in self.elements)

    def with_elements(self, elements: tuple[Element, ...]) -> "Scene":
        return replace(self, elements=tuple(elements))

    # -- validation ---------------------------------------------------------------------------------------------------

    def validate(self) -> None:
        """Check the rules of a scene; raise ``ValueError`` naming the first that is broken.

        Element ids are unique; every glyph is registered; every beam names existing elements and ports; every
        label's anchor exists; computed labels and every inset carry a source; set and default labels name their
        attribute in ``source``; the description is not empty; a stated, assumed, derived or unstated
        parameter names its field in ``source`` (``"driver.cep"``); a label's footnote exists; a look is known; a
        group frames existing elements."""
        from .glyphs import glyph_names, ports_of
        if not self.description.strip():
            raise ValueError("the scene has no description: give it one sentence (the alt text of the figure)")
        if self.layout not in LAYOUTS:
            raise ValueError(f"unknown layout {self.layout!r}; choose from {', '.join(LAYOUTS)}")
        if self.layout == "mechanism" and not isinstance(self, MechanismScene):
            raise ValueError("the mechanism layout is the layout of a MechanismScene")
        if self.layout == "result" and not isinstance(self, ResultScene):
            raise ValueError("the result layout is the layout of a ResultScene")
        if self.layout == "explain" and not isinstance(self, ExplainScene):
            raise ValueError("the explain layout is the layout of an ExplainScene")
        if self.layout == "grid":
            if self.elements:
                raise ValueError("a grid scene holds panels, not elements")
            if not self.panels:
                raise ValueError("a grid scene needs at least one panel")
            for i, p in enumerate(self.panels):
                try:
                    p.validate()
                except ValueError as exc:
                    raise ValueError(f"panel {i}: {exc}") from None
            return
        ids: set[str] = set()
        registered = set(glyph_names())
        for e in self.elements:
            if e.id in ids:
                raise ValueError(f"element ids must be unique: {e.id!r} appears twice")
            ids.add(e.id)
            if e.glyph not in registered:
                raise ValueError(f"element {e.id!r}: glyph {e.glyph!r} is not registered (viz.list_glyphs())")
            if e.look not in LOOKS:
                raise ValueError(f"element {e.id!r}: unknown look {e.look!r}; choose from {', '.join(LOOKS)}")
        for b in self.beams:
            if b.carries not in CARRIES:
                raise ValueError(f"beam {b.src} -> {b.dst}: it carries {b.carries!r}, not one of {', '.join(CARRIES)}")
            for end, (eid, port) in (("source", b.src), ("destination", b.dst)):
                if eid not in ids:
                    raise ValueError(f"beam {b.src} -> {b.dst}: its {end} element {eid!r} does not exist")
                el = self.find(eid)
                ports = ports_of(el)
                if port not in ports:
                    raise ValueError(f"beam {b.src} -> {b.dst}: glyph {el.glyph!r} of element {eid!r} has no port "
                                     f"{port!r}; its ports are {', '.join(ports) or 'none'}")
        for g in self.groups:
            missing = [m for m in g.members if m not in ids]
            if missing or not g.members:
                raise ValueError(f"group {g.id!r}: it frames {', '.join(missing) or 'nothing'}, not elements of the "
                                 f"scene")
            if g.kind not in GROUP_KINDS:
                raise ValueError(f"group {g.id!r}: unknown kind {g.kind!r}")
        for lab in self.labels():
            if lab.anchor not in ids:
                raise ValueError(f"label {lab.text!r}: its anchor {lab.anchor!r} is not an element of the scene")
            if lab.provenance not in PROVENANCES:
                raise ValueError(f"label {lab.text!r}: unknown provenance {lab.provenance!r}")
            if lab.role not in LABEL_ROLES:
                raise ValueError(f"label {lab.text!r}: unknown role {lab.role!r}")
            if lab.provenance == "computed" and not lab.source:
                raise ValueError(f"label {lab.text!r}: a computed value must name the call that computed it in source")
            if lab.provenance in ("set", "default") and not (lab.source and _ATTR_SOURCE.match(lab.source)):
                raise ValueError(f"label {lab.text!r}: a {lab.provenance} value must name its attribute in source "
                                 f"(\"Class.attr\"), not {lab.source!r}")
            if lab.role == "param" and lab.provenance in ("stated", "assumed", "derived", "unstated") \
                    and not (lab.source and _ATTR_SOURCE.match(lab.source)):
                raise ValueError(f"label {lab.text!r}: a {lab.provenance} value must name its field in source "
                                 f"(\"driver.cep\"), not {lab.source!r}")
            if lab.note is not None and not 1 <= lab.note <= len(self.footnotes):
                raise ValueError(f"label {lab.text!r}: its footnote {lab.note} is not one of the scene's "
                                 f"{len(self.footnotes)} footnotes")
        for e in self.elements:
            if e.inset is not None:
                if not e.inset.source:
                    raise ValueError(f"element {e.id!r}: its inset must name the call that computed it in source")
                if e.inset.kind not in INSET_KINDS:
                    raise ValueError(f"element {e.id!r}: unknown inset kind {e.inset.kind!r}")

    # -- JSON ---------------------------------------------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Plain data for JSON: arrays as ``{"dtype", "shape", "data"}``."""
        return _scene_to_dict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Scene":
        """The scene of :meth:`to_dict` (a :class:`MechanismScene`, :class:`ResultScene` or :class:`ExplainScene` for
        the dictionary of one)."""
        kind = d.get("kind")
        if kind == "mechanism":
            return _mechanism_from_dict(d)
        if kind == "result":
            return _result_from_dict(d)
        if kind == "explain":
            return _explain_from_dict(d)
        return _scene_from_dict(d)


# ---------------------------------------------------------------------------------------------------------------------
# computed panels, validity and the mechanism scene
# ---------------------------------------------------------------------------------------------------------------------

SeriesKind = Literal["line", "scatter", "bars", "image", "contour", "fill", "segments", "arrows"]
ColourMap = Literal["sequential", "diverging", "cyclic"]
Norm = Literal["linear", "log", "symmetric"]
LineStyle = Literal["solid", "dashed", "dotted"]
Weight = Literal["fine", "thin", "beam"]
MarkKind = Literal["vline", "hline", "point", "span", "arrow", "text"]
TransitionKind = Literal["absorb", "emit", "decay", "pump", "dephase", "couple", "tunnel"]
GraphLayout = Literal["layered", "circular", "grid", "given"]
Status = Literal["inside", "edge", "outside", "unknown"]

SERIES_KINDS: tuple[str, ...] = get_args(SeriesKind)
COLOUR_MAPS: tuple[str, ...] = get_args(ColourMap)
NORMS: tuple[str, ...] = get_args(Norm)
LINE_STYLES: tuple[str, ...] = get_args(LineStyle)
WEIGHTS: tuple[str, ...] = get_args(Weight)
MARK_KINDS: tuple[str, ...] = get_args(MarkKind)
TRANSITION_KINDS: tuple[str, ...] = get_args(TransitionKind)
GRAPH_LAYOUTS: tuple[str, ...] = get_args(GraphLayout)
#: the statuses of a check, from the best to the worst
STATUSES: tuple[str, ...] = ("inside", "unknown", "edge", "outside")

#: the arrays each kind of series needs (a series may hold more: ``"c"``, the colour values of a scatter or of
#: segments; ``"width"``, the widths of bars; ``"levels"``, the levels of a contour)
SERIES_DATA: Mapping[str, tuple[str, ...]] = {
    "line": ("x", "y"), "scatter": ("x", "y"), "bars": ("x", "y"), "image": ("x", "y", "z"),
    "contour": ("x", "y", "z"), "fill": ("x", "lower", "upper"), "segments": ("x0", "y0", "x1", "y1"),
    "arrows": ("x", "y", "u", "v")}
#: the number of coordinates a mark's ``at`` holds
MARK_COORDS: Mapping[str, int] = {"vline": 1, "hline": 1, "point": 2, "span": 2, "arrow": 4, "text": 2}


def looks_computed(lab: "Label") -> bool:
    """Whether a label prints in the computed look (italic): a value a library call computed. A closed form or a
    reference the figure draws for comparison (its source "closed form: ...") prints upright, as a stated value does."""
    return lab.provenance == "computed" and not str(lab.source or "").startswith("closed form")


def worst_status(statuses: Any) -> str:
    """The worst of some statuses (``inside`` < ``unknown`` < ``edge`` < ``outside``); ``inside`` for none."""
    worst = 0
    for s in statuses:
        worst = max(worst, STATUSES.index(s))
    return STATUSES[worst]


def _arrays(d: Mapping[str, Any]) -> dict[str, np.ndarray]:
    return {str(k): np.asarray(v) for k, v in dict(d).items()}


@dataclass(frozen=True, eq=False)
class Series:
    """Computed data drawn in a plot: ``kind`` says how (:data:`SERIES_DATA` lists the arrays each kind needs: an
    image's ``z`` has one row per ``y`` and one column per ``x``), ``role`` its colour token, ``source`` the library
    call that computed it, ``label`` its legend entry (with its provenance), ``cmap`` and ``norm`` the colour map of
    an image, a contour or coloured points (``diverging`` with the ``symmetric`` norm for signed quantities),
    ``style`` and ``weight`` its line (a reference curve is dashed; many sampled curves are fine). ``element`` is the id of the setup element it depicts or derives from (the driver's intensity law, its cutoff marks): an
    explanation draws it in that element's colour in every panel."""

    kind: SeriesKind
    data: Mapping[str, np.ndarray]
    role: str
    source: str
    label: Optional[Label] = None
    cmap: Optional[ColourMap] = None
    norm: Norm = "linear"
    style: LineStyle = "solid"
    weight: Weight = "thin"
    element: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "data", _arrays(self.data))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Series):
            return NotImplemented
        return (self.kind, self.role, self.source, self.label, self.cmap, self.norm, self.style, self.weight,
                self.element) == \
            (other.kind, other.role, other.source, other.label, other.cmap, other.norm, other.style, other.weight,
             other.element) \
            and _arrays_equal(self.data, other.data)

    __hash__ = None  # type: ignore[assignment]


@dataclass(frozen=True)
class Mark:
    """A drawn value: a line at a value (``vline``, ``hline``: ``at = (v,)``), a ``point`` (x, y), a ``span`` (x0, x1),
    an ``arrow`` (x0, y0, x1, y1) or a ``text`` at (x, y). Its label prints the value with its provenance (``computed``,
    with the call that computed it, for a cutoff, a gap or a coherence length). ``element`` is the id of the setup
    element it derives from, as for a series."""

    kind: MarkKind
    at: tuple[float, ...]
    label: Label
    role: str = "ink"
    style: LineStyle = "dashed"
    element: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "at", tuple(float(v) for v in self.at))


@dataclass(frozen=True)
class Axis:
    """An axis: its label, its unit, linear or log, its limits (from the data or the object's scales) and named
    ticks (``((position, "Γ"), ...)``: high-symmetry points, harmonic orders)."""

    label: str
    unit: Optional[str] = None
    scale: Literal["linear", "log"] = "linear"
    limits: Optional[tuple[float, float]] = None
    ticks: tuple[tuple[float, str], ...] = ()

    def __post_init__(self) -> None:
        if self.limits is not None:
            object.__setattr__(self, "limits", (float(self.limits[0]), float(self.limits[1])))
        object.__setattr__(self, "ticks", tuple((float(p), str(t)) for p, t in self.ticks))

    @property
    def text(self) -> str:
        """The label as printed: "energy (eV)"."""
        return f"{self.label} ({self.unit})" if self.unit else self.label


@dataclass(frozen=True)
class Plot:
    """A computed panel: series on an axis pair, with marks; ``aspect="equal"`` draws x and y to the same scale (a phase
    space, a Brillouin zone); ``colorbar`` labels the colour bar of its image or contour; ``span`` is the number of
    columns of the figure it takes; ``height``, the height of its axes in inches at the notebook theme's type size,
    where the panel's content fixes it (a few rows of values) rather than its width."""

    id: str
    series: tuple[Series, ...]
    x: Axis
    y: Axis
    marks: tuple[Mark, ...] = ()
    aspect: Literal["auto", "equal"] = "auto"
    projection: Literal["cartesian", "polar"] = "cartesian"
    title: Optional[str] = None
    colorbar: Optional[str] = None
    span: int = 1
    legend: bool = True
    height: Optional[float] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "series", tuple(self.series))
        object.__setattr__(self, "marks", tuple(self.marks))
        if self.height is not None:
            object.__setattr__(self, "height", float(self.height))

    __hash__ = None  # type: ignore[assignment]


@dataclass(frozen=True)
class EnergyLevel:
    """A level of a scheme: its energy in the scheme's display unit, its label, its degeneracy and its column
    (side-by-side groups: holes and channels, the arms of a Λ scheme)."""

    id: str
    energy: float
    label: Label
    degeneracy: int = 1
    column: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "energy", float(self.energy))


@dataclass(frozen=True)
class Transition:
    """A transition between two levels: ``absorb`` (a solid arrow in the photon's role colour), ``emit`` (a wavy
    arrow), ``decay`` and ``pump`` (dashed), ``dephase`` (a dotted loop on its level), ``couple`` (a solid two-way
    line), ``tunnel`` (a dotted arrow); ``weight`` (an oscillator strength, a rate, a coupling) sets its drawn
    width; ``role`` the colour token (by default the kind's)."""

    src: str
    dst: str
    kind: TransitionKind
    label: Optional[Label] = None
    weight: Optional[float] = None
    role: Optional[str] = None


@dataclass(frozen=True)
class LevelScheme:
    """Levels and the transitions between them, on an energy axis; ``continuum`` shades the energies above a
    threshold; ``columns`` names the columns."""

    id: str
    levels: tuple[EnergyLevel, ...]
    transitions: tuple[Transition, ...]
    energy: Axis
    title: Optional[str] = None
    continuum: Optional[float] = None
    columns: tuple[str, ...] = ()
    span: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "levels", tuple(self.levels))
        object.__setattr__(self, "transitions", tuple(self.transitions))
        object.__setattr__(self, "columns", tuple(str(c) for c in self.columns))


@dataclass(frozen=True)
class Node:
    """A node of a graph: its label, its kind, an optional value (drawn as its size) and its colour token."""

    id: str
    label: Label
    kind: str
    value: Optional[float] = None
    role: str = "ink"


@dataclass(frozen=True)
class Edge:
    """An edge of a graph: its kind, an optional weight (drawn as its width), label, colour token and line style,
    and whether it is directed (an arrow)."""

    src: str
    dst: str
    kind: str
    weight: Optional[float] = None
    label: Optional[Label] = None
    role: str = "quiet"
    style: LineStyle = "solid"
    directed: bool = False


@dataclass(frozen=True)
class Graph:
    """Nodes and edges, laid out by the visual layer: ``layered`` (a longest-path layering of a directed acyclic
    graph), ``circular`` (a comb), ``grid`` or ``given`` (``positions``, a lattice). A layered graph's layers run
    left to right (``flow="right"``) or top to bottom (``flow="down"``: each node's label beside it, for a narrow
    panel)."""

    id: str
    nodes: tuple[Node, ...]
    edges: tuple[Edge, ...]
    layout: GraphLayout = "layered"
    positions: Optional[Mapping[str, tuple[float, float]]] = None
    title: Optional[str] = None
    span: int = 1
    flow: Literal["right", "down"] = "right"

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "edges", tuple(self.edges))
        if self.positions is not None:
            object.__setattr__(self, "positions", {str(k): (float(v[0]), float(v[1]))
                                                   for k, v in dict(self.positions).items()})

    __hash__ = None  # type: ignore[assignment]


@dataclass(frozen=True)
class Check:
    """One check of a view's validity: a value against its regime and the status that follows (inside; ``edge``:
    within 10 % of a finite, non-zero bound; outside; unknown: no regime is known), with the source of the regime or
    of the verdict (``capability:<engine>``, a lower-layer function, a model statement). A verdict given as a word
    (``average_validity``'s "bright limit") has no regime and carries its status."""

    name: str
    value: Union[float, str, None]
    regime: Optional[tuple[float, float]]
    status: Status
    source: str
    unit: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", _plain(self.value))
        if self.regime is not None:
            object.__setattr__(self, "regime", (float(self.regime[0]), float(self.regime[1])))


@dataclass(frozen=True)
class Validity:
    """The model a view draws and its checks; ``status`` is the worst of the checks (a view without checks states its
    status with its model: ``inside`` for an exact result). ``word`` is the badge's word where the statement has its own
    ("certified at 95 %", "assumed", "no validity statement"); without it the badge says the status's word (valid,
    caution, outside validity, validity unknown)."""

    model: str
    checks: tuple[Check, ...] = ()
    status: Status = "inside"
    word: Optional[str] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "checks", tuple(self.checks))


CardKind = Literal["needs", "outline", "refused", "not_implemented", "statement"]
#: the kinds of a card: the values a scenario leaves unstated, an observable outlined (what the library gives in
#: closed form, and the call that computes it with its cost), a computation the library refuses, what it does not
#: model yet, and what an object states in words (a report's reasons, its note)
CARD_KINDS: tuple[str, ...] = get_args(CardKind)


@dataclass(frozen=True)
class Card:
    """A panel that states instead of drawing: ``needs`` lists the values a scenario leaves unstated, each a line naming
    its field and how to set it (drawn as the dashed "?" card of a setup); ``outline`` draws an observable's ``axis`` with
    the ``marks`` the library gives in closed form (a cutoff, the allowed orders) and lines naming the call that
    computes it and its measured cost; ``refused`` gives the library's reason for refusing; ``not_implemented`` says
    what the library does not model yet; ``statement`` gives what an object states in words (a report's reasons). Its
    ``title`` is the panel's title; ``id`` and ``span`` as for a plot."""

    kind: CardKind
    title: str
    lines: tuple[Label, ...]
    marks: tuple[Mark, ...] = ()
    axis: Optional[Axis] = None
    id: str = "card"
    span: int = 1

    def __post_init__(self) -> None:
        object.__setattr__(self, "lines", tuple(self.lines))
        object.__setattr__(self, "marks", tuple(self.marks))


MechanismPanel = Union[Plot, LevelScheme, Graph, Card, Scene]


def _panel_of(scene: Any, panel_id: str) -> Any:
    for p in scene.panels:
        if getattr(p, "id", None) == panel_id:
            return p
    raise KeyError(f"no panel {panel_id!r} in the scene; its panels are "
                   f"{', '.join(repr(getattr(p, 'id', '?')) for p in scene.panels) or 'none'}")


def _panel_labels(panels: Any) -> list[Label]:
    out: list[Label] = []
    for p in panels:
        if isinstance(p, Plot):
            out += [s.label for s in p.series if s.label is not None]
            out += [m.label for m in p.marks]
        elif isinstance(p, LevelScheme):
            out += [lev.label for lev in p.levels]
            out += [t.label for t in p.transitions if t.label is not None]
        elif isinstance(p, Graph):
            out += [n.label for n in p.nodes]
            out += [e.label for e in p.edges if e.label is not None]
        elif isinstance(p, Card):
            out += list(p.lines)
            out += [m.label for m in p.marks]
    return out


def _validate_panels(view: str, panels: Any) -> None:
    """Every panel of a mechanism or result scene: unique ids, and each panel's own rules."""
    ids: set[str] = set()
    for i, p in enumerate(panels):
        pid = getattr(p, "id", f"panel{i}")
        if isinstance(p, (Plot, LevelScheme, Graph, Card)):
            if pid in ids:
                raise ValueError(f"view {view!r}: panel ids must be unique: {pid!r} appears twice")
            ids.add(pid)
        if isinstance(p, Plot):
            _validate_plot(view, p)
        elif isinstance(p, LevelScheme):
            _validate_scheme(view, p)
        elif isinstance(p, Graph):
            _validate_graph(view, p)
        elif isinstance(p, Card):
            _validate_card(view, p)
        elif isinstance(p, Scene):
            try:
                p.validate()
            except ValueError as exc:
                raise ValueError(f"view {view!r}, panel {i}: {exc}") from None
        else:
            raise ValueError(f"view {view!r}: panel {i} is a {type(p).__name__}, not a Plot, LevelScheme, Graph, Card "
                             f"or Scene")


@dataclass(frozen=True)
class MechanismScene(Scene):
    """The scene of a mechanism view: its panels (plots, level schemes, graphs, or scenes such as a card), every
    input with its provenance (``parameters``: set, default, stated, assumed, derived, or computed with the call), the
    validity it states, its equations (printed with ``show_equations=True``) and its caption, the library functions
    it computes with."""

    elements: tuple[Element, ...] = ()
    layout: Layout = "mechanism"
    panels: tuple[MechanismPanel, ...] = ()  # type: ignore[assignment]
    ncols: int = 2
    view: str = ""
    parameters: tuple[Label, ...] = ()
    validity: Optional[Validity] = None
    equations: tuple[str, ...] = ()
    caption: str = ""

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "parameters", tuple(self.parameters))
        object.__setattr__(self, "equations", tuple(str(e) for e in self.equations))

    __hash__ = None

    def panel(self, panel_id: str) -> MechanismPanel:
        """The panel of id ``panel_id`` (``KeyError`` if there is none)."""
        return _panel_of(self, panel_id)  # type: ignore[no-any-return]

    def labels(self) -> tuple[Label, ...]:
        """Every label of the scene: the parameters, then the labels of the panels (series, marks, levels,
        transitions, nodes, edges, a card's lines) in panel order."""
        return tuple(list(self.parameters) + _panel_labels(self.panels))

    def series(self) -> tuple[Series, ...]:
        """Every series of the scene's plots, in panel order."""
        return tuple(s for p in self.panels if isinstance(p, Plot) for s in p.series)

    def marks(self) -> tuple[Mark, ...]:
        """Every mark of the scene's plots and cards, in panel order."""
        return tuple(m for p in self.panels if isinstance(p, (Plot, Card)) for m in p.marks)

    def validate(self) -> None:
        """Check the rules of a mechanism scene; raise ``ValueError`` naming the first that is broken.

        Beyond a scene's description: the scene names its view, has a caption and a validity whose status is the
        worst of its checks, and each check's status follows from its value and regime; every parameter is a label
        whose provenance names its source (an attribute or a field, or for a computed value the call); panel ids are
        unique; every series and mark names its source, a series holds the arrays its kind needs with matching
        shapes, image data are finite (and positive on a log norm); a level scheme's transitions name its levels; a
        graph's edges name its nodes, and a graph laid out ``given`` places every node."""
        if not self.description.strip():
            raise ValueError("the scene has no description: give it one sentence (the alt text of the figure)")
        if not self.view:
            raise ValueError("a mechanism scene names its view")
        if not self.caption.strip():
            raise ValueError(f"view {self.view!r}: the scene has no caption (the library functions it computes with)")
        if self.validity is None:
            raise ValueError(f"view {self.view!r}: a mechanism scene states its validity")
        _validate_validity(self.view, self.validity)
        if not self.panels:
            raise ValueError(f"view {self.view!r}: the scene has no panel")
        for lab in self.parameters:
            _validate_parameter(self.view, lab)
        _validate_panels(self.view, self.panels)

    def to_dict(self) -> dict[str, Any]:
        return _mechanism_to_dict(self)


# ---------------------------------------------------------------------------------------------------------------------
# results, explanations and animations
# ---------------------------------------------------------------------------------------------------------------------

ResultPanel = Union[Plot, LevelScheme, Graph, Card, Scene]


@dataclass(frozen=True)
class ResultScene(Scene):
    """The scene of a result view: its panels, drawn as a mechanism view's are; the ``strip`` of the setup that made the
    result, a compact beamline above the panels (``None`` where the result records no setup); the validity its producer
    states (``badge_of``: the statement's own words, never ✓ without a check); the parameters with their provenance; and
    its caption, the producer with the version and commit the result's provenance records."""

    elements: tuple[Element, ...] = ()
    layout: Layout = "result"
    panels: tuple[ResultPanel, ...] = ()  # type: ignore[assignment]
    ncols: int = 2
    view: str = ""
    strip: Optional[Scene] = None
    validity: Optional[Validity] = None
    parameters: tuple[Label, ...] = ()
    caption: str = ""
    equations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "parameters", tuple(self.parameters))
        object.__setattr__(self, "equations", tuple(str(e) for e in self.equations))

    __hash__ = None

    def panel(self, panel_id: str) -> ResultPanel:
        """The panel of id ``panel_id`` (``KeyError`` if there is none)."""
        return _panel_of(self, panel_id)  # type: ignore[no-any-return]

    def labels(self) -> tuple[Label, ...]:
        """Every label of the scene: the parameters, then the labels of the panels in panel order."""
        return tuple(list(self.parameters) + _panel_labels(self.panels))

    def series(self) -> tuple[Series, ...]:
        """Every series of the scene's plots, in panel order."""
        return tuple(s for p in self.panels if isinstance(p, Plot) for s in p.series)

    def marks(self) -> tuple[Mark, ...]:
        """Every mark of the scene's plots and cards, in panel order."""
        return tuple(m for p in self.panels if isinstance(p, (Plot, Card)) for m in p.marks)

    def validate(self) -> None:
        """Check the rules of a result scene; raise ``ValueError`` naming the first that is broken: the rules of a
        mechanism scene's panels, parameters, validity and caption, and a strip that is a valid scene."""
        if not self.description.strip():
            raise ValueError("the scene has no description: give it one sentence (the alt text of the figure)")
        if not self.view:
            raise ValueError("a result scene names its view")
        if not self.caption.strip():
            raise ValueError(f"view {self.view!r}: the scene has no caption (the producer of the result)")
        if self.validity is None:
            raise ValueError(f"view {self.view!r}: a result scene states its validity (badge_of: the producer's "
                             f"statement, or that it states none)")
        _validate_validity(self.view, self.validity)
        if not self.panels:
            raise ValueError(f"view {self.view!r}: the scene has no panel")
        for lab in self.parameters:
            _validate_parameter(self.view, lab)
        _validate_panels(self.view, self.panels)
        if self.strip is not None:
            if self.strip.layout != "beamline":
                raise ValueError(f"view {self.view!r}: the strip is a beamline, not a {self.strip.layout} scene")
            try:
                self.strip.validate()
            except ValueError as exc:
                raise ValueError(f"view {self.view!r}, strip: {exc}") from None

    def to_dict(self) -> dict[str, Any]:
        return _result_to_dict(self)


@dataclass(frozen=True)
class ElementKey:
    """The key of one setup element in an explanation: its id (the element's id in the setup drawing), its colour role,
    its colour, the role's second cue and its name ("BSV driver, M = 1")."""

    id: str
    role: str
    colour: str
    cue: str
    label: str


ExplainMode = Literal["computed", "given", "outline", "needs", "refused", "not_implemented", "drawn"]
#: how a panel of an explanation came about: computed by the library, given by the caller (a result, an Answer),
#: outlined (closed forms, and the call with its cost), a needs card, a refusal, not modelled yet, or drawn (the setup)
EXPLAIN_MODES: tuple[str, ...] = get_args(ExplainMode)


@dataclass(frozen=True)
class ExplainScene(Scene):
    """Setup, mechanism and observable as one figure: the setup drawing; the mechanism view, or a card; the observable's
    result scene, or a card; each panel's mode (``modes["mechanism"]``: computed, given, outline, needs, refused,
    not_implemented; the setup's is ``drawn``); the key of the elements (one colour per element in every panel) and the
    scenario's notes, listed under the figure."""

    elements: tuple[Element, ...] = ()
    layout: Layout = "explain"
    setup: Optional[Scene] = None
    mechanism: Optional[Union[MechanismScene, Card]] = None
    observable: Optional[Union[ResultScene, Card]] = None
    modes: Mapping[str, str] = field(default_factory=dict)
    key: tuple[ElementKey, ...] = ()
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "modes", {str(k): str(v) for k, v in dict(self.modes).items()})
        object.__setattr__(self, "key", tuple(self.key))
        object.__setattr__(self, "notes", tuple(str(n) for n in self.notes))

    __hash__ = None

    def tagged(self) -> list[tuple[str, str, str]]:
        """Every element tag of the mechanism and observable panels: (panel, element id, colour role) for each tagged
        series and mark."""
        out: list[tuple[str, str, str]] = []
        for where, sub in (("mechanism", self.mechanism), ("observable", self.observable)):
            if isinstance(sub, (MechanismScene, ResultScene)):
                out += [(where, s.element, s.role) for s in sub.series() if s.element is not None]
                out += [(where, m.element, m.role) for m in sub.marks() if m.element is not None]
            elif isinstance(sub, Card):
                out += [(where, m.element, m.role) for m in sub.marks if m.element is not None]
        return out

    def validate(self) -> None:
        """Check the rules of an explanation; raise ``ValueError`` naming the first that is broken: a description;
        each part valid on its own; a mode for each part drawn, from :data:`EXPLAIN_MODES`; unique keys, each tagged
        series and mark naming an element of the key, in that element's colour role."""
        if not self.description.strip():
            raise ValueError("the scene has no description: give it one sentence (the alt text of the figure)")
        if self.setup is None and self.mechanism is None and self.observable is None:
            raise ValueError("an explanation draws a setup, a mechanism or an observable")
        for where, sub in (("setup", self.setup), ("mechanism", self.mechanism), ("observable", self.observable)):
            if sub is None:
                continue
            mode = self.modes.get(where)
            if mode not in EXPLAIN_MODES:
                raise ValueError(f"the {where} panel states no mode, or an unknown one ({mode!r}); choose from "
                                 f"{', '.join(EXPLAIN_MODES)}")
            try:
                if isinstance(sub, Card):
                    _validate_card(where, sub)
                else:
                    sub.validate()
            except ValueError as exc:
                raise ValueError(f"the {where} panel: {exc}") from None
        ids = [k.id for k in self.key]
        if len(set(ids)) != len(ids):
            raise ValueError(f"element keys must be unique: {', '.join(sorted({i for i in ids if ids.count(i) > 1}))}")
        roles = {k.id: k.role for k in self.key}
        for where, eid, role in self.tagged():
            if eid not in roles:
                raise ValueError(f"the {where} panel tags element {eid!r}, which is not in the key "
                                 f"({', '.join(ids) or 'empty'})")
            if role != roles[eid]:
                raise ValueError(f"the {where} panel draws element {eid!r} in role {role!r}, not its key's "
                                 f"{roles[eid]!r}: one colour per element")

    def to_dict(self) -> dict[str, Any]:
        return _explain_to_dict(self)


#: the most frames an animation holds
MAX_FRAMES = 60


@dataclass(frozen=True)
class FrameSet:
    """The frames of an animation: its name, the parameter that varies, its value in each frame, and one mechanism scene
    per frame. Plain data, so that a test checks the physics frame by frame without pixels."""

    animation: str
    param: str
    values: tuple[float, ...]
    frames: tuple[MechanismScene, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "values", tuple(float(v) for v in self.values))
        object.__setattr__(self, "frames", tuple(self.frames))

    __hash__ = None  # type: ignore[assignment]

    def validate(self) -> None:
        """At most :data:`MAX_FRAMES` frames, one value per frame, each frame a valid mechanism scene."""
        if not self.frames:
            raise ValueError(f"animation {self.animation!r}: a frame set holds at least one frame")
        if len(self.frames) > MAX_FRAMES:
            raise ValueError(f"animation {self.animation!r}: {len(self.frames)} frames; a frame set holds at most "
                             f"{MAX_FRAMES}")
        if len(self.values) != len(self.frames):
            raise ValueError(f"animation {self.animation!r}: {len(self.values)} values for {len(self.frames)} frames")
        for i, f in enumerate(self.frames):
            if not isinstance(f, MechanismScene):
                raise ValueError(f"animation {self.animation!r}: frame {i} is a {type(f).__name__}, not a "
                                 f"MechanismScene")
            try:
                f.validate()
            except ValueError as exc:
                raise ValueError(f"animation {self.animation!r}, frame {i}: {exc}") from None

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "frames", "animation": self.animation, "param": self.param, "values": list(self.values),
                "frames": [f.to_dict() for f in self.frames]}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "FrameSet":
        return cls(animation=d["animation"], param=d["param"], values=tuple(float(v) for v in d["values"]),
                   frames=tuple(_mechanism_from_dict(f) for f in d["frames"]))


def check_status(value: Any, regime: Optional[tuple[float, float]]) -> str:
    """The status of a value against its regime: ``outside`` beyond a bound; ``edge`` within 10 % of a finite,
    non-zero bound (a regime of one point, ``(1, 1)``, has no edge); ``inside``; ``unknown`` without a regime or a
    numeric value."""
    if regime is None or isinstance(value, str) or value is None:
        return "unknown"
    v = float(value)
    lo, hi = float(regime[0]), float(regime[1])
    if not np.isfinite(v):
        return "outside"
    if lo == hi:
        return "inside" if v == lo else "outside"
    if v < lo or v > hi:
        return "outside"
    for b in (lo, hi):
        if np.isfinite(b) and b != 0.0 and abs(v - b) <= 0.1 * abs(b):
            return "edge"
    return "inside"


def _validate_validity(view: str, v: Validity) -> None:
    if not v.model.strip():
        raise ValueError(f"view {view!r}: its validity names no model")
    if v.status not in STATUSES:
        raise ValueError(f"view {view!r}: unknown validity status {v.status!r}; choose from {', '.join(STATUSES)}")
    for c in v.checks:
        if c.status not in STATUSES:
            raise ValueError(f"view {view!r}: check {c.name!r} has an unknown status {c.status!r}")
        if not c.source:
            raise ValueError(f"view {view!r}: check {c.name!r} names no source")
        if c.regime is not None and not isinstance(c.value, str) and c.value is not None:
            want = check_status(c.value, c.regime)
            if c.status != want:
                raise ValueError(f"view {view!r}: check {c.name!r} = {c.value!r} in {c.regime} is {want}, not "
                                 f"{c.status}")
    # a report's verdict, its producer's judgement over its diagnostics, sets the badge; otherwise the worst check does
    verdicts = [c for c in v.checks if c.name == "verdict"]
    want_status = verdicts[-1].status if verdicts else worst_status(c.status for c in v.checks)
    if v.checks and v.status != want_status:
        raise ValueError(f"view {view!r}: the validity status {v.status!r} is not "
                         + (f"its verdict's ({want_status!r})" if verdicts else f"the worst of its checks "
                            f"({want_status!r})"))


def _validate_label(view: str, lab: Label, where: str) -> None:
    if lab.provenance not in PROVENANCES:
        raise ValueError(f"view {view!r}, {where}: label {lab.text!r} has an unknown provenance {lab.provenance!r}")
    if lab.provenance == "computed" and not lab.source:
        raise ValueError(f"view {view!r}, {where}: label {lab.text!r} is computed and must name the call in source")
    if lab.provenance in ("set", "default", "stated", "assumed", "derived", "unstated") \
            and not (lab.source and _ATTR_SOURCE.match(lab.source)):
        raise ValueError(f"view {view!r}, {where}: label {lab.text!r} is {lab.provenance} and must name its attribute "
                         f"or field in source (\"Class.attr\", \"view.param\" or \"driver.omega_au\"), not "
                         f"{lab.source!r}")


def _validate_parameter(view: str, lab: Label) -> None:
    if not lab.text.strip():
        raise ValueError(f"view {view!r}: a parameter label has no text")
    _validate_label(view, lab, "parameters")


def _finite(a: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(a))) if a.dtype.kind in "fc" else True


def _validate_axis(view: str, pid: str, name: str, a: Axis) -> None:
    if a.scale not in ("linear", "log"):
        raise ValueError(f"view {view!r}, plot {pid!r}: its {name} axis has an unknown scale {a.scale!r}")
    if a.limits is not None and not (np.isfinite(a.limits[0]) and np.isfinite(a.limits[1])
                                     and a.limits[0] < a.limits[1]):
        raise ValueError(f"view {view!r}, plot {pid!r}: its {name} limits {a.limits} are not an increasing finite pair")


def _validate_plot(view: str, p: Plot) -> None:
    where = f"plot {p.id!r}"
    _validate_axis(view, p.id, "x", p.x)
    _validate_axis(view, p.id, "y", p.y)
    if p.aspect not in ("auto", "equal") or p.projection not in ("cartesian", "polar"):
        raise ValueError(f"view {view!r}, {where}: unknown aspect {p.aspect!r} or projection {p.projection!r}")
    if p.span < 1:
        raise ValueError(f"view {view!r}, {where}: its span {p.span} is not a positive number of columns")
    if p.height is not None and not (np.isfinite(p.height) and p.height > 0):
        raise ValueError(f"view {view!r}, {where}: its height {p.height} is not a positive number of inches")
    if not p.series and not p.marks:
        raise ValueError(f"view {view!r}, {where}: the plot draws nothing")
    for s in p.series:
        if s.kind not in SERIES_KINDS:
            raise ValueError(f"view {view!r}, {where}: unknown series kind {s.kind!r}; choose from "
                             f"{', '.join(SERIES_KINDS)}")
        if not s.source:
            raise ValueError(f"view {view!r}, {where}: a {s.kind} series names no source (the call that computed it)")
        missing = [k for k in SERIES_DATA[s.kind] if k not in s.data]
        if missing:
            raise ValueError(f"view {view!r}, {where}: a {s.kind} series needs {', '.join(SERIES_DATA[s.kind])}; "
                             f"it lacks {', '.join(missing)}")
        if s.cmap is not None and s.cmap not in COLOUR_MAPS:
            raise ValueError(f"view {view!r}, {where}: unknown colour map {s.cmap!r}; choose from "
                             f"{', '.join(COLOUR_MAPS)}")
        if s.norm not in NORMS or s.style not in LINE_STYLES or s.weight not in WEIGHTS:
            raise ValueError(f"view {view!r}, {where}: unknown norm, style or weight ({s.norm!r}, {s.style!r}, "
                             f"{s.weight!r})")
        if s.kind in ("image", "contour"):
            z, x, y = s.data["z"], s.data["x"], s.data["y"]
            if z.ndim != 2 or z.shape != (y.size, x.size):
                raise ValueError(f"view {view!r}, {where}: an {s.kind}'s z has one row per y and one column per x: "
                                 f"shape {z.shape}, not ({y.size}, {x.size})")
            if not _finite(z):
                raise ValueError(f"view {view!r}, {where}: the {s.kind} data ({s.source}) are not finite")
            if s.norm == "log" and not bool(np.all(z > 0)):
                raise ValueError(f"view {view!r}, {where}: a log norm needs positive data")
        else:
            n = {s.data[k].shape for k in SERIES_DATA[s.kind]}
            if len(n) != 1:
                raise ValueError(f"view {view!r}, {where}: the arrays of a {s.kind} series differ in shape: "
                                 f"{sorted(n)}")
        if s.label is not None:
            _validate_label(view, s.label, where)
    for m in p.marks:
        if m.kind not in MARK_KINDS:
            raise ValueError(f"view {view!r}, {where}: unknown mark kind {m.kind!r}; choose from {', '.join(MARK_KINDS)}")
        if len(m.at) != MARK_COORDS[m.kind]:
            raise ValueError(f"view {view!r}, {where}: a {m.kind} mark has {MARK_COORDS[m.kind]} coordinates, not "
                             f"{len(m.at)}")
        if not m.label.source:
            raise ValueError(f"view {view!r}, {where}: mark {m.label.text!r} names no source")
        if m.style not in LINE_STYLES:
            raise ValueError(f"view {view!r}, {where}: mark {m.label.text!r} has an unknown style {m.style!r}")
        _validate_label(view, m.label, where)


def _validate_scheme(view: str, s: LevelScheme) -> None:
    where = f"level scheme {s.id!r}"
    ids: set[str] = set()
    for lev in s.levels:
        if lev.id in ids:
            raise ValueError(f"view {view!r}, {where}: level ids must be unique: {lev.id!r} appears twice")
        ids.add(lev.id)
        if not np.isfinite(lev.energy):
            raise ValueError(f"view {view!r}, {where}: level {lev.id!r} has no finite energy")
        if lev.degeneracy < 1:
            raise ValueError(f"view {view!r}, {where}: level {lev.id!r} has degeneracy {lev.degeneracy}")
        _validate_label(view, lev.label, where)
    if not s.levels:
        raise ValueError(f"view {view!r}, {where}: the scheme has no level")
    for t in s.transitions:
        if t.kind not in TRANSITION_KINDS:
            raise ValueError(f"view {view!r}, {where}: unknown transition kind {t.kind!r}; choose from "
                             f"{', '.join(TRANSITION_KINDS)}")
        for end in (t.src, t.dst):
            if end not in ids:
                raise ValueError(f"view {view!r}, {where}: a {t.kind} transition names level {end!r}, which is not "
                                 f"in the scheme")
        if t.weight is not None and not (np.isfinite(t.weight) and t.weight >= 0):
            raise ValueError(f"view {view!r}, {where}: transition {t.src} -> {t.dst} has weight {t.weight}")
        if t.label is not None:
            _validate_label(view, t.label, where)


def _validate_graph(view: str, g: Graph) -> None:
    where = f"graph {g.id!r}"
    if g.layout not in GRAPH_LAYOUTS:
        raise ValueError(f"view {view!r}, {where}: unknown layout {g.layout!r}; choose from {', '.join(GRAPH_LAYOUTS)}")
    if g.flow not in ("right", "down"):
        raise ValueError(f"view {view!r}, {where}: flow is 'right' or 'down', not {g.flow!r}")
    ids: set[str] = set()
    for n in g.nodes:
        if n.id in ids:
            raise ValueError(f"view {view!r}, {where}: node ids must be unique: {n.id!r} appears twice")
        ids.add(n.id)
        _validate_label(view, n.label, where)
    if not g.nodes:
        raise ValueError(f"view {view!r}, {where}: the graph has no node")
    for e in g.edges:
        for end in (e.src, e.dst):
            if end not in ids:
                raise ValueError(f"view {view!r}, {where}: an edge names node {end!r}, which is not in the graph")
        if e.style not in LINE_STYLES:
            raise ValueError(f"view {view!r}, {where}: edge {e.src} -> {e.dst} has an unknown style {e.style!r}")
        if e.label is not None:
            _validate_label(view, e.label, where)
    if g.layout == "given":
        missing = [n.id for n in g.nodes if not g.positions or n.id not in g.positions]
        if missing:
            raise ValueError(f"view {view!r}, {where}: a graph laid out 'given' places every node; "
                             f"{', '.join(missing[:5])} have no position")


def _validate_card(view: str, c: Card) -> None:
    where = f"card {c.id!r}"
    if c.kind not in CARD_KINDS:
        raise ValueError(f"view {view!r}, {where}: unknown kind {c.kind!r}; choose from {', '.join(CARD_KINDS)}")
    if not c.title.strip():
        raise ValueError(f"view {view!r}, {where}: a card has a title")
    if c.span < 1:
        raise ValueError(f"view {view!r}, {where}: its span {c.span} is not a positive number of columns")
    if not c.lines and not c.marks:
        raise ValueError(f"view {view!r}, {where}: the card states nothing")
    for lab in c.lines:
        if not lab.text.strip():
            raise ValueError(f"view {view!r}, {where}: a line has no text")
        _validate_label(view, lab, where)
    if c.kind == "needs" and not any(lab.provenance == "unstated" and lab.source and _ATTR_SOURCE.match(lab.source)
                                     for lab in c.lines):
        raise ValueError(f"view {view!r}, {where}: a needs card names at least one unstated field in a line's source "
                         f"(\"driver.params.n_modes\")")
    if c.axis is not None:
        _validate_axis(view, c.id, "x", c.axis)
    if c.marks and c.axis is None:
        raise ValueError(f"view {view!r}, {where}: marks are drawn on an axis; give the card its axis")
    for m in c.marks:
        if m.kind not in ("vline", "span", "text"):
            raise ValueError(f"view {view!r}, {where}: a card's axis takes vline, span and text marks, not {m.kind!r}")
        if len(m.at) != MARK_COORDS[m.kind]:
            raise ValueError(f"view {view!r}, {where}: a {m.kind} mark has {MARK_COORDS[m.kind]} coordinates, not "
                             f"{len(m.at)}")
        if m.style not in LINE_STYLES:
            raise ValueError(f"view {view!r}, {where}: mark {m.label.text!r} has an unknown style {m.style!r}")
        _validate_label(view, m.label, where)


# ---------------------------------------------------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------------------------------------------------

def _array_to_dict(a: np.ndarray) -> dict[str, Any]:
    a = np.asarray(a)
    if a.dtype.kind == "c":
        data: list[Any] = [[float(z.real), float(z.imag)] for z in a.ravel()]
    else:
        data = a.ravel().tolist()
    return {"dtype": str(a.dtype), "shape": list(a.shape), "data": data}


def _array_from_dict(d: Mapping[str, Any]) -> np.ndarray:
    dtype = np.dtype(d["dtype"])
    if dtype.kind == "c":
        flat = np.array([complex(re_, im) for re_, im in d["data"]], dtype=dtype)
    else:
        flat = np.array(d["data"], dtype=dtype)
    return flat.reshape(tuple(d["shape"]))


def _value_to_json(v: Any) -> Any:
    if isinstance(v, tuple):
        return {"tuple": [_value_to_json(x) for x in v]}
    return v


def _value_from_json(v: Any) -> Any:
    if isinstance(v, dict) and set(v) == {"tuple"}:
        return tuple(_value_from_json(x) for x in v["tuple"])
    return v


def _label_to_dict(lab: Label) -> dict[str, Any]:
    out = {"text": lab.text, "value": _value_to_json(lab.value), "unit": lab.unit, "source": lab.source,
           "provenance": lab.provenance, "anchor": lab.anchor, "role": lab.role}
    if lab.note is not None:
        out["note"] = lab.note
    return out


def _label_from_dict(d: Mapping[str, Any]) -> Label:
    return Label(text=d["text"], value=_value_from_json(d["value"]), unit=d["unit"], source=d["source"],
                 provenance=d["provenance"], anchor=d["anchor"], role=d.get("role", "param"), note=d.get("note"))


def _inset_to_dict(ins: Inset) -> dict[str, Any]:
    return {"kind": ins.kind, "xlabel": ins.xlabel, "ylabel": ins.ylabel, "source": ins.source, "xscale": ins.xscale,
            "yscale": ins.yscale, "top_label": ins.top_label, "role": ins.role,
            "xlim": None if ins.xlim is None else list(ins.xlim), "ylim": None if ins.ylim is None else list(ins.ylim),
            "data": {k: _array_to_dict(v) for k, v in ins.data.items()},
            "references": {k: _array_to_dict(v) for k, v in ins.references.items()},
            **({"aspect": ins.aspect} if ins.aspect is not None else {}),
            **({"marks": {k: _array_to_dict(v) for k, v in ins.marks.items()}} if ins.marks else {})}


def _inset_from_dict(d: Mapping[str, Any]) -> Inset:
    return Inset(kind=d["kind"], data={k: _array_from_dict(v) for k, v in d["data"].items()}, xlabel=d["xlabel"],
                 ylabel=d["ylabel"], source=d["source"], xscale=d.get("xscale", "linear"),
                 yscale=d.get("yscale", "linear"),
                 references={k: _array_from_dict(v) for k, v in d.get("references", {}).items()},
                 top_label=d.get("top_label"), role=d.get("role"),
                 xlim=None if d.get("xlim") is None else (d["xlim"][0], d["xlim"][1]),
                 ylim=None if d.get("ylim") is None else (d["ylim"][0], d["ylim"][1]), aspect=d.get("aspect"),
                 marks={k: _array_from_dict(v) for k, v in d.get("marks", {}).items()})


def _element_to_dict(e: Element) -> dict[str, Any]:
    out = {"id": e.id, "glyph": e.glyph, "params": {k: _value_to_json(v) for k, v in e.params.items()},
           "at": None if e.at is None else [e.at[0], e.at[1]], "angle": e.angle, "size": e.size, "mirror": e.mirror,
           "labels": [_label_to_dict(lab) for lab in e.labels],
           "inset": None if e.inset is None else _inset_to_dict(e.inset)}
    if e.look != "normal":
        out["look"] = e.look
    if e.ports:
        out["ports"] = {k: [[p.at[0], p.at[1]], p.angle] for k, p in e.ports.items()}
    return out


def _element_from_dict(d: Mapping[str, Any]) -> Element:
    at = d.get("at")
    return Element(id=d["id"], glyph=d["glyph"], params={k: _value_from_json(v) for k, v in d["params"].items()},
                   labels=tuple(_label_from_dict(x) for x in d.get("labels", [])),
                   inset=None if d.get("inset") is None else _inset_from_dict(d["inset"]),
                   at=None if at is None else (float(at[0]), float(at[1])), angle=float(d.get("angle", 0.0)),
                   size=float(d.get("size", 1.0)), mirror=bool(d.get("mirror", False)),
                   look=d.get("look", "normal"),
                   ports={k: Port(k, (float(v[0][0]), float(v[0][1])), float(v[1]))
                          for k, v in d.get("ports", {}).items()})


def _scene_to_dict(s: Scene) -> dict[str, Any]:
    out: dict[str, Any] = {"layout": s.layout, "title": s.title, "description": s.description,
                           "elements": [_element_to_dict(e) for e in s.elements],
                           "beams": [{"src": list(b.src), "dst": list(b.dst), "carries": b.carries,
                                      "label": None if b.label is None else _label_to_dict(b.label)} for b in s.beams]}
    if s.panels:
        out["panels"] = [_scene_to_dict(p) for p in s.panels]
        out["ncols"] = s.ncols
    if s.footnotes:
        out["footnotes"] = list(s.footnotes)
    if s.legend:
        out["legend"] = list(s.legend)
    if s.groups:
        out["groups"] = [{"id": g.id, "members": list(g.members), "kind": g.kind,
                          "label": None if g.label is None else _label_to_dict(g.label)} for g in s.groups]
    return out


def _scene_from_dict(d: Mapping[str, Any]) -> Scene:
    beams = tuple(Beam(src=(b["src"][0], b["src"][1]), dst=(b["dst"][0], b["dst"][1]), carries=b["carries"],
                       label=None if b.get("label") is None else _label_from_dict(b["label"]))
                  for b in d.get("beams", []))
    groups = tuple(Group(id=g["id"], members=tuple(g["members"]), kind=g.get("kind", "container"),
                         label=None if g.get("label") is None else _label_from_dict(g["label"]))
                   for g in d.get("groups", []))
    return Scene(elements=tuple(_element_from_dict(e) for e in d.get("elements", [])), beams=beams,
                 layout=d.get("layout", "beamline"), title=d.get("title"), description=d.get("description", ""),
                 panels=tuple(_scene_from_dict(p) for p in d.get("panels", [])), ncols=int(d.get("ncols", 3)),
                 footnotes=tuple(d.get("footnotes", ())), groups=groups, legend=tuple(d.get("legend", ())))


SCENE_FIELDS = tuple(f.name for f in fields(Scene))


# ---------------------------------------------------------------------------------------------------------------------
# JSON of the additions
# ---------------------------------------------------------------------------------------------------------------------

def _opt_label(lab: Optional[Label]) -> Optional[dict[str, Any]]:
    return None if lab is None else _label_to_dict(lab)


def _opt_label_from(d: Optional[Mapping[str, Any]]) -> Optional[Label]:
    return None if d is None else _label_from_dict(d)


def _axis_to_dict(a: Axis) -> dict[str, Any]:
    return {"label": a.label, "unit": a.unit, "scale": a.scale,
            "limits": None if a.limits is None else list(a.limits), "ticks": [[p, t] for p, t in a.ticks]}


def _axis_from_dict(d: Mapping[str, Any]) -> Axis:
    lim = d.get("limits")
    return Axis(label=d["label"], unit=d.get("unit"), scale=d.get("scale", "linear"),
                limits=None if lim is None else (float(lim[0]), float(lim[1])),
                ticks=tuple((float(p), str(t)) for p, t in d.get("ticks", ())))


def _series_to_dict(s: Series) -> dict[str, Any]:
    out = {"kind": s.kind, "data": {k: _array_to_dict(v) for k, v in s.data.items()}, "role": s.role,
           "source": s.source, "label": _opt_label(s.label), "cmap": s.cmap, "norm": s.norm, "style": s.style,
           "weight": s.weight}
    if s.element is not None:
        out["element"] = s.element
    return out


def _series_from_dict(d: Mapping[str, Any]) -> Series:
    return Series(kind=d["kind"], data={k: _array_from_dict(v) for k, v in d["data"].items()}, role=d["role"],
                  source=d["source"], label=_opt_label_from(d.get("label")), cmap=d.get("cmap"),
                  norm=d.get("norm", "linear"), style=d.get("style", "solid"), weight=d.get("weight", "thin"),
                  element=d.get("element"))


def _mark_to_dict(m: Mark) -> dict[str, Any]:
    out = {"kind": m.kind, "at": list(m.at), "label": _label_to_dict(m.label), "role": m.role, "style": m.style}
    if m.element is not None:
        out["element"] = m.element
    return out


def _mark_from_dict(d: Mapping[str, Any]) -> Mark:
    return Mark(kind=d["kind"], at=tuple(float(v) for v in d["at"]), label=_label_from_dict(d["label"]),
                role=d.get("role", "ink"), style=d.get("style", "dashed"), element=d.get("element"))


def _card_to_dict(c: Card) -> dict[str, Any]:
    return {"panel": "card", "id": c.id, "kind": c.kind, "title": c.title,
            "lines": [_label_to_dict(lab) for lab in c.lines], "marks": [_mark_to_dict(m) for m in c.marks],
            "axis": None if c.axis is None else _axis_to_dict(c.axis), "span": c.span}


def _card_from_dict(d: Mapping[str, Any]) -> Card:
    return Card(kind=d["kind"], title=d["title"], lines=tuple(_label_from_dict(x) for x in d.get("lines", ())),
                marks=tuple(_mark_from_dict(m) for m in d.get("marks", ())),
                axis=None if d.get("axis") is None else _axis_from_dict(d["axis"]), id=d.get("id", "card"),
                span=int(d.get("span", 1)))


def _panel_to_dict(p: Any) -> dict[str, Any]:
    if isinstance(p, Plot):
        return {"panel": "plot", "id": p.id, "series": [_series_to_dict(s) for s in p.series],
                "x": _axis_to_dict(p.x), "y": _axis_to_dict(p.y), "marks": [_mark_to_dict(m) for m in p.marks],
                "aspect": p.aspect, "projection": p.projection, "title": p.title, "colorbar": p.colorbar,
                "span": p.span, "legend": p.legend, **({"height": p.height} if p.height is not None else {})}
    if isinstance(p, LevelScheme):
        return {"panel": "levels", "id": p.id, "energy": _axis_to_dict(p.energy), "title": p.title,
                "continuum": p.continuum, "columns": list(p.columns), "span": p.span,
                "levels": [{"id": lev.id, "energy": lev.energy, "label": _label_to_dict(lev.label),
                            "degeneracy": lev.degeneracy, "column": lev.column} for lev in p.levels],
                "transitions": [{"src": t.src, "dst": t.dst, "kind": t.kind, "label": _opt_label(t.label),
                                 "weight": t.weight, "role": t.role} for t in p.transitions]}
    if isinstance(p, Graph):
        return {"panel": "graph", "id": p.id, "layout": p.layout, "title": p.title, "span": p.span, "flow": p.flow,
                "positions": None if p.positions is None else {k: list(v) for k, v in p.positions.items()},
                "nodes": [{"id": n.id, "label": _label_to_dict(n.label), "kind": n.kind, "value": n.value,
                           "role": n.role} for n in p.nodes],
                "edges": [{"src": e.src, "dst": e.dst, "kind": e.kind, "weight": e.weight,
                           "label": _opt_label(e.label), "role": e.role, "style": e.style, "directed": e.directed}
                          for e in p.edges]}
    if isinstance(p, Card):
        return _card_to_dict(p)
    if isinstance(p, Scene):
        return {"panel": "scene", "scene": p.to_dict()}
    raise TypeError(f"not a panel: {type(p).__name__}")


def _panel_from_dict(d: Mapping[str, Any]) -> Any:
    kind = d["panel"]
    if kind == "plot":
        return Plot(id=d["id"], series=tuple(_series_from_dict(s) for s in d["series"]), x=_axis_from_dict(d["x"]),
                    y=_axis_from_dict(d["y"]), marks=tuple(_mark_from_dict(m) for m in d.get("marks", ())),
                    aspect=d.get("aspect", "auto"), projection=d.get("projection", "cartesian"),
                    title=d.get("title"), colorbar=d.get("colorbar"), span=int(d.get("span", 1)),
                    legend=bool(d.get("legend", True)), height=d.get("height"))
    if kind == "levels":
        return LevelScheme(
            id=d["id"], energy=_axis_from_dict(d["energy"]), title=d.get("title"), continuum=d.get("continuum"),
            columns=tuple(d.get("columns", ())), span=int(d.get("span", 1)),
            levels=tuple(EnergyLevel(id=x["id"], energy=float(x["energy"]), label=_label_from_dict(x["label"]),
                               degeneracy=int(x.get("degeneracy", 1)), column=int(x.get("column", 0)))
                         for x in d["levels"]),
            transitions=tuple(Transition(src=x["src"], dst=x["dst"], kind=x["kind"],
                                         label=_opt_label_from(x.get("label")), weight=x.get("weight"),
                                         role=x.get("role")) for x in d.get("transitions", ())))
    if kind == "graph":
        pos = d.get("positions")
        return Graph(id=d["id"], layout=d.get("layout", "layered"), title=d.get("title"), span=int(d.get("span", 1)),
                     flow=d.get("flow", "right"),
                     positions=None if pos is None else {k: (float(v[0]), float(v[1])) for k, v in pos.items()},
                     nodes=tuple(Node(id=x["id"], label=_label_from_dict(x["label"]), kind=x["kind"],
                                      value=x.get("value"), role=x.get("role", "ink")) for x in d["nodes"]),
                     edges=tuple(Edge(src=x["src"], dst=x["dst"], kind=x["kind"], weight=x.get("weight"),
                                      label=_opt_label_from(x.get("label")), role=x.get("role", "quiet"),
                                      style=x.get("style", "solid"), directed=bool(x.get("directed", False)))
                                 for x in d.get("edges", ())))
    if kind == "card":
        return _card_from_dict(d)
    if kind == "scene":
        return Scene.from_dict(d["scene"])
    raise ValueError(f"unknown panel kind {kind!r}")


def _validity_to_dict(v: Optional[Validity]) -> Optional[dict[str, Any]]:
    if v is None:
        return None
    out = {"model": v.model, "status": v.status,
           "checks": [{"name": c.name, "value": _value_to_json(c.value), "status": c.status, "source": c.source,
                       "unit": c.unit, "regime": None if c.regime is None else list(c.regime)} for c in v.checks]}
    if v.word is not None:
        out["word"] = v.word
    return out


def _validity_from_dict(d: Optional[Mapping[str, Any]]) -> Optional[Validity]:
    if d is None:
        return None
    return Validity(model=d["model"], status=d.get("status", "inside"), word=d.get("word"),
                    checks=tuple(Check(name=c["name"], value=_value_from_json(c["value"]), status=c["status"],
                                       source=c["source"], unit=c.get("unit"),
                                       regime=None if c.get("regime") is None else (c["regime"][0], c["regime"][1]))
                                 for c in d.get("checks", ())))


def _mechanism_to_dict(s: MechanismScene) -> dict[str, Any]:
    return {"kind": "mechanism", "view": s.view, "layout": s.layout, "title": s.title, "description": s.description,
            "ncols": s.ncols, "panels": [_panel_to_dict(p) for p in s.panels],
            "parameters": [_label_to_dict(lab) for lab in s.parameters], "validity": _validity_to_dict(s.validity),
            "equations": list(s.equations), "caption": s.caption, "footnotes": list(s.footnotes),
            "legend": list(s.legend)}


def _mechanism_from_dict(d: Mapping[str, Any]) -> MechanismScene:
    return MechanismScene(view=d["view"], title=d.get("title"), description=d.get("description", ""),
                          ncols=int(d.get("ncols", 2)), panels=tuple(_panel_from_dict(p) for p in d["panels"]),
                          parameters=tuple(_label_from_dict(x) for x in d.get("parameters", ())),
                          validity=_validity_from_dict(d.get("validity")), equations=tuple(d.get("equations", ())),
                          caption=d.get("caption", ""), footnotes=tuple(d.get("footnotes", ())),
                          legend=tuple(d.get("legend", ())))


def _result_to_dict(s: ResultScene) -> dict[str, Any]:
    return {"kind": "result", "view": s.view, "layout": s.layout, "title": s.title, "description": s.description,
            "ncols": s.ncols, "panels": [_panel_to_dict(p) for p in s.panels],
            "strip": None if s.strip is None else s.strip.to_dict(),
            "parameters": [_label_to_dict(lab) for lab in s.parameters], "validity": _validity_to_dict(s.validity),
            "equations": list(s.equations), "caption": s.caption, "footnotes": list(s.footnotes),
            "legend": list(s.legend)}


def _result_from_dict(d: Mapping[str, Any]) -> ResultScene:
    return ResultScene(view=d["view"], title=d.get("title"), description=d.get("description", ""),
                       ncols=int(d.get("ncols", 2)), panels=tuple(_panel_from_dict(p) for p in d["panels"]),
                       strip=None if d.get("strip") is None else Scene.from_dict(d["strip"]),
                       parameters=tuple(_label_from_dict(x) for x in d.get("parameters", ())),
                       validity=_validity_from_dict(d.get("validity")), equations=tuple(d.get("equations", ())),
                       caption=d.get("caption", ""), footnotes=tuple(d.get("footnotes", ())),
                       legend=tuple(d.get("legend", ())))


def _part_to_dict(p: Any) -> Optional[dict[str, Any]]:
    if p is None:
        return None
    if isinstance(p, Card):
        return _card_to_dict(p)
    return {"panel": "scene", "scene": p.to_dict()}


def _part_from_dict(d: Optional[Mapping[str, Any]]) -> Any:
    if d is None:
        return None
    return _panel_from_dict(d)


def _explain_to_dict(s: ExplainScene) -> dict[str, Any]:
    return {"kind": "explain", "layout": s.layout, "title": s.title, "description": s.description,
            "setup": _part_to_dict(s.setup), "mechanism": _part_to_dict(s.mechanism),
            "observable": _part_to_dict(s.observable), "modes": dict(s.modes),
            "key": [{"id": k.id, "role": k.role, "colour": k.colour, "cue": k.cue, "label": k.label} for k in s.key],
            "notes": list(s.notes), "footnotes": list(s.footnotes), "legend": list(s.legend)}


def _explain_from_dict(d: Mapping[str, Any]) -> ExplainScene:
    return ExplainScene(title=d.get("title"), description=d.get("description", ""),
                        setup=_part_from_dict(d.get("setup")), mechanism=_part_from_dict(d.get("mechanism")),
                        observable=_part_from_dict(d.get("observable")), modes=dict(d.get("modes", {})),
                        key=tuple(ElementKey(id=k["id"], role=k["role"], colour=k["colour"], cue=k["cue"],
                                             label=k["label"]) for k in d.get("key", ())),
                        notes=tuple(d.get("notes", ())), footnotes=tuple(d.get("footnotes", ())),
                        legend=tuple(d.get("legend", ())))
