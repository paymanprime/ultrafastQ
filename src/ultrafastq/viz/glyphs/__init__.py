# SPDX-License-Identifier: MIT
"""The glyph library: the glyphs of the visual layer, in five families.

A glyph is one function that draws a piece of a setup (a pulse, a lens, a gas jet, a spectrometer, an electron) into a
matplotlib ``Axes`` at a place, a size and an angle, with the active theme:

>>> from ultrafastq import viz
>>> viz.list_glyphs("targets")[0].name
'gas_jet'

Every glyph is built from matplotlib patches and paths in glyph coordinates (its box centred at the origin, at size 1)
and placed by one ``Affine2D`` (scale, an optional mirror, rotation, translation) composed with ``ax.transData``. It
takes its colours from the theme's tokens only and its line widths from the theme's lines, and it draws no text: names
and values are labels, so that label placement can see them. A drawn parameter changes only the drawing (the cycles
shown in a pulse), never a physical value. ``viz.register_glyph`` registers a new glyph;
``docs/visual_language.md`` shows the library's glyphs on two sheets, light and dark.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Iterable, Literal, Mapping, Optional, Sequence, Union, get_args

from ..scene import Port
from ..style import Theme, get_theme

if TYPE_CHECKING:
    from matplotlib.artist import Artist
    from matplotlib.axes import Axes
    from matplotlib.patches import Patch

__all__ = ["register_glyph", "list_glyphs", "glyph_info", "glyph_names", "GlyphSpec", "GlyphHandle", "Pen", "FAMILIES",
           "place_ports", "element_box", "draw_glyph", "ports_of", "FRAMES"]

Family = Literal["sources", "optics", "targets", "detectors", "particles", "frames"]
#: the five families of the glyph library (frames are not glyphs of things: see :data:`FRAMES`)
FAMILIES: tuple[str, ...] = get_args(Family)[:5]
Point = tuple[float, float]


@dataclass(frozen=True)
class GlyphSpec:
    """What a glyph declares: its name, family, beam ports (glyph coordinates), drawn parameters and their types,
    nominal box (width, height at size 1) and a one-line summary."""

    name: str
    family: Family
    ports: Mapping[str, Port]
    params: Mapping[str, type]
    box: tuple[float, float] = (1.0, 1.0)
    summary: str = ""
    defaults: Mapping[str, Any] = field(default_factory=dict)
    through: bool = False


@dataclass(frozen=True)
class GlyphHandle:
    """What a drawn glyph returns: its artists, the extent of their geometry in scene units (``x0, y0, x1, y1``) and
    its ports as placed (position and beam direction in degrees)."""

    artists: tuple[Any, ...]
    bbox: tuple[float, float, float, float]
    ports: Mapping[str, tuple[Point, float]]


_SPECS: dict[str, GlyphSpec] = {}
_FUNCS: dict[str, Callable[..., Any]] = {}
#: frames: shapes for what has no glyph of its own (a labelled box, a signal unit, a placeholder); found by
#: glyph_info and drawn like glyphs, but not glyphs of things: list_glyphs and the glyph sheets leave them out
_FRAME_SPECS: dict[str, GlyphSpec] = {}


def _default_ports(family: str, box: tuple[float, float]) -> dict[str, tuple[Point, float]]:
    w, h = box
    if family == "particles":
        return {}
    if family == "detectors":
        return {"in": ((-w / 2, 0.0), 0.0)}
    return {"in": ((-w / 2, 0.0), 0.0), "out": ((w / 2, 0.0), 0.0)}


def register_glyph(name: str, *, family: str, ports: Optional[Mapping[str, tuple[Point, float]]] = None,
          params: Optional[Mapping[str, type]] = None, box: tuple[float, float] = (1.0, 1.0),
          summary: str = "", through: bool = False) -> Callable[[Callable[..., Any]], Callable[..., GlyphHandle]]:
    """Register a glyph. The decorated function receives a :class:`Pen` (the drawing toolkit, in glyph coordinates,
    with the theme) and the drawn parameters as keywords, and returns the patches it made; the registered glyph is
    called as ``g(ax, at=(0, 0), size=1.0, angle=0.0, *, theme=None, mirror=False, **params) -> GlyphHandle``.

    ``ports`` maps a port name to its position in glyph coordinates and its beam direction in degrees; by default a
    glyph has ``in`` and ``out`` on the left and right edges of its box (detectors ``in`` only, particles none).
    ``through`` marks a glyph the beam passes through (a lens, a jet, a film): its beams run on to its centre, under
    its translucent body; other beams end at the ports."""
    if family not in FAMILIES:
        raise ValueError(f"unknown glyph family {family!r}; choose from {', '.join(FAMILIES)}")
    if name in _SPECS:
        raise ValueError(f"glyph {name!r} is already registered")
    port_map = _default_ports(family, box) if ports is None else dict(ports)
    spec_ports = {k: Port(k, (float(v[0][0]), float(v[0][1])), float(v[1])) for k, v in port_map.items()}

    def decorate(fn: Callable[..., Any]) -> Callable[..., GlyphHandle]:
        import inspect
        sig = inspect.signature(fn)
        defaults = {k: p.default for k, p in sig.parameters.items()
                    if p.kind is inspect.Parameter.KEYWORD_ONLY and p.default is not inspect.Parameter.empty}
        types = dict(params or {})
        missing = set(types) - set(defaults)
        if missing:
            raise TypeError(f"glyph {name!r}: drawn parameters without a default: {sorted(missing)}")
        spec = GlyphSpec(name=name, family=family, ports=spec_ports, params=types,  # type: ignore[arg-type]
                         box=(float(box[0]), float(box[1])), summary=summary, defaults=defaults, through=through)

        def drawn(ax: "Axes", at: Point = (0.0, 0.0), size: float = 1.0, angle: float = 0.0, *,
                  theme: Union[Theme, str, None] = None, mirror: bool = False, gid: Optional[str] = None,
                  **kw: Any) -> GlyphHandle:
            return draw_glyph(name, ax, at, size, angle, theme=theme, mirror=mirror, gid=gid, **kw)

        _SPECS[name] = spec
        _FUNCS[name] = fn
        drawn.__name__ = drawn.__qualname__ = fn.__name__
        drawn.__module__ = fn.__module__
        drawn.__doc__ = f"{summary}\n\nGlyph {name!r} ({family}); drawn parameters: " + \
            (", ".join(f"{k} ({t.__name__}, default {defaults[k]!r})" for k, t in types.items()) or "none") + "."
        return drawn

    return decorate


def list_glyphs(family: Optional[str] = None) -> list[GlyphSpec]:
    """The registered glyphs, by family (sources, optics, targets, detectors, particles) and in registration order."""
    if family is not None and family not in FAMILIES:
        raise ValueError(f"unknown glyph family {family!r}; choose from {', '.join(FAMILIES)}")
    order = {f: i for i, f in enumerate(FAMILIES)}
    specs = [s for s in _SPECS.values() if family is None or s.family == family]
    return sorted(specs, key=lambda s: order[s.family])          # sorted() is stable: registration order kept


def glyph_info(name: str) -> GlyphSpec:
    """The spec of the glyph (or frame) ``name``."""
    spec = _SPECS.get(name) or _FRAME_SPECS.get(name)
    if spec is None:
        near = sorted(_SPECS, key=lambda n: _distance(n, name))[:3]
        raise KeyError(f"no glyph {name!r}; nearest: {', '.join(near)} (viz.list_glyphs())")
    return spec


def glyph_names() -> tuple[str, ...]:
    """The names an element may draw: the glyphs, then the frames."""
    return tuple(_SPECS) + tuple(_FRAME_SPECS)


def ports_of(element: Any) -> dict[str, Port]:
    """An element's ports: its glyph's, with the element's own ``ports`` added or replacing them."""
    return {**glyph_info(element.glyph).ports, **dict(getattr(element, "ports", {}) or {})}


def _distance(a: str, b: str) -> int:
    """Levenshtein distance, for the suggestions of an unknown name."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


# ---------------------------------------------------------------------------------------------------------------------
# geometry without matplotlib: placed ports and boxes
# ---------------------------------------------------------------------------------------------------------------------

def _place(pt: Point, at: Point, size: float, angle: float, mirror: bool) -> Point:
    x, y = pt[0] * size, pt[1] * size * (-1.0 if mirror else 1.0)
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return (at[0] + c * x - s * y, at[1] + s * x + c * y)


def place_ports(spec: GlyphSpec, at: Point, size: float = 1.0, angle: float = 0.0,
                mirror: bool = False, extra: Optional[Mapping[str, Port]] = None) -> dict[str, tuple[Point, float]]:
    """The glyph's ports placed in a scene: ``{name: ((x, y), direction in degrees)}``; ``extra`` ports (an
    element's own) are added, or replace the glyph's of the same name."""
    out = {}
    for name, p in {**spec.ports, **dict(extra or {})}.items():
        a = (-p.angle if mirror else p.angle) + angle
        out[name] = (_place(p.at, at, size, angle, mirror), ((a + 180.0) % 360.0) - 180.0)
    return out


def element_box(spec: GlyphSpec, at: Point, size: float = 1.0, angle: float = 0.0,
                mirror: bool = False) -> tuple[float, float, float, float]:
    """The axis-aligned box ``(x0, y0, x1, y1)`` of the glyph's nominal box, placed."""
    w, h = spec.box
    pts = [_place((sx * w / 2, sy * h / 2), at, size, angle, mirror) for sx in (-1, 1) for sy in (-1, 1)]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return (min(xs), min(ys), max(xs), max(ys))


# ---------------------------------------------------------------------------------------------------------------------
# the drawing toolkit
# ---------------------------------------------------------------------------------------------------------------------

Colour = Optional[str]          # a role of the theme, or None for no colour


class Pen:
    """The drawing toolkit of a glyph: patches in glyph coordinates, coloured by role from the theme's tokens, with
    the theme's line weights. Each method returns the patch it made and keeps it, in drawing order, in
    :attr:`artists`."""

    def __init__(self, theme: Theme) -> None:
        import matplotlib.patches as mpatches
        from matplotlib.colors import to_rgba
        from matplotlib.path import Path
        self.theme = theme
        self.tokens = theme.tokens
        self.lines = theme.lines
        self._mp = mpatches
        self._Path = Path
        self._rgba = to_rgba
        self.artists: list[Any] = []

    # colours and weights ----------------------------------------------------------------------------------------------
    def colour(self, role: str, alpha: Optional[float] = None) -> Any:
        c = self.tokens[role]
        return c if alpha is None else self._rgba(c, alpha)

    def width(self, key: Union[str, float]) -> float:
        return float(self.lines[key]) if isinstance(key, str) else float(key)

    def _finish(self, patch: "Patch", fc: Colour, ec: Colour, lw: Union[str, float], ls: Any, fill_alpha: Optional[float],
                hatch: Optional[str], cap: str, join: str, alpha: Optional[float]) -> "Patch":
        patch.set_facecolor("none" if fc is None else self.colour(fc, fill_alpha))
        patch.set_edgecolor("none" if ec is None else self.colour(ec))
        patch.set_linewidth(0.0 if ec is None else self.width(lw))
        patch.set_linestyle(ls)
        patch.set_capstyle(cap)          # type: ignore[arg-type]
        patch.set_joinstyle(join)        # type: ignore[arg-type]
        if hatch is not None:
            patch.set_hatch(hatch)
        if alpha is not None:
            patch.set_alpha(alpha)
        self.artists.append(patch)
        return patch

    # shapes -----------------------------------------------------------------------------------------------------------
    def path(self, points: Sequence[Point], *, closed: bool = False, fc: Colour = None, ec: Colour = "ink",
             lw: Union[str, float] = "outline", ls: Any = "-", fill_alpha: Optional[float] = None,
             hatch: Optional[str] = None, cap: str = "round", join: str = "round",
             alpha: Optional[float] = None) -> "Patch":
        """A polyline (``closed=False``, never filled) or a polygon."""
        Path = self._Path
        pts = [(float(x), float(y)) for x, y in points]
        if closed:
            codes = [Path.MOVETO] + [Path.LINETO] * (len(pts) - 1) + [Path.CLOSEPOLY]
            verts = pts + [pts[0]]
        else:
            codes = [Path.MOVETO] + [Path.LINETO] * (len(pts) - 1)
            verts = pts
            fc = None
        patch = self._mp.PathPatch(Path(verts, codes))
        return self._finish(patch, fc, ec, lw, ls, fill_alpha, hatch, cap, join, alpha)

    def segments(self, segs: Iterable[tuple[Point, Point]], *, ec: str = "ink", lw: Union[str, float] = "outline",
                 ls: Any = "-", cap: str = "round", alpha: Optional[float] = None) -> "Patch":
        """Separate straight segments as one path."""
        Path = self._Path
        verts: list[Point] = []
        codes: list[Any] = []
        for a, b in segs:
            verts += [a, b]
            codes += [Path.MOVETO, Path.LINETO]
        patch = self._mp.PathPatch(Path(verts, codes))
        return self._finish(patch, None, ec, lw, ls, None, None, cap, "round", alpha)

    def curve(self, verts: Sequence[Point], codes: Sequence[int], *, fc: Colour = None, ec: Colour = "ink",
              lw: Union[str, float] = "outline", ls: Any = "-", fill_alpha: Optional[float] = None,
              hatch: Optional[str] = None, alpha: Optional[float] = None) -> "Patch":
        """A path of explicit vertices and codes (Bézier curves)."""
        patch = self._mp.PathPatch(self._Path(list(verts), list(codes)))
        return self._finish(patch, fc, ec, lw, "-" if ls is None else ls, fill_alpha, hatch, "round", "round", alpha)

    def rect(self, x0: float, y0: float, w: float, h: float, *, fc: Colour = "matter_fill", ec: Colour = "matter_line",
             lw: Union[str, float] = "outline", ls: Any = "-", fill_alpha: Optional[float] = None,
             hatch: Optional[str] = None, rounding: float = 0.0, alpha: Optional[float] = None) -> "Patch":
        """A rectangle with its lower left corner at (x0, y0), its corners rounded by ``rounding``."""
        if rounding > 0:
            r = min(rounding, w / 2, h / 2)
            patch: Patch = self._mp.FancyBboxPatch((x0 + r, y0 + r), w - 2 * r, h - 2 * r,
                                                   boxstyle=f"round,pad={r},rounding_size={r}")
        else:
            patch = self._mp.Rectangle((x0, y0), w, h)
        return self._finish(patch, fc, ec, lw, ls, fill_alpha, hatch, "round", "round", alpha)

    def circle(self, c: Point, r: float, *, fc: Colour = "matter_fill", ec: Colour = "matter_line",
               lw: Union[str, float] = "outline", ls: Any = "-", fill_alpha: Optional[float] = None,
               hatch: Optional[str] = None, alpha: Optional[float] = None) -> "Patch":
        return self._finish(self._mp.Circle(c, r), fc, ec, lw, ls, fill_alpha, hatch, "round", "round", alpha)

    def ellipse(self, c: Point, w: float, h: float, angle: float = 0.0, *, fc: Colour = None, ec: Colour = "ink",
                lw: Union[str, float] = "outline", ls: Any = "-", fill_alpha: Optional[float] = None,
                hatch: Optional[str] = None, alpha: Optional[float] = None) -> "Patch":
        """An ellipse of full width ``w`` and height ``h``, rotated by ``angle`` degrees."""
        patch = self._mp.Ellipse(c, w, h, angle=angle)
        return self._finish(patch, fc, ec, lw, ls, fill_alpha, hatch, "round", "round", alpha)

    def dots(self, centres: Sequence[Point], r: float, *, fc: Colour = "ink", ec: Colour = None,
             lw: Union[str, float] = "outline", fill_alpha: Optional[float] = None,
             alpha: Optional[float] = None) -> "Patch":
        """Circles of radius ``r`` at ``centres``, as one compound path."""
        from matplotlib.transforms import Affine2D
        unit = self._Path.unit_circle()
        paths = [Affine2D().scale(r).translate(cx, cy).transform_path(unit) for cx, cy in centres]
        patch = self._mp.PathPatch(self._Path.make_compound_path(*paths))
        return self._finish(patch, fc, ec, lw, "-", fill_alpha, None, "round", "round", alpha)

    def rects(self, boxes: Sequence[tuple[float, float, float, float]], *, fc: Colour = "matter_fill",
              ec: Colour = "matter_line", lw: Union[str, float] = "outline", fill_alpha: Optional[float] = None,
              alpha: Optional[float] = None) -> "Patch":
        """Rectangles ``(x0, y0, w, h)`` as one compound path."""
        Path = self._Path
        paths = [Path([(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x, y)],
                      [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.CLOSEPOLY]) for x, y, w, h in boxes]
        patch = self._mp.PathPatch(Path.make_compound_path(*paths))
        return self._finish(patch, fc, ec, lw, "-", fill_alpha, None, "round", "round", alpha)

    def arc(self, c: Point, r: Union[float, tuple[float, float]], theta1: float, theta2: float, *, ec: str = "ink",
            lw: Union[str, float] = "outline", ls: Any = "-", alpha: Optional[float] = None,
            rotate: float = 0.0) -> "Patch":
        """An open arc from ``theta1`` to ``theta2`` degrees (counter-clockwise) of a circle or, with ``r = (rx, ry)``,
        an ellipse, rotated by ``rotate`` degrees."""
        from matplotlib.transforms import Affine2D
        rx, ry = (r, r) if isinstance(r, (int, float)) else r
        t1, t2 = (theta1, theta2) if theta2 > theta1 else (theta2, theta1)
        unit = self._Path.arc(t1, t2)
        p = Affine2D().scale(rx, ry).rotate_deg(rotate).translate(*c).transform_path(unit)
        patch = self._mp.PathPatch(p)
        return self._finish(patch, None, ec, lw, ls, None, None, "round", "round", alpha)

    def arrow(self, a: Point, b: Point, *, ec: str = "ink", lw: Union[str, float] = "arrow", head: float = 0.09,
              both: bool = False, ls: Any = "-") -> list["Patch"]:
        """A straight arrow from ``a`` to ``b`` with a filled head of length ``head`` (both ends with ``both``)."""
        dx, dy = b[0] - a[0], b[1] - a[1]
        n = math.hypot(dx, dy) or 1.0
        ux, uy = dx / n, dy / n
        shaft_a = (a[0] + ux * head * 0.8, a[1] + uy * head * 0.8) if both else a
        shaft_b = (b[0] - ux * head * 0.8, b[1] - uy * head * 0.8)
        out = [self.path([shaft_a, shaft_b], ec=ec, lw=lw, ls=ls)]
        ends = [(b, (ux, uy))] + ([(a, (-ux, -uy))] if both else [])
        for tip, (vx, vy) in ends:
            base = (tip[0] - vx * head, tip[1] - vy * head)
            half = head * 0.45
            out.append(self.path([tip, (base[0] - vy * half, base[1] + vx * half),
                                  (base[0] + vy * half, base[1] - vx * half)], closed=True, fc=ec, ec=ec,
                                 lw="fine"))
        return out

    # curves -----------------------------------------------------------------------------------------------------------
    @staticmethod
    def wave(x0: float, x1: float, *, amp: float, cycles: float, y: float = 0.0, phase: float = 0.0,
             envelope: Optional[Callable[[float], float]] = None, n: int = 0) -> list[Point]:
        """Points of ``y + amp · env(x) · sin(2π cycles (x − x0)/(x1 − x0) + phase)`` from ``x0`` to ``x1``."""
        n = n or max(24, int(20 * cycles))
        out = []
        for i in range(n + 1):
            t = i / n
            x = x0 + t * (x1 - x0)
            env = envelope(t) if envelope is not None else 1.0
            out.append((x, y + amp * env * math.sin(2 * math.pi * cycles * t + phase)))
        return out

    @staticmethod
    def rotate(points: Sequence[Point], angle: float, about: Point = (0.0, 0.0)) -> list[Point]:
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        return [(about[0] + c * (x - about[0]) - s * (y - about[1]), about[1] + s * (x - about[0]) + c * (y - about[1]))
                for x, y in points]


def sin2(t: float) -> float:
    """The sin² envelope on [0, 1]."""
    return math.sin(math.pi * t) ** 2


def gaussian(t: float, width: float = 0.18) -> float:
    """A Gaussian envelope on [0, 1], centred, of rms ``width``."""
    return math.exp(-0.5 * ((t - 0.5) / width) ** 2)


# ---------------------------------------------------------------------------------------------------------------------
# drawing a glyph
# ---------------------------------------------------------------------------------------------------------------------

_GROUP: list[Any] = []


def element_group(gid: str, children: Sequence["Artist"]) -> "Artist":
    """One artist that draws ``children`` inside one SVG group of id ``gid`` (``<g id="element:jet">``), so that a
    figure's elements can be found in its SVG."""
    if not _GROUP:
        from matplotlib.artist import Artist
        from matplotlib.transforms import Bbox

        class ElementGroup(Artist):
            """The artists of one element, drawn as one group."""

            def __init__(self, gid: str, children: Sequence[Artist]) -> None:
                super().__init__()
                self.set_gid(gid)
                self._kids = list(children)

            def get_children(self) -> list[Artist]:
                return list(self._kids)

            def get_window_extent(self, renderer: Any = None) -> Bbox:
                boxes = [k.get_window_extent(renderer) for k in self._kids]
                boxes = [b for b in boxes if b.width > 0 or b.height > 0]
                return Bbox.union(boxes) if boxes else Bbox([[0, 0], [0, 0]])

            def draw(self, renderer: Any) -> None:
                if not self.get_visible():
                    return
                renderer.open_group("element", gid=self.get_gid())
                for kid in sorted(self._kids, key=lambda k: k.get_zorder()):
                    kid.draw(renderer)
                renderer.close_group("element")
                self.stale = False

        _GROUP.append(ElementGroup)
    return _GROUP[0](gid, children)  # type: ignore[no-any-return]


def glyph_transform(at: Point, size: float, angle: float, mirror: bool) -> Any:
    from matplotlib.transforms import Affine2D
    return Affine2D().scale(size, -size if mirror else size).rotate_deg(angle).translate(at[0], at[1])


def draw_glyph(name: str, ax: "Axes", at: Point = (0.0, 0.0), size: float = 1.0, angle: float = 0.0, *,
               theme: Union[Theme, str, None] = None, mirror: bool = False, gid: Optional[str] = None,
               zorder: float = 2.0, **params: Any) -> GlyphHandle:
    """Draw the glyph (or frame) ``name`` into ``ax`` at ``at`` (scene units), ``size`` times its box, rotated by
    ``angle`` degrees, mirrored across its x axis with ``mirror``; its artists go into one group of id ``gid``."""
    spec = glyph_info(name)
    th = theme if isinstance(theme, Theme) else get_theme(theme)
    unknown = set(params) - set(spec.defaults)
    if unknown:
        raise TypeError(f"glyph {name!r} has no drawn parameter {', '.join(sorted(unknown))}; "
                        f"its parameters are {', '.join(spec.params) or 'none'}")
    kw = {**spec.defaults, **params}
    pen = Pen(th)
    _FUNCS[name](pen, **kw)
    artists = pen.artists
    tr = glyph_transform(at, size, angle, mirror)
    full = tr + ax.transData
    x0 = y0 = math.inf
    x1 = y1 = -math.inf
    for a in artists:
        local = a.get_patch_transform() + tr
        ext = a.get_path().get_extents(local)
        x0, y0, x1, y1 = min(x0, ext.x0), min(y0, ext.y0), max(x1, ext.x1), max(y1, ext.y1)
        a.set_transform(full)
        a.set_zorder(zorder)
        a.axes = ax
        a.set_figure(ax.figure)
    group = element_group(gid or f"glyph:{name}", artists)
    group.set_zorder(zorder)
    ax.add_artist(group)
    if not artists:
        x0, y0, x1, y1 = at[0], at[1], at[0], at[1]
    return GlyphHandle(tuple(artists), (x0, y0, x1, y1), place_ports(spec, at, size, angle, mirror))


def frame(name: str, *, ports: Mapping[str, tuple[Point, float]], box: tuple[float, float],
          summary: str, through: bool = False) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Register a frame: drawn like a glyph (a :class:`Pen`, theme tokens only, no text), found by
    :func:`glyph_info`, but not listed among the glyphs."""
    spec_ports = {k: Port(k, (float(v[0][0]), float(v[0][1])), float(v[1])) for k, v in ports.items()}

    def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
        _FRAME_SPECS[name] = GlyphSpec(name=name, family="frames", ports=spec_ports, params={},
                                       box=(float(box[0]), float(box[1])), summary=summary, defaults={},
                                       through=through)
        _FUNCS[name] = fn
        return fn

    return decorate


@frame("box", ports={"in": ((-0.45, 0.0), 0.0), "out": ((0.45, 0.0), 0.0)}, box=(0.9, 0.56),
       summary="a labelled box: an element without a glyph of its own (a channel, an electronics unit)")
def _box(pen: Pen) -> None:
    pen.rect(-0.45, -0.28, 0.9, 0.56, fc="paper", ec="matter_line", lw="outline", rounding=0.08)
    pen.rect(-0.37, -0.2, 0.74, 0.4, fc="matter_fill", ec=None, rounding=0.05, fill_alpha=0.6)


@frame("unit", ports={"in": ((0.0, 0.25), -90.0), "in_l": ((-0.45, 0.0), 0.0), "out": ((0.45, 0.0), 0.0)},
       box=(0.9, 0.5), summary="a signal unit: coincidence electronics, a timing model; signal lines enter at the top")
def _unit(pen: Pen) -> None:
    pen.rect(-0.45, -0.25, 0.9, 0.5, fc="paper", ec="quiet", lw="outline", rounding=0.06)
    lo, hi = -0.08, 0.1
    pts: list[Point] = [(-0.36, lo)]
    for x in (-0.3, -0.18, -0.06, 0.06, 0.18):         # a pulse train: the signal's mark
        pts += [(x, lo), (x, hi), (x + 0.06, hi), (x + 0.06, lo)]
    pts.append((0.36, lo))
    pen.path(pts, ec="quiet", lw="fine", join="miter", cap="butt")


@frame("placeholder", ports={"in": ((-0.4, 0.0), 0.0), "out": ((0.4, 0.0), 0.0)}, box=(0.8, 0.6),
       summary="a placeholder: a part a scenario leaves unstated (drawn dashed and grey, with a ?)")
def _placeholder(pen: Pen) -> None:
    pen.rect(-0.4, -0.3, 0.8, 0.6, fc="paper", ec="quiet", lw="outline", ls=(0, (3.0, 2.0)), rounding=0.08)


@frame("end", ports={"in": ((-0.15, 0.0), 0.0)}, box=(0.3, 0.3),
       summary="an open end: a beam that leaves the drawing, labelled with its name")
def _end(pen: Pen) -> None:
    pen.path([(-0.06, 0.1), (0.06, 0.0), (-0.06, -0.1)], ec="quiet", lw="thin", join="miter")


@frame("table", ports={}, box=(0.6, 0.2), summary="an anchor for labels, drawn as nothing (a scenario's conditions, "
                                                   "the free field a beam passes)")
def _table(pen: Pen) -> None:
    return None


@frame("pass", ports={"in": ((-0.3, 0.0), 0.0), "out": ((0.3, 0.0), 0.0)}, box=(0.6, 0.2), through=True,
       summary="a point the beam passes, drawn as nothing: the free field of a scenario with no emitter")
def _pass(pen: Pen) -> None:
    return None


#: the frames: shapes for what has no glyph of its own
FRAMES: tuple[str, ...] = tuple(_FRAME_SPECS)

# the families register their glyphs on import
from . import detectors as detectors  # noqa: E402,F401
from . import optics as optics  # noqa: E402,F401
from . import particles as particles  # noqa: E402,F401
from . import sources as sources  # noqa: E402,F401
from . import targets as targets  # noqa: E402,F401
