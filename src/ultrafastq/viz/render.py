# SPDX-License-Identifier: MIT
"""Drawing scenes: to a matplotlib Axes, to SVG text and PNG bytes, and in a notebook.

:func:`render` draws a scene in a fixed order: layout, axes, beams (a halo and a core in the colour of what they carry,
with the role's second cue), glyphs, insets, labels (their look set by their provenance). Without ``ax`` it builds a
figure of the class :class:`VizFigure` outside pyplot, sized by the theme, so that no figure manager holds it; with
``ax`` it draws into that axes and leaves the figure alone. :func:`to_svg` and :func:`to_png` give the same bytes for
the same scene. :func:`notebook` registers the display formatters with IPython; it never runs at import.

matplotlib is imported on the first draw, never at import.
"""

from __future__ import annotations

import io
import math
import re
import time
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional, Sequence, Union, cast

import numpy as np

from .glyphs import draw_glyph, element_box, element_group, glyph_info
from .layout import (
    INSET_SLOT,
    LINESPACING,
    PlacedLabels,
    Placement,
    TextMetrics,
    beam_route,
    ensure_layout,
    layout_card,
    place_labels,
    scene_extent,
)
from .scene import Element, Inset, Scene
from .style import STYLE_CUES, Theme, active_theme, colour_of, get_theme, style
from .text import typeset

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["render", "to_svg", "to_png", "notebook", "figure_svg", "figure_png", "notebook_png", "compact_svg",
           "inline_svg", "glyph_sheet", "FONT_FALLBACK", "SERIF_FALLBACK", "MARGIN", "RECORD_KINDS", "NOTEBOOK_DPI",
           "NOTEBOOK_FORMATS"]

MARGIN = 0.3                     # scene units around a scene's extent
FONT_FALLBACK = "'DejaVu Sans', Arial, Helvetica, sans-serif"
#: the paper theme's
SERIF_FALLBACK = "'DejaVu Serif', 'Times New Roman', Times, serif"

_FIG_CLASS: list[Any] = []


def _viz_figure_class() -> Any:
    """The class of the figures viz builds (created on first use, so that importing viz imports no matplotlib)."""
    if not _FIG_CLASS:
        from matplotlib.figure import Figure

        class VizFigure(Figure):
            """A figure built by viz, outside pyplot: it keeps its scene, its theme and its record (what it shows,
            where its values come from, how long it took), and its one-sentence description."""

            viz_scene: Optional[Scene] = None
            viz_theme: str = "notebook"
            viz_record: dict[str, Any] = {}

            @property
            def description(self) -> str:
                """The figure's one-sentence description (its alt text): its scene's, else its record's (a strip,
                a small multiple)."""
                if self.viz_scene is not None and self.viz_scene.description:
                    return self.viz_scene.description
                return str((self.viz_record or {}).get("description") or "")

        VizFigure.__module__ = __name__
        _FIG_CLASS.append(VizFigure)
    return _FIG_CLASS[0]


def __getattr__(name: str) -> Any:
    if name == "VizFigure":
        return _viz_figure_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _new_figure(width_in: float, height_in: float, theme: Theme) -> "Figure":
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = _viz_figure_class()(figsize=(max(width_in, 0.5), max(height_in, 0.3)), dpi=100)
    FigureCanvasAgg(fig)
    fig.viz_theme = theme.name
    fig.patch.set_facecolor(theme.tokens["paper"])
    return fig  # type: ignore[no-any-return]


def _resolve(theme: Optional[str], ax: Optional["Axes"]) -> Theme:
    if theme is not None:
        return get_theme(theme)
    if ax is not None and getattr(ax.figure, "viz_theme", None):
        return get_theme(ax.figure.viz_theme)  # type: ignore[union-attr]
    act = active_theme()
    return act if act is not None else get_theme("notebook")


# ---------------------------------------------------------------------------------------------------------------------
# the public calls
# ---------------------------------------------------------------------------------------------------------------------

def render(scene: Scene, ax: Optional["Axes"] = None, *, theme: Optional[str] = None,
           show_equations: bool = False) -> "Axes":
    """Draw a scene. Without ``ax``, into a new :class:`VizFigure` sized by the theme; with ``ax``, into that axes, the
    figure left alone. Returns the axes. ``show_equations`` prints a mechanism scene's equations under its panels."""
    th = _resolve(theme, ax)
    t0 = time.perf_counter()
    with style(th.name):
        if scene.layout in ("mechanism", "result"):
            from .mechanism_render import render_mechanism
            from .scene import MechanismScene, ResultScene
            want = MechanismScene if scene.layout == "mechanism" else ResultScene
            if not isinstance(scene, want):
                raise ValueError(f"the {scene.layout} layout is the layout of a {want.__name__}")
            out = render_mechanism(scene, ax, th, show_equations=show_equations)
        elif scene.layout == "explain":
            from .explain_render import render_explain
            from .scene import ExplainScene
            if not isinstance(scene, ExplainScene):
                raise ValueError("the explain layout is the layout of an ExplainScene")
            out = render_explain(scene, ax, th, show_equations=show_equations)
        elif scene.layout == "grid":
            out = _render_grid(scene, ax, th)
        elif scene.layout == "card":
            out = _render_card(scene, ax, th)
        else:
            out = _render_scene(ensure_layout(scene), ax, th)
    fig = out.figure
    if ax is None and fig is not None:
        setattr(fig, "viz_scene", scene)
        setattr(fig, "viz_record", _record(scene, (time.perf_counter() - t0) * 1e3))
    return out


def to_svg(scene: Scene, *, theme: Optional[str] = None, compact: bool = True) -> str:
    """The scene as SVG text: text kept as text, a sans-serif fallback after DejaVu Sans, the same bytes for the same
    scene. ``compact`` (the default) writes path data on one line with two decimals of a point, no indentation and
    single quotes: the same picture in 13 to 30 % fewer bytes; ``compact=False`` gives matplotlib's own layout."""
    ax = render(scene, theme=theme)
    return figure_svg(ax.figure, compact=compact)  # type: ignore[arg-type]


def to_png(scene: Scene, *, dpi: int = 100, theme: Optional[str] = None) -> bytes:
    """The scene as PNG bytes at ``dpi``, the same bytes for the same scene."""
    ax = render(scene, theme=theme)
    return figure_png(ax.figure, dpi=dpi)  # type: ignore[arg-type]


def figure_svg(fig: "Figure", *, compact: bool = True) -> str:
    """A viz figure as SVG text, saved in its theme (fixed hash salt, no date), its fonts with a sans-serif fallback."""
    buf = io.StringIO()
    with style(getattr(fig, "viz_theme", "notebook")):
        fig.savefig(buf, format="svg", metadata={"Date": None})
    svg = _font_fallback(buf.getvalue())
    return compact_svg(svg) if compact else svg


#: the deflate strategy of a figure's PNG: zlib's default (``Z_DEFAULT_STRATEGY``)
PNG_STRATEGY = 0


def figure_png(fig: "Figure", *, dpi: int = 100) -> bytes:
    """A viz figure as PNG bytes, saved in its theme without the software stamp.

    The pixels are deflated with zlib's default strategy. A PNG encoder that is not told a strategy chooses the
    filtered one for a full-colour image, which stores the line art of a figure in about 1.4 times the bytes."""
    buf = io.BytesIO()
    with style(getattr(fig, "viz_theme", "notebook")):
        fig.savefig(buf, format="png", dpi=dpi, metadata={"Software": None}, pil_kwargs={"compress_type": PNG_STRATEGY})
    return buf.getvalue()


#: the resolution of a figure a notebook stores as PNG: twice the 72 dpi of matplotlib's inline figures
NOTEBOOK_DPI = 144
#: the formats :func:`notebook` stores a figure in: PNG, which every notebook viewer shows (GitHub's included), and SVG
NOTEBOOK_FORMATS = ("png", "svg")
#: a figure keeps its palette of 256 colours when 99 % of its pixels move by at most this many of 255 levels
PALETTE_TOLERANCE = 8


def notebook_png(fig: "Figure") -> bytes:
    """A viz figure as the PNG a notebook stores: :data:`NOTEBOOK_DPI` dpi, opaque on the theme's background, with a
    palette of at most 256 colours, the same bytes for the same figure.

    The palette is exact for a figure of at most 256 colours. A figure of more colours (its antialiased edges, a colour
    map) is reduced to 256 when that moves 99 % of its pixels by at most :data:`PALETTE_TOLERANCE` of 255 levels,
    which stores it in about 40 % of the bytes of its full colours; a figure the palette would change more keeps its
    full colours."""
    from matplotlib.colors import to_rgba
    from PIL import Image
    im = Image.open(io.BytesIO(figure_png(fig, dpi=NOTEBOOK_DPI)))
    if im.mode == "RGBA" and int(np.asarray(im.getchannel("A")).min()) < 255:    # on the figure's own background
        bg = tuple(int(round(255 * c)) for c in to_rgba(fig.get_facecolor())[:3])
        full = Image.alpha_composite(Image.new("RGBA", im.size, (*bg, 255)), im).convert("RGB")
    else:
        full = im.convert("RGB")
    colours = cast(Optional[list[tuple[int, tuple[int, int, int]]]], full.getcolors(256))
    if colours is not None:                              # exact
        flat = [v for _, rgb in colours for v in rgb]
        palette = Image.new("P", (1, 1))
        palette.putpalette(flat + flat[:3] * (256 - len(colours)))
        out = full.quantize(palette=palette, dither=Image.Dither.NONE)
    else:
        out = full.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
        moved = np.abs(np.asarray(out.convert("RGB"), dtype=np.int16) - np.asarray(full, dtype=np.int16)).max(axis=-1)
        if np.percentile(moved, 99) > PALETTE_TOLERANCE:
            out = full
    buf = io.BytesIO()
    out.save(buf, format="PNG", compress_level=9)
    return buf.getvalue()


# ---------------------------------------------------------------------------------------------------------------------
# a scene
# ---------------------------------------------------------------------------------------------------------------------

def _scale_for(ax: Optional["Axes"], width: float, height: float, th: Theme) -> float:
    """Inches per scene unit: the theme's unit, narrowed to the theme's width; or what a given axes allows."""
    if ax is None:
        return min(th.unit_in, th.width_in / max(width, 1e-9))
    fig = ax.figure
    pos = ax.get_position()
    w_in = pos.width * fig.get_figwidth()             # type: ignore[union-attr]
    h_in = pos.height * fig.get_figheight()           # type: ignore[union-attr]
    return min(w_in / max(width, 1e-9), h_in / max(height, 1e-9))


def _placed_labels(scene: Scene, ax: Optional["Axes"], th: Theme) -> tuple[PlacedLabels, tuple[float, float, float,
                                                                                                    float], float]:
    """Place the labels at the scale the figure will have.

    Into a new figure, the elements and beams fix the scale (the theme's unit, narrowed so that they fit the theme's
    width) and the labels are placed once; a label that sticks out widens the figure rather than shrinking the
    scale, so the drawn text is exactly the text that was placed. Into a given axes the scale also depends on the
    labels' extent, so placement and scale are iterated (damped) to agreement."""
    ext = scene_extent(scene)
    scale = _scale_for(ax, ext[2] - ext[0] + 2 * MARGIN, ext[3] - ext[1] + 2 * MARGIN, th)
    metrics = TextMetrics(th, scale)
    placed = place_labels(scene, metrics)

    def title_height(m: TextMetrics) -> float:
        return m.size(scene.title, float(th.sizes["title"]), "bold")[1] + 0.12 if scene.title else 0.0

    if ax is not None:
        for _ in range(6):
            full = scene_extent(scene, placed)
            new = _scale_for(ax, full[2] - full[0] + 2 * MARGIN,
                             full[3] - full[1] + 2 * MARGIN + title_height(metrics), th)
            if new >= 0.998 * scale:
                break
            scale = max(new, 0.85 * scale)
            metrics = metrics.with_scale(scale)
            placed = place_labels(scene, metrics)
    full = scene_extent(scene, placed)
    return placed, (full[0], full[1], full[2], full[3] + title_height(metrics)), scale


def _frame(scene: Scene, ax: Optional["Axes"], th: Theme) -> tuple[Any, Any, float, list[tuple[Any, ...]],
                                                                      tuple[float, float, float, float]]:
    """A drawing's labels, extent, scale, the block under it, and its frame (scene units, margins included)."""
    placed, ext, scale = _placed_labels(scene, ax, th)
    metrics = TextMetrics(th, scale)
    block = _under_block(scene, ext, metrics, th)
    if block:
        ext = (ext[0], ext[1] - block[-1][-1], ext[2], ext[3])
    # the title and the lines under the drawing widen the figure rather than leave it: nothing is cut at its edge
    right = ext[2]
    if scene.title:
        right = max(right, ext[0] + metrics.size(scene.title, float(th.sizes["title"]), "bold")[0])
    small = float(th.sizes["small"])
    for kind, what, x, _, _ in block:
        if kind == "role":
            right = max(right, x + 0.55 + metrics.size(what, small)[0])
        elif kind in ("text", "note"):
            right = max(right, x + metrics.size(what, small)[0])
    ext = (ext[0], ext[1], right, ext[3])
    return placed, ext, scale, block, (ext[0] - MARGIN, ext[1] - MARGIN, ext[2] + MARGIN, ext[3] + MARGIN)


def drawing_size(scene: Scene, theme: Optional[str] = None) -> tuple[float, float]:
    """The size (inches) of a drawing's own figure: what :func:`render` gives a beamline scene without an axes."""
    th = get_theme(theme) if isinstance(theme, str) or theme is None else theme
    _placed, _ext, scale, _block, (x0, y0, x1, y1) = _frame(ensure_layout(scene), None, th)
    return float((x1 - x0) * scale), float((y1 - y0) * scale)


def _render_scene(scene: Scene, ax: Optional["Axes"], th: Theme) -> "Axes":
    placed, ext, scale, block, (x0, y0, x1, y1) = _frame(scene, ax, th)
    if ax is None:
        fig = _new_figure((x1 - x0) * scale, (y1 - y0) * scale, th)
        ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
        ax.set_aspect("equal", adjustable="box")
    else:
        ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_axis_off()
    _draw_beams(ax, scene, th)
    for e in scene.elements:
        _draw_element(ax, e, th)
        if e.inset is not None:
            assert e.at is not None
            spec = glyph_info(e.glyph)
            bx = element_box(spec, e.at, e.size, e.angle, e.mirror)
            w, h = INSET_SLOT
            cx = (bx[0] + bx[2]) / 2
            slot = (cx - w / 2, bx[3] + 0.35, cx + w / 2, bx[3] + 0.35 + h)
            _draw_inset(ax, e.inset, (slot[0] + 0.46, slot[1] + 0.36, slot[2] - 0.06, slot[3] - 0.06), th, e.id)
    _draw_frames(ax, scene, placed, th)
    _draw_placements(ax, placed, th)
    if block:
        _draw_under_block(ax, block, th)
    if scene.title:
        ax.text(ext[0], ext[3], scene.title, ha="left", va="top", fontsize=th.sizes["title"], fontweight="bold",
                color=th.tokens["ink"], zorder=4, gid="title")
        if not ax.get_title():                  # the axes title names the figure (ax.get_title()); drawn above
            ax.set_title(scene.title, visible=False)
    return ax


def grey_theme(th: Theme) -> Theme:
    """The theme an element the library does not model is drawn in: every colour role in grey (lines in the quiet
    token, fills in a light grey), the paper kept."""
    from dataclasses import replace as _replace
    from types import MappingProxyType

    from .style import FIELD_ROLES
    tok = dict(th.tokens)
    for role in FIELD_ROLES + ("matter_line", "ink", "good", "warning", "critical"):
        tok[role] = th.tokens["quiet"]
    tok["matter_fill"] = th.tokens["grid"]
    return _replace(th, tokens=MappingProxyType(tok))


def _draw_element(ax: "Axes", e: Element, th: Theme) -> None:
    assert e.at is not None
    look = th if e.look == "normal" else grey_theme(th)
    draw_glyph(e.glyph, ax, e.at, e.size, e.angle, theme=look, mirror=e.mirror, gid=f"element:{e.id}", **e.params)
    name = next((lab for lab in e.labels if lab.role == "name"), None)
    # the "?" of a part nothing states; a part the record states but the library does not model (a detector of the
    # experiment's own) keeps the dashed frame without it
    if e.look == "placeholder" and (name is None or name.provenance == "unstated"):
        ax.text(e.at[0], e.at[1], "?", ha="center", va="center", fontsize=th.sizes["title"], fontweight="bold",
                color=th.tokens["quiet"], zorder=2.5, gid=f"placeholder:{e.id}")


def _draw_frames(ax: "Axes", scene: Scene, placed: PlacedLabels, th: Theme) -> None:
    """The groups' frames: dashed rounded rectangles around their members and their labels."""
    from matplotlib.patches import FancyBboxPatch
    for gid, (x0, y0, x1, y1) in placed.frames:
        ax.add_patch(FancyBboxPatch((x0 + 0.04, y0 + 0.04), x1 - x0 - 0.08, y1 - y0 - 0.08,
                                    boxstyle="round,pad=0.04,rounding_size=0.12", facecolor="none",
                                    edgecolor=th.tokens["quiet"], linewidth=th.lines["fine"] + 0.2,
                                    linestyle=(0, (4.0, 2.5)), zorder=0.8, gid=f"group:{gid}"))


# ---------------------------------------------------------------------------------------------------------------------
# under the drawing: the legend and the footnotes
# ---------------------------------------------------------------------------------------------------------------------

FOOTNOTE_WRAP = 90               # characters a footnote line holds
FOOTNOTE_MAX = 640               # characters of a footnote drawn; Scene.footnotes keeps the full text


def _short(text: str, n: int = FOOTNOTE_MAX) -> str:
    """The footnote as drawn: whole, wrapped by the caller; a note beyond ``n`` characters is cut at a word boundary."""
    if len(text) <= n:
        return text
    cut = text[: n - 1]
    return (cut.rsplit(" ", 1)[0] if " " in cut else cut).rstrip(" ,;:") + " …"


def _under_block(scene: Scene, ext: tuple[float, float, float, float], metrics: TextMetrics,
                 th: Theme) -> list[tuple[Any, ...]]:
    """What goes under a drawing, laid out from its bottom edge down: the legend's role samples in a row, its lines
    of text, then the footnotes in two columns. Each entry ends with its bottom offset below ``ext[1]``."""
    import textwrap

    from .layout import superscript
    if not scene.legend and not scene.footnotes:
        return []
    small = float(th.sizes["small"])
    width = max(ext[2] - ext[0], th.width_in / metrics.scale - 2 * MARGIN)     # the theme's width at least
    line_h = metrics.size("Xg", small)[1] * 1.25
    y = 0.25
    out: list[tuple[Any, ...]] = []
    # a role may carry the words it is shown with after a colon ("harmonic:X-ray photons")
    roles = [x for x in scene.legend if x.split(":", 1)[0] in STYLE_CUES
             and x.split(":", 1)[0] in ("driver", "field2", "harmonic", "electron", "quantum", "signal")]
    texts = [x for x in scene.legend if x not in roles]
    x = ext[0]
    if roles:
        y += line_h * 0.5
        for role in roles:
            w = metrics.size(role.split(":", 1)[-1], small)[0]
            if x + 0.55 + w > ext[0] + width and x > ext[0]:
                x, y = ext[0], y + line_h
            out.append(("role", role, x, y, y + line_h * 0.5))
            x += 0.55 + w + 0.3
        y += line_h * 0.5
    for text in texts:
        chars = max(30, int(width / max(metrics.size("n", small)[0], 1e-6)))
        for k, line in enumerate(textwrap.wrap(text, chars) or [""]):
            y += line_h
            out.append(("text", line, ext[0], y, y))
    if scene.footnotes:
        y += line_h * 0.4
        col_w = width / 2.0
        chars = max(30, min(FOOTNOTE_WRAP, int((col_w - 0.2) / max(metrics.size("n", small)[0], 1e-6))))
        notes: list[list[str]] = []
        for i, note in enumerate(scene.footnotes, 1):
            wrapped = textwrap.wrap(_short(typeset(note)), chars - 3) or [""]
            notes.append([f"{superscript(i)} {wrapped[0]}"] + [f"   {w}" for w in wrapped[1:]])
        total = sum(len(n) for n in notes)
        split, run = len(notes), 0                      # whole footnotes per column, the first column the longer
        for k, n in enumerate(notes):
            run += len(n)
            if run >= total / 2:
                split = k + 1
                break
        cols = ([ln for n in notes[:split] for ln in n], [ln for n in notes[split:] for ln in n])
        for col, chunk in enumerate(cols):
            yy = y
            for line in chunk:
                yy += line_h
                out.append(("note", line, ext[0] + col * col_w, yy, yy))
        y += line_h * max(len(cols[0]), len(cols[1]))
    out.append(("end", None, ext[0], y, y + 0.05))
    return out


def _draw_under_block(ax: "Axes", block: list[tuple[Any, ...]], th: Theme) -> None:
    from matplotlib.lines import Line2D
    top = ax.get_ylim()[0] + MARGIN + block[-1][-1]          # the drawing's bottom edge
    small = th.sizes["small"]
    for kind, what, x, y, _ in block:
        yy = top - y
        if kind == "role":
            what, _, shown = what.partition(":")             # the role, and the words it is shown with
            shown = shown or what
            colour = colour_of(what, th.name)
            cue = STYLE_CUES[what]
            if what != "signal":
                ax.add_line(Line2D([x, x + 0.45], [yy, yy], color=colour, alpha=0.25, linewidth=th.lines["halo"] * 0.6,
                                   solid_capstyle="butt", zorder=3.0))
            ax.add_line(Line2D([x, x + 0.45], [yy, yy], color=colour, linewidth=th.lines[cue.width],
                               linestyle=cast(Any, cue.linestyle), solid_capstyle="butt", zorder=3.1,
                               gid=f"legend:{what}"))
            # the role's own marks on its swatch, as the beams carry them
            if cue.marker == "ticks":
                for tx in (x + 0.12, x + 0.225, x + 0.33):
                    ax.add_line(Line2D([tx, tx], [yy - 0.06, yy + 0.06], color=colour, linewidth=th.lines["thin"],
                                       solid_capstyle="butt", zorder=3.2))
            elif cue.marker == "ellipses":
                from matplotlib.patches import Ellipse
                ax.add_patch(Ellipse((x + 0.225, yy), 0.13, 0.06, facecolor=th.tokens["paper"], edgecolor=colour,
                                     linewidth=th.lines["fine"] + 0.2, zorder=3.2))
            ax.text(x + 0.55, yy, shown, ha="left", va="center", fontsize=small, color=th.tokens["ink"], zorder=4.0)
        elif kind in ("text", "note"):
            ax.text(x, yy, what, ha="left", va="center", fontsize=small, color=th.tokens["quiet"], zorder=4.0,
                    gid="footnote" if kind == "note" else "legend")


def _beam_markers(pts: Sequence[tuple[float, float]], spacing: float) -> list[tuple[float, float, float]]:
    """Points every ``spacing`` along a polyline, with the direction there (radians); none within half a spacing of
    its ends."""
    out = []
    carry = spacing / 2
    for (ax_, ay), (bx, by) in zip(pts, pts[1:]):
        seg = math.hypot(bx - ax_, by - ay)
        if seg <= 0:
            continue
        ang = math.atan2(by - ay, bx - ax_)
        d = carry
        while d < seg - 1e-9:
            t = d / seg
            out.append((ax_ + t * (bx - ax_), ay + t * (by - ay), ang))
            d += spacing
        carry = d - seg
    total = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
    return out if total > spacing else []


def offset_polyline(pts: Sequence[tuple[float, float]], d: float) -> list[tuple[float, float]]:
    """A polyline moved ``d`` scene units to its left (a parallel line), its corners mitred."""
    if abs(d) < 1e-12 or len(pts) < 2:
        return list(pts)
    normals = []
    for (ax_, ay), (bx, by) in zip(pts, pts[1:]):
        n = math.hypot(bx - ax_, by - ay) or 1.0
        normals.append((-(by - ay) / n, (bx - ax_) / n))
    out = []
    for i, (px, py) in enumerate(pts):
        if i == 0:
            nx, ny = normals[0]
        elif i == len(pts) - 1:
            nx, ny = normals[-1]
        else:
            (n1x, n1y), (n2x, n2y) = normals[i - 1], normals[i]
            mx, my = n1x + n2x, n1y + n2y
            dot = mx * n1x + my * n1y
            nx, ny = (mx / dot, my / dot) if abs(dot) > 1e-9 else (n1x, n1y)
        out.append((px + d * nx, py + d * ny))
    return out


#: the distance between the parallel lines of a beam that carries several roles
PARALLEL = 0.075


def _draw_beams(ax: "Axes", scene: Scene, th: Theme) -> None:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Ellipse
    bundles: dict[tuple[tuple[str, str], tuple[str, str]], list[Any]] = {}
    for b in scene.beams:
        bundles.setdefault((b.src, b.dst), []).append(b)
    for b in scene.beams:
        bundle = bundles[(b.src, b.dst)]
        k, n = bundle.index(b), len(bundle)
        pts = offset_polyline(beam_route(scene, b), (k - (n - 1) / 2) * PARALLEL)
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        colour = colour_of(b.carries, th.name)
        cue = STYLE_CUES[b.carries if b.carries in STYLE_CUES else "driver"]
        arts: list[Any] = []
        if b.carries != "signal":
            arts.append(Line2D(xs, ys, color=colour, alpha=0.25, linewidth=th.lines["halo"] * (1.0 if n == 1 else 0.45),
                               solid_capstyle="butt", solid_joinstyle="round"))
        arts.append(Line2D(xs, ys, color=colour, linewidth=th.lines[cue.width], linestyle=cast(Any, cue.linestyle),
                           solid_capstyle="butt", dash_capstyle="round", solid_joinstyle="round"))
        if cue.marker == "ticks":
            for x, y, a in _beam_markers(pts, 0.16):
                nx, ny = -math.sin(a) * 0.07, math.cos(a) * 0.07
                arts.append(Line2D([x - nx, x + nx], [y - ny, y + ny], color=colour, linewidth=th.lines["thin"],
                                   solid_capstyle="butt"))
        elif cue.marker == "ellipses":
            for x, y, a in _beam_markers(pts, 0.42):
                arts.append(Ellipse((x, y), 0.13, 0.06, angle=math.degrees(a), facecolor=th.tokens["paper"],
                                    edgecolor=colour, linewidth=th.lines["fine"] + 0.2))
        for art in arts:
            art.set_transform(ax.transData)
            art.axes = ax
            art.set_figure(ax.figure)
            art.set_zorder(1.0)
        group = element_group(f"beam:{b.src[0]}.{b.src[1]}-{b.dst[0]}.{b.dst[1]}", arts)
        group.set_zorder(1.0)
        ax.add_artist(group)


def _draw_placements(ax: "Axes", placed: Union[PlacedLabels, Sequence[Placement]], th: Theme,
                     prefix: str = "label") -> None:
    from matplotlib.patches import FancyBboxPatch
    tok = th.tokens
    count: dict[str, int] = {}
    for p in placed:
        if p.leader is not None:
            (lx0, ly0), (lx1, ly1) = p.leader
            ax.plot([lx0, lx1], [ly0, ly1], color=tok["quiet"], linewidth=th.lines["leader"], zorder=3.9,
                    solid_capstyle="round", gid=f"leader:{p.label.anchor}:{count.get(p.label.anchor, 0)}")
        k = count.get(p.label.anchor, 0)
        count[p.label.anchor] = k + 1
        ax.text(p.x, p.y, p.text, ha="center", va="center", fontsize=p.size, fontweight=p.weight,
                fontstyle=p.style, color=tok[p.colour], zorder=4.0, gid=f"{prefix}:{p.label.anchor}:{k}",
                linespacing=LINESPACING, multialignment="left" if p.label.role == "note" else "center")
        if p.frame == "badge":
            x0, y0, x1, y1 = p.box
            ax.add_patch(FancyBboxPatch((x0 + 0.02, y0 + 0.02), x1 - x0 - 0.04, y1 - y0 - 0.04,
                                        boxstyle="round,pad=0.02,rounding_size=0.05", facecolor=tok["paper"],
                                        edgecolor=tok["quiet"], linewidth=th.lines["fine"], zorder=3.95))
        elif p.frame is not None:
            # inset within the label's box: 1 pt of paper between neighbouring frames
            x0, y0, x1, y1 = p.box
            ax.add_patch(FancyBboxPatch((x0 + 0.027, y0 + 0.027), x1 - x0 - 0.054, y1 - y0 - 0.054,
                                        boxstyle="round,pad=0.02,rounding_size=0.03", facecolor="none",
                                        edgecolor=tok["quiet"], linewidth=th.lines["fine"],
                                        linestyle=(0, (3.0, 2.0)) if p.frame == "assumed" else (0, (4.0, 1.5, 1.0, 1.5)),
                                        zorder=3.95))


# ---------------------------------------------------------------------------------------------------------------------
# insets
# ---------------------------------------------------------------------------------------------------------------------

def _colormap(th: Theme, role: str) -> Any:
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(f"viz_{th.name}_{role}", [th.tokens["paper"], th.tokens[role]])


def _draw_inset(ax: "Axes", inset: Inset, box: tuple[float, float, float, float], th: Theme, eid: str) -> "Axes":
    tok = th.tokens
    role = inset.role if inset.role is not None and inset.role in tok else "ink"
    colour = tok[role]
    small = th.sizes["small"]
    iax = ax.inset_axes((box[0], box[1], box[2] - box[0], box[3] - box[1]), transform=ax.transData, zorder=3.0)
    iax.set_gid(f"inset:{eid}")
    d = inset.data
    if inset.kind == "line":
        iax.plot(d["x"], d["y"], color=colour, linewidth=th.lines["thin"], solid_joinstyle="round")
    elif inset.kind == "bars":
        x = d["x"]
        width = 0.7 * (float(min(abs(x[1:] - x[:-1]))) if len(x) > 1 else 1.0)
        iax.bar(x, d["y"], width=width, color=colour, linewidth=0)
    elif inset.kind == "ellipse":
        from matplotlib.patches import Ellipse
        centres = d["centre"] if "centre" in d else d["center"]      # the layer's spelling, and the earlier key
        for c, w, h, a in zip(centres.reshape(-1, 2), d["width"].ravel(), d["height"].ravel(),
                              d["angle"].ravel()):
            iax.add_patch(Ellipse((float(c[0]), float(c[1])), float(w), float(h), angle=float(a), facecolor=colour,
                                  alpha=0.25, edgecolor="none"))
            iax.add_patch(Ellipse((float(c[0]), float(c[1])), float(w), float(h), angle=float(a), facecolor="none",
                                  edgecolor=colour, linewidth=th.lines["thin"], hatch="////"))
        iax.set_aspect("equal", adjustable="datalim")
    elif inset.kind == "image":
        z = np.asarray(d["z"], float)
        top = float(np.nanmax(np.abs(z))) if z.size else 0.0
        signed = top > 0 and float(np.nanmin(z)) < -1e-3 * top and not d.get("magnitude", False)
        if signed:
            # a signed image (a Wigner function with its negative regions): the diverging map, zero at the paper
            # colour, as every signed panel of the visual layer is drawn; a magnitude on a log scale (``magnitude``:
            # log₁₀|D|², which crosses zero at its arbitrary unit) keeps the sequential map
            from .style import colour_map
            mesh = iax.pcolormesh(d["x"], d["y"], z, cmap=colour_map("diverging", th.name), vmin=-top, vmax=top,
                                  shading="auto", rasterized=True)
        else:
            mesh = iax.pcolormesh(d["x"], d["y"], z, cmap=_colormap(th, role), shading="auto", rasterized=True)
        mesh.set_rasterized(True)
        # equal aspect only where both axes are one quantity (x and p, two pixels' indices); an image of a harmonic
        # order against an intensity keeps the inset's shape
        if inset.aspect == "equal" or (inset.aspect != "auto" and _same_quantity(inset.xlabel, inset.ylabel)):
            iax.set_aspect("equal", adjustable="box")
        if d.get("matrix", False):                        # a matrix: row 0 at the top (integer ticks below)
            iax.invert_yaxis()
        lo_z, hi_z = (float(np.nanmin(z)), float(np.nanmax(z))) if z.size else (0.0, 0.0)
        if abs(lo_z) < 1e-9 * abs(hi_z):                  # a negligible minimum (6.2e−90 of a Gaussian's tail) is 0
            lo_z = 0.0
        # the image's range above it, as no colour bar fits an inset
        iax.text(1.0, 1.02, f"colour: {_short_num(lo_z)} … {_short_num(hi_z)}", transform=iax.transAxes,
                 ha="right", va="bottom", fontsize=small, color=tok["quiet"], gid=f"inset_range:{eid}")
    _DASHES = ((0, (3.0, 2.0)), (0, (1.0, 1.5)), (0, (5.0, 1.5, 1.0, 1.5)), (0, (6.0, 2.5)))
    def _dense(a: Any, scale: str) -> Any:                # a two-point segment as many points, which a legend
        if scale == "log" and np.all(np.asarray(a) > 0):    # placed at "best" sees along its whole length
            return np.geomspace(a[0], a[1], 24)
        return np.linspace(a[0], a[1], 24)
    for k, (name, ref) in enumerate(inset.references.items()):
        ref = ref.reshape(2, -1)
        if ref.shape[1] == 2:
            ref = np.array([_dense(ref[0], inset.xscale), _dense(ref[1], inset.yscale)])
        # each reference its own dash
        iax.plot(ref[0], ref[1], color=tok["quiet"], linewidth=th.lines["fine"] + 0.2,
                 linestyle=_DASHES[k % len(_DASHES)], label=name)
    for name, pts in inset.marks.items():
        pts = pts.reshape(2, -1)
        iax.plot(pts[0], pts[1], linestyle="none", marker="o", markersize=4.5, markerfacecolor="none",
                 markeredgecolor=tok["ink"], markeredgewidth=th.lines["fine"] + 0.3, label=name)
    if (inset.references or inset.marks) and inset.kind != "image":
        # outside the data where a filled shape is drawn (an ellipse, a band), whose patches "best" does not avoid
        # (an inset with a top axis keeps its legend inside: above, it ran into the top axis's ticks and label)
        top_axis = bool(inset.top_label and "top_x" in d)
        if not top_axis and (inset.kind == "ellipse" or bool(inset.references)):
            iax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=small, frameon=False, handlelength=1.6,
                       borderaxespad=0.1, labelcolor=tok["quiet"], ncol=min(2, len(inset.references) + len(inset.marks)))
        else:
            iax.legend(loc="best", fontsize=small, frameon=False, handlelength=1.6, borderaxespad=0.2,
                       labelcolor=tok["quiet"])
    iax.set_xscale(inset.xscale)
    iax.set_yscale(inset.yscale)
    if inset.kind == "image" and d.get("matrix", False):
        # after the scales, which reset the locators
        from matplotlib.ticker import MaxNLocator
        iax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        iax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    if inset.kind == "image" and d.get("band", False):  # a one-row band (a stack's depth): its y axis means nothing
        iax.set_yticks([])
    if inset.kind == "bars" and inset.xscale == "linear":
        xb = np.asarray(d["x"], float)
        if xb.size and np.all(np.abs(xb - np.round(xb)) < 1e-9):
            # bars at whole numbers (sidebands, photon numbers) are ticked at whole numbers
            from matplotlib.ticker import MaxNLocator
            iax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    if inset.kind == "ellipse":
        iax.autoscale_view()
    if inset.aspect == "equal" and inset.kind in ("line", "bars"):
        iax.set_aspect("equal", adjustable="datalim")
    if inset.xlim is not None:
        iax.set_xlim(*inset.xlim)
    if inset.ylim is not None:
        iax.set_ylim(*inset.ylim)
    iax.set_xlabel(inset.xlabel, fontsize=small, color=tok["ink"], labelpad=1.5)
    iax.set_ylabel(inset.ylabel, fontsize=small, color=tok["ink"], labelpad=1.5)
    iax.tick_params(labelsize=small, colors=tok["quiet"], length=2.0, width=0.5, pad=1.5)
    for sp in iax.spines.values():
        sp.set_color(tok["quiet"])
        sp.set_linewidth(0.6)
    iax.set_facecolor(tok["paper"])
    _clear_corner(iax)
    if inset.top_label and "top_x" in d:
        sec = iax.secondary_xaxis("top")
        sec.set_xticks([float(v) for v in d["top_x"]], labels=[str(t) for t in d["top_text"]])
        sec.set_xlabel(inset.top_label, fontsize=small, color=tok["ink"], labelpad=1.5)
        sec.tick_params(labelsize=small, colors=tok["quiet"], length=2.0, width=0.5, pad=1.0)
        sec.spines["top"].set_color(tok["quiet"])
    return iax


def _same_quantity(xlabel: str, ylabel: str) -> bool:
    """Whether an image's two axes are one kind of quantity, drawn at equal aspect: the two quadratures of phase
    space (x, p), two positions or two indices of the same thing (pixels, modes, outcomes)."""
    import re
    def key(s: str) -> str:
        s = re.sub(r"\(.*?\)", "", str(s)).strip().lower()
        return re.sub(r"[_\s]*[0-9₀-₉′']*$", "", s)
    pair = {key(xlabel), key(ylabel)}
    if pair <= {"x", "p", "q"} or len(pair) == 1:      # one quantity on both axes (q and q′, t and t′)
        return True
    words = ("pixel", "mode", "outcome", "reported m", "incident n", "position", "site")
    return any(w in key(xlabel) for w in words) and any(w in key(ylabel) for w in words)


def _short_num(v: float) -> str:
    return f"{v:.2g}".replace("-", "−")


def _clear_corner(iax: "Axes") -> None:
    """Hide the y-axis tick label nearest an inset's lower-left corner when the x-axis's first label, centred under its
    tick near the same corner, runs into it. Measured with the renderer that draws the figure; labels that clear each
    other are left alone."""
    if iax.xaxis.get_scale() != "linear" or iax.yaxis.get_scale() != "linear":
        return
    from .mechanism_render import _renderer
    r = _renderer(iax.figure)

    def first(axis: Any) -> Optional[Any]:
        axis.get_majorticklabels()                                 # positions the ticks and their labels
        lo, hi = sorted(axis.get_view_interval())
        tol = 1e-9 * ((hi - lo) or 1.0)
        inside = [(tick.get_loc(), tick.label1) for tick in axis.get_major_ticks()
                  if tick.get_loc() is not None and lo - tol <= tick.get_loc() <= hi + tol
                  and tick.label1.get_visible() and tick.label1.get_text().strip()]
        return min(inside, key=lambda p: p[0])[1] if inside else None

    xl, yl = first(iax.xaxis), first(iax.yaxis)
    if xl is None or yl is None:
        return
    xb, yb = xl.get_window_extent(r), yl.get_window_extent(r)
    if min(xb.x1, yb.x1) - max(xb.x0, yb.x0) > 0.5 and min(xb.y1, yb.y1) - max(xb.y0, yb.y0) > 0.5:
        yl.set_visible(False)


# ---------------------------------------------------------------------------------------------------------------------
# a card
# ---------------------------------------------------------------------------------------------------------------------

def _render_card(scene: Scene, ax: Optional["Axes"], th: Theme) -> "Axes":
    from matplotlib.patches import FancyBboxPatch
    metrics = TextMetrics(th, th.unit_in)
    cl = layout_card(scene, metrics)
    W, H = cl.frame[2], cl.frame[3]                       # the notebook card: 6.4 in at the theme's unit
    if ax is not None:
        scale = _scale_for(ax, W + 0.04, H + 0.04, th)
        if abs(scale - th.unit_in) > 0.01 * th.unit_in:
            cl = layout_card(scene, metrics.with_scale(scale))
            W, H = cl.frame[2], cl.frame[3]
        ax.set_aspect("equal", adjustable="box")
    else:
        fig = _new_figure((W + 0.04) * th.unit_in, (H + 0.04) * th.unit_in, th)
        ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
        ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-0.02, W + 0.02)
    ax.set_ylim(-0.02, H + 0.02)
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((0.03, 0.03), W - 0.06, H - 0.06, boxstyle="round,pad=0.0,rounding_size=0.08",
                                facecolor=th.tokens["paper"], edgecolor=th.tokens["grid"],
                                linewidth=th.lines["outline"], zorder=0.5, gid="card"))
    _draw_beams(ax, cl.scene, th)
    for e in cl.scene.elements:
        _draw_element(ax, e, th)
    main = cl.scene.elements[0]
    if main.inset is not None and cl.inset_axes is not None:
        _draw_inset(ax, main.inset, cl.inset_axes, th, main.id)
    _draw_placements(ax, cl.placements, th, prefix="cell")
    extra = [p for p in (cl.title, cl.source) if p is not None]
    _draw_placements(ax, extra, th, prefix="card")
    return ax


# ---------------------------------------------------------------------------------------------------------------------
# a grid
# ---------------------------------------------------------------------------------------------------------------------

def _natural_aspect(panel: Scene, th: Theme) -> float:
    """A panel's height over width as it would be drawn alone."""
    if panel.layout == "card":
        cl = layout_card(panel, TextMetrics(th, th.unit_in))
        return cl.frame[3] / max(cl.frame[2], 1e-9)
    if panel.layout == "grid":
        return 0.75
    laid = ensure_layout(panel)
    _, ext, _ = _placed_labels(laid, None, th)
    return (ext[3] - ext[1] + 2 * MARGIN) / max(ext[2] - ext[0] + 2 * MARGIN, 1e-9)


def _render_grid(scene: Scene, ax: Optional["Axes"], th: Theme) -> "Axes":
    panels = scene.panels
    ncols = max(1, min(scene.ncols, len(panels)))
    nrows = math.ceil(len(panels) / ncols)
    aspects = [_natural_aspect(p, th) for p in panels]
    row_h = [max(aspects[r * ncols:(r + 1) * ncols]) for r in range(nrows)]
    if ax is None:
        cell_w = th.width_in / ncols
        fig = _new_figure(th.width_in, sum(h * cell_w for h in row_h) + 0.1 * nrows, th)
        ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.set_axis_off()
    total = sum(row_h)
    y_top = 1.0
    for r in range(nrows):
        hr = row_h[r] / total
        for c in range(ncols):
            i = r * ncols + c
            if i >= len(panels):
                break
            cell = ax.inset_axes((c / ncols + 0.01, y_top - hr + 0.01, 1.0 / ncols - 0.02, hr - 0.02))
            cell.set_gid(f"panel:{i}")
            render(panels[i], cell, theme=th.name)
        y_top -= hr
    return ax


# ---------------------------------------------------------------------------------------------------------------------
# the glyph sheet
# ---------------------------------------------------------------------------------------------------------------------

SHEET_SCALE = 0.62              # inches per scene unit on a glyph sheet


def glyph_sheet(family: Optional[str] = None, *, theme: Optional[str] = None, ax: Optional["Axes"] = None,
                columns: int = 10) -> "Axes":
    """Every glyph (or one family's) on a sheet: each fitted to its cell, its name under it, the families titled.
    The sheets of ``docs/visual_language.md`` and two of the baselines."""
    from .glyphs import FAMILIES, list_glyphs
    th = _resolve(theme, ax)
    fams = [family] if family is not None else list(FAMILIES)
    cw, ch, tw = 1.6, 1.42, 0.5
    rows: list[tuple[str, list[Any]]] = []
    for f in fams:
        specs = list_glyphs(f)
        for k in range(0, len(specs), columns):
            rows.append((f if k == 0 else "", specs[k:k + columns]))
    height = sum(ch + (tw if title else 0.0) for title, _ in rows)
    width = columns * cw
    with style(th.name):
        if ax is None:
            fig = _new_figure(width * SHEET_SCALE, height * SHEET_SCALE, th)
            ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
            ax.set_aspect("equal", adjustable="box")
        else:
            ax.set_aspect("equal", adjustable="box")
        ax.set_xlim(0.0, width)
        ax.set_ylim(0.0, height)
        ax.set_axis_off()
        y = height
        small = float(th.sizes["small"])
        for title, specs in rows:
            if title:
                ax.text(0.12, y - tw * 0.5, f"{title} ({len(list_glyphs(title))})", ha="left", va="center",
                        fontsize=th.sizes["name"], fontweight="bold", color=th.tokens["ink"], gid=f"family:{title}")
                y -= tw
            for i, spec in enumerate(specs):
                bw, bh = spec.box
                size = min(1.12 / bw, 0.8 / bh, 1.3)
                cx, cy = cw * (i + 0.5), y - ch * 0.42
                draw_glyph(spec.name, ax, (cx, cy), size, theme=th, gid=f"glyph:{spec.name}")
                ax.text(cx, y - ch + 0.16, spec.name, ha="center", va="center", fontsize=small,
                        color=th.tokens["ink"], gid=f"name:{spec.name}")
            y -= ch
    if ax.figure is not None and isinstance(ax.figure, _viz_figure_class()):
        if family is not None:
            names = [s_.name for s_ in list_glyphs(family)]
            desc = (f"The {len(names)} glyphs of the {family} family, each with its name, in the {th.name} theme: "
                    f"{', '.join(names)}.")
        else:
            counts = ", ".join(f"{f} ({len(list_glyphs(f))})" for f in fams)
            desc = (f"The {len(list_glyphs())} glyphs of the visual layer in {len(fams)} families, each with its "
                    f"name, in the {th.name} theme: {counts}.")
        ax.figure.viz_scene = Scene(elements=(), layout="free", description=desc)  # type: ignore[union-attr]
        ax.figure.viz_record = {"kind": "glyphs", "name": family or "all",  # type: ignore[union-attr]
                                "object": None, "params": {}, "badge": None, "ms": 0, "description": desc}
    return ax


# ---------------------------------------------------------------------------------------------------------------------
# SVG post-processing
# ---------------------------------------------------------------------------------------------------------------------

_FONT_RE = re.compile(r"font-family:\s*'DejaVu (?P<a>Sans|Serif)'|font-family:\s*DejaVu (?P<b>Sans|Serif)|"
                      r"(?P<pre>font:\s*[^;\"']*?)'DejaVu (?P<c>Sans|Serif)'")


def _font_fallback(svg: str) -> str:
    """Name a fallback after the theme's font: sans-serif ones after DejaVu Sans, so that a viewer without it never
    falls back to a serif, and serif ones after the paper theme's DejaVu Serif."""
    def sub(m: "re.Match[str]") -> str:
        fb = SERIF_FALLBACK if (m.group("a") or m.group("b") or m.group("c")) == "Serif" else FONT_FALLBACK
        if m.group("pre") is not None:
            return f"{m.group('pre')}{fb}"
        return f"font-family: {fb}"
    return _FONT_RE.sub(sub, svg)


_NUM = re.compile(r"-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _round_numbers(text: str) -> str:
    def fmt(m: "re.Match[str]") -> str:
        v = round(float(m.group(0)), 2)
        s = f"{v:.2f}".rstrip("0").rstrip(".")
        return "0" if s in ("-0", "") else s
    return _NUM.sub(fmt, text)


_TAG = re.compile(r"<[^<>!]+>")
_ATTR_D = re.compile(r'\s(d|points)="([^"]*)"')
_ATTR = re.compile(r'(\s[\w:-]+)="([^"\']*)"')


def _compact_tag(m: "re.Match[str]") -> str:
    tag = _ATTR_D.sub(lambda a: f" {a.group(1)}=\"{_round_numbers(' '.join(a.group(2).split()))}\"", m.group(0))
    return _ATTR.sub(lambda a: f"{a.group(1)}='{a.group(2)}'", tag)


_PNG_DATA = re.compile(r"data:image/png;base64,\s*([A-Za-z0-9+/=\s]+)")


def palette_png(png: bytes) -> bytes:
    """A PNG losslessly re-encoded with a palette when it has at most 256 colours (alpha included), else as it is: a
    colour-mapped raster (a Wigner function, a covariance) holds at most the 256 colours of its map, and its RGBA
    encoding cost three to four times the bytes. The pixels are unchanged, which is checked by decoding the result."""
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(png))
        im.load()
    except Exception:                                    # noqa: BLE001 - not a PNG this can read: kept as it is
        return png
    if im.mode not in ("RGB", "RGBA"):
        return png
    arr = np.asarray(im)
    flat = arr.reshape(-1, arr.shape[-1])
    colours, index = np.unique(flat, axis=0, return_inverse=True)
    if len(colours) > 256:
        return png
    pal = Image.fromarray(index.reshape(arr.shape[:2]).astype(np.uint8), mode="P")
    pal.putpalette(colours.astype(np.uint8).ravel().tolist(), rawmode=im.mode)
    buf = io.BytesIO()
    pal.save(buf, format="PNG", optimize=True)
    out = buf.getvalue()
    back = np.asarray(Image.open(io.BytesIO(out)).convert(im.mode))
    return out if len(out) < len(png) and np.array_equal(back, arr) else png


def _palette_images(svg: str) -> str:
    import base64

    def sub(m: "re.Match[str]") -> str:
        raw = base64.b64decode("".join(m.group(1).split()))
        return "data:image/png;base64," + base64.b64encode(palette_png(raw)).decode("ascii")
    return _PNG_DATA.sub(sub, svg)


#: the ids matplotlib numbers its artists with ("line2d_12"), which nothing in a figure references: the clip paths
#: and markers it refers to by ``url(#…)`` and ``#…`` carry hashed ids, and the layer's own ``gid``s are names
_AUTO_ID = re.compile(r" id='(?:figure|axes|patch|line2d|text|xtick|ytick|matplotlib\.axis|legend|PathCollection|"
                      r"LineCollection|PolyCollection|FillBetweenPolyCollection|QuadMesh|image|Collection)_\d+'")
_BARE_G = re.compile(r"<g>((?:(?!<g[ >]).)*?)</g>", re.S)


def _drop_auto_ids(svg: str) -> str:
    """Matplotlib's numbered ids left out, and the groups that are left with no attribute unwrapped (a group without
    attributes changes nothing): 8 to 11 % of a figure, the same picture."""
    svg = _AUTO_ID.sub("", svg)
    prev = None
    while prev != svg:
        prev, svg = svg, _BARE_G.sub(lambda m: m.group(1), svg)
    return svg


_USE = re.compile(r"<use xlink:href='(#[^']+)' x='([^']*)' y='([^']*)'(?: style='([^']*)')?/>")
#: the style properties an element inherits from its parent group (``opacity`` is not one: on a group it would
#: composite the markers as one image, not each marker)
_INHERITED = frozenset({"fill", "fill-opacity", "fill-rule", "stroke", "stroke-opacity", "stroke-width",
                        "stroke-linecap", "stroke-linejoin", "stroke-miterlimit", "stroke-dasharray",
                        "stroke-dashoffset"})


def _compact_uses(svg: str) -> str:
    """The markers matplotlib places one ``<use>`` each (a scatter's points, a line's markers, the ticks): their
    positions rounded to two decimals of a point, like path data, and a run of three or more of one marker in one style
    given that style once, on a group around them, when it holds only inherited properties. The picture is the same:
    each marker inherits the group's style as it had its own."""
    out: list[str] = []
    run: list[tuple[str, str, str, Optional[str]]] = []

    def flush() -> None:
        if not run:
            return
        style = run[0][3]
        props = {p.split(":", 1)[0].strip() for p in style.split(";") if p.strip()} if style else set()
        if len(run) >= 3 and style and props <= _INHERITED:
            out.append(f"<g style='{style}'>" + "".join(f"<use xlink:href='{h}' x='{x}' y='{y}'/>"
                                                         for h, x, y, _ in run) + "</g>")
        else:
            out.append("".join(f"<use xlink:href='{h}' x='{x}' y='{y}'" + (f" style='{s}'" if s else "") + "/>"
                               for h, x, y, s in run))
        run.clear()

    pos = 0
    for m in _USE.finditer(svg):
        gap = svg[pos:m.start()]
        if run and (gap.strip() or m.group(1) != run[0][0] or m.group(4) != run[0][3]):
            flush()
        if not run:
            out.append(gap)
        run.append((m.group(1), _round_numbers(m.group(2)), _round_numbers(m.group(3)), m.group(4)))
        pos = m.end()
    flush()
    out.append(svg[pos:])
    return "".join(out)


def compact_svg(svg: str) -> str:
    """One pass over an SVG: path data and point lists on one line with numbers rounded to two decimals of a point,
    no indentation or blank lines, single-quoted attributes, embedded rasters of at most 256 colours stored with a
    palette (:func:`palette_png`, lossless), matplotlib's numbered ids left out (:func:`_drop_auto_ids`), and the
    markers' positions rounded and their repeated style given once (:func:`_compact_uses`). Only tags change:
    transforms and every other attribute value are kept, and text content is never touched."""
    svg = _compact_uses(_drop_auto_ids(_TAG.sub(_compact_tag, _palette_images(svg))))
    return "\n".join(ln.strip() for ln in svg.splitlines() if ln.strip())


_DOCTYPE = re.compile(r"<!DOCTYPE[^>]*>\s*", re.S)
_METADATA = re.compile(r"<metadata>.*?</metadata>\s*", re.S)


def inline_svg(svg: str) -> str:
    """The form a notebook stores: a compact SVG on one line, without its document type and its RDF metadata. A notebook
    file stores an SVG as a list of its lines, each a quoted and indented JSON string, which costs 11 to 24 % of the
    figure; one line costs nothing. Tags are joined directly, any other line break becomes a space (text never spans
    lines in a viz figure), so the picture is the same."""
    svg = _METADATA.sub("", _DOCTYPE.sub("", svg, count=1), count=1)
    out: list[str] = []
    for ln in svg.splitlines():
        s = ln.strip()
        if not s:
            continue
        if out and not (out[-1].endswith(">") and s.startswith("<")):
            out.append(" ")
        out.append(s)
    return "".join(out)


# ---------------------------------------------------------------------------------------------------------------------
# records and notebook display
# ---------------------------------------------------------------------------------------------------------------------

#: the kinds of a figure's record: what the tutorials' manifests list and their tests read
RECORD_KINDS = ("card", "setup", "scenario", "mechanism", "result", "explain", "small_multiple", "strip",
                "animation", "glyphs", "plot")


def _setup_name(scene: Scene) -> str:
    """A setup's name in its record: its elements' ids in drawing order, joined by ">" (the setup's title, or
    "setup", when it has none)."""
    ids = [e.id for e in scene.elements]
    return ">".join(ids) if ids else (scene.title or "setup")


def _kind_and_name(scene: Scene, obj: Any) -> tuple[str, str]:
    """The kind of a figure and its name: a view's name for a mechanism or a result; the class for a card; the
    elements' ids for a setup; the preset for a scenario and an explanation."""
    from .scene import ExplainScene, MechanismScene, ResultScene
    if isinstance(scene, MechanismScene):
        return "mechanism", scene.view
    if isinstance(scene, ResultScene):
        return "result", scene.view
    if isinstance(scene, ExplainScene):
        title = scene.title or "explain"
        return "explain", title[len("explaining "):] if title.startswith("explaining ") else title
    if type(obj).__name__ == "Scenario" and type(obj).__module__.startswith("ultrafastq.scenario"):
        titled = getattr(obj, "drawing_title", None)
        if callable(titled):                          # a preset changed says so
            return "scenario", str(titled(by="preset") or "scenario")
        return "scenario", str(getattr(obj, "preset", None) or (obj.to_dict().get("label") if hasattr(obj, "to_dict")
                                                                 else None) or "scenario")
    if scene.layout in ("card", "grid"):
        if obj is not None:
            return "card", _card_name(obj)
        return "card", scene.title or "card"
    return "setup", _setup_name(scene)


def _card_name(obj: Any) -> str:
    """A card's name in its record: the class, or for the visual layer's own elements what they draw
    (``sources.pdc``, ``sources.state``, ``optics.focus``, a modelled element's label)."""
    cls = type(obj).__name__
    if cls == "SourceElement":
        return f"sources.{str(getattr(obj, 'kind', 'source')).replace('_degenerate', '')}"
    if cls == "StateSource":
        return "sources.state"
    if cls == "OpticsElement":
        return f"optics.{getattr(obj, 'kind', 'element')}"
    if cls == "ModelledElement":
        return str(getattr(obj, "label", cls))
    return cls


def _setup_parts(parts: Any) -> list[Any]:
    """The elements of a setup's parts, in order: arms, merges and two-output branches opened, a cavity's elements
    after it."""
    out: list[Any] = []
    for p in parts:
        if type(p).__name__ == "_RunPart":                      # a part drawn with a run's values: the part itself
            p = p.obj
        if isinstance(p, (list, tuple)):
            out.extend(_setup_parts(p))
        elif type(p).__name__ == "Arm":
            out.extend(_setup_parts(getattr(p, "parts", ())))
        else:
            out.append(p)
            if type(p).__name__ == "OpticsElement":            # a cavity's elements (no other part's "inner")
                out.extend(_setup_parts(tuple(getattr(p, "inner", ()) or ())))
    return out


def _part_key(obj: Any) -> str:
    """An element of a setup as its record names it: a library object by its class's dotted path, the visual layer's
    own elements by what they draw (``sources.pdc``, ``sources.state``, ``optics.focus``, ``modelled.<function>``)."""
    cls = type(obj).__name__
    if cls == "_Unbuilt":                   # an element a result names but could not rebuild: its class's name
        return f"unbuilt.{obj.cls}"
    if cls == "ModelledElement":
        return f"modelled.{getattr(obj, 'function', 'element')}"
    if cls in ("SourceElement", "StateSource", "OpticsElement"):
        return _card_name(obj)
    return f"{type(obj).__module__}.{type(obj).__qualname__}"


def _answer_drawn(scene: Any) -> Optional[dict[str, Any]]:
    """The Answer an explanation draws as its observable (``answer=``): its question and its value as drawn."""
    from .scene import ResultScene
    obs = getattr(scene, "observable", None)
    if not isinstance(obs, ResultScene):
        return None
    for lab in obs.parameters:
        if lab.source == "questions.Answer.value":
            q = obs.view[len("answer:"):] if obs.view.startswith("answer:") else obs.view
            return {"question": q, "value": lab.value}
    return None


def _record(scene: Scene, ms: float, obj: Any = None) -> dict[str, Any]:
    """What a figure shows: its kind (one of :data:`RECORD_KINDS`), its name, the object's class, each value's
    provenance, its badge, its time (build and render, in ms) and its description."""
    from .scene import ExplainScene, MechanismScene, ResultScene
    params: dict[str, str] = {}
    if isinstance(scene, (MechanismScene, ResultScene)):
        labels: tuple[Any, ...] = scene.parameters
    elif isinstance(scene, ExplainScene):
        labels = ()
    else:
        labels = scene.labels()
    for lab in labels:
        if lab.role == "param" and lab.source:
            call = lab.source.split("(")[0].strip()
            # a call (or an item of its result) names the value by its last attribute; a closed form or another
            # description by the label's own name
            if re.fullmatch(r"[A-Za-z_][\w.]*(\[[^\]]*\])*(,\s*\[[^\]]*\])*", call):
                key = call.split(".")[-1]
            else:
                key = str(lab.text).split("=")[0].strip() or call
            params[key] = lab.provenance
    kind, name = _kind_and_name(scene, obj)
    out: dict[str, Any] = {"kind": kind, "name": name, "object": None if obj is None else
           f"{type(obj).__module__}.{type(obj).__qualname__}", "params": params, "badge": None,
           "ms": int(round(ms)), "description": scene.description}
    if isinstance(scene, (MechanismScene, ResultScene)):
        out["view"] = scene.view
        out["badge"] = None if scene.validity is None else scene.validity.status
    if isinstance(scene, ResultScene):
        out["strip"] = scene.strip is not None
    if type(obj).__name__ == "Setup" and hasattr(obj, "parts"):
        # what a setup draws, by class: the gallery says which notebooks draw each card from these
        out["elements"] = sorted({_part_key(p) for p in _setup_parts(obj.parts)})
    if isinstance(scene, ExplainScene):
        out["modes"] = dict(scene.modes)
        out["view"] = scene.mechanism.view if isinstance(scene.mechanism, MechanismScene) else None
        out["badge"] = (scene.observable.validity.status if isinstance(scene.observable, (MechanismScene, ResultScene))
                        and scene.observable.validity is not None else None)
        given = _answer_drawn(scene)
        if given is not None:
            out["answer"] = given
    return out


@dataclass
class _Warned:
    done: bool = False


_WARNED = _Warned()


def notebook(theme: str = "notebook", format: str = "png") -> int:
    """Register display formatters with IPython: an object of a drawable class at the end of a cell shows its card,
    and a viz figure (or an Axes drawn on one) shows once, with its record in the output's metadata.

    ``format="png"`` (the default) stores each figure as a PNG of :data:`NOTEBOOK_DPI` dpi (:func:`notebook_png`),
    which every notebook viewer shows, GitHub's included. ``format="svg"`` stores it as compact SVG on one line
    (:func:`inline_svg`), which keeps its text as text and stays sharp at any zoom, but which GitHub's notebook view
    does not show. A figure is stored in one format only; calling this again switches the format.

    Returns the number of types registered (every adapter class, the viz figure and Axes); outside IPython it returns
    0 and warns once. It never runs at import."""
    if format not in NOTEBOOK_FORMATS:
        raise ValueError(f"viz.notebook: format {format!r}; one of {', '.join(NOTEBOOK_FORMATS)}")
    try:
        from IPython import get_ipython
    except ImportError:
        get_ipython = None
    ip = get_ipython() if get_ipython is not None else None
    if ip is None:
        if not _WARNED.done:
            warnings.warn("viz.notebook: no IPython session; nothing registered", stacklevel=2)
            _WARNED.done = True
        return 0
    get_theme(theme)
    formatters = ip.display_formatter.formatters
    store = formatters["image/png" if format == "png" else "image/svg+xml"]
    other = formatters.get("image/svg+xml" if format == "png" else "image/png")
    txt_f = formatters.get("text/plain")
    from .adapters import registry, scene_of

    def encode(fig: Any) -> Union[bytes, str]:
        return notebook_png(fig) if format == "png" else inline_svg(figure_svg(fig, compact=True))

    def object_out(obj: Any) -> tuple[Union[bytes, str], dict[str, Any]]:
        t0 = time.perf_counter()
        scene = scene_of(obj)
        scene.validate()
        data = encode(render(scene, theme=theme).figure)
        rec = _record(scene, (time.perf_counter() - t0) * 1e3, obj)
        return data, {"ultrafastq": {"viz": rec}}

    def figure_out(fig: Any) -> tuple[Union[bytes, str], dict[str, Any]]:
        # the record's time is the figure's build and render (set where it was made) and its stored image (here)
        t0 = time.perf_counter()
        data = encode(fig)
        rec = dict(getattr(fig, "viz_record", {}) or {})
        rec["ms"] = int(round(float(rec.get("ms") or 0.0) + (time.perf_counter() - t0) * 1e3))
        rec.setdefault("description", fig.description)
        return data, {"ultrafastq": {"viz": rec}}

    def axes_out(axes: Any) -> Optional[tuple[Union[bytes, str], dict[str, Any]]]:
        fig = axes.figure
        if isinstance(fig, _viz_figure_class()):
            return figure_out(fig)
        return None

    def axes_text(axes: Any, p: Any, cycle: bool) -> None:
        fig = axes.figure
        p.text(fig.description or "viz figure" if isinstance(fig, _viz_figure_class()) else repr(axes))

    def nothing(obj: Any) -> None:
        return None

    count = 0
    for key, entry in registry().items():
        module, _, name = key.rpartition(".")
        store.for_type_by_name(module, name, object_out)
        if other is not None:
            other.for_type_by_name(module, name, nothing)
        count += 1
    fig_cls = _viz_figure_class()
    from matplotlib.axes import Axes
    store.for_type(fig_cls, figure_out)
    store.for_type(Axes, axes_out)
    if other is not None:                                # stored once, in one format
        other.for_type(fig_cls, nothing)
        other.for_type(Axes, nothing)
    if txt_f is not None:
        txt_f.for_type(fig_cls, lambda fig, p, cycle: p.text(fig.description or "viz figure"))
        txt_f.for_type(Axes, axes_text)
    return count + 2
