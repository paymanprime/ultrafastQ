# SPDX-License-Identifier: MIT
"""Drawing the parts of a result figure beyond its panels: the setup strip above a result, and cards.

A result scene is laid out as a mechanism scene is (:mod:`~ultrafastq.viz.mechanism_render`), with two additions
drawn here:

* **the strip**, one row above the panels: each element of the setup that made the result at 60 % of its card size,
  joined by its beams (their role colours and second cues, as in a setup), its name and the value the result depends
  on most written under it, each value with its provenance's look. A strip never wraps: the elements share the row,
  and their labels wrap under them.
* **cards**, panels that state instead of drawing: a ``needs`` card is the dashed grey box with "?" of a setup, listing the
  unstated fields; an ``outline`` card draws the observable's axis with its closed-form marks, its frame dashed (not
  computed), and names the call that computes it with its cost; a ``refused`` card is framed and marked ✕; a
  ``not_implemented`` card is dotted and marked ° (not modelled), as a setup marks what the library does not model;
  a ``statement`` card frames what an object states in words.

matplotlib is imported on the first draw, never at import.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .scene import Card, Label, Scene
from .style import Theme

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["STRIP_GLYPH", "StripGeometry", "strip_geometry", "draw_strip", "card_height", "draw_card",
           "card_line_text"]

#: the size of a strip's glyphs: 60 % of a card's (a card draws its glyph at 1.2)
STRIP_GLYPH = 0.72
_GAP_UNITS = 0.06                 # between a glyph and its labels, scene units
_LINE = 1.22                      # line height over the font size


@dataclass(frozen=True)
class StripGeometry:
    """Where a strip is drawn: inches per scene unit, each element's centre (scene units), each element's label
    lines, the glyphs' half height and the height of the strip in inches."""

    scale: float
    xs: tuple[float, ...]
    lines: tuple[tuple[tuple[str, str, str, str], ...], ...]      # per element: (text, weight, style, colour) lines
    half: float
    width_units: float
    height_in: float


def _label_lines(e: Any, th: Theme) -> list[tuple[str, str, str, str]]:
    """An element's labels as drawn in a strip: its name, then its values, each with its provenance's look."""
    from .layout import label_look
    out: list[tuple[str, str, str, str]] = []
    for lab in e.labels:
        text, style, colour, weight, _frame = label_look(lab, th)
        out.append((text, "bold" if lab.role == "name" else "normal", style, colour))
    return out


def strip_geometry(strip: Scene, width_in: float, th: Theme) -> StripGeometry:
    """Lay out a strip ``width_in`` wide: the elements share the row evenly, each label wrapped to its share."""
    from .glyphs import glyph_info
    from .layout import TextMetrics
    from .mechanism_render import wrap_text
    scale = float(th.unit_in)
    small = float(th.sizes["small"])
    mt = TextMetrics(th, scale)
    n = max(len(strip.elements), 1)
    width_units = width_in / scale
    cell = width_units / n
    xs = tuple((i + 0.5) * cell for i in range(n))
    half = 0.0
    lines: list[tuple[tuple[str, str, str, str], ...]] = []
    for e in strip.elements:
        bw, bh = glyph_info(e.glyph).box
        half = max(half, 0.5 * bh * e.size)
        out: list[tuple[str, str, str, str]] = []
        for text, weight, style, colour in _label_lines(e, th):
            for part in wrap_text(text, max((cell - 0.15) * scale, 0.6), small, mt):
                out.append((part, weight, style, colour))
        lines.append(tuple(out))
    line_in = small / 72.0 * _LINE
    most = max((len(x) for x in lines), default=0)
    height_in = (2 * half + _GAP_UNITS + 0.10) * scale + most * line_in + 0.06
    return StripGeometry(scale, xs, tuple(lines), half, width_units, height_in)


def draw_strip(sax: "Axes", strip: Scene, th: Theme, geom: StripGeometry) -> None:
    """Draw a strip into its axes: the beams, the glyphs at their size, the labels under them, and a beam's label
    (the elided elements: "… 3 more") above it."""
    from .render import _draw_beams, _draw_element
    small = float(th.sizes["small"])
    tok = th.tokens
    els = tuple(dataclasses.replace(e, at=(x, 0.0)) for e, x in zip(strip.elements, geom.xs))
    placed = dataclasses.replace(strip, elements=els)
    line_units = small / 72.0 * _LINE / geom.scale
    top = geom.half + 0.10
    bottom = top - geom.height_in / geom.scale
    sax.set_xlim(0.0, geom.width_units)
    sax.set_ylim(bottom, top)
    sax.set_aspect("equal", adjustable="box")
    sax.set_axis_off()
    _draw_beams(sax, placed, th)
    for e in els:
        _draw_element(sax, e, th)
    for e, x, lines in zip(els, geom.xs, geom.lines):
        y = -geom.half - _GAP_UNITS - 0.5 * line_units
        for k, (text, weight, style, colour) in enumerate(lines):
            sax.text(x, y - k * line_units, text, ha="center", va="center", fontsize=small, fontweight=weight,
                     fontstyle=style, color=tok[colour], zorder=4.0, gid=f"strip_label:{e.id}:{k}")
    for b in placed.beams:
        if b.label is None:
            continue
        src = next(e for e in els if e.id == b.src[0])
        dst = next(e for e in els if e.id == b.dst[0])
        assert src.at is not None and dst.at is not None
        sax.text(0.5 * (src.at[0] + dst.at[0]), geom.half * 0.6, b.label.text, ha="center", va="bottom",
                 fontsize=small, color=tok["quiet"], zorder=4.0, gid="strip_elided",
                 bbox={"boxstyle": "round,pad=0.15", "facecolor": tok["paper"], "edgecolor": "none"})


# ---------------------------------------------------------------------------------------------------------------------
# cards
# ---------------------------------------------------------------------------------------------------------------------

#: the frame of each kind of card: (line style, mark, mark colour token)
_CARD_LOOK: dict[str, tuple[Any, str, str]] = {
    "needs": ((0, (4.0, 2.5)), "?", "quiet"),
    "outline": ((0, (4.0, 2.5)), "", "quiet"),
    "refused": ("-", "✕", "critical"),
    "not_implemented": ((0, (0.8, 1.8)), "°", "quiet"),
    "statement": ("-", "", "quiet"),
}


def card_line_text(lab: Label) -> tuple[str, str, str]:
    """A card's line as drawn: its text, its font style and its colour token (a computed value italic, an unstated
    field grey)."""
    from .scene import looks_computed
    style = "italic" if looks_computed(lab) else "normal"
    colour = "quiet" if lab.provenance in ("unstated",) or lab.role == "note" else "ink"
    return lab.text, style, colour


def _wrapped(card: Card, w_in: float, th: Theme) -> list[tuple[str, str, str]]:
    from .layout import TextMetrics
    from .mechanism_render import wrap_text
    small = float(th.sizes["small"])
    mt = TextMetrics(th, 1.0)
    out: list[tuple[str, str, str]] = []
    for lab in card.lines:
        text, style, colour = card_line_text(lab)
        for part in wrap_text(text, max(w_in, 0.6), small, mt):
            out.append((part, style, colour))
    return out


def _text_margin(card: Card, k: float) -> float:
    """The width a card's lines leave free: the padding, and the corner mark of a card drawn without an axis."""
    marked = card.axis is None and bool(_CARD_LOOK.get(card.kind, ("-", "", ""))[1])
    return (0.30 + (0.26 if marked else 0.0)) * k


def _text_span(card: Card) -> tuple[float, float, bool]:
    """Where a card with an axis prints its lines (axes fractions, from and to) and whether they need a ground: right of
    the marks near the left edge and left of the first mark after them, so that no line strikes through them; when that
    leaves less than half the width, the full width on a paper ground."""
    if card.axis is None or not card.axis.limits:
        return 0.03, 1.0, False
    x0, x1 = (float(v) for v in card.axis.limits)
    log = card.axis.scale == "log"
    fr = []
    for m in card.marks:
        if m.kind in ("vline", "span"):
            for v in m.at:
                if log and v <= 0:
                    continue
                f = (np.log10(v) - np.log10(x0)) / (np.log10(x1) - np.log10(x0)) if log else (v - x0) / (x1 - x0)
                fr.append(float(f))
    left = [f for f in fr if 0.0 <= f < 0.45]
    start = max(left) + 0.03 if left else 0.03
    right = [f for f in fr if f > start + 0.02]
    end = min(right) - 0.02 if right else 1.0
    if end - start < 0.5:
        return 0.03, 1.0, True
    return start, end, False


def card_height(card: Card, w_in: float, th: Theme) -> float:
    """The height (inches) a card needs at the width ``w_in``: its wrapped lines, or for an outline card with an
    axis, a plot's height with its lines inside."""
    k = float(th.sizes["small"]) / 7.0
    small = float(th.sizes["small"])
    line_in = small / 72.0 * _LINE
    if card.axis is not None:
        a, b, _ = _text_span(card)
        n = len(_wrapped(card, (w_in - 0.30 * k) * (b - a + 0.03), th))
    else:
        n = len(_wrapped(card, w_in - _text_margin(card, k), th))
    if card.axis is not None:
        return max(1.2 * k, min(0.62 * w_in, 2.2 * k), n * line_in + 0.45 * k + (1.8 * line_in if card.marks else 0.0))
    return max(0.8 * k, n * line_in + 0.30 * k)


def draw_card(ax: "Axes", card: Card, th: Theme, h_in: float, w_in: float) -> None:
    """Draw a card into its axes (the panel's title is drawn above it, as a plot's)."""
    from matplotlib.patches import FancyBboxPatch

    from .mechanism_render import _apply_axis, _draw_mark, _settle, _style_axes
    tok = th.tokens
    small = float(th.sizes["small"])
    k = small / 7.0
    line_in = small / 72.0 * _LINE
    dash, mark, mark_colour = _CARD_LOOK.get(card.kind, ("-", "", "quiet"))
    if card.axis is not None:
        _style_axes(ax, th)
        _apply_axis(ax, card.axis, "x", th)
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linestyle(dash)
        texts = [t for t in (_draw_mark(ax, m, th) for m in card.marks) if t is not None]
        x_text, x_end, ground = _text_span(card)
        lines = _wrapped(card, (w_in - 0.30 * k) * (x_end - x_text + 0.03), th)
        top = 0.10 * k + (1.8 * line_in if card.marks else 0.0)      # under the marks' labels at the top
        y0 = 1.0 - (top + 0.5 * line_in) / max(h_in, 1e-6)
        marks = [t for t in texts if hasattr(t, "xyann")]
        if marks:
            # the marks' labels settled first, the lines under the lowest of them
            boxes = _settle(ax, marks, th, fixed=[])
            from .mechanism_render import _renderer
            abox = ax.get_window_extent(_renderer(ax.figure))
            if boxes and abox.height > 0:
                low = (min(b.y0 for b in boxes) - abox.y0) / abox.height
                y0 = min(y0, low - (0.5 * line_in + 0.03 * k) / max(h_in, 1e-6))
        # an opaque ground, its pad closing the gaps between lines: the marks' lines stop at the text
        bbox = {"boxstyle": "square,pad=0.18", "facecolor": tok["paper"], "edgecolor": "none", "alpha": 1.0} \
            if ground else None
        for i, (text, style, colour) in enumerate(lines):
            texts.append(ax.text(x_text, y0 - i * line_in / max(h_in, 1e-6), text, transform=ax.transAxes, ha="left",
                                 va="center", fontsize=small, fontstyle=style, color=tok[colour], zorder=4.5,
                                 gid="card_line", bbox=bbox))
        ax.set_gid(f"card:{card.kind}:{card.id}")
        return
    ax.set_axis_off()
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.add_patch(FancyBboxPatch((0.01, 0.01), 0.98, 0.98, boxstyle="round,pad=0.0,rounding_size=0.03",
                                transform=ax.transAxes, facecolor=tok["paper"], edgecolor=tok["quiet"],
                                linewidth=th.lines["fine"] + 0.3, linestyle=dash, zorder=0.5,
                                gid=f"card:{card.kind}:{card.id}"))
    if mark:
        ax.text(0.97, 0.94, mark, transform=ax.transAxes, ha="right", va="top",
                fontsize=float(th.sizes["title"]) * (1.4 if mark == "?" else 1.0), fontweight="bold",
                color=tok[mark_colour], zorder=2.0, gid="card_mark")
    lines = _wrapped(card, w_in - _text_margin(card, k), th)
    y = 1.0 - (0.10 * k + 0.5 * line_in) / max(h_in, 1e-6)
    for text, style, colour in lines:
        ax.text(0.04, y, text, transform=ax.transAxes, ha="left", va="center", fontsize=small, fontstyle=style,
                color=tok[colour], zorder=2.0, gid="card_line")
        y -= line_in / max(h_in, 1e-6)
