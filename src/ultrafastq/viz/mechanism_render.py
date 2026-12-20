# SPDX-License-Identifier: MIT
"""Drawing a mechanism scene: computed panels in a grid, the validity badge, and under the panels the validity sentence,
the parameters with their provenance, the equations and the caption.

The figure is laid out in inches from the theme: its width is the theme's, its panels sit in ``ncols`` columns (one
on the paper theme's 3.4 in), each panel's height follows from its kind and aspect, and the lines under the panels
are wrapped to the width with the same text metrics that draw them, so that nothing is cut at the figure's edge.
Panels are axes styled by the tokens: lines in their role colour with the role's weight, images and contours in the
three colour maps (:func:`~ultrafastq.viz.style.colour_map`), marks dashed with their value written beside them in
italic (computed values are italic, as on every card). A level scheme draws absorption as a solid arrow in the
photon's role colour, emission as a wavy arrow, decay and pumping dashed, dephasing as a dotted loop, coupling as a
two-way line, tunnelling dotted; a graph is laid out here, with no new dependency (a longest-path layering, a circle,
a grid, or given positions).

The badge, the status word and icon of the view's validity (✓ valid, ! caution, ✕ outside validity, ? unknown), sits
on the top-right corner of the first panel. matplotlib is imported on the first draw, never at import.

Result scenes are drawn with the same layout: the strip of the setup that made the result sits in one row above
the panels, cards take their place among the panels (:mod:`~ultrafastq.viz.result_render`), and a badge says the
statement's own word where it has one ("certified at 95 %", "assumed").
"""

from __future__ import annotations

import math
import textwrap
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence, cast

import numpy as np

from .scene import (
    Axis,
    Card,
    Graph,
    Label,
    LevelScheme,
    Mark,
    MechanismScene,
    Plot,
    Scene,
    Series,
    Validity,
)
from .scene import looks_computed as _looks_computed
from .style import STYLE_CUES, Theme, colour_map

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["render_mechanism", "validity_sentence", "parameter_text", "STATUS_TOKEN", "STATUS_ICON", "graph_positions",
           "under_lines", "badge_text", "scene_height", "line_heights"]

#: the colour token of each validity status
STATUS_TOKEN = {"inside": "good", "edge": "warning", "outside": "critical", "unknown": "quiet"}
#: the icon and word of each status: the second cue of the badge (the good, warning and critical cues of the style)
STATUS_ICON = {"inside": (STYLE_CUES["good"].icon or "✓", STYLE_CUES["good"].word or "valid"),
               "edge": (STYLE_CUES["warning"].icon or "!", STYLE_CUES["warning"].word or "caution"),
               "outside": (STYLE_CUES["critical"].icon or "✕", STYLE_CUES["critical"].word or "outside validity"),
               "unknown": ("?", "validity unknown")}
_DASH: dict[str, Any] = {"solid": "-", "dashed": (0, (3.0, 2.0)), "dotted": (0, (0.8, 1.6))}

# the layout, in inches at the notebook theme's type size (scaled with the type on the paper theme)
_LEFT, _RIGHT, _BOTTOM, _TOP, _TOP_TITLE = 0.52, 0.12, 0.40, 0.10, 0.24
_COLORBAR = 0.46
_ROW_GAP, _TITLE_H, _PAD = 0.06, 0.30, 0.08
_MIN_COL_IN = 1.6                 # the narrowest column: the paper theme's 3.4 in holds two


# ---------------------------------------------------------------------------------------------------------------------
# text under the panels
# ---------------------------------------------------------------------------------------------------------------------

def _fmt(v: Any) -> str:
    if isinstance(v, bool) or v is None:
        return str(v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        x = float(v)
        if x == 0 or not math.isfinite(x):
            return f"{x:g}"
        a = abs(x)
        if a >= 1e5 or a < 1e-3:
            return f"{x:.3g}"
        return f"{x:.4g}"
    return str(v)


def badge_text(v: Validity) -> str:
    """The badge: the status's icon and the statement's own word, or the status's word ("✓ valid", "? no validity
    statement", "✓ certified at 95 %")."""
    icon, word = STATUS_ICON[v.status]
    return f"{icon} {v.word or word}"


def badge_reason(v: Validity) -> str:
    """The check that sets a caution or an outside badge, to follow the badge where no validity line does (a strip, a
    plot): ``": top node I/I_BSI = 2.11"``; empty for ✓ and ?."""
    worst = next((c for c in v.checks if c.status == v.status and v.status in ("edge", "outside")), None)
    if worst is None:
        return ""
    return f": {worst.name} = {worst.value:.3g}" if isinstance(worst.value, float) else f": {worst.name}, {worst.value}"


def validity_sentence(v: Validity) -> str:
    """The badge's sentence: the model, then each check with its value and icon, and why an edge or outside check is
    one ("SFA classical trajectories, monochromatic, no Coulomb · Keldysh γ = 0.94 ! (within 10 % of 1)")."""
    parts = [f"{STATUS_ICON[v.status][0]} {v.model}"]
    for c in v.checks:
        val = c.value if isinstance(c.value, str) else _fmt(c.value)
        unit = f" {c.unit}" if c.unit else ""
        text = f"{c.name} = {val}{unit} {STATUS_ICON[c.status][0]}"
        if c.regime is not None and c.status in ("edge", "outside") and not isinstance(c.value, str):
            lo, hi = c.regime
            if c.status == "edge":
                near = min((b for b in (lo, hi) if math.isfinite(b) and b != 0.0),
                           key=lambda b: abs(float(c.value) - b))   # type: ignore[arg-type]
                text += f" (within 10 % of {_fmt(near)})"
            else:
                text += f" (outside {_fmt(lo)} to {_fmt(hi)})"
        elif c.status == "unknown" and c.regime is None and not isinstance(c.value, str):
            text += " (no regime known)"
        parts.append(text)
    return " · ".join(parts)


def parameter_text(lab: Label, view: str = "") -> str:
    """A parameter as printed under the panels: its text, then where it comes from: the attribute or field it was
    read from and its mark ("Ip = 15.76 eV (GasJet.Ip, set)"), or the mark alone for the view's own parameters and
    computed values ("I = 1.5e14 W/cm² (set)", "Up = 8.96 eV (computed)")."""
    src = lab.source or ""
    own = bool(view) and src.startswith(f"{view}.")
    if lab.provenance == "computed" or own or not src:
        return f"{lab.text} ({lab.provenance})"
    return f"{lab.text} ({src}, {lab.provenance})"


def _wrap_items(items: Sequence[str], width_in: float, size: float, metrics: Any, sep: str = " · ") -> list[str]:
    """Join items into lines no wider than ``width_in`` (items are kept whole where they fit)."""
    lines: list[str] = []
    cur = ""
    for it in items:
        cand = it if not cur else cur + sep + it
        if metrics.inches(cand, size)[0] <= width_in or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = it
        while metrics.inches(cur, size)[0] > width_in and len(cur) > 20:
            chars = max(20, int(len(cur) * width_in / metrics.inches(cur, size)[0]) - 1)
            head, *rest = textwrap.wrap(cur, chars) or [cur]
            while metrics.inches(head, size)[0] > width_in and chars > 20:     # the estimate is an average width:
                chars -= max(1, chars // 25)                                   # a line of wide letters is narrowed
                head, *rest = textwrap.wrap(cur, chars) or [cur]
            if rest and len(" ".join(rest)) <= 2 and " " in head:              # a status mark never stands alone
                head, last = head.rsplit(" ", 1)                               # on a line: its last word goes with it
                rest = [last, *rest]
            lines.append(head)
            cur = " ".join(rest)
            if not rest:
                cur = ""
                break
    if cur:
        lines.append(cur)
    return lines


def under_lines(scene: Any, width_in: float, th: Theme, show_equations: bool) -> list[tuple[str, str, str]]:
    """The lines under the panels of a mechanism or result scene, each (kind, text, colour token): the validity
    sentence, the parameters, the equations (with ``show_equations``), the notes, the caption; wrapped to
    ``width_in``."""
    from .layout import TextMetrics
    from .text import typeset
    m = TextMetrics(th, 1.0)
    small = float(th.sizes["small"])
    out: list[tuple[str, str, str]] = []
    if scene.validity is not None:
        for line in _wrap_items([typeset(s) for s in validity_sentence(scene.validity).split(" · ")], width_in,
                                small, m):
            out.append(("validity", line, "ink"))
    params = [typeset(parameter_text(lab, scene.view)) for lab in scene.parameters]
    for line in _wrap_items(params, width_in, small, m):
        out.append(("parameters", line, "ink"))
    equations = tuple(getattr(scene, "equations", ()))
    if show_equations and equations:
        for line in _wrap_items(list(equations), width_in, small, m, sep="     "):
            out.append(("equation", line, "ink"))
    for note in scene.footnotes:
        for line in _wrap_items([typeset(note)], width_in, small, m):
            out.append(("note", line, "quiet"))
    for line in _wrap_items([typeset(scene.caption)], width_in, small, m):
        out.append(("caption", line, "quiet"))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the layout
# ---------------------------------------------------------------------------------------------------------------------

Rect = tuple[float, float, float, float]          # x0, top, width, height: inches from the container's top left


@dataclass(frozen=True)
class _Cell:
    panel: Any
    index: int
    axes: Rect                                    # the panel's axes
    colorbar: Optional[Rect]                      # its colour bar, if it has one
    title_at: tuple[float, float]                 # the left end of its title's baseline
    right: float                                  # the right edge of its axes and colour bar
    badge_up: float = 0.0                         # the badge's lift above the title line, when they do not fit
    title_lines: tuple[str, ...] = ()             # its title, wrapped to the cell's width


def _span(p: Any) -> int:
    return int(getattr(p, "span", 1) or 1)


def _has_colorbar(p: Any) -> bool:
    return isinstance(p, Plot) and bool(p.colorbar) and any(s.kind in ("image", "contour") or "c" in s.data
                                                           for s in p.series)


#: the width of the paper theme's figures that span both columns of a page (a panel too wide for one column)
WIDE_PAPER_IN = 7.0


def _label_in(text: str, size: float, mt: Any) -> float:
    return max((mt.inches(line, size)[0] for line in text.split("\n")), default=0.0)


def _plot_left(p: Plot, th: Theme, mt: Any) -> float:
    """The left margin of a plot (inches): :data:`_LEFT`, or what its named y ticks and its axis label need beside the
    axes when that is more."""
    k = float(th.sizes["small"]) / 7.0
    if not p.y.ticks:
        return _LEFT * k
    small = float(th.sizes["small"])
    widest = max((_label_in(t, small, mt) for _, t in p.y.ticks), default=0.0)
    label = small / 72.0 * 1.25 + 0.04 if p.y.text else 0.0
    return max(_LEFT * k, widest + 0.10 * k + label)


def level_columns(s: LevelScheme, th: Theme, mt: Any) -> list[float]:
    """The width of each column's level labels, in inches."""
    small = float(th.sizes["small"])
    ncol = max([lev.column for lev in s.levels] + [len(s.columns) - 1]) + 1
    out = [0.0] * ncol
    for lev in s.levels:
        text = lev.label.text + (f"  ×{lev.degeneracy}" if lev.degeneracy > 1 else "")
        out[lev.column] = max(out[lev.column], _label_in(text, small, mt))
    for c, name in enumerate(s.columns):
        out[c] = max(out[c], _label_in(name, small, mt) - 0.30)
    return out


_LINE_MIN_IN, _LINE_MAX_IN, _LEVEL_GAP_IN, _LABEL_GAP_IN = 0.30, 1.40, 0.10, 0.05


def min_width(p: Any, th: Theme, mt: Any) -> float:
    """The narrowest width (inches) at which a panel shows its labels apart: a plot 1.5 in (with a colour bar 2.0; with
    named x ticks, their labels side by side); a level scheme its energy axis, and per column a short line and its
    widest label; a layered graph a node and its widest label per layer, a ring twice its widest label around a 1.2 in
    circle, a chain its labels side by side; a scene (a card) 2.4 in."""
    k = float(th.sizes["small"]) / 7.0
    small = float(th.sizes["small"])
    if isinstance(p, Plot):
        base = (2.0 if _has_colorbar(p) else 1.5) * k
        left = _plot_left(p, th, mt)
        if p.x.ticks:                             # named ticks side by side
            base = max(base, left + sum(_label_in(t, small, mt) + 0.05 for _, t in p.x.ticks) + _RIGHT * k)
        if p.y.ticks:                             # named y ticks beside an axes of at least 1 in
            base = max(base, left + 1.0 * k + _RIGHT * k)
        return base
    if isinstance(p, LevelScheme):
        cols = level_columns(p, th, mt)
        return (_LEFT * k + _LEVEL_GAP_IN + sum(_LINE_MIN_IN + _LABEL_GAP_IN + w for w in cols)
                + (len(cols) - 1) * _PATH_GAP_IN + _RIGHT * k)
    if isinstance(p, Card):
        return 1.8 * k
    if isinstance(p, Graph):
        widths = {n.id: _label_in(n.label.text, small, mt) for n in p.nodes}
        if not widths:
            return 1.5 * k
        widest = max(widths.values())
        if p.layout == "circular":
            return 1.2 * k + 2.0 * widest + 0.2
        pos = graph_positions(p)
        xs = [x for x, _ in pos.values()]
        ys = [y for _, y in pos.values()]
        if p.layout == "grid":
            m = max(1, math.ceil(math.sqrt(len(widths))))
            return m * (0.16 + widest) + 0.2
        if p.layout == "given":
            if (max(ys) - min(ys)) < 1e-9:                                     # a chain, its labels above the nodes
                return sum(widths.values()) + 0.06 * len(widths) + 0.2
            if (max(xs) - min(xs)) < 1e-9:                                     # a column, its labels beside the nodes
                return 0.4 + widest
            return 1.2 * k + 2.0 * widest + 0.2                                # a drawing in the plane, as a ring
        layers: dict[float, float] = {}
        for i, (x, _y) in pos.items():
            layers[x] = max(layers.get(x, 0.0), widths[i])
        return sum(0.16 + w for w in layers.values()) + 0.2
    return 2.4 * k


def ncols_for(scene: MechanismScene, width_in: float, th: Optional[Theme] = None) -> int:
    """The columns a figure of ``width_in`` holds for a scene: its ``ncols`` or fewer, at most one per 1.6 in, and
    (given the theme) few enough that every panel gets the width it needs (:func:`min_width`)."""
    n = max(1, min(int(scene.ncols or 2), max(1, int(width_in // _MIN_COL_IN)),
                   sum(_span(p) for p in scene.panels) or 1))          # the columns the panels' spans fill
    if th is None:
        return n
    from .layout import TextMetrics
    mt = TextMetrics(th, 1.0)
    need = [(min_width(p, th, mt), _span(p)) for p in scene.panels]
    while n > 1:
        cw = (width_in - 2 * _PAD) / n
        if all(w <= min(s_, n) * cw for w, s_ in need):
            break
        n -= 1
    return n


def figure_width(scene: MechanismScene, th: Theme) -> float:
    """The width of a scene's figure: the theme's, or for the paper theme, when a panel needs more than one column
    of a page, the width of both (:data:`WIDE_PAPER_IN`)."""
    if th.name != "paper":
        return float(th.width_in)
    from .layout import TextMetrics
    mt = TextMetrics(th, 1.0)
    widest = max((min_width(p, th, mt) for p in scene.panels), default=0.0)
    return float(th.width_in) if widest <= th.width_in - 2 * _PAD else WIDE_PAPER_IN


def wrap_text(text: str, width_in: float, size: float, mt: Any) -> tuple[str, ...]:
    """``text`` broken at spaces into lines at most ``width_in`` wide at font size ``size`` (a word wider than that
    keeps its own line); a no-break space (U+00A0) holds its neighbours together ("3 + 1/⟨n⟩")."""
    lines: list[str] = []
    for word in (w for w in text.replace("\n", " ").replace("\t", " ").split(" ") if w):
        if lines and mt.inches(f"{lines[-1]} {word}", size)[0] <= width_in:
            lines[-1] = f"{lines[-1]} {word}"
        else:
            lines.append(word)
    return tuple(lines) or ("",)


def _title_line_in(th: Theme) -> float:
    return float(th.sizes["label"]) / 72.0 * 1.22


def _cells(scene: Any, width_in: float, th: Theme, lift: Optional[float] = None,
           clip: Optional[float] = None, top: float = 0.0) -> tuple[list[_Cell], float]:
    """Place the panels: rows of ``ncols`` columns (a panel takes ``span`` of them), each panel's axes inside its
    cell with the margins its ticks and labels need, top-aligned in its row so that the titles line up; a title wider
    than its cell (or than a figure cut to ``clip`` inches) is wrapped, and its row moves down by the extra lines.
    ``top`` inches are kept free under the figure's title (a result's strip). Returns the cells and the height they
    take below the figure's top edge."""
    from .layout import TextMetrics
    from .result_render import card_height
    mt = TextMetrics(th, 1.0)
    lab_size = float(th.sizes["label"])
    title_line = _title_line_in(th)
    k = float(th.sizes["small"]) / 7.0
    ncols = ncols_for(scene, width_in, th)
    cw = (width_in - 2 * _PAD) / ncols
    rows: list[list[tuple[int, Any, int]]] = [[]]
    used = 0
    for i, p in enumerate(scene.panels):
        s = min(_span(p), ncols)
        if used + s > ncols:
            rows.append([])
            used = 0
        rows[-1].append((i, p, s))
        used += s
    cells: list[_Cell] = []
    y = _PAD + (_TITLE_H if scene.title else 0.0) + top
    badge_line = 0.0 if lift is None else lift
    for r, row in enumerate(rows):
        specs = []
        col = 0
        for i, p, s in row:
            w = s * cw
            x_cell = _PAD + col * cw
            col += s
            titled = bool(getattr(p, "title", None)) or (r == 0 and i == 0)
            if isinstance(p, Graph):
                left, bottom = 0.06, 0.06
            elif isinstance(p, LevelScheme):
                left, bottom = _LEFT * k, 0.10
            elif isinstance(p, Plot):
                left, bottom = _plot_left(p, th, mt), _BOTTOM * k
            elif isinstance(p, Card) and p.axis is not None:
                left, bottom = 0.18 * k, _BOTTOM * k                     # an axis without y ticks
            else:
                left, bottom = 0.06, 0.06
            right = _RIGHT * k
            top_m = (_TOP_TITLE if titled else _TOP) * k + (badge_line if r == 0 else 0.0)
            cbar = _has_colorbar(p)
            reserve = (0.08 + 0.09 + 0.40) * k if cbar else 0.0
            iw = max(w - left - right - reserve, 0.4)
            if isinstance(p, Plot) and p.height is not None:            # the panel's content fixes its height
                ih = p.height * k
                aw = iw
            elif isinstance(p, Plot) and p.aspect == "equal":
                ih = min(iw, 2.5 * k)
                aw = ih
            elif isinstance(p, Card):
                ih = card_height(p, iw, th)
                aw = iw
            elif isinstance(p, Graph) and p.layout in ("circular", "grid", "given"):
                chain = p.layout == "given" and p.positions is not None and len(p.positions) > 1 and \
                    float(np.ptp([v[1] for v in p.positions.values()])) < 1e-9
                # a chain (a linear cluster) is one row of nodes: the height of its labels, not a square
                ih = min(iw * 0.8, (0.9 if chain else 2.3) * k)
                aw = iw
            elif isinstance(p, Scene) and not isinstance(p, MechanismScene):
                ih = min(iw * 0.6, 2.6 * k)
                aw = iw
            elif s == 1:
                ih = max(1.2 * k, min(0.62 * cw - 0.1, 2.2 * k))
                aw = iw
            else:
                ih = max(1.35 * k, min(0.30 * w, 2.3 * k))
                aw = iw
            title = getattr(p, "title", None)
            avail = w - left - 0.04
            if clip is not None:
                avail = min(avail, clip - _PAD - (x_cell + left))
            tl = wrap_text(title, max(avail, 0.5), lab_size, mt) if title else ()
            specs.append((i, p, x_cell, left, top_m, aw, ih, bottom, cbar, k, tl))
        extra = (max(len(sp[10]) for sp in specs) - 1) * title_line if any(sp[10] for sp in specs) else 0.0
        # one top margin for the row, so that its axes line up
        tm_row = max(sp[4] for sp in specs)
        specs = [sp[:4] + (tm_row,) + sp[5:] for sp in specs]
        hrow = max(tm + ih + bottom for (_, _, _, _, tm, _, ih, bottom, _, _, _) in specs) + extra
        for (i, p, x_cell, left, tm, aw, ih, bottom, cbar, k_, tl) in specs:
            ax_rect = (x_cell + left, y + tm + extra, aw, ih)
            cb = (x_cell + left + aw + 0.08 * k_, y + tm + extra, 0.09 * k_, ih) if cbar else None
            right_edge = (cb[0] + cb[2] + 0.30 * k_) if cb is not None else x_cell + left + aw
            cells.append(_Cell(p, i, ax_rect, cb, (x_cell + left, y + tm + extra - 0.05 * k_), right_edge,
                               badge_line if r == 0 else 0.0, tl))
        y += hrow + _ROW_GAP
    if lift is None and scene.validity is not None and cells:
        bw = mt.inches(badge_text(scene.validity), float(th.sizes["small"]))[0] + 0.12
        lines = cells[0].title_lines
        tw = max((mt.inches(t, lab_size)[0] for t in lines), default=0.0)
        if cells[0].title_at[0] + tw + 0.1 > cells[0].right - bw:      # title and badge do not fit side by side
            up = float(th.sizes["small"]) / 72.0 * 1.8 + (max(len(lines), 1) - 1) * title_line
            return _cells(scene, width_in, th, up, clip, top)
    return cells, y - _ROW_GAP


# ---------------------------------------------------------------------------------------------------------------------
# the scene
# ---------------------------------------------------------------------------------------------------------------------

_HEIGHTS: dict[tuple[str, float, tuple[str, ...]], float] = {}


def _drawn_height(text: str, size: float, family: tuple[str, ...] = ("DejaVu Sans",)) -> float:
    """The height in inches of one line as it is drawn under the panels (with matplotlib's own line spacing): a line
    of mathtext is as tall as its fractions, sums and exponents make it. TextMetrics measures labels at their fixed
    line spacing, which gives every single line the same height."""
    key = (text, float(size), family)
    if key not in _HEIGHTS:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        from matplotlib.font_manager import FontProperties
        from matplotlib.text import Text
        fig = Figure(dpi=100)
        canvas: Any = FigureCanvasAgg(fig)                      # matplotlib types get_renderer loosely
        t = Text(0.0, 0.0, text, fontproperties=FontProperties(family=list(family), size=size), va="center")
        t.set_figure(fig)
        _HEIGHTS[key] = float(t.get_window_extent(canvas.get_renderer()).height) / fig.dpi
    return _HEIGHTS[key]


def line_heights(lines: Sequence[tuple[str, str, str]], th: Theme) -> list[float]:
    """The height of each line under the panels: an equation set in mathtext (fractions, sums, exponents) takes the
    height it needs."""
    small = float(th.sizes["small"])
    line_h = small / 72.0 * 1.32
    return [max(line_h, 1.1 * _drawn_height(text, small, th.fonts)) if kind == "equation" else line_h
            for kind, text, _ in lines]


def scene_height(scene: Any, width_in: float, th: Theme, *, show_equations: bool = False,
                 lift: Optional[float] = None) -> float:
    """The height (inches) a mechanism or result scene's figure takes at the width ``width_in``: its title, strip,
    panels and the lines under them (what :func:`render_mechanism` gives a new figure); ``lift`` as there."""
    from .result_render import strip_geometry
    strip = getattr(scene, "strip", None)
    if strip is not None and not strip.elements:
        strip = None
    geom = strip_geometry(strip, width_in - 2 * _PAD, th) if strip is not None else None
    sh = geom.height_in + _ROW_GAP if geom is not None else 0.0
    _cells_, panels_h = _cells(scene, width_in, th, lift, top=sh)
    lines = under_lines(scene, width_in - 2 * _PAD, th, show_equations)
    return float(panels_h + 0.10 + sum(line_heights(lines, th)) + _PAD)


def badge_lift(scene: Any, width_in: float, th: Theme) -> float:
    """How far the scene's badge rises above its first panel's title (0 when they fit side by side)."""
    cells, _h = _cells(scene, width_in, th)
    return float(cells[0].badge_up) if cells else 0.0


def render_mechanism(scene: Any, ax: Optional["Axes"], th: Theme, *, show_equations: bool = False,
                     lift: Optional[float] = None) -> "Axes":
    """Draw a mechanism scene, or a result scene (its strip above the panels): into a new figure of the theme's width
    (its height from the panels and the lines under them), or into ``ax``, which then holds the panels as inset axes.
    Returns the container axes; the panels are its ``child_axes`` in panel order (a colour bar follows its panel; a
    strip comes first). ``lift`` sets how far the badge rises above the first title (a small multiple gives its columns
    one, so that their panels line up; by default the scene's own, :func:`badge_lift`)."""
    from .layout import TextMetrics
    from .render import _new_figure
    from .result_render import draw_strip, strip_geometry
    small = float(th.sizes["small"])
    m = TextMetrics(th, 1.0)
    strip = getattr(scene, "strip", None)
    if strip is not None and not strip.elements:
        strip = None

    def heights(lines: list[tuple[str, str, str]]) -> list[float]:
        return line_heights(lines, th)

    if ax is None:
        full = figure_width(scene, th)
        width = full
        geom = strip_geometry(strip, width - 2 * _PAD, th) if strip is not None else None
        sh = geom.height_in + _ROW_GAP if geom is not None else 0.0
        cells, panels_h = _cells(scene, width, th, top=sh)
        content = max((c.right for c in cells), default=width) + _RIGHT + _PAD
        if content < width and strip is None:     # a narrow figure (one square panel) is cut to its content
            width = max(content, 0.62 * th.width_in)
            cells, panels_h = _cells(scene, full, th, clip=width)
        lines = under_lines(scene, width - 2 * _PAD, th, show_equations)
        hs = heights(lines)
        height = panels_h + 0.10 + sum(hs) + _PAD
        fig = _new_figure(width, height, th)
        ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
        fy = 1.0
    else:
        fig = ax.figure                                                        # type: ignore[assignment]
        pos = ax.get_position()
        width = pos.width * fig.get_figwidth()
        height = pos.height * fig.get_figheight()
        geom = strip_geometry(strip, width - 2 * _PAD, th) if strip is not None else None
        sh = geom.height_in + _ROW_GAP if geom is not None else 0.0
        cells, panels_h = _cells(scene, width, th, lift, top=sh)
        lines = under_lines(scene, width - 2 * _PAD, th, show_equations)
        hs = heights(lines)
        need = panels_h + 0.10 + sum(hs) + _PAD
        fy = min(1.0, max(0.3, (height - (need - panels_h)) / panels_h)) if panels_h > 0 and need > height else 1.0
    ax.set_axis_off()
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    tok = th.tokens

    def frac(rect: Rect) -> Rect:
        x0, top, w, h = rect
        return (x0 / width, 1.0 - (top * fy + h * fy) / height, w / width, h * fy / height)

    if scene.title:
        size = float(th.sizes["title"])
        tw = TextMetrics(th, 1.0).inches(scene.title, size, "bold")[0]
        if tw > width - 2 * _PAD:                 # a title wider than the figure is set smaller, down to the label size
            size = max(float(th.sizes["label"]), size * (width - 2 * _PAD) / tw)
        ax.text(_PAD / width, 1.0 - _PAD / height, scene.title, ha="left", va="top", fontsize=size,
                fontweight="bold", color=tok["ink"], transform=ax.transAxes, gid="title")
        if not ax.get_title():
            ax.set_title(scene.title, visible=False)
    if strip is not None and geom is not None:
        top_in = _PAD + (_TITLE_H if scene.title else 0.0)
        sax = ax.inset_axes((_PAD / width, 1.0 - (top_in + geom.height_in) * fy / height, (width - 2 * _PAD) / width,
                             geom.height_in * fy / height), transform=ax.transAxes)
        sax.set_gid("strip")
        draw_strip(sax, strip, th, geom)
    for n, c in enumerate(cells):
        pax = ax.inset_axes(frac(c.axes), transform=ax.transAxes)
        pid = getattr(c.panel, "id", f"panel{c.index}")
        pax.set_gid(f"panel:{pid}")
        cax = None
        if c.colorbar is not None:
            cax = ax.inset_axes(frac(c.colorbar), transform=ax.transAxes)
            cax.set_gid(f"colorbar:{pid}")
        _draw_panel(pax, c.panel, th, cax, c.axes[3] * fy, c.axes[2])
        tx, ty = c.title_at[0] / width, 1.0 - c.title_at[1] * fy / height
        if c.title_lines:
            ax.text(tx, ty, "\n".join(c.title_lines), ha="left", va="bottom", fontsize=th.sizes["label"],
                    color=tok["ink"], transform=ax.transAxes, gid="panel_title", linespacing=1.1)
        if n == 0 and scene.validity is not None:
            colour = tok[STATUS_TOKEN[scene.validity.status]]
            ax.text(c.right / width, ty + c.badge_up * fy / height, badge_text(scene.validity), ha="right",
                    va="bottom",
                    fontsize=small, color=colour,
                    transform=ax.transAxes, zorder=10, gid="badge",
                    bbox={"boxstyle": "round,pad=0.22", "facecolor": tok["paper"], "edgecolor": colour,
                          "linewidth": th.lines["fine"] + 0.2})
    y = panels_h * fy + 0.10
    for (kind, text, colour), h in zip(lines, hs):
        y += h
        yy = 1.0 - (y - 0.5 * h) / height
        x = _PAD / width
        if kind == "validity" and scene.validity is not None and text.startswith(STATUS_ICON[scene.validity.status][0]):
            icon = STATUS_ICON[scene.validity.status][0]
            ax.text(x, yy, icon, ha="left", va="center", fontsize=small, fontweight="bold",
                    color=tok[STATUS_TOKEN[scene.validity.status]], transform=ax.transAxes, gid="validity_icon")
            x += m.inches(icon + " ", small, "bold")[0] / width
            text = text[len(icon):].lstrip()
        ax.text(x, yy, text, ha="left", va="center", fontsize=small, color=tok[colour], transform=ax.transAxes,
                gid=kind)
    return ax


def _draw_panel(pax: "Axes", p: Any, th: Theme, cax: Optional["Axes"], h_in: float, w_in: float = 3.0) -> None:
    from .render import render
    if isinstance(p, Plot):
        _draw_plot(pax, p, th, cax, box=(w_in, h_in))
    elif isinstance(p, Card):
        from .result_render import draw_card
        draw_card(pax, p, th, h_in, w_in)
    elif isinstance(p, LevelScheme):
        _draw_levels(pax, p, th, h_in, w_in)
    elif isinstance(p, Graph):
        _draw_graph(pax, p, th)
    elif isinstance(p, Scene):
        render(p, pax, theme=th.name)


# ---------------------------------------------------------------------------------------------------------------------
# plots
# ---------------------------------------------------------------------------------------------------------------------

def _style_axes(ax: "Axes", th: Theme) -> None:
    tok = th.tokens
    small = th.sizes["small"]
    ax.set_facecolor(tok["paper"])
    for sp in ax.spines.values():
        sp.set_color(tok["quiet"])
        sp.set_linewidth(0.6)
    ax.tick_params(labelsize=small, colors=tok["quiet"], length=2.5, width=0.6, pad=1.5)
    ax.tick_params(which="minor", length=1.5, width=0.5, colors=tok["quiet"])


def _colour(th: Theme, role: Optional[str], default: str = "ink") -> str:
    tok = th.tokens
    if role and role in tok:
        return tok[role]
    if role == "signal":
        return tok["quiet"]
    return tok[default]


def _norm(s: Series, z: np.ndarray) -> Any:
    from matplotlib.colors import LogNorm, Normalize
    zf = z[np.isfinite(z)] if z.dtype.kind in "fc" else z
    if s.norm == "symmetric":
        m = float(np.max(np.abs(zf))) if zf.size else 1.0
        if "vmax" in s.data and np.size(s.data["vmax"]):            # one scale for several images (animation frames)
            m = max(m, float(np.ravel(s.data["vmax"])[0]))
        m = m if m > 0 else 1.0
        return Normalize(vmin=-m, vmax=m)
    if s.norm == "log":
        hi = float(np.max(zf)) if zf.size else 1.0
        lo = float(np.min(zf[zf > 0])) if np.any(zf > 0) else hi * 1e-6
        return LogNorm(vmin=max(lo, hi * 1e-8), vmax=hi)
    lo, hi = (float(np.min(zf)), float(np.max(zf))) if zf.size else (0.0, 1.0)
    return Normalize(vmin=lo, vmax=hi if hi > lo else lo + 1.0)


#: the most points a scatter series draws as vector marks; a denser cloud is rasterized
RASTER_POINTS = 600


def _draw_series(ax: "Axes", s: Series, th: Theme) -> Any:
    d = s.data
    colour = _colour(th, s.role)
    lw = th.lines[s.weight]
    ls = _DASH[s.style]
    label = s.label.text if s.label is not None else None
    if s.kind == "line":
        (h,) = ax.plot(d["x"], d["y"], color=colour, linewidth=lw, linestyle=ls, label=label, solid_joinstyle="round",
                       zorder=2.0)
        return h
    if s.kind == "scatter":
        # a cloud of more than RASTER_POINTS points is stored as an image; the points stay vector below it, where each
        # one is read
        dense = np.size(d["x"]) > RASTER_POINTS
        if "c" in d:
            return ax.scatter(d["x"], d["y"], c=d["c"], cmap=colour_map(s.cmap or "sequential", th.name),
                              norm=_norm(s, np.asarray(d["c"], float)), s=9.0, linewidths=0, label=label, zorder=2.2,
                              rasterized=dense)
        if s.style != "solid":
            # a reference set of points, dashed or dotted like a reference curve, is drawn open, a little larger, so
            # that a computed point under it stays visible
            return ax.scatter(d["x"], d["y"], s=26.0, facecolors="none", edgecolors=colour,
                              linewidths=th.lines["fine"] + 0.4, label=label, zorder=2.3, rasterized=dense)
        return ax.scatter(d["x"], d["y"], s=10.0, color=colour, linewidths=0, label=label, zorder=2.2,
                          rasterized=dense)
    if s.kind == "bars":
        x = np.asarray(d["x"], float)
        y = np.asarray(d["y"], float)
        if "width" in d:
            width: Any = d["width"]
        else:
            width = 0.7 * (float(np.min(np.abs(np.diff(np.sort(x))))) if x.size > 1 else 1.0)
        keep = y != 0.0                                  # a bar of no height draws nothing, and is left out
        if keep.any() and not keep.all():
            x, y = x[keep], y[keep]
            if np.ndim(width):
                width = np.asarray(width)[keep]
        return ax.bar(x, y, width=width, color=colour, linewidth=0, label=label, zorder=2.0,
                      alpha=0.9 if s.style == "solid" else 0.45)
    if s.kind == "fill":
        return ax.fill_between(d["x"], d["lower"], d["upper"], color=colour, alpha=0.22, linewidth=0, label=label,
                               zorder=1.5)
    if s.kind == "image":
        cm = colour_map(s.cmap or "sequential", th.name)
        return ax.pcolormesh(d["x"], d["y"], d["z"], cmap=cm, norm=_norm(s, np.asarray(d["z"], float)),
                             shading="auto", rasterized=True, zorder=1.0)
    if s.kind == "contour":
        z = np.asarray(d["z"], float)
        levels: Any = d["levels"] if "levels" in d else 6
        if s.cmap is not None:
            return ax.contour(d["x"], d["y"], z, levels=levels, cmap=colour_map(s.cmap, th.name), norm=_norm(s, z),
                              linewidths=th.lines["fine"] + 0.2, linestyles=[ls])
        return ax.contour(d["x"], d["y"], z, levels=levels, colors=[colour], linewidths=th.lines["fine"] + 0.2,
                          linestyles=[ls])                             # a dashed reference contour is dashed
    if s.kind == "segments":
        from matplotlib.collections import LineCollection
        x0, y0, x1, y1 = (np.asarray(d[k], float).ravel() for k in ("x0", "y0", "x1", "y1"))
        c = np.asarray(d["c"], float).ravel() if "c" in d else None
        widths: Any = lw
        if "w" in d:
            w = np.abs(np.asarray(d["w"], float)).ravel()
            wmax = float(w.max()) if w.size and w.max() > 0 else 1.0
            widths = th.lines["fine"] + (th.lines["beam"] - th.lines["fine"]) * w / wmax
        lines, first = join_segments(x0, y0, x1, y1, c, widths if np.ndim(widths) else None)
        if np.ndim(widths):
            widths = np.asarray(widths)[first]
        if c is not None:
            lc = LineCollection(lines, cmap=colour_map(s.cmap or "sequential", th.name), norm=_norm(s, c),
                                linewidths=widths, linestyles=ls, zorder=2.0)
            lc.set_array(c[first])
        else:
            lc = LineCollection(lines, colors=[colour], linewidths=widths, linestyles=ls, zorder=2.0, label=label)
        ax.add_collection(lc)
        if lines:
            ax.update_datalim(np.concatenate(lines))
        ax.autoscale_view()
        return lc
    if s.kind == "arrows":
        return ax.quiver(d["x"], d["y"], d["u"], d["v"], color=colour, angles="xy", scale_units="xy", scale=1.0,
                         width=0.004, headwidth=4.0, headlength=4.5, zorder=2.5)
    raise ValueError(f"unknown series kind {s.kind!r}")                       # validated before


def join_segments(x0: np.ndarray, y0: np.ndarray, x1: np.ndarray, y1: np.ndarray,
                  *keys: Optional[np.ndarray]) -> tuple[list[np.ndarray], np.ndarray]:
    """Segments joined into polylines wherever one ends where the next begins and they share every key (a colour value,
    a width): a trajectory drawn as segments of one colour becomes one path, not one per segment. Returns the polylines,
    each an (n, 2) array, and the index of each one's first segment, whose keys it takes."""
    n = int(x0.size)
    if n == 0:
        return [], np.zeros(0, dtype=int)
    joined = (x1[:-1] == x0[1:]) & (y1[:-1] == y0[1:])
    for k in keys:
        if k is not None:
            joined &= k[:-1] == k[1:]
    breaks = np.flatnonzero(~joined) + 1
    first = np.concatenate([[0], breaks]).astype(int)
    last = np.concatenate([breaks, [n]]).astype(int)
    lines = [np.column_stack([np.append(x0[a:b], x1[b - 1]), np.append(y0[a:b], y1[b - 1])])
             for a, b in zip(first, last)]
    return lines, first


def _tick(v: float, _pos: Any = None, digits: int = 4, sci: Optional[bool] = None) -> str:
    """A tick label: up to ``digits`` significant digits in fixed point from 10⁻³ to 10⁵ (whole numbers as such: 35000,
    not 3.5e+04, as ``%.4g`` would give beside plain neighbours), in scientific notation beyond
    (three digits at the default four); ``sci`` forces one notation (an axis takes one for all its ticks); no offset
    or multiplier text (which would collide with a panel's title)."""
    if v == 0:
        return "0"
    a = abs(v)
    if (a >= 1e5 or a < 1e-3) if sci is None else sci:
        m, e = f"{v:.{max(digits - 2, 2)}e}".split("e")
        m = m.rstrip("0").rstrip(".")
        return f"{m}e{int(e)}"
    decimals = max(0, digits - 1 - int(math.floor(math.log10(a))))
    text = f"{v:.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _linear_formatter() -> Any:
    """The linear axes' tick labels: :func:`_tick`'s four significant digits, and as many more as it takes for
    neighbouring ticks not to read the same; one notation for the whole axis, scientific when any tick needs it (2.5e-4
    beside 1.75e-3, not beside 0.00175)."""
    from matplotlib.ticker import Formatter

    class _Ticks(Formatter):
        digits = 4
        sci: Optional[bool] = None

        def set_locs(self, locs: Any) -> None:
            super().set_locs(locs)
            vals = [float(v) for v in locs]
            lo, hi = self.axis.get_view_interval() if self.axis is not None else (min(vals or [0]), max(vals or [0]))
            shown = [abs(v) for v in vals if v != 0 and min(lo, hi) - 1e-12 * abs(hi - lo) <= v
                     <= max(lo, hi) + 1e-12 * abs(hi - lo)]
            self.sci = any(a >= 1e5 or a < 1e-3 for a in shown) if shown else None
            srt = sorted(set(vals))
            step = min((b - a for a, b in zip(srt, srt[1:])), default=0.0)
            for d in range(4, 13):
                labels = [_tick(v, digits=d, sci=self.sci) for v in vals]
                # distinct, and each the value of its tick
                exact = step <= 0 or all(abs(float(t) - v) <= 1e-3 * step for t, v in zip(labels, vals))
                if len(set(labels)) == len(labels) and exact:
                    break
            self.digits = d

        def __call__(self, x: float, pos: Any = None) -> str:
            # the typographic minus, as matplotlib's own formatters print it (axes.unicode_minus); _tick itself stays
            # ASCII, which set_locs reads back as a number
            return _tick(x, digits=self.digits, sci=self.sci).replace("-", "\u2212")

    return _Ticks()


#: the mantissas a log axis labels, densest first: (mantissas, labels per decade)
_LOG_KEEP: tuple[frozenset[float], ...] = (frozenset({1.0, 2.0, 3.0, 5.0}), frozenset({1.0, 2.0, 5.0}),
                                           frozenset({1.0, 3.0}), frozenset({1.0}))


def _log_tick(axis: Any, v: float, size: float = 7.0) -> str:
    """A log-axis tick label: the decades, and between them the 2×, 3× and 5× ticks as far as the axis has room for
    them (an x label is about five characters wide, a y label one line high); when even the decades crowd, every
    second or third. Plain numbers when the whole axis lies within 0.01–10⁴, powers of ten otherwise. A log axis so
    never prints matplotlib's 2×10²-style clutter of minor labels."""
    if not (v > 0 and math.isfinite(v)):
        return ""
    lo, hi = sorted(float(t) for t in axis.get_view_interval())
    lo = max(lo, 1e-300)
    span = math.log10(hi / lo) if hi > lo else 0.0
    e = math.floor(math.log10(v) + 1e-9)
    m = round(v / 10.0 ** e, 6)
    plain = lo >= 0.00999 and hi <= 10001.0
    box = axis.axes.bbox
    dpi = float(axis.axes.figure.dpi)
    is_x = axis.axis_name == "x"
    length_pt = (box.width if is_x else box.height) / dpi * 72.0
    need_pt = size * ((3.2 if plain else 4.6) if is_x else 1.5)               # one label and the gap after it
    per_decade = length_pt / max(span, 0.3)
    keep: frozenset[float] = frozenset({1.0})
    every = 1
    for k in _LOG_KEEP:
        if per_decade >= need_pt * len(k) and (span <= 1.0 or len(k) <= 3) and (span <= 3.0 or len(k) == 1):
            keep = k
            break
    else:
        every = max(1, math.ceil(need_pt / max(per_decade, 1e-9)))
    if m not in keep:
        return ""
    if every > 1:
        # every few decades: counted along the major ticks, which the locator may already have spaced by two or more
        # decades
        exps = sorted({math.floor(math.log10(t) + 1e-9) for t in axis.get_majorticklocs() if t > 0})
        step = min((b - a for a, b in zip(exps, exps[1:])), default=1)
        stride = max(1, math.ceil(every / max(step, 1)))
        if e not in exps or exps.index(e) % stride:
            return ""
    if plain:
        return _tick(v).replace("-", "\u2212")
    return f"$10^{{{e}}}$" if m == 1.0 else f"${m:g}\\times10^{{{e}}}$"


def _apply_axis(ax: "Axes", a: Axis, which: str, th: Theme) -> None:
    from matplotlib.ticker import FuncFormatter
    small = th.sizes["small"]
    tok = th.tokens
    setter = ax.set_xlabel if which == "x" else ax.set_ylabel
    setter(a.text, fontsize=small, color=tok["ink"], labelpad=1.5)
    (ax.set_xscale if which == "x" else ax.set_yscale)(a.scale)
    axis = ax.xaxis if which == "x" else ax.yaxis
    if a.scale == "linear":
        axis.set_major_formatter(_linear_formatter())
    elif a.scale == "log":
        axis.set_major_formatter(FuncFormatter(lambda v, _p=None, _a=axis, _s=small: _log_tick(_a, v, _s)))
        axis.set_minor_formatter(FuncFormatter(lambda v, _p=None, _a=axis, _s=small: _log_tick(_a, v, _s)))
    if a.limits is not None:
        (ax.set_xlim if which == "x" else ax.set_ylim)(*a.limits)
    if a.ticks:
        (ax.set_xticks if which == "x" else ax.set_yticks)([p for p, _ in a.ticks], labels=[t for _, t in a.ticks])
        if a.scale == "log":                       # the named ticks alone: a log axis' minor labels ran into them
            from matplotlib.ticker import NullFormatter
            axis.set_minor_formatter(NullFormatter())


def _mark_text_style(lab: Label) -> str:
    return "italic" if _looks_computed(lab) else "normal"


def _frac(v: float, lo: float, hi: float, log: bool) -> float:
    if log and v > 0 and lo > 0 and hi > 0:
        return (math.log(v) - math.log(lo)) / max(math.log(hi) - math.log(lo), 1e-12)
    return (v - lo) / (hi - lo) if hi != lo else 0.5


def _draw_mark(ax: "Axes", m: Mark, th: Theme) -> Any:
    """Draw a mark and its value; returns the text artist (or ``None``)."""
    tok = th.tokens
    small = th.sizes["small"]
    colour = _colour(th, m.role)
    lw = th.lines["fine"] + 0.3
    ls = _DASH[m.style]
    text = m.label.text
    st = _mark_text_style(m.label)
    tag = f"element:{m.element}" if m.element else None
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    kw: dict[str, Any] = {"fontsize": small, "fontstyle": st, "color": tok["ink"], "zorder": 4.0, "gid": "mark",
                          "bbox": {"boxstyle": "round,pad=0.12", "facecolor": tok["paper"], "edgecolor": "none",
                                   "alpha": 0.8}}
    if m.kind == "vline":
        # a reference line stands behind the data it marks: bars, points and curves draw over it
        ax.axvline(m.at[0], color=colour, linewidth=lw, linestyle=ls, zorder=1.2, gid=tag)
        right = _frac(m.at[0], x0, x1, ax.get_xscale() == "log") > 0.62
        t = ax.annotate(text, xy=(m.at[0], 1.0), xycoords=("data", "axes fraction"),
                        xytext=(-2.5 if right else 2.5, -2.5), textcoords="offset points",
                        ha="right" if right else "left", va="top", **kw)
        # a label that would run off its side of the axes takes the other side of its line
        r = _renderer(ax.figure)
        bb, ab = t.get_window_extent(r), ax.get_window_extent(r)
        if (not right and bb.x1 > ab.x1 + 1.0) or (right and bb.x0 < ab.x0 - 1.0):
            t.xyann = (2.5 if right else -2.5, -2.5)
            t.set_horizontalalignment("left" if right else "right")
            if t.get_window_extent(r).x0 < ab.x0 - 1.0 or t.get_window_extent(r).x1 > ab.x1 + 1.0:
                t.xyann = (-2.5 if right else 2.5, -2.5)                        # neither side: its own
                t.set_horizontalalignment("right" if right else "left")
        return t
    if m.kind == "hline":
        ax.axhline(m.at[0], color=colour, linewidth=lw, linestyle=ls, zorder=1.2, gid=tag)
        f = _frac(m.at[0], y0, y1, ax.get_yscale() == "log")
        low = f > 0.85
        t = ax.annotate(text, xy=(1.0, m.at[0]), xycoords=("axes fraction", "data"),
                        xytext=(-2.5, -2.5 if low else 2.0), textcoords="offset points", ha="right",
                        va="top" if low else "bottom", **kw)
        # a label over a drawn curve takes the other side of its line, or its other end
        r = _renderer(ax.figure)
        if _hits_curves(ax, t.get_window_extent(r)):
            sides = [(-2.5, -2.5, "top"), (-2.5, 2.0, "bottom")] if not low else [(-2.5, -2.5, "top")]
            if f < 0.15:
                sides = [(-2.5, 2.0, "bottom")]
            options = [(1.0, "right", dx, dy, va) for dx, dy, va in sides] + \
                      [(0.0, "left", -dx, dy, va) for dx, dy, va in sides]
            for xf, ha, dx, dy, va in options:
                t.xy = (xf, m.at[0])
                t.xyann = (dx, dy)
                t.set_horizontalalignment(cast(Any, ha))
                t.set_verticalalignment(cast(Any, va))
                if not _hits_curves(ax, t.get_window_extent(r)):
                    break
            else:                                         # none is free: its own place
                t.xy, t.xyann = (1.0, m.at[0]), (-2.5, -2.5 if low else 2.0)
                t.set_horizontalalignment("right")
                t.set_verticalalignment("top" if low else "bottom")
        return t
    if m.kind == "point":
        ax.plot([m.at[0]], [m.at[1]], linestyle="none", marker="o", markersize=5.0, markerfacecolor="none",
                color=colour, markeredgecolor=colour, markeredgewidth=lw + 0.2, zorder=3.0, gid=tag)
        right = _frac(m.at[0], x0, x1, ax.get_xscale() == "log") > 0.62
        top = _frac(m.at[1], y0, y1, ax.get_yscale() == "log") > 0.8              # beside the point, not above it
        t = ax.annotate(text, xy=(m.at[0], m.at[1]), xytext=((-6.0 if right else 6.0), 0.0 if top else 3.0),
                        textcoords="offset points", ha="right" if right else "left",
                        va="center" if top else "bottom", **kw)
        # a label across a drawn curve takes the first free side of its point, inside the axes
        r = _renderer(ax.figure)
        if _hits_curves(ax, t.get_window_extent(r)):
            start = (t.xyann, cast(Any, t).get_ha(), cast(Any, t).get_va())
            abox = ax.get_window_extent(r)
            for dx, dy, ha, va in ((6.0, 3.0, "left", "bottom"), (-6.0, 3.0, "right", "bottom"),
                                   (6.0, -3.0, "left", "top"), (-6.0, -3.0, "right", "top"),
                                   (0.0, 7.0, "center", "bottom"), (0.0, -7.0, "center", "top")):
                t.xyann = (dx, dy)
                t.set_horizontalalignment(cast(Any, ha))
                t.set_verticalalignment(cast(Any, va))
                bb = t.get_window_extent(r)
                inside = bb.x0 >= abox.x0 - 1 and bb.x1 <= abox.x1 + 1 and bb.y0 >= abox.y0 - 1 and \
                    bb.y1 <= abox.y1 + 1
                if inside and not _hits_curves(ax, bb):
                    break
            else:
                t.xyann = start[0]
                t.set_horizontalalignment(start[1])
                t.set_verticalalignment(start[2])
        return t
    if m.kind == "span":
        ax.axvspan(m.at[0], m.at[1], color=colour, alpha=0.12, linewidth=0, zorder=0.8, gid=tag)
        return ax.annotate(text, xy=(0.5 * (m.at[0] + m.at[1]), 1.0), xycoords=("data", "axes fraction"),
                           xytext=(0, -2.5), textcoords="offset points", ha="center", va="top", **kw)
    if m.kind == "arrow":
        ax.annotate("", xy=(m.at[2], m.at[3]), xytext=(m.at[0], m.at[1]),
                    arrowprops={"arrowstyle": "-|>", "color": colour, "linewidth": lw, "mutation_scale": 7.0,
                                "shrinkA": 0.0, "shrinkB": 0.0}, zorder=3.0)
        if text:
            t = ax.annotate(text, xy=(0.5 * (m.at[0] + m.at[2]), 0.5 * (m.at[1] + m.at[3])), xytext=(3.0, 0.0),
                            textcoords="offset points", ha="left", va="center", **kw)
            r = _renderer(ax.figure)
            if _hits_curves(ax, t.get_window_extent(r), pad=2.0):
                _clear_arrow_label(ax, t, m.at, r)
            return t
        return None
    if m.kind == "text":                          # near the right edge it ends at its point, inside the frame
        right = _frac(m.at[0], x0, x1, ax.get_xscale() == "log") > 0.8
        return ax.text(m.at[0], m.at[1], text, ha="right" if right else "left", va="center", **kw)
    return None


def _clear_arrow_label(ax: "Axes", t: Any, at: Sequence[float], r: Any) -> None:
    """Move the label of an arrow off the drawn curves: beside the arrow at its middle, at three quarters, at its head
    or at a quarter of its length, on either side and 3 to 15 pt from it, or beyond its head; the first of these
    places inside the axes where it covers no curve, and its own place when there is none."""
    start = (t.xy, t.xyann, t.get_ha(), t.get_va())
    abox = ax.get_window_extent(r)
    p0, p1 = (np.asarray(ax.transData.transform((at[0], at[1])), float),
              np.asarray(ax.transData.transform((at[2], at[3])), float))
    d = p1 - p0
    length = float(np.hypot(d[0], d[1]))
    if length <= 0.0:
        return
    u = d / length
    n = np.array([-u[1], u[0]])
    bb = t.get_window_extent(r)
    half = 0.5 * np.array([bb.width, bb.height])
    px = ax.figure.dpi / 72.0
    across = abs(n[0]) * half[0] + abs(n[1]) * half[1]          # the label's half-extent across and along the arrow
    along = abs(u[0]) * half[0] + abs(u[1]) * half[1]
    places = [(f, p0 + f * d + side * n * (across + gap * px)) for gap in (3.0, 6.0, 10.0, 15.0)
              for f in (0.5, 0.75, 1.0, 0.25) for side in (1.0, -1.0)]
    places += [(1.0, p1 + u * (along + gap * px)) for gap in (3.0, 6.0)]
    t.set_horizontalalignment("center")
    t.set_verticalalignment("center")
    inv = ax.transData.inverted()
    for f, centre in places:
        base = p0 + f * d
        t.xy = tuple(float(v) for v in inv.transform(base))
        t.xyann = (float((centre[0] - base[0]) / px), float((centre[1] - base[1]) / px))
        b = t.get_window_extent(r)
        if b.x0 >= abox.x0 + 1 and b.x1 <= abox.x1 - 1 and b.y0 >= abox.y0 + 1 and b.y1 <= abox.y1 - 1 \
                and not _hits_curves(ax, b, pad=2.0):
            return
    t.xy, t.xyann = start[0], start[1]
    t.set_horizontalalignment(start[2])
    t.set_verticalalignment(start[3])


def _hits_curves(ax: "Axes", box: Any, pad: float = 1.0) -> bool:
    """Whether a drawn data curve (a line in data coordinates) passes through ``box`` (display coordinates): each
    segment sampled at eight points."""
    for line in ax.get_lines():
        if not line.get_visible() or line.get_transform() != ax.transData:
            continue
        xy = np.column_stack([np.asarray(line.get_xdata(), float), np.asarray(line.get_ydata(), float)])
        if xy.shape[0] < 1:
            continue
        pts = line.get_transform().transform(xy)
        if pts.shape[0] > 1:
            f = np.linspace(0.0, 1.0, 8)[None, :, None]
            pts = (pts[:-1, None, :] * (1.0 - f) + pts[1:, None, :] * f).reshape(-1, 2)
        pts = pts[np.all(np.isfinite(pts), axis=1)]
        inside = ((pts[:, 0] > box.x0 - pad) & (pts[:, 0] < box.x1 + pad) & (pts[:, 1] > box.y0 - pad)
                  & (pts[:, 1] < box.y1 + pad))
        if bool(np.any(inside)):
            return True
    return False


def _overlap(a: Any, b: Any, pad: float = 1.0) -> bool:
    return bool(min(a.x1, b.x1) - max(a.x0, b.x0) > -pad and min(a.y1, b.y1) - max(a.y0, b.y0) > -pad)


def _offsets(t: Any, step: float, flip: bool = False) -> list[tuple[float, float, str, str]]:
    """Candidate offsets of an annotation: its own, then one to five lines above and below, then (``flip``) the same
    on the other side of its point."""
    dx, dy = t.xyann
    ha, va = t.get_ha(), t.get_va()
    out = [(dx, dy + k * step, ha, va) for k in (0, -1, 1, -2, 2, -3, 3, -4, 4, -5, 5)]
    if flip:
        other = {"left": "right", "right": "left"}.get(ha, ha)
        out += [(-dx, dy + k * step, other, va) for k in (0, -1, 1, -2, 2, -3, 3)]
    return out


def _renderer(fig: Any) -> Any:
    """The renderer that measures text on ``fig``: its canvas's, or, for a bare ``Figure`` (no pyplot, its canvas the
    base one, which cannot render), an Agg canvas attached to it, as ``savefig`` would."""
    get = getattr(fig.canvas, "get_renderer", None)
    if get is None:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        get = FigureCanvasAgg(fig).get_renderer
    return get()


def _settle(ax: "Axes", texts: list[Any], th: Theme, fixed: Sequence[Any] = (), *, inside: bool = True,
            candidates: Optional[Callable[[Any], list[tuple[float, float, str, str]]]] = None,
            own: Optional[dict[int, Any]] = None) -> list[Any]:
    """Place annotations so that none overlaps another or a ``fixed`` box (display coordinates; ``own`` maps a text's
    ``id`` to the one fixed box it may touch, such as its own arrow) and, with ``inside``, none leaves the axes: each
    takes the first of its candidate offsets (by default its own, then a line up or down at a time) that is free, or
    keeps its own when none is. Returns the boxes of the fixed and placed texts."""
    fig = ax.figure
    r = _renderer(fig)
    step = float(th.sizes["small"]) * 1.25
    abox = ax.get_window_extent(r)
    m = 2.0
    starts = {id(t): (t.xyann, t.get_ha(), t.get_va()) for t in texts if hasattr(t, "xyann")}

    px_per_pt = fig.dpi / 72.0

    def place(pad: float, clamp: bool = False) -> tuple[list[Any], int]:
        placed: list[Any] = list(fixed)
        stuck = 0
        for t in texts:
            if not hasattr(t, "xyann"):
                placed.append(t.get_window_extent(r))
                continue
            chosen = None
            mine = (own or {}).get(id(t))
            tries = list(candidates(t) if candidates is not None else _offsets(t, step))
            for k, (dx, dy, ha, va) in enumerate(tries + (tries if clamp else [])):
                t.xyann = (dx, dy)
                t.set_horizontalalignment(cast(Any, ha))
                t.set_verticalalignment(cast(Any, va))
                bb = t.get_window_extent(r)
                if k >= len(tries) and inside and bb.width <= abox.width - 2 * m:
                    # the last resort: a label wider than the room right of its point is moved
                    # left, along its row, until it ends inside the axes ("H28.5 = (Ip + 3.17 Up)/ω, mean field"
                    # ran off a narrow panel of the paper theme, so that no place was free and it kept its own, on
                    # another label)
                    shift = (abox.x1 - m - bb.x1) if bb.x1 > abox.x1 + m else \
                        (abox.x0 + m - bb.x0) if bb.x0 < abox.x0 - m else 0.0
                    if shift and abs(shift) <= 0.5 * bb.width:          # it stays at its point: half its width at most
                        t.xyann = (dx + shift / px_per_pt, dy)
                        bb = t.get_window_extent(r)
                if inside and (bb.x0 < abox.x0 - m or bb.x1 > abox.x1 + m or bb.y0 < abox.y0 - m or
                               bb.y1 > abox.y1 + m):
                    continue
                if not any(_overlap(bb, q, pad=pad) for q in placed if q is not mine):
                    chosen = bb
                    break
            if chosen is None:
                stuck += 1
                t.xyann, ha, va = starts[id(t)]
                t.set_horizontalalignment(cast(Any, ha))
                t.set_verticalalignment(cast(Any, va))
                chosen = t.get_window_extent(r)
            placed.append(chosen)
        return placed, stuck

    # a gap of 3 px between labels, which never touch; where that leaves a label without a free place, the whole
    # placement again with the 1 px of before
    placed, stuck = place(3.0)
    for clamp in (False, True):
        if not stuck:
            break
        for t in texts:
            if id(t) in starts:
                t.xyann, ha, va = starts[id(t)]
                t.set_horizontalalignment(cast(Any, ha))
                t.set_verticalalignment(cast(Any, va))
        placed, stuck = place(1.0, clamp)
    return placed


_LEGEND_LOCS = ("upper right", "upper left", "lower right", "lower left", "best", "center right", "center left",
                "upper center", "lower center")                        # a clean corner first
_LEGEND_PAD_PX = 3.0                                                   # data this close to the box counts as covered


#: what a hidden marker costs a legend's place, in samples of a line under it: a marker is a value of its own
_MARKER_COST = 25.0


def _legend_badness(ax: "Axes", bb: Any, boxes: list[Any], r: Any) -> float:
    """How much a legend box covers: printed values (heavily), then the drawn data (each marker as a value of its own,
    line vertices resampled along the path, bar or patch corners inside it)."""
    bad = 1000.0 * sum(1 for q in boxes if _overlap(bb, q, 0.0))
    bb = bb.expanded((bb.width + 2 * _LEGEND_PAD_PX) / max(bb.width, 1e-9),
                     (bb.height + 2 * _LEGEND_PAD_PX) / max(bb.height, 1e-9))
    for line in ax.lines:
        xy = line.get_transform().transform(np.asarray(line.get_xydata(), float))
        xy = xy[np.isfinite(xy).all(axis=1)]
        if len(xy) > 1 and line.get_linestyle() not in ("None", "none", ""):
            seg = np.hypot(*np.diff(xy, axis=0).T)                             # resampled every 3 px of the path,
            s_ = np.concatenate([[0.0], np.cumsum(seg)])                       # so that a steep flank counts
            n = int(min(6000, max(2, s_[-1] / 3.0)))
            t = np.linspace(0.0, s_[-1], n)
            xy = np.column_stack([np.interp(t, s_, xy[:, 0]), np.interp(t, s_, xy[:, 1])])
        if xy.size:
            inside = (xy[:, 0] >= bb.x0) & (xy[:, 0] <= bb.x1) & (xy[:, 1] >= bb.y0) & (xy[:, 1] <= bb.y1)
            bad += float(np.count_nonzero(inside))
    for patch in ax.patches:
        e = patch.get_window_extent(r)
        if _overlap(bb, e, 0.0):
            bad += 4.0
    from matplotlib.collections import PathCollection
    for coll in ax.collections:
        offs = np.asarray(coll.get_offsets())
        if len(offs):
            xy = coll.get_offset_transform().transform(np.asarray(offs, float))
            inside = (xy[:, 0] >= bb.x0) & (xy[:, 0] <= bb.x1) & (xy[:, 1] >= bb.y0) & (xy[:, 1] <= bb.y1)
            cost = _MARKER_COST if isinstance(coll, PathCollection) else 1.0      # a scatter's markers
            bad += cost * float(np.count_nonzero(inside))
    return bad


def _legend_setup(ax: "Axes", th: Theme) -> tuple[list[Any], list[str], list[str], dict[str, Any],
                                                   list[tuple[Any, Any]]]:
    """The legend's handles, its labels as given and wrapped to the axes' width, its keywords and the places it may
    take (the corners and edges first, then places inside the axes)."""
    from .layout import TextMetrics
    fig = ax.figure
    r = _renderer(fig)
    ax.get_xlim()                                  # settle a pending autoscale: the data transform reads the limits
    ax.get_ylim()
    small = float(th.sizes["small"])
    kw: dict[str, Any] = {"fontsize": small, "frameon": True, "facecolor": th.tokens["paper"], "edgecolor": "none",
          "framealpha": 0.85, "fancybox": False, "borderpad": 0.3, "handlelength": 1.6, "borderaxespad": 0.3,
          "labelcolor": th.tokens["ink"], "scatterpoints": 1}
    handles, raw = ax.get_legend_handles_labels()
    for proxy in getattr(ax, "_viz_proxies", ()):       # the swatches of clipped bar series
        handles.append(proxy)
        raw.append(str(proxy.get_label()))
    avail = ax.get_window_extent(r).width / fig.dpi - (1.6 + 0.8 + 0.6) * small / 72.0 - 0.06   # less the handle
    mt = TextMetrics(th, 1.0)
    labels = ["\n".join(wrap_text(lb, max(avail, 0.5), small, mt)) if mt.inches(lb, small)[0] > avail else lb
              for lb in raw]
    # the corners and edges first; then places inside the axes, for a legend that every corner would put on the data
    places: list[tuple[Any, Any]] = [(loc, None) for loc in _LEGEND_LOCS]
    places += [("center", (fx, fy)) for fy in (0.8, 0.6, 0.4, 0.2) for fx in (0.3, 0.5, 0.7)]
    return handles, list(raw), labels, kw, places


def _search_legend(ax: "Axes", handles: list[Any], labs: list[str], kw: dict[str, Any],
                   places: list[tuple[Any, Any]], boxes: list[Any],
                   extra_kw: dict[str, Any]) -> tuple[tuple[Any, Any], float]:
    """The place of ``places`` where the legend covers the least (:func:`_legend_badness`), and that cover; the
    first clean corner ends the search."""
    r = _renderer(ax.figure)
    ab = ax.get_window_extent(r)
    best: tuple[Any, Any] = ("best", None)
    best_bad = math.inf
    for loc, anchor in places:
        extra = {} if anchor is None else {"bbox_to_anchor": anchor}
        leg = ax.legend(handles, labs, loc=cast(Any, loc), **extra, **kw, **extra_kw)
        lb = leg.get_window_extent(r)
        leg.remove()
        if (anchor is not None or extra_kw) and (lb.x0 < ab.x0 - 0.5 or lb.x1 > ab.x1 + 0.5
                                                 or lb.y0 < ab.y0 - 0.5 or lb.y1 > ab.y1 + 0.5):
            continue                                                   # a place inside the axes must fit in them
        bad = _legend_badness(ax, lb, boxes, r)
        if bad < best_bad - 1e-9:
            best, best_bad = (loc, anchor), bad
        if bad == 0.0 and anchor is None:
            break                                                      # a clean corner: no need to look inside
    return best, best_bad


#: a legend that covers at least this much of the data at its best place (samples of a line under it, as
#: :func:`_legend_badness` counts them) makes room above the data, raising the top of an autoscaled y axis by its own
#: height, at most by ``_ROOM_MAX_FRAC`` of the axes' height
_ROOM_MIN_BAD = 4.0
_ROOM_MAX_FRAC = 0.5


def _make_legend_room(ax: "Axes", th: Theme) -> bool:
    """Raise the top of an autoscaled y axis (linear or log) by the legend's height and padding when the legend would
    cover the data wherever it went, so that it sits above them in an upper corner. Returns whether it did."""
    handles, _raw, labels, kw, places = _legend_setup(ax, th)
    if not handles:
        return False
    (_loc, _anchor), bad = _search_legend(ax, handles, labels, kw, places, [], {})
    if bad < _ROOM_MIN_BAD:
        return False
    r = _renderer(ax.figure)
    leg = ax.legend(handles, labels, loc="upper right", **kw)
    h = leg.get_window_extent(r).height
    leg.remove()
    ab = ax.get_window_extent(r)
    pad_px = 2.0 * _LEGEND_PAD_PX + 2.0 * float(kw["borderaxespad"]) * float(kw["fontsize"]) * ax.figure.dpi / 72.0
    frac = (h + pad_px) / max(ab.height, 1e-9)
    if frac > _ROOM_MAX_FRAC:
        return False
    y0, y1 = ax.get_ylim()
    if not (math.isfinite(y0) and math.isfinite(y1)) or y1 <= y0:
        return False
    if ax.get_yscale() == "log":
        if y0 <= 0.0:
            return False
        top = math.exp(math.log(y0) + (math.log(y1) - math.log(y0)) / (1.0 - frac))
    elif ax.get_yscale() == "linear":
        top = y0 + (y1 - y0) / (1.0 - frac)
    else:
        return False
    ax.set_ylim(y0, top)
    return True


def _place_legend(ax: "Axes", th: Theme, boxes: list[Any]) -> None:
    """The legend in the corner (or matplotlib's best place) that covers the fewest printed values and data; an entry
    too long for the axes is wrapped, so that the legend stays inside them. A legend that would hide a marker or a
    printed value wherever it went in one column tries one row of its entries, where that fits the axes' width."""
    handles, raw, labels, kw, places = _legend_setup(ax, th)
    (loc, anchor), bad = _search_legend(ax, handles, labels, kw, places, boxes, {})
    row: dict[str, Any] = {}
    if bad >= _MARKER_COST and len(handles) > 1:
        # one row of the entries, unwrapped
        (loc_r, anchor_r), bad_r = _search_legend(ax, handles, list(raw), kw, places, boxes,
                                                  {"ncols": len(handles), "columnspacing": 1.2})
        if bad_r < bad - 1e-9:
            loc, anchor, labels, row = loc_r, anchor_r, list(raw), {"ncols": len(handles), "columnspacing": 1.2}
    ax.legend(handles, labels, loc=cast(Any, loc), **({} if anchor is None else {"bbox_to_anchor": anchor}),
              **kw, **row).set_zorder(5.0)


def _fit_category_ticks(ax: "Axes", th: Theme) -> None:
    """Named x ticks that do not fit side by side, all of them across the axes or any two neighbours at their own
    positions, are set at 35° (their ends at the ticks)."""
    from .layout import TextMetrics
    labs = [t for t in ax.get_xticklabels() if t.get_text().strip()]
    if len(labs) < 2:
        return
    mt = TextMetrics(th, 1.0)
    small = float(th.sizes["small"])
    dpi = float(ax.figure.dpi)
    width = ax.get_window_extent(_renderer(ax.figure)).width / dpi
    widths = [mt.inches(t.get_text(), small)[0] for t in labs]
    xs = [float(ax.get_xaxis_transform().transform((t.get_position()[0], 0.0))[0]) / dpi for t in labs]
    order = sorted(range(len(labs)), key=lambda i: xs[i])
    crowded = any(0.5 * (widths[a] + widths[b]) + 0.03 > xs[b] - xs[a] for a, b in zip(order, order[1:]))
    if crowded or sum(w + 0.05 for w in widths) > 0.95 * width:
        for t in ax.get_xticklabels():
            t.set_rotation(35.0)
            t.set_horizontalalignment("right")
            t.set_rotation_mode("anchor")


def _display_simplified(ax: "Axes", x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """A polyline's points (n, 2) with those matplotlib's line simplification drops left out: the points within a
    ninth of a pixel of the line through their neighbours, in display space."""
    from matplotlib.path import Path
    pts = ax.transData.transform(np.column_stack([x, y]))
    cleaned = Path(pts).cleaned(simplify=True)
    verts = np.asarray(cleaned.vertices, float)
    v = verts if cleaned.codes is None else verts[np.asarray(cleaned.codes) != Path.STOP]
    return np.asarray(ax.transData.inverted().transform(v), float)


def _simplify_band(ax: "Axes", s: Series, coll: Any) -> None:
    """A filled band's polygon built from its edges simplified like lines: matplotlib simplifies a line for display but
    never a polygon, so a band of 1024 samples kept its 2048 vertices (34 kB of a field object's 116 kB) while the shots
    beside it were drawn with about 240 each. Only a single band of finite samples, on linear axes, is simplified;
    anything else is left as drawn."""
    from matplotlib.collections import PolyCollection
    x = np.asarray(s.data["x"], float)
    lo, hi = np.asarray(s.data["lower"], float), np.asarray(s.data["upper"], float)
    if x.size < 256 or not (np.all(np.isfinite(x)) and np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        return
    if ax.get_xscale() != "linear" or ax.get_yscale() != "linear" or len(coll.get_paths()) != 1:
        return
    upper = _display_simplified(ax, x, hi)
    lower = _display_simplified(ax, x, lo)[::-1]
    PolyCollection.set_verts(coll, [np.vstack([upper, lower])], closed=True)


#: the second cue of the solid, labelled curves of one panel after the first, so that a legend's entries differ by their
#: dashes too
_SERIES_DASHES: tuple[Any, ...] = ((0, (5.0, 1.6)), (0, (1.0, 1.3)), (0, (5.0, 1.5, 1.0, 1.5)),
                                   (0, (3.0, 1.2, 1.0, 1.2, 1.0, 1.2)), (0, (8.0, 2.2)), (0, (2.0, 2.0)))


def _draw_plot(ax: "Axes", p: Plot, th: Theme, cax: Optional["Axes"],
               box: Optional[tuple[float, float]] = None) -> None:
    _style_axes(ax, th)
    mappable = None
    handles = []
    fills = []
    seen_points = False
    solid = [s for s in p.series if s.kind == "line" and s.style == "solid" and s.label is not None]
    cued = len(solid) >= 2 and len({s.role for s in solid}) >= 2
    k_solid = 0
    group_dash: dict[tuple[str, str], Any] = {}        # the dashes of a labelled curve, which its group shares
    for s in p.series:
        h = _draw_series(ax, s, th)
        if cued and s.kind == "line" and s.style == "solid" and s.label is not None and h is not None:
            group_dash.pop((s.role, s.source), None)
            if k_solid:
                dash = _SERIES_DASHES[(k_solid - 1) % len(_SERIES_DASHES)]
                h.set_linestyle(dash)
                group_dash[(s.role, s.source)] = dash
            k_solid += 1
        elif cued and s.kind == "line" and s.style == "solid" and h is not None and (s.role, s.source) in group_dash:
            # an unlabelled curve after a labelled one of its role and source is one of the curves that legend entry
            # stands for (shots 1–7 of one entry), so it takes the entry's dashes
            h.set_linestyle(group_dash[(s.role, s.source)])
        if s.kind == "scatter":
            seen_points = True
        elif s.kind == "line" and seen_points and h is not None:      # a curve given after a cloud of points (its
            h.set_zorder(2.4)                                         # covariance's 1/e contour) lies on top of it
        if s.kind == "bars" and h is not None:
            handles.append(h)
        if s.kind == "fill" and h is not None:
            fills.append((s, h))
        if s.element and h is not None:                  # the element it depicts or derives from
            for art in (getattr(h, "patches", None) or [h]):
                if hasattr(art, "set_gid"):
                    art.set_gid(f"element:{s.element}")
        if mappable is None and (s.kind == "image" or (s.kind == "contour" and s.cmap is not None)
                                 or (s.kind in ("scatter", "segments") and "c" in s.data)):
            mappable = h
    _apply_axis(ax, p.x, "x", th)
    _apply_axis(ax, p.y, "y", th)
    if p.x.limits is not None:                           # bars beyond the drawn range are clipped: they are not drawn
        lo, hi = sorted(ax.get_xlim())
        for h in handles:
            hidden = False
            for patch in getattr(h, "patches", ()):
                a, b = sorted((patch.get_x(), patch.get_x() + patch.get_width()))
                if a > hi or b < lo:
                    patch.set_visible(False)
                    hidden = True
            # the legend draws a bar container's first patch: keep its swatch when that bar is clipped
            patches = list(getattr(h, "patches", ()))
            if hidden and patches and not patches[0].get_visible():
                shown = next((q for q in patches if q.get_visible()), None)
                if shown is not None and h.get_label() and not str(h.get_label()).startswith("_"):
                    from matplotlib.patches import Patch
                    # a swatch for the legend alone (not drawn on the axes)
                    proxy = Patch(facecolor=shown.get_facecolor(), edgecolor=shown.get_edgecolor(),
                                  label=h.get_label(), hatch=shown.get_hatch())
                    h.set_label("_" + str(h.get_label()))             # the container out of the legend
                    setattr(ax, "_viz_proxies", list(getattr(ax, "_viz_proxies", [])) + [proxy])
    if p.aspect == "equal":
        # the data limits give way, not the box: the axes keep the square the layout gave them, so that a row's panels,
        # its titles and the badge line up with it; without the box's size (a plot of viz.plots) the box gives way
        if box is not None and ax.get_xscale() == "linear" and ax.get_yscale() == "linear":
            # the shorter range widened about its centre to the box's shape (matplotlib's own "datalim" may narrow
            # one instead, which cut a Gaussian mixture's ellipse)
            (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
            dx, dy = x1 - x0, y1 - y0
            ratio = float(box[1]) / max(float(box[0]), 1e-9)          # the box's height over its width
            if dx != 0 and dy != 0:
                if abs(dy) / abs(dx) > ratio:                           # data taller than the box: wider x
                    c, half = 0.5 * (x0 + x1), 0.5 * abs(dy) / ratio * (1 if dx > 0 else -1)
                    ax.set_xlim(c - half, c + half)
                else:                                                   # data wider than the box: taller y
                    c, half = 0.5 * (y0 + y1), 0.5 * abs(dx) * ratio * (1 if dy > 0 else -1)
                    ax.set_ylim(c - half, c + half)
        ax.set_aspect("equal", adjustable="box")
        ax.apply_aspect()                          # the drawn box now, so that labels and the legend see it
    for s, h in fills:                             # a band's edges simplified as a line is, once the axes are set
        _simplify_band(ax, s, h)
    if p.x.ticks:
        _fit_category_ticks(ax, th)
    texts = [t for t in (_draw_mark(ax, m, th) for m in p.marks) if t is not None]
    labelled = p.legend and any(s.label is not None for s in p.series)
    if (labelled and p.y.limits is None and p.aspect != "equal"
            and not any(s.kind in ("image", "contour") for s in p.series)):
        _make_legend_room(ax, th)                  # before the labels settle: they read the final limits
    boxes = _settle(ax, texts, th) if texts else []
    if labelled:
        _place_legend(ax, th, boxes)
    if cax is not None and mappable is not None:
        fig = ax.figure
        cb = fig.colorbar(mappable, cax=cax)
        cb.set_label(p.colorbar or "", fontsize=th.sizes["small"], color=th.tokens["ink"], labelpad=2.0)
        cb.ax.tick_params(labelsize=th.sizes["small"], colors=th.tokens["quiet"], length=2.0, width=0.5, pad=1.5)
        cb.outline.set_edgecolor(th.tokens["quiet"])
        cb.outline.set_linewidth(0.6)
    elif cax is not None:
        cax.set_axis_off()


# ---------------------------------------------------------------------------------------------------------------------
# level schemes
# ---------------------------------------------------------------------------------------------------------------------

_KIND_ROLE = {"absorb": "driver", "emit": "harmonic", "decay": "quiet", "pump": "quiet", "dephase": "quiet",
              "couple": "ink", "tunnel": "electron"}


def _spread(ys: list[float], gap: float) -> list[float]:
    """Positions at least ``gap`` apart, each as near its wish as the order allows (a 1-D label repulsion)."""
    n = len(ys)
    if n < 2:
        return list(ys)
    order = sorted(range(n), key=lambda i: ys[i])
    pos = [ys[i] for i in order]
    for _ in range(60):
        moved = False
        for k in range(1, n):
            if pos[k] - pos[k - 1] < gap:
                mid = 0.5 * (pos[k] + pos[k - 1])
                pos[k - 1], pos[k] = mid - gap / 2, mid + gap / 2
                moved = True
        if not moved:
            break
    out = [0.0] * n
    for k, i in enumerate(order):
        out[i] = pos[k]
    return out


def _wavy(x0: float, y0: float, x1: float, y1: float, amp: float, n_waves: float,
          aspect: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """A wavy path from (x0, y0) to (x1, y1): a sine across the line, ``amp`` in x units (``aspect`` = the y units
    per x unit on the drawing, so that the waves stay perpendicular)."""
    t = np.linspace(0.0, 1.0, 120)
    env = np.sin(np.pi * np.clip(t / 0.85, 0.0, 1.0))
    dx, dy = x1 - x0, (y1 - y0) / max(aspect, 1e-300)
    n = float(np.hypot(dx, dy)) or 1.0
    nx, ny = -dy / n, dx / n
    w = amp * env * np.sin(2 * np.pi * n_waves * t)
    return x0 + dx * t + nx * w, y0 + (dy * t + ny * w) * aspect


_PATH_GAP_IN = 0.40                # between two columns of levels: room for the transitions that join them


def level_geometry(s: LevelScheme, th: Theme, w_in: float, mt: Any) -> tuple[list[float], float, float, list[bool]]:
    """Where a level scheme's columns go, in inches from the axes' left edge: each column's line start, the common
    line length (as long as the labels leave room for, between 0.30 and 1.40 in), the x extent of the drawing (the
    axes' width, or more when the labels need it) and, per column, whether its labels stand left of its lines: with
    two columns or more the first column's labels stand on its outer (left) side, so that the transitions between
    the columns cross no label."""
    labels = level_columns(s, th, mt)
    ncol = len(labels)
    left = [ncol > 1 and c == 0 for c in range(ncol)]
    fixed = sum(_LABEL_GAP_IN + w for w in labels) + _LEVEL_GAP_IN + (ncol - 1) * _PATH_GAP_IN
    line = min(_LINE_MAX_IN, max(_LINE_MIN_IN, (w_in - fixed - 0.05) / max(ncol, 1)))
    starts, x = [], _LEVEL_GAP_IN
    for c, w in enumerate(labels):
        if c:
            x += _PATH_GAP_IN
        if left[c]:
            x += w + _LABEL_GAP_IN
            starts.append(x)
            x += line
        else:
            starts.append(x)
            x += line + _LABEL_GAP_IN + w
    return starts, line, max(w_in, x + 0.05), left


def _draw_levels(ax: "Axes", s: LevelScheme, th: Theme, h_in: float, w_in: float = 3.0) -> None:
    """A level scheme: x in inches across the axes (so that lines, labels and arrows keep their sizes at any width),
    the columns side by side, each line followed by its label (labels in a column pushed apart along the energy and
    tied to their level by a leader when moved), and the transitions within the lines of their column, their labels
    placed clear of the level labels and of each other."""
    from matplotlib.patches import Arc, FancyArrowPatch

    from .layout import TextMetrics
    tok = th.tokens
    small = float(th.sizes["small"])
    _style_axes(ax, th)
    mt = TextMetrics(th, 1.0)
    starts, line, x_max, left_labels = level_geometry(s, th, w_in, mt)
    label_w = level_columns(s, th, mt)
    energies = [lev.energy for lev in s.levels]
    lo, hi = min(energies), max(energies)
    span = hi - lo if hi > lo else max(abs(hi), 1.0)
    if s.energy.limits is not None:
        lo_l, hi_l = s.energy.limits
    else:
        lo_l, hi_l = lo - 0.08 * span, hi + 0.12 * span
        if s.continuum is not None:
            hi_l = max(hi_l, s.continuum + 0.15 * span)
        if s.columns:                             # room above the top label for the column headings
            frac = small / 72.0 * 1.3 / max(h_in, 0.1)                         # a line, as a fraction of the axes
            hi_l = max(hi_l, hi + (hi - lo_l) * 2.6 * frac / max(1.0 - 2.6 * frac, 0.3))
    ax.set_xlim(0.0, x_max)
    ax.set_ylim(lo_l, hi_l)
    ax.set_ylabel(s.energy.text, fontsize=small, color=tok["ink"], labelpad=1.5)
    ax.set_xticks([])
    if s.energy.ticks:                            # named ticks: levels drawn apart print their own energies
        ax.set_yticks([p for p, _ in s.energy.ticks])
        ax.set_yticklabels([t for _, t in s.energy.ticks])
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    fixed: list[Any] = []                         # texts that stay where they are: headings and level labels
    moving: list[Any] = []                        # the transition labels, placed around them
    if s.continuum is not None:
        ax.axhspan(s.continuum, hi_l, color=tok["matter_fill"], alpha=0.7, linewidth=0, zorder=0.5)
        fixed.append(ax.text(0.02, s.continuum, " continuum", transform=ax.get_yaxis_transform(), ha="left",
                             va="bottom", fontsize=small, color=tok["quiet"], zorder=1.0, gid="continuum"))
    for c, name in enumerate(s.columns):
        x_head = starts[c] - (_LABEL_GAP_IN + label_w[c] if left_labels[c] else 0.0)
        fixed.append(ax.text(x_head, 0.995, name, transform=ax.get_xaxis_transform(), ha="left", va="top",
                             fontsize=small, color=tok["quiet"], gid="column"))
    # the levels and their labels, the labels pushed apart within their column
    per_in = (hi_l - lo_l) / max(h_in, 0.1)
    gap = small / 72.0 * 1.25 * per_in
    by_col: dict[int, list[int]] = {}
    for i, lev in enumerate(s.levels):
        by_col.setdefault(lev.column, []).append(i)
    for col, idx in by_col.items():
        want = [s.levels[i].energy for i in idx]
        got = _spread(want, gap)
        xa, xb = starts[col], starts[col] + line
        for i, y in zip(idx, got):
            lev = s.levels[i]
            lw = th.lines["thin"] + (0.6 if lev.degeneracy > 1 else 0.0)
            ax.plot([xa, xb], [lev.energy, lev.energy], color=tok["ink"], linewidth=lw, solid_capstyle="butt",
                    zorder=2.0)
            text = lev.label.text + (f"  ×{lev.degeneracy}" if lev.degeneracy > 1 else "")
            on_left = left_labels[col]
            fixed.append(ax.text(xa - _LABEL_GAP_IN if on_left else xb + _LABEL_GAP_IN, y, text,
                                 ha="right" if on_left else "left", va="center", fontsize=small,
                                 fontstyle="italic" if _looks_computed(lev.label) else "normal",
                                 color=tok["ink"], zorder=4.0, gid="level"))
            if abs(y - lev.energy) > 0.5 * gap:
                end = xa if on_left else xb
                ax.plot([end, end + (-0.8 if on_left else 0.8) * _LABEL_GAP_IN], [lev.energy, y], color=tok["quiet"],
                        linewidth=th.lines["leader"], zorder=3.0)
    # the transitions, side by side within the lines of their column
    weights = [t.weight for t in s.transitions if t.weight is not None]
    wmax = max(weights) if weights and max(weights) > 0 else 1.0
    level_of = {lev.id: lev for lev in s.levels}
    slots: dict[int, int] = {}
    counts: dict[int, int] = {}
    for t in s.transitions:
        c = level_of[t.src].column
        counts[c] = counts.get(c, 0) + 1
    aspect = (hi_l - lo_l) / max(h_in, 0.1) / (x_max / max(w_in, 0.1))       # y units per x unit on the page
    arrows: list[tuple[tuple[float, float], tuple[float, float]]] = []
    owner: dict[int, int] = {}                    # a transition label -> its arrow
    for t in s.transitions:
        a, b = level_of[t.src], level_of[t.dst]
        c = a.column
        k = slots.get(c, 0)
        slots[c] = k + 1
        n = counts[c]
        x = starts[c] + line * (0.083 + (k + 0.5) * (0.833 / max(n, 1)))
        xb_ = x if b.column == c else starts[b.column] + 0.5 * line
        colour = _colour(th, t.role if t.role is not None else _KIND_ROLE[t.kind])
        lw = th.lines["fine"] + 0.3
        if t.weight is not None:
            lw = th.lines["fine"] + (th.lines["beam"] - th.lines["fine"]) * min(t.weight / wmax, 1.0)
        y0, y1 = a.energy, b.energy
        if t.kind == "dephase":
            ax.add_patch(Arc((x, y0 + 0.25 * gap), 0.12, 0.9 * gap, theta1=20, theta2=340, color=colour,
                             linewidth=lw, linestyle=_DASH["dotted"], zorder=3.0))
        elif t.kind == "emit":
            wx, wy = _wavy(x, y0, xb_, y1, 0.05, max(2.0, min(6.0, abs(y1 - y0) / max(gap, 1e-12) / 1.5)), aspect)
            ax.plot(wx[:-8], wy[:-8], color=colour, linewidth=lw, zorder=3.0)
            ax.add_patch(FancyArrowPatch((wx[-9], wy[-9]), (xb_, y1), arrowstyle="-|>", mutation_scale=7.0,
                                         color=colour, linewidth=lw, shrinkA=0.0, shrinkB=0.0, zorder=3.0))
        else:
            style = {"absorb": "-|>", "decay": "-|>", "pump": "-|>", "couple": "<|-|>", "tunnel": "-|>"}[t.kind]
            ls = {"absorb": "-", "decay": _DASH["dashed"], "pump": _DASH["dashed"], "couple": "-",
                  "tunnel": _DASH["dotted"]}[t.kind]
            ax.add_patch(FancyArrowPatch((x, y0), (xb_, y1), arrowstyle=style, mutation_scale=7.0, color=colour,
                                         linewidth=lw, linestyle=ls, shrinkA=0.0, shrinkB=0.0, zorder=3.0))
        arrows.append(((x, y0), (xb_, y1)))
        if t.label is not None and t.label.text:
            left = False
            owner[len(moving)] = len(arrows) - 1
            moving.append(ax.annotate(t.label.text, xy=(0.5 * (x + xb_), 0.5 * (y0 + y1)),
                                      xytext=(-3.0 if left else 3.0, 0.0), textcoords="offset points",
                                      ha="right" if left else "left", va="center", fontsize=small,
                                      fontstyle="italic" if _looks_computed(t.label) else "normal",
                                      color=colour, zorder=4.0, gid="transition",
                                      bbox={"boxstyle": "round,pad=0.08", "facecolor": tok["paper"],
                                            "edgecolor": "none", "alpha": 0.8}))
    if moving:
        r = _renderer(ax.figure)
        step = small * 1.25
        from matplotlib.transforms import Bbox
        boxes = []                                # each arrow's box: no label may sit on another transition
        for (xa_, ya_), (xb2, yb_) in arrows:
            (p0, q0), (p1, q1) = ax.transData.transform([(xa_, ya_), (xb2, yb_)])
            boxes.append(Bbox.from_extents(min(p0, p1) - 1.5, min(q0, q1), max(p0, p1) + 1.5, max(q0, q1)))
        own = {id(moving[i]): boxes[j] for i, j in owner.items()}
        _settle(ax, moving, th, [t.get_window_extent(r) for t in fixed] + boxes,
                candidates=lambda t: _offsets(t, step, flip=True), own=own)


# ---------------------------------------------------------------------------------------------------------------------
# graphs
# ---------------------------------------------------------------------------------------------------------------------

def graph_positions(g: Graph) -> dict[str, tuple[float, float]]:
    """Where the nodes of a graph go: ``given``; ``circular``, on the unit circle from the top, clockwise;
    ``grid``, row by row in a square grid; ``layered``, a longest-path layering (each node one layer right of its
    deepest predecessor, or one layer below it with ``flow="down"``; a cycle is broken at its first node), each layer
    ordered by the mean place of its predecessors. Down the page the members of a layer stand one under the other,
    each layer indented from the last, so that every label stands beside its node."""
    ids = [n.id for n in g.nodes]
    if g.layout == "given" and g.positions is not None:
        return {i: g.positions[i] for i in ids}
    n = len(ids)
    if g.layout == "circular":
        return {i: (math.sin(2 * math.pi * k / n), math.cos(2 * math.pi * k / n)) for k, i in enumerate(ids)}
    if g.layout == "grid":
        m = max(1, math.ceil(math.sqrt(n)))
        return {i: (float(k % m), -float(k // m)) for k, i in enumerate(ids)}
    preds: dict[str, list[str]] = {i: [] for i in ids}
    for e in g.edges:
        if e.src != e.dst:
            preds[e.dst].append(e.src)
    layer: dict[str, int] = {}
    visiting: set[str] = set()

    def depth(i: str) -> int:
        if i in layer:
            return layer[i]
        if i in visiting:                       # a cycle: broken here
            return 0
        visiting.add(i)
        d = 0
        for q in preds[i]:
            d = max(d, depth(q) + 1)
        visiting.discard(i)
        layer[i] = d
        return d

    for i in ids:
        depth(i)
    layers: dict[int, list[str]] = {}
    for i in ids:
        layers.setdefault(layer[i], []).append(i)
    place: dict[str, float] = {}
    pos: dict[str, tuple[float, float]] = {}
    row = 0.0                                   # flowing down: the next free row
    for d in sorted(layers):
        members = layers[d]
        if d > 0:
            members.sort(key=lambda i: (np.mean([place[q] for q in preds[i] if q in place]) if any(q in place for q in
                                         preds[i]) else 0.0, ids.index(i)))
        k = len(members)
        for r, i in enumerate(members):
            place[i] = r - (k - 1) / 2
            if g.flow == "down":
                pos[i] = (0.35 * float(d), -row)
                row += 1.0
            else:
                pos[i] = (float(d), -place[i])
    return pos


def _draw_graph(ax: "Axes", g: Graph, th: Theme) -> None:
    from matplotlib.patches import FancyArrowPatch
    tok = th.tokens
    small = float(th.sizes["small"])
    ax.set_axis_off()
    pos = graph_positions(g)
    xs = np.array([p[0] for p in pos.values()])
    ys = np.array([p[1] for p in pos.values()])
    weights = [abs(e.weight) for e in g.edges if e.weight is not None]
    wmax = max(weights) if weights and max(weights) > 0 else 1.0
    edge_texts: list[Any] = []
    node_texts: list[Any] = []
    ground = {"boxstyle": "round,pad=0.08", "facecolor": tok["paper"], "edgecolor": "none", "alpha": 0.85}
    for e in g.edges:
        (x0, y0), (x1, y1) = pos[e.src], pos[e.dst]
        lw = th.lines["fine"] + 0.3
        if e.weight is not None:
            lw = th.lines["fine"] + (th.lines["beam"] - th.lines["fine"]) * min(abs(e.weight) / wmax, 1.0)
        colour = _colour(th, e.role, "quiet")
        if e.src == e.dst:
            continue
        # down the page an edge leaves its node downwards and enters the next from the left, as an outline's
        down = g.layout == "layered" and g.flow == "down" and x1 > x0 + 1e-9
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>" if e.directed else "-",
                                     mutation_scale=6.0, color=colour, linewidth=lw, linestyle=_DASH[e.style],
                                     shrinkA=4.0, shrinkB=4.0, zorder=1.5,
                                     connectionstyle="angle,angleA=-90,angleB=180,rad=3" if down
                                     else "arc3,rad=0.0"))
        if e.label is not None and e.label.text:
            flat = abs(y1 - y0) < 1e-12 and float(np.ptp(ys)) < 1e-9 * max(float(np.ptp(xs)), 1.0)
            edge_texts.append(ax.annotate(e.label.text, xy=(0.5 * (x0 + x1), 0.5 * (y0 + y1)),
                                          xytext=(0.0, -7.0 if flat else 0.0), textcoords="offset points",
                                          ha="center", va="top" if flat else "center", fontsize=small,
                                          color=tok["quiet"], zorder=3.5, gid="edge",
                                          bbox={"boxstyle": "round,pad=0.1", "facecolor": tok["paper"],
                                                "edgecolor": "none"}))
    values = [abs(n.value) for n in g.nodes if n.value is not None]
    vmax = max(values) if values and max(values) > 0 else 1.0
    circular = g.layout == "circular"
    chain = g.layout == "given" and float(np.ptp(ys)) < 1e-9 * max(float(np.ptp(xs)), 1.0)
    # a node whose edges all leave to the right takes its label on the left, off its own edges
    right_of: dict[str, list[bool]] = {}
    for e in g.edges:
        if e.src != e.dst:
            right_of.setdefault(e.src, []).append(pos[e.dst][0] > pos[e.src][0] + 1e-9)
            right_of.setdefault(e.dst, []).append(pos[e.src][0] > pos[e.dst][0] + 1e-9)
    on_left = ({nid for nid, r in right_of.items() if r and all(r)}
               if not (chain or circular or g.flow == "down") else set())
    for nd in g.nodes:
        x, y = pos[nd.id]
        size = 5.5 if nd.value is None else 4.0 + 5.0 * min(abs(nd.value) / vmax, 1.0)
        colour = _colour(th, nd.role)
        ax.plot([x], [y], linestyle="none", marker="o", markersize=size, markerfacecolor=tok["paper"],
                markeredgecolor=colour, markeredgewidth=th.lines["thin"], zorder=3.0)
        if circular:
            r = math.hypot(x, y) or 1.0
            ux, uy = x / r, y / r
            node_texts.append(ax.annotate(nd.label.text, xy=(x, y), xytext=(10.0 * ux, 10.0 * uy),
                                          textcoords="offset points",
                                          ha="left" if ux > 0.2 else ("right" if ux < -0.2 else "center"),
                                          va="bottom" if uy > 0.2 else ("top" if uy < -0.2 else "center"),
                                          fontsize=small, color=tok["ink"], zorder=4.0, gid="node", bbox=ground))
        elif chain:
            node_texts.append(ax.annotate(nd.label.text, xy=(x, y), xytext=(0.0, 6.0), textcoords="offset points",
                                          ha="center", va="bottom", fontsize=small, color=tok["ink"], zorder=4.0,
                                          gid="node", bbox=ground))
        else:
            left = nd.id in on_left
            node_texts.append(ax.annotate(nd.label.text, xy=(x, y), xytext=(-5.0 if left else 5.0, 0.0),
                                          textcoords="offset points", ha="right" if left else "left", va="center",
                                          fontsize=small, color=tok["ink"], zorder=4.0, gid="node", bbox=ground))
    if chain:
        span = float(np.ptp(xs)) or 1.0
        ax.set_xlim(float(xs.min()) - 0.06 * span, float(xs.max()) + 0.06 * span)
        ax.set_ylim(-1.0, 1.0)
    else:
        pad_x = 0.35 if circular else (0.9 if on_left else (0.1 if g.flow == "down" else 0.2))
        ax.set_xlim(float(xs.min()) - pad_x, float(xs.max()) + (0.45 if circular else 0.9))
        ax.set_ylim(float(ys.min()) - (0.6 if g.flow == "down" else 0.35), float(ys.max()) + 0.35)
        if g.layout in ("circular", "grid", "given"):
            ax.set_aspect("equal", adjustable="box")
    _place_graph_labels(ax, node_texts, edge_texts, th, chain)


def _node_candidates(t: Any, step: float) -> list[tuple[float, float, str, str]]:
    """A node label's places: its own, the four sides of its node, then nudged a line up or down."""
    own = (t.xyann[0], t.xyann[1], t.get_ha(), t.get_va())
    sides = [own, (6.0, 0.0, "left", "center"), (-6.0, 0.0, "right", "center"), (0.0, 7.0, "center", "bottom"),
             (0.0, -7.0, "center", "top"), (5.0, 5.0, "left", "bottom"), (-5.0, 5.0, "right", "bottom"),
             (5.0, -5.0, "left", "top"), (-5.0, -5.0, "right", "top")]
    out = list(dict.fromkeys(sides))
    out += [(dx, dy + k * step * 0.6, ha, va) for k in (1, -1) for dx, dy, ha, va in sides[:3]]
    return out


def _place_graph_labels(ax: "Axes", nodes: list[Any], edges: list[Any], th: Theme, chain: bool) -> None:
    """Node labels apart from each other (each on the first free side of its node), edge labels apart from them, and
    the axes' limits widened until every label lies inside them."""
    step = float(th.sizes["small"]) * 1.1
    fig = ax.figure
    r = _renderer(fig)
    for _ in range(3):
        boxes = _settle(ax, nodes, th, inside=False, candidates=lambda t: _node_candidates(t, step))
        _settle(ax, edges, th, boxes, inside=False)
        texts = nodes + edges
        if not texts:
            return
        inv = ax.transData.inverted()
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        nx0, nx1, ny0, ny1 = x0, x1, y0, y1
        for t in texts:
            bb = t.get_window_extent(r)
            (a, b), (c, d) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
            nx0, nx1, ny0, ny1 = min(nx0, a), max(nx1, c), min(ny0, b), max(ny1, d)
        if (nx0, nx1, ny0, ny1) == (x0, x1, y0, y1):
            return
        px, py = 0.02 * (nx1 - nx0), 0.02 * (ny1 - ny0)
        ax.set_xlim(nx0 - (px if nx0 < x0 else 0.0), nx1 + (px if nx1 > x1 else 0.0))
        ax.set_ylim(ny0 - (py if ny0 < y0 else 0.0), ny1 + (py if ny1 > y1 else 0.0))
        if chain:
            return

