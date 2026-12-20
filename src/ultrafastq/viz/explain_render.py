# SPDX-License-Identifier: MIT
"""Drawing an explanation: the setup across the top, the mechanism and the observable side by side under it, each headed
by what it is and how it came about (its mode), and under them the key of the elements (one colour each, in every
panel), the notes of the scenario and what the figure computed.

The figure is half as wide again as the theme's (9.6 in on the screen themes; the two-column width of 7 in on the
paper theme). The setup keeps its own drawing's size (its labels keep their type size; a figure too narrow for it is
widened); each of the other two parts is drawn as its own figure would be (:func:`~ultrafastq.viz.mechanism_render.render_mechanism`
into a container axes, or a card), in a column of half the remaining width.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any, Optional, Sequence

from .scene import Card, ExplainScene, MechanismScene, ResultScene
from .style import Theme

if TYPE_CHECKING:
    from matplotlib.axes import Axes

__all__ = ["render_explain", "explain_width", "MODE_WORDS"]

#: how each mode reads in a part's heading
MODE_WORDS = {"computed": "computed", "given": "given", "outline": "outline", "needs": "needs values",
              "refused": "refused", "not_implemented": "not implemented", "drawn": "drawn"}
_PAD, _GAP = 0.10, 0.24


def explain_width(th: Theme) -> float:
    """The width (inches) of an explanation's figure in the theme."""
    from .mechanism_render import WIDE_PAPER_IN
    return float(WIDE_PAPER_IN) if th.name == "paper" else 1.5 * float(th.width_in)


def _part_height(part: Any, width_in: float, th: Theme, show_equations: bool) -> float:
    from .mechanism_render import scene_height
    from .result_render import card_height
    if isinstance(part, (MechanismScene, ResultScene)):
        return scene_height(part, width_in, th, show_equations=show_equations)
    if isinstance(part, Card):
        lines = len(_card_title_lines(part, width_in, th))
        title = float(th.sizes["label"]) / 72.0 * (1.6 + 1.25 * (lines - 1))
        return title + card_height(part, width_in - 0.12, th) + 0.12
    return 0.0


def _card_title_lines(card: Card, width_in: float, th: Theme) -> list[str]:
    """A card's title wrapped to its column."""
    from .layout import TextMetrics
    from .mechanism_render import wrap_text
    return list(wrap_text(card.title, max(width_in - 0.12, 0.5), float(th.sizes["label"]), TextMetrics(th, 1.0))) \
        or [card.title]


def _key_rows(scene: ExplainScene, width_in: float, th: Theme, mt: Any) -> list[list[tuple[str, str, float]]]:
    """The key's items (colour, text, width), in rows that fit ``width_in``."""
    small = float(th.sizes["small"])
    rows: list[list[tuple[str, str, float]]] = [[]]
    x = 0.0
    lead = mt.inches("key: ", small, "bold")[0]
    x = lead
    for k in scene.key:
        text = f"{k.label} ({k.cue})"
        w = mt.inches("■ " + text, small)[0] + 0.22
        if x + w > width_in and rows[-1]:
            rows.append([])
            x = lead
        rows[-1].append((k.colour, text, w))
        x += w
    return rows


def _note_columns(notes: Sequence[str], width_in: float, th: Theme, mt: Any) -> list[list[str]]:
    """The notes wrapped, in two columns where the figure is wide enough (one on a narrow figure)."""
    from .mechanism_render import wrap_text
    small = float(th.sizes["small"])
    ncol = 2 if width_in >= 6.0 and len(notes) > 3 else 1
    col_w = (width_in - (ncol - 1) * 0.25) / ncol
    wrapped = [list(wrap_text(n, col_w, small, mt)) for n in notes]
    if ncol == 1:
        return [[line for w in wrapped for line in w]]
    total = sum(len(w) for w in wrapped)
    left: list[str] = []
    k = 0
    while k < len(wrapped) and len(left) + len(wrapped[k]) <= (total + 1) // 2:
        left += wrapped[k]
        k += 1
    right = [line for w in wrapped[k:] for line in w]
    return [left, right]


def render_explain(scene: ExplainScene, ax: Optional["Axes"], th: Theme, *,
                   show_equations: bool = False) -> "Axes":
    """Draw an explanation into a new figure (or into ``ax``, which then holds the parts as inset axes). Returns the
    container axes; its ``child_axes`` are the setup's axes, then the mechanism's and the observable's containers."""
    from .layout import TextMetrics
    from .mechanism_render import render_mechanism
    from .render import _new_figure, drawing_size, render
    from .result_render import card_height, draw_card
    tok = th.tokens
    small, lab_size, title_size = float(th.sizes["small"]), float(th.sizes["label"]), float(th.sizes["title"])
    mt = TextMetrics(th, 1.0)
    line_h = small / 72.0 * 1.32
    head_h = lab_size / 72.0 * 1.7
    title_h = title_size / 72.0 * 1.7 if scene.title else 0.0

    # the setup at its own size: its labels keep their type size, so a drawing is never shrunk (a figure too narrow
    # for it is widened)
    sw, sh = (drawing_size(dataclasses.replace(scene.setup, footnotes=()), th.name) if scene.setup is not None
              else (0.0, 0.0))
    if ax is None:
        width = max(explain_width(th), sw + 2 * _PAD)
    else:
        width = ax.get_position().width * ax.figure.get_figwidth()
        f = min(1.0, (width - 2 * _PAD) / sw if sw > 0 else 1.0)
        sw, sh = sw * f, sh * f
    inner = width - 2 * _PAD
    parts = [("mechanism", scene.mechanism), ("observable", scene.observable)]
    # a mechanism of several panels beside an observable of one (a given answer's value, a card) takes the wider
    # column
    mech, obs = scene.mechanism, scene.observable
    wide = isinstance(mech, MechanismScene) and len(getattr(mech, "panels", ()) or ()) >= 2 and \
        (isinstance(obs, Card) or (isinstance(obs, ResultScene) and len(getattr(obs, "panels", ()) or ()) <= 1))
    share = 0.6 if wide else 0.5
    colws = [(inner - _GAP) * share, (inner - _GAP) * (1.0 - share)]
    heights = [_part_height(p, colws[i], th, show_equations) if p is not None else 0.0
               for i, (_, p) in enumerate(parts)]
    body = max(heights) if heights else 0.0
    key_rows = _key_rows(scene, inner, th, mt)
    cols = _note_columns(scene.notes, inner, th, mt)
    notes_h = max((len(c) for c in cols), default=0) * line_h
    under = 0.08 + len(key_rows) * line_h + (0.06 + notes_h if notes_h else 0.0)
    need = _PAD + title_h + (head_h + sh + 0.10 if scene.setup is not None else 0.0) + head_h + body + under + _PAD
    if ax is None:
        height = need
        fig = _new_figure(width, height, th)
        ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    else:
        fig = ax.figure                                                        # type: ignore[assignment]
        height = ax.get_position().height * fig.get_figheight()
    fy = min(1.0, height / need) if need > 0 else 1.0
    ax.set_axis_off()
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)

    def at(x_in: float, y_in: float) -> tuple[float, float]:                  # inches from the top left
        return x_in / width, 1.0 - y_in * fy / height

    def rect(x_in: float, y_in: float, w_in: float, h_in: float) -> tuple[float, float, float, float]:
        return x_in / width, 1.0 - (y_in + h_in) * fy / height, w_in / width, h_in * fy / height

    def heading(x_in: float, y_in: float, word: str, rest: str, gid: str) -> None:
        x, y = at(x_in, y_in + head_h * 0.62)
        ax.text(x, y, word, ha="left", va="baseline", fontsize=lab_size, fontweight="bold", color=tok["ink"],
                transform=ax.transAxes, gid=f"heading:{gid}")
        if rest:
            dx = (mt.inches(word + "  ", lab_size, "bold")[0]) / width
            ax.text(x + dx, y, rest, ha="left", va="baseline", fontsize=small, color=tok["quiet"],
                    transform=ax.transAxes, gid=f"mode:{gid}")

    y = _PAD
    if scene.title:
        ax.text(*at(_PAD, y + title_h * 0.72), scene.title, ha="left", va="baseline", fontsize=title_size,
                fontweight="bold", color=tok["ink"], transform=ax.transAxes, gid="title")
        if not ax.get_title():
            ax.set_title(scene.title, visible=False)
        y += title_h
    if scene.setup is not None:
        heading(_PAD, y, "Setup", MODE_WORDS.get(scene.modes.get("setup", "drawn"), ""), "setup")
        y += head_h
        sax = ax.inset_axes(rect(_PAD + (inner - sw) / 2.0, y, sw, sh), transform=ax.transAxes)
        sax.set_gid("explain:setup")
        render(dataclasses.replace(scene.setup, footnotes=()), sax, theme=th.name)   # its notes go under the figure
        y += sh + 0.10
    for i, (where, part) in enumerate(parts):
        if part is None:
            continue
        colw = colws[i]
        x0 = _PAD + (colws[0] + _GAP if i else 0.0)
        mode = scene.modes.get(where, "")
        what = getattr(part, "view", None) if isinstance(part, MechanismScene) else None
        rest = " · ".join(t for t in (what, MODE_WORDS.get(mode, mode)) if t)
        heading(x0, y, "Mechanism" if where == "mechanism" else "Observable", rest, where)
        top = y + head_h
        if isinstance(part, (MechanismScene, ResultScene)):
            cax = ax.inset_axes(rect(x0, top, colw, heights[i]), transform=ax.transAxes)
            cax.set_gid(f"explain:{where}")
            render_mechanism(part, cax, th, show_equations=show_equations)
        elif isinstance(part, Card):
            cax = ax.inset_axes(rect(x0, top, colw, heights[i]), transform=ax.transAxes)
            cax.set_axis_off()
            cax.set_gid(f"explain:{where}")
            hh = heights[i] * fy

            def crect(x_in: float, y_in: float, w_in: float, h_in: float) -> tuple[float, float, float, float]:
                return x_in / colw, 1.0 - (y_in * fy + h_in * fy) / hh, w_in / colw, h_in * fy / hh
            tlines = _card_title_lines(part, colw, th)
            for j, tl in enumerate(tlines):
                cax.text(0.06 / colw, 1.0 - lab_size / 72.0 * (1.25 + 1.25 * j) * fy / hh, tl, ha="left",
                         va="baseline", fontsize=lab_size, color=tok["ink"], transform=cax.transAxes,
                         gid="panel_title")
            ch = card_height(part, colw - 0.12, th)
            left = 0.18 * small / 7.0 if part.axis is not None else 0.0
            bottom = 0.40 * small / 7.0 if part.axis is not None else 0.0
            title_in = lab_size / 72.0 * (1.6 + 1.25 * (len(tlines) - 1))
            pax = cax.inset_axes(crect(0.06 + left, title_in, colw - 0.12 - left, ch - bottom),
                                 transform=cax.transAxes)
            draw_card(pax, part, th, (ch - bottom) * fy, colw - 0.12 - left)
    y += head_h + body + 0.08
    # the key: one colour per element
    for r, row in enumerate(key_rows):
        x = _PAD
        yy = y + (r + 0.75) * line_h
        if r == 0:
            ax.text(*at(x, yy), "key:", ha="left", va="baseline", fontsize=small, fontweight="bold",
                    color=tok["ink"], transform=ax.transAxes, gid="key")
        x += mt.inches("key: ", small, "bold")[0]
        for colour, text, w in row:
            ax.text(*at(x, yy), "■", ha="left", va="baseline", fontsize=small, color=colour, transform=ax.transAxes,
                    gid="key_swatch")
            ax.text(*at(x + mt.inches("■ ", small)[0], yy), text, ha="left", va="baseline", fontsize=small,
                    color=tok["ink"], transform=ax.transAxes, gid="key")
            x += w
    y += len(key_rows) * line_h + 0.06
    col_w = (inner - (len(cols) - 1) * 0.25) / max(len(cols), 1)
    for c, lines in enumerate(cols):
        for k, text in enumerate(lines):
            ax.text(*at(_PAD + c * (col_w + 0.25), y + (k + 0.75) * line_h), text, ha="left", va="baseline",
                    fontsize=small, color=tok["quiet"], transform=ax.transAxes, gid="note")
    return ax
