# SPDX-License-Identifier: MIT
"""Glyphs of detectors (13): spectrometers, diodes, counters, cameras, electron and ion detectors, and a dump."""

from __future__ import annotations

import math

from . import Pen, register_glyph


def _body(p: Pen, x0: float, x1: float, h: float, face: bool = True) -> None:
    """A detector body from ``x0`` to ``x1`` of height ``h`` with its sensor face on the left."""
    p.rect(x0, -h / 2, x1 - x0, h, fc="matter_fill", ec="matter_line", rounding=0.04)
    if face:
        p.rect(x0, -h / 2 + 0.06, 0.05, h - 0.12, fc="ink", ec=None)


def _display(p: Pen, x0: float, x1: float, h: float) -> None:
    p.path([(x0 - 0.05, 0.0), (x0, 0.0)], ec="matter_line", lw="outline")
    p.rect(x0, -h / 2, x1 - x0, h, fc="paper", ec="ink", lw="outline", rounding=0.02)


@register_glyph("spectrometer", family="detectors", box=(1.2, 0.8), params={"pixels": int},
       ports={"in": ((-0.6, 0.0), 0.0)}, summary="a spectrometer: a grating and a camera")
def spectrometer(p: Pen, *, pixels: int = 8) -> None:
    p.rect(-0.6, -0.4, 1.2, 0.8, fc="matter_fill", ec="matter_line", rounding=0.05)
    p.segments([((-0.6, 0.07), (-0.6, 0.4 - 0.05)), ((-0.6, -0.07), (-0.6, -0.4 + 0.05))], ec="ink", lw=1.6,
               cap="butt")
    gx = 0.42
    pts = []
    n = 6
    for k in range(n + 1):
        y = 0.3 - 0.6 * k / n
        pts += [(gx, y), (gx - 0.05, y - 0.05)] if k < n else [(gx, y)]
    p.path(pts, ec="ink", lw="fine")
    p.path([(-0.6, 0.0), (gx - 0.03, 0.08)], ec="harmonic", lw="fine")
    for k, t in enumerate((-0.32, -0.12, 0.08)):
        p.path([(gx - 0.03, 0.02), (t, -0.22)], ec="harmonic", lw="fine", alpha=0.5 + 0.25 * k)
    x0, x1 = -0.42, 0.18
    p.rect(x0, -0.32, x1 - x0, 0.1, fc="ink", ec=None)
    m = max(2, min(int(pixels), 24))
    p.segments([((x0 + (x1 - x0) * k / m, -0.32), (x0 + (x1 - x0) * k / m, -0.22)) for k in range(1, m)],
               ec="paper", lw="fine")


@register_glyph("photodiode", family="detectors", box=(0.5, 0.6), ports={"in": ((-0.25, 0.0), 0.0)}, summary="a photodiode")
def photodiode(p: Pen) -> None:
    p.rect(-0.1, -0.3, 0.3, 0.6, fc="matter_fill", ec="matter_line", rounding=0.04)
    p.curve([(-0.1, 0.22), (-0.3, 0.22), (-0.25, 0.0), (-0.3, -0.22), (-0.1, -0.22), (-0.1, 0.22)],
            [1, 3, 3, 3, 3, 79], fc="ink", ec="ink", lw="fine")
    p.segments([((0.2, 0.12), (0.25, 0.12)), ((0.2, -0.12), (0.25, -0.12))], ec="matter_line", lw="outline")


@register_glyph("balanced_homodyne", family="detectors", box=(1.2, 0.92),
       ports={"in": ((-0.6, 0.0), 0.0), "in_r": ((-0.3, -0.46), 90.0)},
       summary="balanced homodyne: a splitter, two diodes and their difference")
def balanced_homodyne(p: Pen) -> None:
    c = (-0.3, 0.0)
    s = 0.15
    p.path([(-0.6, 0.0), (c[0] - s, 0.0)], ec="quiet", lw="fine")
    p.path([(c[0], -0.46), (c[0], -s)], ec="quiet", lw="fine")
    p.rect(c[0] - s, -s, 2 * s, 2 * s, fc="optic", ec="optic", fill_alpha=0.22)
    p.path([(c[0] - s, -s), (c[0] + s, s)], ec="optic", lw="thin", alpha=0.7)
    # the two diodes: right of the splitter (transmitted) and above it (reflected)
    p.curve([(0.0, 0.1), (-0.09, 0.1), (-0.07, 0.0), (-0.09, -0.1), (0.0, -0.1), (0.0, 0.1)], [1, 3, 3, 3, 3, 79],
            fc="ink", ec="ink", lw="fine")
    p.curve([(c[0] - 0.1, 0.33), (c[0] - 0.1, 0.24), (c[0], 0.26), (c[0] + 0.1, 0.24), (c[0] + 0.1, 0.33),
             (c[0] - 0.1, 0.33)], [1, 3, 3, 3, 3, 79], fc="ink", ec="ink", lw="fine")
    node = (0.46, 0.0)
    p.path([(0.0, 0.0), (node[0] - 0.12, 0.0)], ec="quiet", lw="fine")
    p.path([(c[0], 0.33), (c[0], 0.46), (node[0], 0.46), (node[0], 0.12)], ec="quiet", lw="fine")
    p.circle(node, 0.12, fc="paper", ec="ink")
    p.path([(node[0] - 0.06, 0.0), (node[0] + 0.06, 0.0)], ec="ink", lw="thin")
    p.path([(node[0], -0.12), (node[0], -0.3)], ec="quiet", lw="fine")


@register_glyph("balanced_diodes", family="detectors", box=(1.2, 0.92),
       ports={"in": ((-0.6, 0.0), 0.0), "in_r": ((-0.3, -0.46), 90.0)},
       summary="balanced detection of two beams already split: a diode for each and their difference")
def balanced_diodes(p: Pen) -> None:
    # the two outputs of a Wollaston prism on the two diodes of a balanced detector, which the
    # balanced homodyne's splitter would have mixed again
    c = (-0.3, 0.0)
    p.path([(-0.6, 0.0), (-0.09, 0.0)], ec="quiet", lw="fine")
    p.path([(c[0], -0.46), (c[0], 0.24)], ec="quiet", lw="fine")
    p.curve([(0.0, 0.1), (-0.09, 0.1), (-0.07, 0.0), (-0.09, -0.1), (0.0, -0.1), (0.0, 0.1)], [1, 3, 3, 3, 3, 79],
            fc="ink", ec="ink", lw="fine")
    p.curve([(c[0] - 0.1, 0.33), (c[0] - 0.1, 0.24), (c[0], 0.26), (c[0] + 0.1, 0.24), (c[0] + 0.1, 0.33),
             (c[0] - 0.1, 0.33)], [1, 3, 3, 3, 3, 79], fc="ink", ec="ink", lw="fine")
    node = (0.46, 0.0)
    p.path([(0.0, 0.0), (node[0] - 0.12, 0.0)], ec="quiet", lw="fine")
    p.path([(c[0], 0.33), (c[0], 0.46), (node[0], 0.46), (node[0], 0.12)], ec="quiet", lw="fine")
    p.circle(node, 0.12, fc="paper", ec="ink")
    p.path([(node[0] - 0.06, 0.0), (node[0] + 0.06, 0.0)], ec="ink", lw="thin")
    p.path([(node[0], -0.12), (node[0], -0.3)], ec="quiet", lw="fine")


@register_glyph("pnr_detector", family="detectors", box=(0.9, 0.6), ports={"in": ((-0.45, 0.0), 0.0)},
       summary="a photon-number-resolving detector with its number readout")
def pnr_detector(p: Pen) -> None:
    _body(p, -0.45, 0.12, 0.6)
    _display(p, 0.17, 0.45, 0.4)
    for k, h in enumerate((0.1, 0.22, 0.3)):
        p.rect(0.215 + k * 0.075, -0.16, 0.05, h, fc="ink", ec=None)


@register_glyph("click_detector", family="detectors", box=(0.9, 0.6), ports={"in": ((-0.45, 0.0), 0.0)},
       summary="an on/off (click) detector with its click readout")
def click_detector(p: Pen) -> None:
    _body(p, -0.45, 0.12, 0.6)
    _display(p, 0.17, 0.45, 0.4)
    p.path([(0.34, 0.15), (0.26, 0.01), (0.33, 0.01), (0.27, -0.15)], ec="ink", lw="thin")


@register_glyph("spad_array", family="detectors", box=(0.7, 0.7), params={"channels": int, "rows": int, "cols": int},
       ports={"in": ((-0.35, 0.0), 0.0)}, summary="an array of single-photon avalanche diodes")
def spad_array(p: Pen, *, channels: int = 9, rows: int = 0, cols: int = 0) -> None:
    """``rows`` and ``cols`` (a pixel grid's own shape, each drawn up to 16) draw the array as it is; without them,
    a square of about ``channels`` pixels."""
    p.rect(-0.35, -0.35, 0.7, 0.7, fc="matter_fill", ec="matter_line", rounding=0.04)
    if rows > 0 and cols > 0:
        nr, nc = min(int(rows), 16), min(int(cols), 16)
        step = 0.56 / max(nr, nc)
        x0, y0 = -step * nc / 2, -step * nr / 2
        centres = [(x0 + step * (i + 0.5), y0 + step * (j + 0.5)) for i in range(nc) for j in range(nr)]
        if len(centres) > 64:
            # a large grid's pixels as squares, four vertices each
            h = step * 0.36
            p.rects([(cx - h, cy - h, 2 * h, 2 * h) for cx, cy in centres], fc="ink", ec=None)
        else:
            p.dots(centres, step * 0.36, fc="ink")
        return
    n = max(2, min(int(math.isqrt(max(int(channels), 4))), 6))
    step = 0.56 / n
    p.dots([(-0.28 + step * (i + 0.5), -0.28 + step * (j + 0.5)) for i in range(n) for j in range(n)], step * 0.36,
           fc="ink")


@register_glyph("emccd_camera", family="detectors", box=(0.9, 0.6), ports={"in": ((-0.45, 0.0), 0.0)},
       summary="a cooled (EMCCD) camera")
def emccd_camera(p: Pen) -> None:
    p.rect(-0.45, -0.15, 0.16, 0.3, fc="matter_fill", ec="matter_line")
    _body(p, -0.3, 0.32, 0.6)
    p.rects([(0.32, -0.21 + 0.14 * k - 0.03, 0.13, 0.06) for k in range(4)], fc="matter_line", ec=None)


@register_glyph("xuv_spectrometer", family="detectors", box=(1.4, 0.8), ports={"in": ((-0.7, 0.0), 0.0)},
       summary="an XUV spectrometer: a grazing grating, a microchannel plate and a phosphor screen")
def xuv_spectrometer(p: Pen) -> None:
    p.rect(-0.7, -0.4, 1.4, 0.8, fc="matter_fill", ec="matter_line", rounding=0.05, fill_alpha=0.45)
    g0, g1 = (-0.45, -0.18), (0.0, -0.1)
    p.path([g0, g1, (0.0, -0.17), (g0[0], -0.25)], closed=True, fc="matter_line", ec="matter_line")
    teeth = [(g0[0] + (g1[0] - g0[0]) * k / 8, g0[1] + (g1[1] - g0[1]) * k / 8) for k in range(9)]
    p.segments([((x, y), (x + 0.02, y + 0.025)) for x, y in teeth[:-1]], ec="ink", lw="fine")
    p.path([(-0.7, 0.0), (-0.25, -0.14)], ec="harmonic", lw="fine")
    for k, y in enumerate((0.28, 0.12, -0.04)):
        p.path([(-0.22, -0.13), (0.42, y)], ec="harmonic", lw="fine", alpha=0.45 + 0.25 * k)
    p.rect(0.42, -0.32, 0.08, 0.64, fc="matter_line", ec="matter_line")
    p.segments([((0.43, -0.3 + 0.08 * k), (0.49, -0.26 + 0.08 * k)) for k in range(7)], ec="paper", lw="fine")
    p.rect(0.53, -0.32, 0.05, 0.64, fc="harmonic", ec="matter_line", fill_alpha=0.45, lw="fine")


@register_glyph("electron_tof", family="detectors", box=(1.4, 0.5), ports={"in": ((-0.7, 0.0), 0.0)},
       summary="an electron time-of-flight spectrometer: a drift tube and its detector")
def electron_tof(p: Pen) -> None:
    p.rect(-0.7, -0.2, 1.24, 0.4, fc="matter_fill", ec="matter_line", fill_alpha=0.5)
    p.path([(-0.66, 0.0), (0.5, 0.0)], ec="electron", lw="fine", ls=(0.0, (0.1, 1.8)))
    p.dots([(x, 0.0) for x in (-0.3, 0.05, 0.38)], 0.022, fc="electron")
    p.rect(0.58, -0.25, 0.12, 0.5, fc="ink", ec=None)


@register_glyph("vmi", family="detectors", box=(1.2, 0.9), ports={"in": ((-0.6, 0.0), 0.0)},
       summary="velocity-map imaging: electrodes and an imaging detector")
def vmi(p: Pen) -> None:
    for x, hole in ((-0.575, 0.0), (-0.32, 0.08), (-0.07, 0.1)):
        if hole == 0.0:
            p.rect(x - 0.025, -0.4, 0.05, 0.8, fc="matter_line", ec="matter_line")
        else:
            for s in (1, -1):
                p.rect(x - 0.025, hole if s > 0 else -0.4, 0.05, 0.4 - hole, fc="matter_line", ec="matter_line")
    for k, spread in enumerate((0.12, 0.24, 0.34)):
        pts = [(-0.45 + 0.95 * t, spread * math.sin(math.pi * t * 0.5) * (1 if k % 2 else -1)) for t in
               [i / 30 for i in range(31)]]
        p.path(pts, ec="electron", lw="fine", ls=(0.0, (0.1, 1.6)))
    p.ellipse((0.53, 0.0), 0.14, 0.9, fc="ink", ec=None, fill_alpha=0.85)


@register_glyph("mcp_phosphor", family="detectors", box=(0.6, 0.9), ports={"in": ((-0.3, 0.0), 0.0)},
       summary="a microchannel plate and a phosphor screen")
def mcp_phosphor(p: Pen) -> None:
    p.rect(-0.3, -0.45, 0.22, 0.9, fc="matter_line", ec="matter_line")
    p.segments([((-0.28, -0.42 + 0.1 * k), (-0.1, -0.36 + 0.1 * k)) for k in range(8)], ec="paper", lw="fine")
    p.rect(0.04, -0.45, 0.12, 0.9, fc="matter_fill", ec="matter_line")
    p.rect(0.16, -0.45, 0.14, 0.9, fc="quiet", ec="matter_line", fill_alpha=0.35)


@register_glyph("beam_dump", family="detectors", box=(0.6, 0.7), ports={"in": ((-0.3, 0.0), 0.0)},
       summary="a beam dump: an absorbing block")
def beam_dump(p: Pen) -> None:
    p.rect(-0.3, -0.35, 0.6, 0.7, fc="ink", ec="ink", rounding=0.03)
    p.path([(-0.3, 0.18), (0.12, 0.0), (-0.3, -0.18)], closed=True, fc="quiet", ec=None, fill_alpha=0.6)
