# SPDX-License-Identifier: MIT
"""Glyphs of optics (16): lenses, mirrors, splitters, plates, gratings, stages, fibres, cavities and modulators."""

from __future__ import annotations

import math

from . import Pen, register_glyph

CURVE3, MOVETO, LINETO, CLOSE = 3, 1, 2, 79


def _splitter_ports(h: float) -> dict[str, tuple[tuple[float, float], float]]:
    return {"in": ((-h, 0.0), 0.0), "in_r": ((0.0, -h), 90.0), "out_t": ((h, 0.0), 0.0), "out_r": ((0.0, h), 90.0)}


def _back_ticks(p: Pen, a: tuple[float, float], b: tuple[float, float], side: float, n: int = 6,
                depth: float = 0.07) -> None:
    """Short ticks behind a mirror face from ``a`` to ``b``, on the side ``side`` (+1: left of a→b)."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    nx, ny = -dy / length * side, dx / length * side
    segs = []
    for k in range(n):
        t = (k + 0.5) / n
        x, y = a[0] + t * dx, a[1] + t * dy
        segs.append(((x, y), (x + nx * depth - dx / length * depth * 0.6, y + ny * depth - dy / length * depth * 0.6)))
    p.segments(segs, ec="matter_line", lw="fine")


@register_glyph("lens", family="optics", box=(0.3, 1.0), params={"focal_side": str}, through=True,
       summary="a lens: biconvex, or plano-convex with focal_side 'left' or 'right'")
def lens(p: Pen, *, focal_side: str = "both") -> None:
    left = (-0.3, 0.0) if focal_side in ("both", "left") else (0.0, 0.0)
    right = (0.3, 0.0) if focal_side in ("both", "right") else (0.0, 0.0)
    if focal_side == "left":
        p.curve([(0.08, 0.5), (-0.22, 0.0), (0.08, -0.5), (0.15, -0.5), (0.15, 0.5), (0.08, 0.5)],
                [MOVETO, CURVE3, CURVE3, LINETO, LINETO, CLOSE], fc="optic", ec="optic", fill_alpha=0.25)
        return
    if focal_side == "right":
        p.curve([(-0.08, 0.5), (0.22, 0.0), (-0.08, -0.5), (-0.15, -0.5), (-0.15, 0.5), (-0.08, 0.5)],
                [MOVETO, CURVE3, CURVE3, LINETO, LINETO, CLOSE], fc="optic", ec="optic", fill_alpha=0.25)
        return
    p.curve([(0.0, 0.5), left, (0.0, -0.5), right, (0.0, 0.5), (0.0, 0.5)],
            [MOVETO, CURVE3, CURVE3, CURVE3, CURVE3, CLOSE], fc="optic", ec="optic", fill_alpha=0.25)


@register_glyph("flat_mirror", family="optics", box=(0.6, 0.6), params={"tilt": float}, through=True,
       ports={"in": ((-0.3, 0.0), 0.0), "out": ((0.3, 0.0), 0.0)}, summary="a flat mirror at 45°")
def flat_mirror(p: Pen, *, tilt: float = 45.0) -> None:
    a = math.radians(tilt)
    h = 0.3 / max(abs(math.cos(a)), abs(math.sin(a)))
    off = (0.0, 0.015)                                              # the face sits forward of the back ticks
    pa = (off[0] - h * math.cos(a), off[1] - h * math.sin(a))
    pb = (off[0] + h * math.cos(a), off[1] + h * math.sin(a))
    _back_ticks(p, pa, pb, side=-1.0)
    p.path([pa, pb], ec="optic", lw=2.2, cap="butt")


@register_glyph("curved_mirror", family="optics", box=(0.18, 1.0), params={"tilt": float}, through=True,
       ports={"in": ((-0.09, 0.0), 0.0), "out": ((0.09, 0.0), 0.0)}, summary="a focusing mirror")
def curved_mirror(p: Pen, *, tilt: float = 0.0) -> None:
    # concave toward the incoming beam (from the left), its centre of curvature on that side, the back ticks on the
    # convex right
    R = 1.0
    th = math.degrees(math.asin(0.5 / R))
    # the arc and its ticks centred in the 0.18-wide box: the arc spans cx + cos 30° … cx + R, the ticks 0.05 more
    cx = -0.9568
    pts = [(cx + R * math.cos(math.radians(t)), R * math.sin(math.radians(t))) for t in
           [-th + 2 * th * k / 30 for k in range(31)]]
    pts = p.rotate(pts, tilt)
    for k in range(6):
        i = int((k + 0.5) / 6 * 30)
        x, y = pts[i]
        p.path([(x, y), (x + 0.05, y - 0.035)], ec="matter_line", lw="fine")
    p.path(pts, ec="optic", lw=2.2, cap="butt")


@register_glyph("beam_splitter", family="optics", box=(0.6, 0.6), params={"ratio": float}, ports=_splitter_ports(0.3),
       through=True, summary="a cube beam splitter: transmitted out_t, reflected out_r")
def beam_splitter(p: Pen, *, ratio: float = 0.5) -> None:
    p.rect(-0.3, -0.3, 0.6, 0.6, fc="optic", ec="optic", fill_alpha=0.22)
    p.path([(-0.3, -0.3), (0.3, 0.3)], ec="optic", lw="thin", alpha=0.35 + 0.65 * min(max(float(ratio), 0.0), 1.0))


@register_glyph("dichroic_mirror", family="optics", box=(0.6, 0.6), ports=_splitter_ports(0.3), through=True,
       summary="a splitter that separates two roles: transmits the driver, reflects the harmonics")
def dichroic_mirror(p: Pen) -> None:
    d, t = 0.3, 0.035
    plate = [(-d + t, -d), (d, d - t), (d - t, d), (-d, -d + t)]
    p.path(plate, closed=True, fc="optic", ec="optic", fill_alpha=0.3)
    p.path([(-d, -d + t), (d - t, d)], ec="harmonic", lw="thin", cap="butt")


@register_glyph("filter", family="optics", box=(0.16, 0.9), through=True,
       ports={"in": ((-0.08, 0.0), 0.0), "out": ((0.08, 0.0), 0.0)},
       summary="a thin plate; its material is a label")
def filter_(p: Pen) -> None:
    p.rect(-0.08, -0.45, 0.16, 0.9, fc="matter_fill", ec="matter_line", rounding=0.02)
    p.path([(0.0, -0.4), (0.0, 0.4)], ec="matter_line", lw="fine", alpha=0.6)


def _plate(p: Pen, axis_angle: float, lines: int) -> None:
    p.rect(-0.1, -0.45, 0.2, 0.9, fc="optic", ec="optic", fill_alpha=0.25, rounding=0.02)
    a = math.radians(axis_angle)
    half = 0.08
    for k in range(lines):
        yc = 0.0 if lines == 1 else (0.16 if k == 0 else -0.16)
        dy = half * math.tan(a) if abs(math.cos(a)) > 1e-6 else 0.3
        p.path([(-half, yc - dy), (half, yc + dy)], ec="ink", lw="outline")


@register_glyph("half_wave_plate", family="optics", box=(0.2, 0.9), params={"axis_angle": float}, through=True,
       ports={"in": ((-0.1, 0.0), 0.0), "out": ((0.1, 0.0), 0.0)},
       summary="a half-wave plate with its axis (two strokes)")
def half_wave_plate(p: Pen, *, axis_angle: float = 45.0) -> None:
    _plate(p, axis_angle, 2)


@register_glyph("quarter_wave_plate", family="optics", box=(0.2, 0.9), params={"axis_angle": float}, through=True,
       ports={"in": ((-0.1, 0.0), 0.0), "out": ((0.1, 0.0), 0.0)},
       summary="a quarter-wave plate with its axis (one stroke)")
def quarter_wave_plate(p: Pen, *, axis_angle: float = 45.0) -> None:
    _plate(p, axis_angle, 1)


@register_glyph("polarizer", family="optics", box=(0.2, 0.9), params={"axis_angle": float}, through=True,
       ports={"in": ((-0.1, 0.0), 0.0), "out": ((0.1, 0.0), 0.0)},
       summary="a polarizer with its transmission lines")
def polarizer(p: Pen, *, axis_angle: float = 90.0) -> None:
    p.rect(-0.1, -0.45, 0.2, 0.9, fc="matter_fill", ec="matter_line", rounding=0.02)
    a = math.radians(axis_angle)
    for x in (-0.05, 0.0, 0.05):
        ux, uy = math.cos(a), math.sin(a)
        s = 0.38 if abs(uy) > 0.5 else 0.05
        p.path([(x - ux * s, -uy * s), (x + ux * s, uy * s)], ec="ink", lw="fine")


@register_glyph("grating", family="optics", box=(0.3, 1.0), params={"lines": int}, through=True,
       ports={"in": ((-0.15, 0.0), 0.0), "out": ((0.15, 0.0), 0.0)}, summary="a ruled grating")
def grating(p: Pen, *, lines: int = 8) -> None:
    n = max(3, min(int(lines), 20))
    pts = [(0.15, -0.5), (0.15, 0.5), (-0.05, 0.5)]
    step = 1.0 / n
    for k in range(n):
        y = 0.5 - k * step
        pts += [(-0.15, y - step * 0.7), (-0.05, y - step)]
    p.path(pts, closed=True, fc="matter_fill", ec="matter_line")


@register_glyph("prism", family="optics", box=(0.8, 0.7), through=True,
       ports={"in": ((-0.4, 0.0), 0.0), "out": ((0.4, 0.0), 0.0)}, summary="a prism")
def prism(p: Pen) -> None:
    p.path([(-0.4, -0.35), (0.4, -0.35), (0.0, 0.35)], closed=True, fc="optic", ec="optic", fill_alpha=0.25)


@register_glyph("delay_stage", family="optics", box=(1.0, 0.76), through=True,
       ports={"in": ((-0.5, 0.0), 0.0), "out": ((0.5, 0.0), 0.0)},
       summary="a retroreflector on a rail, with the delay arrow")
def delay_stage(p: Pen) -> None:
    p.path([(-0.5, -0.3), (0.5, -0.3)], ec="matter_line", lw="outline")
    p.segments([((-0.5, -0.38), (-0.5, -0.22)), ((0.5, -0.38), (0.5, -0.22))], ec="matter_line", lw="outline")
    p.rect(-0.16, -0.3, 0.32, 0.1, fc="matter_fill", ec="matter_line", rounding=0.02)
    p.path([(-0.1, 0.18), (0.12, -0.04), (-0.1, -0.26)], ec="optic", lw=2.0)
    p.arrow((-0.34, 0.33), (0.34, 0.33), ec="quiet", lw="arrow", both=True, head=0.08)


@register_glyph("iris", family="optics", box=(0.3, 1.0), params={"opening": float}, through=True,
       ports={"in": ((-0.15, 0.0), 0.0), "out": ((0.15, 0.0), 0.0)}, summary="an aperture")
def iris(p: Pen, *, opening: float = 0.3) -> None:
    o = min(max(float(opening), 0.05), 0.8) / 2
    for s in (1, -1):
        p.path([(-0.15, s * 0.5), (0.15, s * 0.5), (0.03, s * o), (-0.03, s * o)], closed=True, fc="matter_fill",
               ec="matter_line")


@register_glyph("fibre", family="optics", box=(1.0, 0.6), ports={"in": ((-0.5, 0.0), 0.0), "out": ((0.5, 0.0), 0.0)},
       summary="an optical fibre on its spool")
def fibre(p: Pen) -> None:
    p.circle((0.0, 0.0), 0.3, fc="matter_fill", ec="matter_line")
    for r in (0.26, 0.21, 0.16):
        p.circle((0.0, 0.0), r, fc=None, ec="optic", lw="thin")
    p.circle((0.0, 0.0), 0.06, fc="matter_line", ec=None)
    p.path([(-0.5, 0.0), (-0.36, 0.0), (-0.26, 0.0)], ec="optic", lw="thin")
    p.path([(0.26, 0.0), (0.5, 0.0)], ec="optic", lw="thin")


@register_glyph("cavity", family="optics", box=(1.2, 0.8), params={"round_trips": int},
       ports={"in": ((-0.6, 0.0), 0.0), "out": ((0.6, 0.0), 0.0)},
       summary="two facing mirrors, with the round trips drawn")
def cavity(p: Pen, *, round_trips: int = 3) -> None:
    R = 0.9
    th = math.degrees(math.asin(0.4 / R))
    for side in (-1, 1):
        cx = -side * (R - 0.52)
        pts = [(cx + side * R * math.cos(math.radians(t)), R * math.sin(math.radians(t)))
               for t in [-th + 2 * th * k / 30 for k in range(31)]]
        for k in range(5):
            x, y = pts[int((k + 0.5) / 5 * 30)]
            p.path([(x, y), (x + side * 0.08, y - 0.05)], ec="matter_line", lw="fine")
        p.path(pts, ec="optic", lw=2.2, cap="butt")
    n = max(1, min(int(round_trips), 8))
    xs = 0.5
    seq = [(-xs, -0.25)]
    for k in range(2 * n):
        seq.append((xs if k % 2 == 0 else -xs, -0.25 + 0.5 * (k + 1) / (2 * n)))
    p.path(seq, ec="driver", lw="fine", alpha=0.8)


@register_glyph("slm", family="optics", box=(0.36, 1.0), params={"pixels": int}, through=True,
       ports={"in": ((-0.18, 0.0), 0.0), "out": ((0.18, 0.0), 0.0)}, summary="a pixelated spatial light modulator")
def slm(p: Pen, *, pixels: int = 8) -> None:
    n = max(3, min(int(pixels), 16))
    p.rect(-0.18, -0.5, 0.36, 1.0, fc="matter_fill", ec="matter_line", rounding=0.02)
    pattern = (1, 3, 2, 4, 1, 3, 2, 4, 2, 4, 3, 1, 3, 2, 4, 1)          # four grey levels, a fixed pattern
    h = 0.9 / n
    for level in (1, 2, 3, 4):
        boxes = [(-0.13 + c * 0.13, 0.45 - (r + 1) * h + 0.01, 0.12, h - 0.02) for r in range(n) for c in range(2)
                 if pattern[(r * 2 + c * 5) % len(pattern)] == level]
        if boxes:
            p.rects(boxes, fc="quiet", ec=None, fill_alpha=0.2 * level)


# ---------------------------------------------------------------------------------------------------------------------
# elements the library models with functions (drawn by viz.modelled)
# ---------------------------------------------------------------------------------------------------------------------

@register_glyph("su11_amplifier", family="optics", box=(0.8, 0.8), ports=_splitter_ports(0.4), through=True,
       summary="a parametric amplifier of two modes: a pumped χ(2) crystal with two inputs and two outputs")
def su11_amplifier(p: Pen) -> None:
    p.arrow((0.0, -0.4), (0.0, -0.2), ec="driver", lw="thin", head=0.07)
    p.rect(-0.26, -0.2, 0.52, 0.4, fc="optic", ec="optic", fill_alpha=0.3, rounding=0.02)
    for s in (1, -1):                                  # the signal and idler modes, amplified together
        p.path([(-0.4, s * 0.06), (0.4, s * 0.06)], ec="quantum", lw="thin" if s > 0 else "fine")
    p.path([(0.0, 0.2), (0.0, 0.4)], ec="quantum", lw="fine")   # the second output (out_r)
    p.dots([(0.0, 0.0)], 0.03, fc="driver")


@register_glyph("eo_crystal", family="optics", box=(0.4, 0.84), through=True,
       ports={"in": ((-0.2, 0.0), 0.0), "out": ((0.2, 0.0), 0.0)},
       summary="an electro-optic crystal: a field rotates the polarization of the gate pulse that crosses it")
def eo_crystal(p: Pen) -> None:
    p.rect(-0.2, -0.42, 0.4, 0.84, fc="optic", ec="optic", fill_alpha=0.25, rounding=0.02)
    p.path(p.wave(-0.16, 0.16, amp=0.05, cycles=1.5, y=0.22), ec="driver", lw="fine")
    p.ellipse((0.0, -0.16), 0.24, 0.12, 20.0, fc=None, ec="driver", lw="fine")


@register_glyph("wollaston_prism", family="optics", box=(0.6, 0.6), through=True,
       ports={"in": ((-0.3, 0.0), 0.0), "out_t": ((0.3, 0.0), 0.0), "out_r": ((0.0, 0.3), 90.0)},
       summary="a Wollaston prism: two orthogonal polarizations leave by two outputs")
def wollaston_prism(p: Pen) -> None:
    p.path([(-0.3, -0.3), (0.3, -0.3), (0.3, 0.3), (-0.3, 0.3)], closed=True, fc="optic", ec="optic",
           fill_alpha=0.2)
    p.path([(-0.3, -0.3), (0.3, 0.3)], ec="optic", lw="thin")
    p.segments([((-0.2, -0.12), (-0.2, 0.12)), ((0.12, -0.2), (0.12, -0.08))], ec="ink", lw="fine")
    p.dots([(0.12, 0.12)], 0.025, fc="ink")
