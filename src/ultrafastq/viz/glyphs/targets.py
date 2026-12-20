# SPDX-License-Identifier: MIT
"""Glyphs of targets and media (12): gases, films, crystals, tips, atoms, molecules, lattices and structures."""

from __future__ import annotations

import math

from . import Pen, register_glyph

# fixed scatter of gas atoms in the unit square (deterministic: drawings never depend on a random state)
_SCATTER = ((0.12, 0.81), (0.55, 0.93), (0.31, 0.62), (0.77, 0.71), (0.48, 0.42), (0.18, 0.33), (0.86, 0.38),
            (0.63, 0.18), (0.36, 0.12), (0.92, 0.88), (0.05, 0.55), (0.69, 0.52), (0.25, 0.92), (0.82, 0.08))


def _atom(p: Pen, c: tuple[float, float], r: float) -> None:
    # the bound electrons in the electrons' colour around a nucleus in the matter colour, as every target's body is
    for k, f in enumerate((1.0, 0.7, 0.42)):
        p.circle(c, r * f, fc="electron", ec=None, fill_alpha=0.11 + 0.02 * k)
    p.circle(c, r * 0.18, fc="matter_line", ec=None)


@register_glyph("gas_jet", family="targets", box=(0.8, 1.0), params={"plume": float}, through=True,
       ports={"in": ((-0.4, 0.0), 0.0), "out": ((0.4, 0.0), 0.0)},
       summary="a gas nozzle with its plume, the beam crossing the plume")
def gas_jet(p: Pen, *, plume: float = 0.6) -> None:
    L = min(max(float(plume), 0.2), 1.0)
    tip_y, tip_w = 0.22, 0.06
    bottom = tip_y - 1.2 * L
    spread = tip_w + 0.56 * L
    for k, f in enumerate((1.0, 0.72, 0.45)):
        poly = [(-tip_w, tip_y), (tip_w, tip_y), (spread * f, bottom + (1 - f) * 0.15),
                (-spread * f, bottom + (1 - f) * 0.15)]
        p.path(poly, closed=True, fc="matter_line", ec=None, fill_alpha=0.1 + 0.03 * k)
    pts = []
    for u, v in _SCATTER:
        y = tip_y - v * (tip_y - bottom) * 0.95
        half = tip_w + (spread - tip_w) * (tip_y - y) / (tip_y - bottom)
        pts.append(((2 * u - 1) * half * 0.85, y))
    p.dots(pts, 0.014, fc="matter_line", fill_alpha=0.7)
    p.path([(-0.18, 0.5), (0.18, 0.5), (tip_w, tip_y), (-tip_w, tip_y)], closed=True, fc="matter_fill",
           ec="matter_line")


@register_glyph("gas_cell", family="targets", box=(1.0, 0.54), params={"length": float}, through=True,
       ports={"in": ((-0.5, 0.0), 0.0), "out": ((0.5, 0.0), 0.0)}, summary="a gas cell with its windows")
def gas_cell(p: Pen, *, length: float = 1.0) -> None:
    half = 0.5 * min(max(float(length), 0.4), 1.0)
    p.rect(-0.03, 0.2, 0.06, 0.07, fc="matter_fill", ec="matter_line", lw="fine")
    p.rect(-0.12, -0.27, 0.24, 0.07, fc="matter_line", ec="matter_line", lw="fine")
    p.rect(-half + 0.08, -0.2, 2 * half - 0.16, 0.4, fc="matter_fill", ec="matter_line", fill_alpha=0.6)
    p.dots([(-half + 0.14 + u * (2 * half - 0.28), -0.15 + 0.3 * v) for u, v in _SCATTER[:10]], 0.013,
           fc="matter_line", fill_alpha=0.7)
    for x in (-half, half - 0.08):
        p.rect(x, -0.14, 0.08, 0.28, fc="optic", ec="optic", fill_alpha=0.35)


@register_glyph("capillary", family="targets", box=(1.2, 0.36), params={"length": float}, through=True,
       ports={"in": ((-0.6, 0.0), 0.0), "out": ((0.6, 0.0), 0.0)}, summary="a hollow-core capillary")
def capillary(p: Pen, *, length: float = 1.0) -> None:
    half = 0.6 * min(max(float(length), 0.4), 1.0)
    p.rect(-half, -0.1, 2 * half, 0.2, fc="matter_fill", ec=None, fill_alpha=0.5)
    for y0 in (0.1, -0.18):
        p.rect(-half, y0, 2 * half, 0.08, fc="optic", ec="optic", fill_alpha=0.3, lw="fine")


@register_glyph("thin_film", family="targets", box=(0.5, 1.0), params={"thickness": float}, through=True,
       ports={"in": ((-0.25, 0.0), 0.0), "out": ((0.25, 0.0), 0.0)}, summary="a film on a substrate")
def thin_film(p: Pen, *, thickness: float = 0.1) -> None:
    t = min(max(float(thickness), 0.03), 0.25)
    p.rect(-0.25 + t, -0.5, 0.5 - t, 1.0, fc="matter_fill", ec="matter_line")
    p.rect(-0.25, -0.5, t, 1.0, fc="matter_line", ec="matter_line")


@register_glyph("bulk_crystal", family="targets", box=(0.8, 0.8), params={"axis_angle": float}, through=True,
       ports={"in": ((-0.4, 0.0), 0.0), "out": ((0.4, 0.0), 0.0)}, summary="a crystal block with its optic axis")
def bulk_crystal(p: Pen, *, axis_angle: float = 60.0) -> None:
    # a target's body in the matter colour, like every other target glyph
    d = 0.12
    p.path([(-0.4, 0.4 - d), (-0.4 + d, 0.4), (0.4, 0.4), (0.4 - d, 0.4 - d)], closed=True, fc="matter_line",
           ec="matter_line", fill_alpha=0.45)
    p.path([(0.4 - d, 0.4 - d), (0.4, 0.4), (0.4, -0.4 + d), (0.4 - d, -0.4)], closed=True, fc="matter_line",
           ec="matter_line", fill_alpha=0.32)
    p.rect(-0.4, -0.4, 0.8 - d, 0.8 - d, fc="matter_line", ec="matter_line", fill_alpha=0.18)
    a = math.radians(axis_angle)
    c = (-d / 2, -d / 2)
    r = 0.26
    p.arrow((c[0] - r * math.cos(a), c[1] - r * math.sin(a)), (c[0] + r * math.cos(a), c[1] + r * math.sin(a)),
            ec="quiet", lw="arrow", head=0.07)


@register_glyph("nanotip", family="targets", box=(0.5, 0.8), through=True,
       ports={"in": ((-0.25, 0.0), 0.0), "out": ((0.25, 0.0), 0.0)},
       summary="a sharp metal tip with its apex, electrons leaving it")
def nanotip(p: Pen) -> None:
    p.circle((0.0, 0.0), 0.08, fc="driver", ec=None, fill_alpha=0.3)
    p.curve([(-0.25, -0.4), (-0.04, -0.12), (-0.02, -0.02), (0.0, 0.015), (0.02, -0.02), (0.04, -0.12), (0.25, -0.4),
             (-0.25, -0.4)], [1, 3, 3, 3, 3, 3, 3, 79], fc="matter_fill", ec="matter_line")
    p.path([(0.0, 0.06), (0.0, 0.4)], ec="electron", lw="fine", ls=(0.0, (0.1, 1.6)), alpha=0.8)
    for y in (0.14, 0.26, 0.38):
        p.circle((0.0, y), 0.02, fc="electron", ec=None)


@register_glyph("atom", family="targets", box=(0.8, 0.8), through=True,
       ports={"in": ((-0.4, 0.0), 0.0), "out": ((0.4, 0.0), 0.0)}, summary="a nucleus and its electron cloud")
def atom(p: Pen) -> None:
    _atom(p, (0.0, 0.0), 0.4)


@register_glyph("molecule", family="targets", box=(1.0, 0.36), params={"axis_angle": float}, through=True,
       ports={"in": ((-0.5, 0.0), 0.0), "out": ((0.5, 0.0), 0.0)}, summary="a diatomic molecule with its axis")
def molecule(p: Pen, *, axis_angle: float = 0.0) -> None:
    a = math.radians(axis_angle)
    ux, uy = math.cos(a), math.sin(a)
    p.path([(-0.5 * ux, -0.5 * uy), (0.5 * ux, 0.5 * uy)], ec="quiet", lw="fine", ls=(0.0, (2.0, 1.5)))
    p.path([(-0.27 * ux, -0.27 * uy), (0.27 * ux, 0.27 * uy)], ec="ink", lw="thin")
    for s in (-1, 1):
        _atom(p, (s * 0.27 * ux, s * 0.27 * uy), 0.18)


@register_glyph("lattice_chain", family="targets", box=(1.2, 0.16),
       params={"sites": int, "dimerized": bool, "positions": tuple, "strong": tuple}, through=True,
       ports={"in": ((-0.6, 0.0), 0.0), "out": ((0.6, 0.0), 0.0)}, summary="lattice sites and their bonds")
def lattice_chain(p: Pen, *, sites: int = 6, dimerized: bool = False, positions: tuple[float, ...] = (),
                  strong: tuple[bool, ...] = ()) -> None:
    """``positions`` (a chain's own site positions, any unit) place the sites to scale, and ``strong`` (one flag per
    bond) draws each bond strong or weak; without them, ``sites`` sit evenly, dimerized or not."""
    if len(positions) >= 2:
        lo, hi = min(positions), max(positions)
        xs = [-0.5 + (float(x) - lo) / ((hi - lo) or 1.0) for x in positions]
        n = len(xs)
    else:
        n = max(2, min(int(sites), 12))
        xs = [-0.5 + k / (n - 1) for k in range(n)]
    # discs that leave every bond visible at the even spacing of six sites
    r_out, r_in = (0.08, 0.024) if n <= 12 else (max(0.035, 0.6 / n), max(0.012, 0.18 / n))
    gap = min((b - a for a, b in zip(sorted(xs), sorted(xs)[1:])), default=1.0)
    if gap < 2.5 * r_out * (1.0 - 1e-9):      # denser than six even sites: discs half the nearest spacing wide,
        r_out, r_in = max(0.25 * gap, 0.012), max(0.08 * gap, 0.005)    # so that every bond shows over half its length
    for k in range(n - 1):
        s = bool(strong[k]) if k < len(strong) else ((k % 2 == 0) or not dimerized)
        p.path([(xs[k], 0.0), (xs[k + 1], 0.0)], ec="ink", lw="thin" if s else "fine",
               ls="-" if s else (0.0, (2.0, 1.5)))
    if n > 12:
        p.dots([(x, 0.0) for x in xs], r_out, fc="matter_fill", ec="matter_line")
        p.dots([(x, 0.0) for x in xs], r_in, fc="ink")
        return
    p.dots([(x, 0.0) for x in xs], r_out, fc="matter_fill", ec="matter_line")
    p.dots([(x, 0.0) for x in xs], r_in, fc="ink")


@register_glyph("plasma_slab", family="targets", box=(0.6, 1.0), params={"gradient": float}, through=True,
       ports={"in": ((-0.3, 0.0), 0.0), "out": ((0.3, 0.0), 0.0)},
       summary="a dense plasma slab with its density gradient")
def plasma_slab(p: Pen, *, gradient: float = 0.2) -> None:
    g = min(max(float(gradient), 0.05), 0.4)
    x_front = 0.3 - 0.4
    p.rect(x_front, -0.5, 0.4, 1.0, fc="matter_line", ec="matter_line", fill_alpha=0.85)
    steps = 4
    for k in range(steps):
        w = g / steps
        p.rect(x_front - (k + 1) * w, -0.5, w, 1.0, fc="matter_line", ec=None, fill_alpha=0.6 - 0.14 * k)


@register_glyph("nuclear_film", family="targets", box=(0.5, 1.0), params={"layers": int}, through=True,
       ports={"in": ((-0.25, 0.0), 0.0), "out": ((0.25, 0.0), 0.0)},
       summary="a thin-film stack with its resonant layer")
def nuclear_film(p: Pen, *, layers: int = 5) -> None:
    n = max(3, min(int(layers), 9))
    w = 0.5 / n
    for k in range(n):
        res = k == n // 2
        p.rect(-0.25 + k * w, -0.5, w, 1.0, fc="harmonic" if res else ("matter_fill" if k % 2 else "matter_line"),
               ec="matter_line", fill_alpha=0.75 if res else None, lw="fine")


@register_glyph("near_field_structure", family="targets", box=(1.0, 0.6), through=True,
       ports={"in": ((-0.5, 0.0), 0.0), "out": ((0.5, 0.0), 0.0)},
       summary="a nanostructure with its near-field lobes")
def near_field_structure(p: Pen) -> None:
    p.ellipse((0.0, 0.0), 0.34, 0.6, fc="driver", ec=None, fill_alpha=0.18)
    p.ellipse((0.0, 0.0), 0.18, 0.34, fc="driver", ec=None, fill_alpha=0.25)
    for s in (-1, 1):
        p.path([(s * 0.5, 0.24), (s * 0.05, 0.0), (s * 0.5, -0.24)], closed=True, fc="matter_fill", ec="matter_line")


# ---------------------------------------------------------------------------------------------------------------------
# media the library models with functions (drawn by viz.modelled)
# ---------------------------------------------------------------------------------------------------------------------

def _helix(p: Pen, c: tuple[float, float], h: float, r: float, turns: float, handed: int) -> None:
    n = 60
    pts = [(c[0] + handed * r * math.sin(2 * math.pi * turns * i / n), c[1] - h / 2 + h * i / n) for i in range(n + 1)]
    p.path(pts, ec="matter_line", lw="thin")
    p.dots([pts[0], pts[-1]], 0.022, fc="matter_line")


@register_glyph("chiral_medium", family="targets", box=(0.9, 0.8), params={"handedness": str}, through=True,
       ports={"in": ((-0.45, 0.0), 0.0), "out": ((0.45, 0.0), 0.0)},
       summary="a medium of chiral molecules: helices of one handedness")
def chiral_medium(p: Pen, *, handedness: str = "right") -> None:
    s = -1 if str(handedness).lower().startswith("l") else 1          # right-handed unless "left"
    p.rect(-0.45, -0.4, 0.9, 0.8, fc="matter_line", ec="matter_line", fill_alpha=0.12, rounding=0.06)
    for x, y in ((-0.22, 0.12), (0.2, -0.1), (0.02, 0.18)):
        _helix(p, (x, y), 0.36, 0.07, 1.5, s)


@register_glyph("kerr_crystal", family="targets", box=(0.8, 0.72), through=True,
       ports={"in": ((-0.4, 0.0), 0.0), "out": ((0.4, 0.0), 0.0)},
       summary="a χ(3) medium: the index depends on the intensity, and the beam focuses itself")
def kerr_crystal(p: Pen) -> None:
    p.rect(-0.4, -0.36, 0.8, 0.72, fc="matter_line", ec="matter_line", fill_alpha=0.18)
    for s in (1, -1):                                   # the beam narrowing as it goes: self-focusing
        p.curve([(-0.4, s * 0.22), (-0.05, s * 0.2), (0.15, s * 0.07), (0.4, s * 0.05)], [1, 4, 4, 4], ec="driver",
                lw="fine")
    p.path([(-0.4, 0.0), (0.4, 0.0)], ec="driver", lw="fine", ls=(0.0, (2.0, 1.5)), alpha=0.6)


@register_glyph("time_crystal", family="targets", box=(0.72, 0.9), params={"periods": int}, through=True,
       ports={"in": ((-0.36, 0.0), 0.0), "out": ((0.36, 0.0), 0.0)},
       summary="a photonic time crystal: a medium whose index is modulated in time")
def time_crystal(p: Pen, *, periods: int = 3) -> None:
    n = max(1, min(int(periods), 6))
    p.rect(-0.36, -0.45, 0.72, 0.7, fc="matter_line", ec="matter_line", fill_alpha=0.12)
    w = 0.72 / (2 * n)
    p.rects([(-0.36 + 2 * k * w, -0.45, w, 0.7) for k in range(n)], fc="matter_line", ec=None, fill_alpha=0.22)
    p.path(p.wave(-0.36, 0.36, amp=0.06, cycles=n, y=0.36, n=24 * n), ec="ink", lw="fine")
