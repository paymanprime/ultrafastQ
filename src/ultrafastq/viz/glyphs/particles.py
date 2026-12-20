# SPDX-License-Identifier: MIT
"""Glyphs of fields and particles (10): wave packets, electrons, ions, photons, combs, polarizations, wavefronts,
phase-space ellipses and energy levels. Particles have no ports."""

from __future__ import annotations

import math

from . import Pen, gaussian, register_glyph


@register_glyph("wave_packet", family="particles", box=(1.0, 0.6), params={"cycles": float, "role": str},
       summary="a localized oscillation of light, in its role's colour")
def wave_packet(p: Pen, *, cycles: float = 4.0, role: str = "quantum") -> None:
    # light, in the colour of its role
    role = role if role in ("driver", "field2", "harmonic", "quantum") else "quantum"
    cyc = min(max(float(cycles), 1.0), 10.0)
    def env(t: float) -> float:
        return gaussian(t, 0.16)

    n = 72
    top = [(-0.5 + i / n, 0.3 * env(i / n)) for i in range(n + 1)]
    p.path(top + [(x, -y) for x, y in reversed(top)], closed=True, fc=role, ec=None, fill_alpha=0.12)
    p.path(p.wave(-0.5, 0.5, amp=0.3, cycles=cyc, envelope=env, phase=math.pi / 2 - math.pi * cyc, n=n),
           ec=role, lw="thin")


@register_glyph("electron", family="particles", box=(0.3, 0.3), summary="an electron: a filled dot")
def electron(p: Pen) -> None:
    p.circle((0.0, 0.0), 0.15, fc="electron", ec=None)
    p.path([(-0.065, 0.0), (0.065, 0.0)], ec="paper", lw="thin", cap="butt")


@register_glyph("ion", family="particles", box=(0.5, 0.5), summary="an ion: a larger dot with its charge")
def ion(p: Pen) -> None:
    p.circle((0.0, 0.0), 0.25, fc="electron", ec="electron", fill_alpha=0.55)
    p.segments([((-0.1, 0.0), (0.1, 0.0)), ((0.0, -0.1), (0.0, 0.1))], ec="paper", lw="thin", cap="butt")


@register_glyph("photon", family="particles", box=(1.0, 0.26), summary="a photon: a wavy arrow")
def photon(p: Pen) -> None:
    pts = p.wave(-0.5, 0.33, amp=0.1, cycles=3.0, n=90)
    p.path(pts, ec="driver", lw="thin")
    p.path([(0.5, 0.0), (0.33, 0.13), (0.36, 0.0), (0.33, -0.13)], closed=True, fc="driver", ec="driver", lw="fine")


@register_glyph("harmonic_comb", family="particles", box=(1.0, 0.8), params={"orders": int},
       summary="harmonic orders: bars at the odd orders, a plateau and a cutoff")
def harmonic_comb(p: Pen, *, orders: int = 7) -> None:
    n = max(3, min(int(orders), 15))
    p.path([(-0.5, -0.4), (0.5, -0.4)], ec="quiet", lw="fine")
    w = 0.9 / n
    bars = []
    for k in range(n):
        t = k / (n - 1)
        h = 0.8 if k == 0 else (0.56 if k == 1 else (0.42 - 0.04 * t if k < n - 1 else 0.14))
        x = -0.45 + w * (k + 0.5)
        bars.append((x - w * 0.28, -0.4, w * 0.56, h))
    p.rects(bars, fc="harmonic", ec=None)


@register_glyph("field_arrow", family="particles", box=(0.12, 0.8), params={"direction": float},
       summary="a polarization arrow")
def field_arrow(p: Pen, *, direction: float = 90.0) -> None:
    a = math.radians(direction)
    ux, uy = math.cos(a), math.sin(a)
    p.arrow((-0.4 * ux, -0.4 * uy), (0.4 * ux, 0.4 * uy), ec="driver", lw="thin", head=0.13, both=True)


@register_glyph("polarization_ellipse", family="particles", box=(0.8, 0.46), params={"ellipticity": float, "handedness": str},
       summary="a polarization ellipse with its handedness")
def polarization_ellipse(p: Pen, *, ellipticity: float = 0.5, handedness: str = "right") -> None:
    e = min(max(float(ellipticity), 0.05), 1.0)
    # inside its box at every ellipticity: the full width while the height fits (e ≤ 0.5), smaller beyond
    w = min(0.8, 0.4 / e)
    h = 0.5 * w * e
    yc = -0.03
    p.ellipse((0.0, yc), w, 2 * h, fc="driver", ec="driver", fill_alpha=0.08, lw="thin")
    s = -1.0 if handedness == "right" else 1.0
    h = h + yc
    tip = (s * 0.09, h)
    p.path([tip, (tip[0] - s * 0.13, h + 0.06), (tip[0] - s * 0.13, h - 0.06)], closed=True, fc="driver",
           ec="driver", lw="fine")


@register_glyph("helical_wavefront", family="particles", box=(1.2, 0.7), params={"charge": int},
       summary="a twisted wavefront: a beam with orbital angular momentum")
def helical_wavefront(p: Pen, *, charge: int = 1) -> None:
    q = max(1, min(abs(int(charge)), 4))
    p.path([(-0.6, 0.0), (0.6, 0.0)], ec="quiet", lw="fine", ls=(0.0, (2.0, 1.5)))
    for x in (-0.42, 0.0, 0.42):
        p.ellipse((x, 0.0), 0.12, 0.7, fc=None, ec="quiet", lw="fine", alpha=0.6)
    n = 90
    for k in range(q):
        ph0 = 2 * math.pi * k / q
        seg: list[tuple[float, float]] = []
        front = None
        for i in range(n + 1):
            t = i / n
            ph = 2 * math.pi * 2.0 * t + ph0
            pt = (-0.6 + 1.2 * t, 0.33 * math.sin(ph))
            is_front = math.cos(ph) >= 0
            if front is None:
                front = is_front
            if is_front != front:
                p.path(seg + [pt], ec="driver", lw="thin" if front else "fine", alpha=1.0 if front else 0.4)
                seg, front = [pt], is_front
            else:
                seg.append(pt)
        p.path(seg, ec="driver", lw="thin" if front else "fine", alpha=1.0 if front else 0.4)


def _ellipse_extent(a: float, b: float, angle: float) -> tuple[float, float]:
    t = math.radians(angle)
    return (math.sqrt((a * math.cos(t)) ** 2 + (b * math.sin(t)) ** 2),
            math.sqrt((a * math.sin(t)) ** 2 + (b * math.cos(t)) ** 2))


_PSE_A = 0.45
_PSE_EXT = _ellipse_extent(_PSE_A, _PSE_A * 0.4, 30.0)
_PSE_R = _PSE_A * math.sqrt(0.4)
_PSE_BOX = (2 * max(_PSE_EXT[0], _PSE_R), 2 * max(_PSE_EXT[1], _PSE_R))


@register_glyph("phase_space_ellipse", family="particles", params={"ratio": float, "orientation": float}, box=_PSE_BOX,
       summary="a squeezed ellipse in phase space and the vacuum circle of the same area")
def phase_space_ellipse(p: Pen, *, ratio: float = 0.4, orientation: float = 30.0) -> None:
    r = min(max(float(ratio), 0.05), 1.0)
    # scaled to stay inside the glyph's box at every ratio and orientation
    ex, ey = _ellipse_extent(_PSE_A, _PSE_A * r, float(orientation))
    rad = _PSE_A * math.sqrt(r)
    s = min(1.0, 0.5 * _PSE_BOX[0] / max(ex, rad), 0.5 * _PSE_BOX[1] / max(ey, rad))
    a, b = _PSE_A * s, _PSE_A * s * r
    p.circle((0.0, 0.0), math.sqrt(a * b), fc=None, ec="quiet", lw="fine", ls=(0.0, (2.5, 1.5)))
    p.ellipse((0.0, 0.0), 2 * a, 2 * b, angle=orientation, fc="quantum", ec=None, fill_alpha=0.2)
    p.ellipse((0.0, 0.0), 2 * a, 2 * b, angle=orientation, fc=None, ec="quantum", lw="thin", hatch="////")


@register_glyph("energy_level", family="particles", box=(0.8, 0.16), params={"population": float},
       summary="an energy level, with its population")
def energy_level(p: Pen, *, population: float = 1.0) -> None:
    p.path([(-0.4, 0.0), (0.4, 0.0)], ec="ink", lw=1.6, cap="butt")
    pop = min(max(float(population), 0.0), 1.0)
    if pop > 0:
        p.circle((0.0, 0.0), 0.08 * math.sqrt(pop), fc="electron", ec="paper", lw="fine")
