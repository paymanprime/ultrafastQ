# SPDX-License-Identifier: MIT
"""Glyphs of light, electron and X-ray sources (10)."""

from __future__ import annotations

import math
from typing import Callable

from . import Pen, gaussian, register_glyph, sin2

# the second output leaves the upper cone at its outer corner
_SPLIT_PORTS = {"in": ((-0.5, 0.0), 0.0), "out": ((0.5, 0.0), 0.0), "out_t": ((0.5, 0.0), 0.0),
                "out_r": ((0.5, 0.5), 90.0)}


def _gaussian_env(t: float) -> float:
    return gaussian(t, 0.17)


def _flat_env(t: float) -> float:
    return min(1.0, 6.0 * t, 6.0 * (1.0 - t))


def _envelope(name: str) -> Callable[[float], float]:
    if name == "gaussian":
        return _gaussian_env
    if name == "flat":
        return _flat_env
    return sin2


def _pulse(p: Pen, role: str, cycles: float, env_name: str, w: float = 1.2, amp: float = 0.4,
           fill: bool = True, ls: object = "-", phase_shift: float = 0.0, lw: str = "thin") -> None:
    env = _envelope(env_name)
    x0, x1 = -w / 2, w / 2
    n = 48
    top = [(x0 + (x1 - x0) * i / n, amp * env(i / n)) for i in range(n + 1)]
    if fill:
        p.path(top + [(x, -y) for x, y in reversed(top)], closed=True, fc=role, ec=None, fill_alpha=0.13)
        p.path(top, ec=role, lw="fine", alpha=0.5)
        p.path([(x, -y) for x, y in top], ec=role, lw="fine", alpha=0.5)
    phase = math.pi / 2 - math.pi * cycles + phase_shift          # the carrier peaks at the centre
    p.path(p.wave(x0, x1, amp=amp, cycles=cycles, envelope=env, phase=phase, n=max(48, int(20 * cycles))),
           ec=role, lw=lw, ls=ls)


@register_glyph("laser_pulse", family="sources", box=(1.2, 0.8), params={"cycles": float, "envelope": str, "role": str},
       ports={"in": ((-0.6, 0.0), 0.0), "out": ((0.6, 0.0), 0.0)},
       summary="a carrier under a sin² envelope: a driving pulse")
def laser_pulse(p: Pen, *, cycles: float = 6.0, envelope: str = "sin2", role: str = "driver") -> None:
    """``role="field2"`` draws the pulse of a second field: its colour and its dash-dot stroke."""
    if role not in ("driver", "field2"):
        raise ValueError(f"a pulse is drawn as the driver or as a second field (role='field2'), not {role!r}")
    _pulse(p, role, min(max(float(cycles), 3.0), 12.0), envelope,
           ls="-" if role == "driver" else (0.0, (4.0, 1.5, 1.0, 1.5)))


@register_glyph("two_colour_pulse", family="sources", box=(1.2, 0.8), params={"ratio": float, "cycles": float},
       ports={"in": ((-0.6, 0.0), 0.0), "out": ((0.6, 0.0), 0.0)},
       summary="two carriers, ω and 2ω, under one envelope")
def two_colour_pulse(p: Pen, *, ratio: float = 0.5, cycles: float = 5.0) -> None:
    cyc = min(max(float(cycles), 3.0), 12.0)
    _pulse(p, "driver", cyc, "sin2")
    env = _envelope("sin2")
    amp2 = 0.4 * min(max(float(ratio), 0.1), 1.0)
    phase = math.pi / 2 - 2 * math.pi * cyc
    p.path(p.wave(-0.6, 0.6, amp=amp2, cycles=2 * cyc, envelope=env, phase=phase, n=int(36 * cyc)),
           ec="field2", lw="thin", ls=(0.0, (4.0, 1.5, 1.0, 1.5)))


@register_glyph("cw_laser", family="sources", box=(1.0, 0.5), ports={"in": ((-0.5, 0.0), 0.0), "out": ((0.5, 0.0), 0.0)},
       summary="a laser head with its continuous beam")
def cw_laser(p: Pen) -> None:
    p.rect(-0.5, -0.25, 0.66, 0.5, rounding=0.06)
    p.rect(-0.4, -0.07, 0.44, 0.14, fc="driver", ec="driver", fill_alpha=0.3, lw="fine", rounding=0.05)
    p.rect(0.16, -0.06, 0.03, 0.12, fc="ink", ec=None)
    p.path([(0.19, 0.0), (0.5, 0.0)], ec="driver", lw="beam", cap="butt")


@register_glyph("attosecond_pulse", family="sources", box=(1.0, 0.8), ports={"in": ((-0.5, 0.0), 0.0), "out": ((0.5, 0.0), 0.0)},
       summary="a short burst of XUV light")
def attosecond_pulse(p: Pen) -> None:
    def env(t: float) -> float:
        return gaussian(t, 0.11)

    n = 90
    top = [(-0.5 + i / n, 0.4 * env(i / n)) for i in range(n + 1)]
    p.path(top + [(x, -y) for x, y in reversed(top)], closed=True, fc="harmonic", ec=None, fill_alpha=0.16)
    cycles = 9.0
    p.path(p.wave(-0.5, 0.5, amp=0.4, cycles=cycles, envelope=env, phase=math.pi / 2 - math.pi * cycles, n=n),
           ec="harmonic", lw="thin")


@register_glyph("frequency_comb", family="sources", box=(1.0, 0.8), params={"teeth": int},
       ports={"in": ((-0.5, 0.0), 0.0), "out": ((0.5, 0.0), 0.0)},
       summary="evenly spaced teeth under an envelope")
def frequency_comb(p: Pen, *, teeth: int = 9) -> None:
    n = max(3, min(int(teeth), 25))
    def env(t: float) -> float:
        return gaussian(t, 0.24)

    xs = [-0.42 + 0.84 * k / (n - 1) for k in range(n)]
    top = env(0.5)
    p.segments([((x, -0.4), (x, -0.4 + 0.8 * env((x + 0.5)) / top)) for x in xs], ec="driver", lw="thin")
    p.path([(-0.5 + i / 60, -0.4 + 0.8 * env(i / 60) / top) for i in range(61)], ec="quiet", lw="fine",
           ls=(0.0, (2.0, 1.5)))
    p.path([(-0.5, -0.4), (0.5, -0.4)], ec="quiet", lw="fine")


@register_glyph("bsv_source", family="sources", box=(1.2, 0.8), params={"crystal_length": float},
       ports={"in": ((-0.6, 0.0), 0.0), "out": ((0.6, 0.0), 0.0)},
       summary="a pump entering a nonlinear crystal, a broad cone of squeezed vacuum out")
def bsv_source(p: Pen, *, crystal_length: float = 0.3) -> None:
    L = min(max(float(crystal_length), 0.12), 0.5)
    x_in = -0.3
    p.path([(-0.6, 0.0), (x_in, 0.0)], ec="driver", lw="beam", cap="butt")
    cone = [(x_in + L, 0.06), (0.6, 0.4), (0.6, -0.4), (x_in + L, -0.06)]
    p.path(cone, closed=True, fc="quantum", ec=None, fill_alpha=0.2)
    p.path(cone, closed=True, fc=None, ec="quantum", lw="fine", hatch="////")
    p.rect(x_in, -0.2, L, 0.4, fc="optic", ec="optic", fill_alpha=0.3, rounding=0.02)


@register_glyph("pdc_crystal", family="sources", box=(1.0, 1.0), params={"crystal_length": float, "type": str},
       ports=_SPLIT_PORTS, summary="a crystal with its signal and idler cones")
def pdc_crystal(p: Pen, *, crystal_length: float = 0.3, type: str = "I") -> None:
    L = min(max(float(crystal_length), 0.12), 0.45)
    x0 = -0.5
    p.path([(-0.5, 0.0), (x0 + 0.12, 0.0)], ec="driver", lw="thin", cap="butt")
    xe = x0 + 0.12 + L
    for sign, hatch in ((1, "////"), (-1, "\\\\\\\\" if type.upper() == "II" else "////")):
        cone = [(xe, 0.0), (0.5, sign * 0.5), (0.5, sign * 0.18)]
        p.path(cone, closed=True, fc="quantum", ec=None, fill_alpha=0.2)
        p.path(cone, closed=True, fc=None, ec="quantum", lw="fine", hatch=hatch)
    p.rect(x0 + 0.12, -0.18, L, 0.36, fc="optic", ec="optic", fill_alpha=0.3, rounding=0.02)


@register_glyph("fel_undulator", family="sources", box=(1.4, 0.8), params={"periods": int},
       ports={"in": ((-0.7, 0.0), 0.0), "out": ((0.7, 0.0), 0.0)},
       summary="alternating magnets, the electron path between them, and the light")
def fel_undulator(p: Pen, *, periods: int = 6) -> None:
    n = max(2, min(int(periods), 12))
    m = 2 * n
    w = 1.4 / m
    p.path([(-0.2, 0.0), (0.7, 0.07), (0.7, -0.07)], closed=True, fc="harmonic", ec=None, fill_alpha=0.25)
    for dark in (True, False):
        boxes = [(-0.7 + k * w + 0.008, y0, w - 0.016, 0.2) for k in range(m) for y0, flip in ((0.2, 0), (-0.4, 1))
                 if ((k + flip) % 2 == 0) == dark]
        p.rects(boxes, fc="matter_line" if dark else "matter_fill", ec="matter_line", lw="fine")
    p.path(p.wave(-0.7, 0.7, amp=0.09, cycles=n, n=40 * n), ec="electron", lw="thin", ls=(0.0, (0.1, 1.8)))


@register_glyph("electron_gun", family="sources", box=(1.0, 0.7), ports={"in": ((-0.5, 0.0), 0.0), "out": ((0.5, 0.0), 0.0)},
       summary="a cathode, an anode and the electron beam")
def electron_gun(p: Pen) -> None:
    p.curve([(-0.5, -0.3), (-0.38, -0.3), (-0.3, 0.0), (-0.38, 0.3), (-0.5, 0.3), (-0.5, -0.3)],
            [1, 3, 3, 3, 3, 79], fc="matter_line", ec="matter_line")
    for sgn in (1, -1):
        p.rect(-0.1, 0.06 if sgn > 0 else -0.35, 0.08, 0.29, fc="matter_fill", ec="matter_line")
    p.path([(-0.28, 0.0), (0.5, 0.0)], ec="electron", lw="fine", alpha=0.6)
    p.dots([(x, 0.0) for x in (0.08, 0.22, 0.36, 0.48)], 0.022, fc="electron")


@register_glyph("xray_source", family="sources", box=(1.0, 0.56), ports={"in": ((-0.5, 0.0), 0.0), "out": ((0.5, 0.0), 0.0)},
       summary="an X-ray tube: cathode, anode and the emitted rays")
def xray_source(p: Pen) -> None:
    p.ellipse((-0.12, 0.0), 0.76, 0.56, fc="optic", ec="optic", fill_alpha=0.18)
    p.rect(-0.46, -0.04, 0.16, 0.08, fc="matter_line", ec=None)
    p.path([(-0.5, 0.0), (-0.46, 0.0)], ec="matter_line", lw="outline")
    p.path([(0.0, -0.16), (0.14, 0.12), (0.14, -0.16)], closed=True, fc="matter_line", ec="matter_line")
    p.path([(-0.3, 0.0), (0.02, 0.0)], ec="electron", lw="fine", ls=(0.0, (0.1, 1.6)))
    for y in (-0.22, 0.0, 0.22):
        p.path([(0.14, 0.0), (0.5, y)], ec="harmonic", lw="thin")


# ---------------------------------------------------------------------------------------------------------------------
# sources the library models with functions (drawn by viz.modelled)
# ---------------------------------------------------------------------------------------------------------------------

@register_glyph("vortex_beam", family="sources", box=(1.2, 0.64), params={"charge": int},
       ports={"in": ((-0.6, 0.0), 0.0), "out": ((0.6, 0.0), 0.0)},
       summary="a beam with a twisted phase front: orbital angular momentum ℓ")
def vortex_beam(p: Pen, *, charge: int = 1) -> None:
    q = max(1, min(abs(int(charge)), 3))
    n = 72
    p.rect(-0.6, -0.32, 1.2, 0.64, fc="driver", ec=None, fill_alpha=0.1, rounding=0.12)
    for k in range(q):                                   # the helical phase fronts: front strands bold, back faint
        ph0 = 2 * math.pi * k / q
        pts = [(-0.55 + 1.1 * i / n, 0.28 * math.sin(2 * math.pi * 1.5 * i / n + ph0)) for i in range(n + 1)]
        front = [math.cos(2 * math.pi * 1.5 * i / n + ph0) >= 0 for i in range(n + 1)]
        seg = [pts[0]]
        for i in range(1, n + 1):
            seg.append(pts[i])
            if front[i] != front[i - 1] or i == n:
                p.path(seg, ec="driver", lw="thin" if front[i - 1] else "fine", alpha=1.0 if front[i - 1] else 0.4)
                seg = [pts[i]]
    p.ellipse((0.47, 0.0), 0.12, 0.56, fc=None, ec="driver", lw="fine", alpha=0.7)
    p.dots([(0.47, 0.0)], 0.03, fc="paper")
    p.circle((0.47, 0.0), 0.03, fc=None, ec="driver", lw="fine")


@register_glyph("vector_beam", family="sources", box=(1.0, 0.68),
       ports={"in": ((-0.5, 0.0), 0.0), "out": ((0.5, 0.0), 0.0)},
       summary="a beam of radial polarization: its cross-section with the field pointing outward")
def vector_beam(p: Pen) -> None:
    p.path([(-0.5, 0.0), (-0.36, 0.0)], ec="driver", lw="thin")
    p.path([(0.36, 0.0), (0.5, 0.0)], ec="driver", lw="thin")
    p.circle((0.0, 0.0), 0.34, fc="driver", ec="driver", fill_alpha=0.1, lw="fine")
    p.circle((0.0, 0.0), 0.06, fc="paper", ec="driver", lw="fine")
    for k in range(8):
        a = 2 * math.pi * k / 8
        p.arrow((0.1 * math.cos(a), 0.1 * math.sin(a)), (0.3 * math.cos(a), 0.3 * math.sin(a)), ec="driver",
                lw="fine", head=0.06)


@register_glyph("emitter_ensemble", family="sources", box=(1.0, 0.68),
       ports={"in": ((-0.5, 0.0), 0.0), "out": ((0.5, 0.0), 0.0)},
       summary="an ensemble of two-level emitters and the light they emit together")
def emitter_ensemble(p: Pen) -> None:
    p.path([(-0.5, 0.0), (-0.42, 0.0)], ec="driver", lw="thin")          # the drive that enters
    cone = [(0.12, 0.08), (0.5, 0.34), (0.5, -0.34), (0.12, -0.08)]
    p.path(cone, closed=True, fc="quantum", ec=None, fill_alpha=0.18)
    p.path(cone, closed=True, fc=None, ec="quantum", lw="fine", hatch="////")
    sites = ((-0.36, 0.2), (-0.18, 0.28), (-0.02, 0.16), (-0.3, -0.02), (-0.12, 0.04), (-0.38, -0.24),
             (-0.2, -0.2), (-0.04, -0.12), (0.06, -0.3))
    for x, y in sites:                                  # each emitter: its two levels, the upper one filled
        p.path([(x - 0.05, y + 0.035), (x + 0.05, y + 0.035)], ec="ink", lw="fine")
        p.path([(x - 0.05, y - 0.035), (x + 0.05, y - 0.035)], ec="ink", lw="fine")
        p.circle((x, y + 0.035), 0.018, fc="quantum", ec=None)


@register_glyph("xray_pair_crystal", family="sources", box=(1.0, 1.0), ports=_SPLIT_PORTS,
       summary="a diamond crystal splitting an X-ray pump into signal and idler photons")
def xray_pair_crystal(p: Pen) -> None:
    p.path([(-0.5, 0.0), (-0.24, 0.0)], ec="harmonic", lw="thin", cap="butt")
    for sign, hatch in ((1, "////"), (-1, "\\\\\\\\")):
        cone = [(0.06, 0.0), (0.5, sign * 0.5), (0.5, sign * 0.16)]
        p.path(cone, closed=True, fc="quantum", ec=None, fill_alpha=0.2)
        p.path(cone, closed=True, fc=None, ec="quantum", lw="fine", hatch=hatch)
    d = 0.2
    p.path([(-0.24, 0.0), (-0.24 + d, d), (-0.24 + 2 * d, 0.0), (-0.24 + d, -d)], closed=True, fc="matter_line",
           ec="matter_line", fill_alpha=0.3)
    p.dots([(-0.24 + d + dx, dy) for dx, dy in ((0.0, 0.0), (-0.08, 0.0), (0.08, 0.0), (0.0, 0.08), (0.0, -0.08))],
           0.015, fc="matter_line")


@register_glyph("thick_crystal", family="sources", box=(1.4, 0.52), params={"domains": int},
       ports={"in": ((-0.7, 0.0), 0.0), "out": ((0.7, 0.0), 0.0)},
       summary="a long χ(2) crystal with its poled domains: the pairs' spectrum depends on where they are born")
def thick_crystal(p: Pen, *, domains: int = 8) -> None:
    n = max(3, min(int(domains), 16))
    p.path([(-0.7, 0.0), (-0.5, 0.0)], ec="driver", lw="beam", cap="butt")
    cone = [(0.5, 0.06), (0.7, 0.26), (0.7, -0.26), (0.5, -0.06)]
    p.path(cone, closed=True, fc="quantum", ec=None, fill_alpha=0.2)
    p.path(cone, closed=True, fc=None, ec="quantum", lw="fine", hatch="////")
    p.rect(-0.5, -0.2, 1.0, 0.4, fc="optic", ec="optic", fill_alpha=0.25, rounding=0.02)
    w = 1.0 / n
    p.rects([(-0.5 + k * w, -0.2, w, 0.4) for k in range(0, n, 2)], fc="optic", ec=None, fill_alpha=0.25)
    p.path([(-0.46, 0.0), (0.46, 0.0)], ec="quantum", lw="fine", ls=(0.0, (2.0, 1.5)))


@register_glyph("opo_cavity", family="sources", box=(1.4, 0.72),
       ports={"in": ((-0.7, 0.0), 0.0), "out": ((0.7, 0.0), 0.0)},
       summary="an optical parametric oscillator: a χ(2) crystal between two mirrors, pumped from the left")
def opo_cavity(p: Pen) -> None:
    R = 0.9
    th = math.degrees(math.asin(0.36 / R))
    for side in (-1, 1):
        cx = -side * (R - 0.6)
        pts = [(cx + side * R * math.cos(math.radians(t)), R * math.sin(math.radians(t)))
               for t in [-th + 2 * th * k / 30 for k in range(31)]]
        p.path(pts, ec="optic", lw=2.2, cap="butt")
    p.path([(-0.7, 0.0), (-0.6, 0.0)], ec="driver", lw="thin")
    p.path([(-0.5, 0.12), (0.5, 0.12)], ec="quantum", lw="fine")
    p.path([(-0.5, -0.12), (0.5, -0.12)], ec="quantum", lw="fine")
    p.path([(0.6, 0.0), (0.7, 0.0)], ec="quantum", lw="thin")
    p.rect(-0.2, -0.2, 0.4, 0.4, fc="optic", ec="optic", fill_alpha=0.3, rounding=0.02)
