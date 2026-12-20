# SPDX-License-Identifier: MIT
"""Programmatic schematics: experimental setups and theory diagrams.

A registry of annotated matplotlib illustrations — one per major physics
scenario in the library — callable by name:

>>> from ultrafastq.viz import show_schematic, list_schematics
>>> list_schematics()                 # catalog with module mapping
>>> show_schematic("kraken")          # draw the KRAKEN beamline
>>> show_schematic("three_step", ax=my_ax)   # compose into layouts

Every schematic follows the library-wide plotting API (``ax=None`` →
new figure; returns the Axes) and uses only matplotlib primitives, so the
diagrams render anywhere matplotlib does. They are *illustrations* —
stylized, not to scale.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from . import plots as _plots

if TYPE_CHECKING:
    import matplotlib.pyplot as plt

# matplotlib is imported on the first schematic: _load() sets these names
plt: Any = None  # type: ignore[no-redef]
Circle = Ellipse = FancyArrowPatch = FancyBboxPatch = Polygon = Rectangle = Wedge = None  # type: Any


def _require_mpl():
    _plots._require_mpl()
    _load()


def _load():
    """Import pyplot and the patches into this module's names, once."""
    global plt, Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle, Wedge
    if plt is None:
        from matplotlib import patches as _p
        Circle, Ellipse, FancyArrowPatch = _p.Circle, _p.Ellipse, _p.FancyArrowPatch
        FancyBboxPatch, Polygon, Rectangle, Wedge = _p.FancyBboxPatch, _p.Polygon, _p.Rectangle, _p.Wedge
        _plots._require_mpl()
        plt = _plots.plt


def _get_ax(ax, **fig_kw):
    _require_mpl()
    return _plots._get_ax(ax, **fig_kw)


# ---------------------------------------------------------------------------
# drawing helpers
# ---------------------------------------------------------------------------

def _setup(ax, xlim, ylim, title=None):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=11)
    return ax


def _box(ax, x, y, w, h, label, fc="#dbe9f6", fontsize=8, ec="k", rotation=0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                                fc=fc, ec=ec, lw=1.0))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
            fontsize=fontsize, rotation=rotation)


def _arrow(ax, x1, y1, x2, y2, color="crimson", lw=1.6, style="-|>",
           label=None, fontsize=8, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=14, color=color, lw=lw,
                                 linestyle=ls))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.15, label, ha="center",
                fontsize=fontsize, color=color)


def _beam(ax, x1, y1, x2, y2, color="crimson", lw=5, alpha=0.35):
    ax.plot([x1, x2], [y1, y2], color=color, lw=lw, alpha=alpha,
            solid_capstyle="round")


def _wave(ax, x1, x2, y, amp=0.12, cycles=6, color="crimson", lw=1.4):
    xs = np.linspace(x1, x2, 300)
    ax.plot(xs, y + amp * np.sin(2 * np.pi * cycles * (xs - x1) / (x2 - x1)),
            color=color, lw=lw)


def _lens(ax, x, y, h=0.5, label=None):
    ax.add_patch(Ellipse((x, y), 0.12, 2 * h, fc="#bfe3ff", ec="k", lw=1.0,
                         alpha=0.9))
    if label:
        ax.text(x, y - h - 0.18, label, ha="center", fontsize=8)


def _detector(ax, x, y, label="det", size=0.3):
    ax.add_patch(Wedge((x, y), size, 90, 270, fc="#444", ec="k"))
    ax.text(x + 0.1, y, label, fontsize=8, va="center")


# ---------------------------------------------------------------------------
# semiclassical / strong-field
# ---------------------------------------------------------------------------

def schematic_three_step(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """Three-step model: tunnel ionization → excursion → recollision."""
    ax = _get_ax(ax, figsize=(7.2, 4.2))
    _setup(ax, (-4.2, 4.2), (-2.6, 2.4), "Three-step model of HHG")
    x = np.linspace(-4, 4, 400)
    ax.plot(x, -1.0 / np.sqrt(x**2 + 0.25) + 0.6 * x * 0.35, "k", lw=1.5)
    ax.plot(x, -1.0 / np.sqrt(x**2 + 0.25), "k--", lw=0.8, alpha=0.5)
    ax.text(-3.9, 1.3, "field-bent\nCoulomb potential", fontsize=8)
    ax.add_patch(Circle((0, -1.9), 0.12, fc="royalblue", ec="k"))
    ax.text(0, -2.35, "bound e$^-$", ha="center", fontsize=8)
    _arrow(ax, 0.15, -1.75, 1.5, -0.42, color="royalblue")
    ax.text(1.25, -1.35, "1. tunnel", fontsize=8, color="royalblue")
    th = np.linspace(0, np.pi, 100)
    ax.plot(1.9 + 1.3 * np.cos(th - np.pi), 0.0 + 1.1 * np.sin(th), color="royalblue",
            lw=1.6, ls=":")
    ax.text(2.8, 1.35, "2. excursion\n(gains up to 3.17$U_p$)", fontsize=8,
            color="royalblue")
    _arrow(ax, 0.65, 0.32, 0.08, -1.6, color="royalblue")
    _wave(ax, 0.1, 2.6, -2.0, amp=0.18, cycles=7, color="darkviolet", lw=1.6)
    _arrow(ax, 2.0, -2.0, 3.4, -2.0, color="darkviolet")
    ax.text(2.6, -2.5, "3. recollision → XUV burst", ha="center", fontsize=8, color="darkviolet")
    return ax


def schematic_hhg_beamline(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """Generic HHG beamline: driver → focus → medium → filter → spectrometer."""
    ax = _get_ax(ax, figsize=(9.0, 3.2))
    _setup(ax, (0, 12), (0, 3.2), "HHG beamline (driver × medium × detection)")
    _box(ax, 0.2, 1.1, 1.8, 1.0, "driver\n(laser / BSV /\nsqueezed)", fc="#ffe4c4")
    _beam(ax, 2.1, 1.6, 4.4, 1.6)
    _lens(ax, 4.5, 1.6, h=0.7, label="focus")
    _beam(ax, 4.6, 1.6, 6.0, 1.6)
    ax.add_patch(Ellipse((6.3, 1.6), 0.5, 1.3, fc="#c9f0c9", ec="k"))
    ax.text(6.3, 0.45, "medium\n(gas jet / solid /\nplasma)", ha="center", fontsize=8)
    _beam(ax, 6.6, 1.6, 8.3, 1.6, color="darkviolet", lw=3)
    _box(ax, 8.3, 1.35, 0.6, 0.5, "Al", fc="#e6e6e6", fontsize=7)
    ax.text(8.6, 1.05, "IR filter", ha="center", fontsize=7)
    _beam(ax, 8.9, 1.6, 9.9, 1.6, color="darkviolet", lw=3)
    _box(ax, 9.9, 0.9, 1.9, 1.4, "XUV\nspectrometer /\nEMCCD", fc="#dcd0ff")
    ax.annotate("harmonics $q\\omega$", (7.4, 1.9), fontsize=8, color="darkviolet")
    return ax


def schematic_quantum_ensemble(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """Quantum-driver HHG theory: P(I)-weighted ensemble of classical runs."""
    ax = _get_ax(ax, figsize=(8.6, 3.4))
    _setup(ax, (0, 12), (0, 3.6), "Quantum-driver ensemble: $S_q = \\int dI\\,P(I)\\,S_{cl}(I)$")
    xs = np.linspace(0.4, 3.2, 200)
    ax.plot(xs, 0.6 + 2.2 * np.exp(-((xs - 0.7) ** 2) / 0.25), "k", lw=1.2)
    ax.plot(xs, 0.6 + 1.4 * np.exp(-(xs - 0.4) / 0.9), "crimson", lw=1.4)
    ax.text(1.7, 3.2, "driver $P(I)$", fontsize=9)
    ax.text(2.5, 1.35, "BSV tail", color="crimson", fontsize=8)
    ax.text(0.4, 0.2, "coherent $\\delta(I-\\bar I)$", fontsize=8)
    for k, (yo, a) in enumerate([(2.6, 1.0), (1.9, 0.6), (1.2, 0.3)]):
        xs2 = np.linspace(4.6, 7.4, 100)
        ax.plot(xs2, yo + 0.5 * np.exp(-np.maximum(xs2 - (5.4 + 0.7 * k), 0) * 2),
                lw=1.2, color=plt.cm.viridis(0.2 + 0.3 * k))
        ax.text(7.5, yo, f"$S_{{cl}}(I_{k+1})$", fontsize=8,
                color=plt.cm.viridis(0.2 + 0.3 * k))
    _arrow(ax, 3.4, 1.8, 4.4, 1.8, color="k", label="sample CDF")
    _arrow(ax, 8.6, 1.8, 9.4, 1.8, color="k", label="$\\Sigma$ weights")
    xs3 = np.linspace(9.7, 11.7, 120)
    ax.plot(xs3, 1.4 + 0.9 * np.exp(-np.maximum(xs3 - 10.9, 0) * 1.4), "darkviolet", lw=2)
    ax.text(10.6, 2.7, "extended cutoff", color="darkviolet", fontsize=9)
    return ax


def schematic_squeezed_drivers(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """Driver zoo in phase space: coherent, amp/phase squeezed, BSV."""
    ax = _get_ax(ax, figsize=(8.4, 3.0))
    _setup(ax, (0, 12), (0, 3.4), "Driver photon statistics in phase space")
    specs = [(1.8, "coherent", 0.45, 0.45, "#7fb3ff"),
             (4.8, "amplitude-\nsqueezed", 0.2, 0.7, "#7fdc9a"),
             (7.8, "phase-\nsqueezed", 0.7, 0.2, "#ffb37f"),
             (10.6, "BSV\n(vacuum-centered)", 0.9, 0.25, "#e07fff")]
    for xc, lbl, wx, wy, c in specs:
        cx = xc if "BSV" not in lbl else xc
        cy = 2.0 if "BSV" not in lbl else 1.7
        if "BSV" not in lbl:
            _arrow(ax, xc - 1.2, 0.6, cx - 0.15, cy - 0.15, color="gray", lw=1.0)
        ax.add_patch(Ellipse((cx, cy), 2 * wx, 2 * wy, fc=c, ec="k", alpha=0.8))
        ax.text(xc, 0.35, lbl, ha="center", fontsize=8)
    ax.text(0.3, 3.1, "p", fontsize=9)
    ax.text(11.7, 0.15, "x", fontsize=9)
    return ax


# ---------------------------------------------------------------------------
# qed / measurement
# ---------------------------------------------------------------------------

def schematic_qed_conditioning(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """QED conditioning: displacement branches → conditioned cat."""
    ax = _get_ax(ax, figsize=(8.6, 3.6))
    _setup(ax, (0, 12), (0, 3.8), "QED conditioning of the driver after HHG")
    _box(ax, 0.3, 1.4, 2.0, 1.0, "driver $|\\alpha\\rangle$", fc="#ffe4c4")
    _arrow(ax, 2.4, 1.9, 3.6, 1.9, color="k")
    _box(ax, 3.6, 1.4, 2.2, 1.0, "HHG medium\n$D(\\delta\\alpha)$", fc="#c9f0c9")
    _arrow(ax, 5.9, 2.2, 7.1, 2.9, color="royalblue",
           label="$|\\alpha+\\delta\\alpha\\rangle\\,|{\\rm XUV}\\rangle$")
    _arrow(ax, 5.9, 1.6, 7.1, 0.9, color="gray",
           label="$|\\alpha\\rangle\\,|0\\rangle$ (no emission)")
    _box(ax, 7.3, 2.5, 2.1, 1.0, "condition on\nXUV detected", fc="#dcd0ff")
    _arrow(ax, 9.5, 3.0, 10.3, 3.0, color="darkviolet")
    xg = np.linspace(-1, 1, 60)
    Xg, Pg = np.meshgrid(xg, xg)
    W = (np.exp(-((Xg - 0.5) ** 2 + Pg**2) * 6) + np.exp(-((Xg + 0.5) ** 2 + Pg**2) * 6)
         - 0.8 * np.exp(-(Xg**2 + Pg**2) * 6) * np.cos(6 * Pg))
    ax.imshow(W, extent=(10.3, 11.9, 2.2, 3.8), cmap="RdBu_r", origin="lower")
    ax.text(11.1, 1.9, "optical cat\n(Wigner)", ha="center", fontsize=8)
    return ax


def schematic_homodyne(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """Balanced homodyne detection layout."""
    ax = _get_ax(ax, figsize=(7.4, 3.8))
    _setup(ax, (0, 10), (0, 5.5), "Balanced homodyne detection")
    _box(ax, 0.2, 3.6, 1.9, 0.9, "signal\n(harmonic mode)", fc="#dcd0ff")
    _box(ax, 0.2, 0.6, 1.9, 0.9, "local oscillator\nphase $\\theta$", fc="#ffe4c4")
    _beam(ax, 2.2, 4.05, 4.8, 4.05, color="darkviolet", lw=3)
    _beam(ax, 2.2, 1.05, 4.8, 1.05, color="crimson")
    _beam(ax, 4.8, 1.05, 4.8, 4.05, color="crimson")
    ax.plot([4.45, 5.15], [3.7, 4.4], "k", lw=2)
    ax.text(5.0, 3.35, "50:50 BS", fontsize=8)
    _beam(ax, 4.8, 4.05, 7.2, 4.05, color="purple")
    _beam(ax, 4.8, 4.05, 4.8, 4.9, color="purple")
    _detector(ax, 7.35, 4.05, "")
    ax.text(7.2, 3.55, "PD$_1$", ha="center", fontsize=8)
    ax.add_patch(Rectangle((4.55, 4.9), 0.5, 0.35, fc="#444"))
    ax.text(4.4, 5.05, "PD$_2$", ha="right", va="center", fontsize=8)
    _box(ax, 7.9, 2.2, 1.8, 1.0, "$i_1 - i_2$\n$\\propto X_\\theta$", fc="#e6e6e6")
    _arrow(ax, 7.6, 3.9, 8.4, 3.25, color="k", lw=1.0)
    _arrow(ax, 5.15, 5.07, 9.3, 3.25, color="k", lw=1.0)
    return ax


def schematic_hom(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """Hong–Ou–Mandel interferometer with coincidence logic."""
    ax = _get_ax(ax, figsize=(7.0, 3.6))
    _setup(ax, (0, 10), (0, 4.6), "Hong–Ou–Mandel interference")
    _box(ax, 0.2, 3.2, 1.7, 0.8, "photon a", fc="#dcd0ff")
    _box(ax, 0.2, 0.6, 1.7, 0.8, "photon b\n(delay $\\tau$)", fc="#dcd0ff")
    _beam(ax, 2.0, 3.6, 4.6, 3.6, color="darkviolet")
    _beam(ax, 2.0, 1.0, 4.6, 1.0, color="darkviolet")
    _beam(ax, 4.6, 1.0, 4.6, 3.6, color="darkviolet")
    ax.plot([4.25, 4.95], [3.25, 3.95], "k", lw=2)
    ax.text(4.9, 2.85, "50:50", fontsize=8)
    _beam(ax, 4.6, 3.6, 6.8, 3.6, color="purple")
    _beam(ax, 4.6, 3.6, 4.6, 4.4, color="purple")
    _detector(ax, 6.95, 3.6, "D$_1$")
    ax.add_patch(Rectangle((4.35, 4.4), 0.5, 0.3, fc="#444"))
    ax.text(5.0, 4.55, "D$_2$", fontsize=8)
    _box(ax, 7.6, 1.6, 2.0, 1.0, "coincidences\n$\\to$ dip at $\\tau=0$", fc="#e6e6e6")
    return ax


def schematic_kraken(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """KRAKEN photoelectron quantum-state tomography beamline."""
    ax = _get_ax(ax, figsize=(9.2, 3.6))
    _setup(ax, (0, 13), (0, 4.2), "KRAKEN: photoelectron density-matrix tomography")
    _box(ax, 0.2, 2.6, 1.8, 1.0, "attosecond\nXUV pulse", fc="#dcd0ff")
    _box(ax, 0.2, 0.5, 1.8, 1.2, "bichromatic IR\n$\\omega\\pm\\delta\\omega/2$\ndelay $\\tau$",
         fc="#ffe4c4")
    _beam(ax, 2.1, 3.1, 5.2, 2.3, color="darkviolet", lw=3)
    _beam(ax, 2.1, 1.1, 5.2, 2.0, color="crimson")
    ax.add_patch(Circle((5.5, 2.15), 0.4, fc="#c9f0c9", ec="k"))
    ax.text(5.5, 1.35, "atomic target", ha="center", fontsize=8)
    _arrow(ax, 5.9, 2.4, 7.4, 3.1, color="royalblue", label="e$^-$")
    _box(ax, 7.5, 2.6, 2.4, 1.1, "electron spectrometer\n(MBES)", fc="#e6e6e6")
    _arrow(ax, 10.0, 3.1, 10.9, 3.1, color="k")
    xg = np.linspace(-1, 1, 40)
    Xg, Yg = np.meshgrid(xg, xg)
    R = np.exp(-((Xg - Yg) ** 2) * 3) * np.exp(-(Xg**2 + Yg**2))
    ax.imshow(R, extent=(10.9, 12.7, 2.2, 4.0), cmap="viridis", origin="lower")
    ax.text(11.8, 1.8, "$\\rho(\\varepsilon,\\varepsilon')$\n(sideband lock-in at $\\delta\\omega$)",
            ha="center", fontsize=8)
    return ax


def schematic_rabbitt(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """RABBITT energy-ladder diagram with two-path interference."""
    ax = _get_ax(ax, figsize=(6.6, 4.2))
    _setup(ax, (0, 9), (0, 6), "RABBITT: sideband two-path interference")
    for y, lbl in [(1.0, "H$_{q-1}$"), (3.0, "SB$_q$"), (5.0, "H$_{q+1}$")]:
        ax.plot([2.0, 6.4], [y, y], "k", lw=1.6)
        ax.text(6.6, y, lbl, fontsize=9, va="center")
    ax.plot([2.0, 6.4], [3.0, 3.0], "k--", lw=1.2)
    _arrow(ax, 3.0, 1.05, 3.0, 2.9, color="crimson", label="+$\\omega_{IR}$")
    _arrow(ax, 5.2, 4.95, 5.2, 3.1, color="crimson", label="$-\\omega_{IR}$")
    _arrow(ax, 2.5, 0.2, 2.5, 0.95, color="darkviolet", lw=1.2)
    _arrow(ax, 5.7, 0.2, 5.7, 4.9, color="darkviolet", lw=1.2)
    ax.text(1.2, 0.4, "XUV\ncomb", fontsize=8, color="darkviolet")
    ax.text(3.3, 5.5, "$S \\propto \\cos(2\\omega_{IR}\\tau - \\Delta\\phi)$", fontsize=10)
    return ax


# ---------------------------------------------------------------------------
# plasma
# ---------------------------------------------------------------------------

def schematic_plasma_mirror(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """Relativistic plasma mirror: ROM/CWE harmonic generation."""
    ax = _get_ax(ax, figsize=(7.8, 3.6))
    _setup(ax, (0, 11), (0, 4.4), "Relativistic plasma mirror (ROM / CWE)")
    ax.add_patch(Rectangle((7.6, 0.4), 3.0, 3.6, fc="#ffd9d9", ec="k", alpha=0.8))
    ax.text(9.1, 3.6, "overdense plasma\n$n > n_c$", ha="center", fontsize=8)
    xs = np.linspace(7.6, 8.2, 50)
    ax.plot(xs, 2.2 + 0.35 * np.sin(18 * xs), "crimson", lw=1.4)
    ax.text(8.6, 1.0, "oscillating\nsurface ($\\gamma^3$)", fontsize=7)
    _beam(ax, 0.6, 2.9, 7.6, 2.4, color="crimson", lw=5)
    ax.text(2.2, 3.3, "$a_0 \\gtrsim 1$ drive", color="crimson", fontsize=9)
    _beam(ax, 7.6, 1.9, 0.8, 1.0, color="darkviolet", lw=3)
    for k in range(4):
        _wave(ax, 2.2 + k * 1.2, 2.9 + k * 1.2, 1.35 - 0.13 * k, amp=0.09,
              cycles=4 + 3 * k, color="darkviolet", lw=1.0)
    ax.text(1.0, 0.4, "attosecond train / harmonics to $\\sqrt{8\\alpha_t}\\,\\gamma^3$",
            fontsize=8, color="darkviolet")
    return ax


def schematic_plasma_fwm(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """Plasma four-wave mixing: entangled pair emission from crossed pumps."""
    ax = _get_ax(ax, figsize=(7.2, 4.0))
    _setup(ax, (0, 10), (0, 5.4), "Plasma FWM: entangled photon pairs (Qu–Fisch)")
    ax.add_patch(Circle((5.0, 2.7), 1.5, fc="#ffe9e9", ec="k", alpha=0.8))
    ax.text(5.0, 2.7, "plasma\n$\\omega_p$", ha="center", fontsize=9)
    _beam(ax, 0.4, 4.4, 4.0, 3.2, color="crimson", lw=4)
    _beam(ax, 0.4, 1.0, 4.0, 2.2, color="orangered", lw=4)
    ax.text(0.5, 4.7, "pump $\\omega_1$", color="crimson", fontsize=9)
    ax.text(0.5, 0.5, "pump $\\omega_2$", color="orangered", fontsize=9)
    _arrow(ax, 6.1, 3.6, 8.8, 4.6, color="darkviolet", label="signal")
    _arrow(ax, 6.1, 1.8, 8.8, 0.8, color="purple", label="idler")
    ax.text(8.0, 2.7, "orthogonal\nsqueezed pair\n$r = \\Gamma L/\\lambda$",
            fontsize=8, ha="center")
    return ax


# ---------------------------------------------------------------------------
# dynamics / free-electron
# ---------------------------------------------------------------------------

def schematic_pinem(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """PINEM: electron beam + optically driven near field → energy comb."""
    ax = _get_ax(ax, figsize=(8.8, 3.6))
    _setup(ax, (0, 12), (0, 4.4), "PINEM: free-electron–photon interaction")
    _arrow(ax, 0.5, 2.6, 5.4, 2.6, color="royalblue", lw=2.2, label="e$^-$ beam")
    ax.add_patch(Rectangle((5.4, 1.7), 1.6, 0.7, fc="#c9c9c9", ec="k"))
    ax.text(6.2, 1.35, "photonic structure\n(near field, mode $a$)", ha="center",
            fontsize=8)
    _beam(ax, 6.2, 0.3, 6.2, 1.7, color="crimson", lw=4)
    ax.text(6.9, 0.55, "drive $|\\beta\\rangle$", color="crimson", fontsize=8)
    _arrow(ax, 7.2, 2.6, 8.6, 2.6, color="royalblue", lw=2.2)
    ks = np.arange(-3, 4)
    from scipy.special import jv
    P = jv(ks, 2 * 0.9) ** 2
    for k, p in zip(ks, P):
        ax.add_patch(Rectangle((9.4 + 0.33 * k, 1.2), 0.24, 2.6 * p, fc="royalblue"))
    ax.text(9.5, 0.65, "energy comb $P_k = |J_k(2|g\\beta|)|^2$", ha="center",
            fontsize=8)
    ax.text(9.5, 4.0, "$S=\\exp(g b^\\dagger a - g^* b a^\\dagger)$", ha="center",
            fontsize=9)
    return ax


def schematic_electron_herald_cat(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """Free-electron heralded cat generation (conditional displacement)."""
    ax = _get_ax(ax, figsize=(9.0, 3.4))
    _setup(ax, (0, 12.5), (0, 4.0), "Electron-heralded photonic cat states")
    _box(ax, 0.2, 1.5, 2.1, 1.0, "shaped e$^-$ comb\n$|-1\\rangle + |{+}1\\rangle$",
         fc="#cfe0ff")
    _arrow(ax, 2.4, 2.0, 3.6, 2.0, color="royalblue", lw=2)
    ax.add_patch(Ellipse((4.6, 2.0), 1.8, 1.2, fc="none", ec="k", lw=1.4))
    ax.text(4.6, 2.0, "cavity\n$|\\beta\\rangle$", ha="center", fontsize=8)
    _arrow(ax, 5.6, 2.0, 6.9, 2.0, color="royalblue", lw=2)
    _box(ax, 7.0, 1.5, 2.3, 1.0, "e$^-$ spectrometer:\nherald sideband $k$",
         fc="#e6e6e6")
    _arrow(ax, 9.4, 2.0, 10.2, 2.0, color="darkviolet")
    xg = np.linspace(-1, 1, 60)
    Xg, Pg = np.meshgrid(xg, xg)
    W = (np.exp(-((Xg - 0.5) ** 2 + Pg**2) * 6) + np.exp(-((Xg + 0.5) ** 2 + Pg**2) * 6)
         - 0.7 * np.exp(-(Xg**2 + Pg**2) * 5) * np.cos(7 * Pg))
    ax.imshow(W, extent=(10.2, 12.2, 1.0, 3.0), cmap="RdBu_r", origin="lower")
    ax.text(11.2, 0.55, "conditional-displacement cat", ha="center", fontsize=8)
    return ax


def schematic_cavity_hhg(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """Cavity-QED HHG: driven emitter coupled to a lossy cavity mode."""
    ax = _get_ax(ax, figsize=(6.8, 3.6))
    _setup(ax, (0, 9.5), (0, 4.6), "Cavity-embedded HHG (Pauli–Fierz)")
    ax.add_patch(Rectangle((2.2, 0.8), 0.25, 3.0, fc="#9db8d2", ec="k"))
    ax.add_patch(Rectangle((6.9, 0.8), 0.25, 3.0, fc="#9db8d2", ec="k"))
    _wave(ax, 2.5, 6.9, 2.3, amp=0.5, cycles=3, color="purple", lw=1.4)
    ax.text(4.7, 3.4, "cavity mode $\\omega_c$, coupling $g$", ha="center", fontsize=8)
    ax.add_patch(Circle((4.7, 1.6), 0.3, fc="#c9f0c9", ec="k"))
    ax.text(4.7, 1.0, "emitter", ha="center", fontsize=8)
    _beam(ax, 0.3, 1.6, 4.35, 1.6, color="crimson", lw=4)
    ax.text(0.5, 2.0, "drive $E(t)$", color="crimson", fontsize=8)
    _arrow(ax, 7.2, 2.3, 8.7, 2.3, color="purple", label="loss $\\kappa$")
    return ax


# ---------------------------------------------------------------------------
# x-ray / nuclear / FEL
# ---------------------------------------------------------------------------

def schematic_nuclear_cavity(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """Heeg–Evers thin-film Mössbauer cavity."""
    ax = _get_ax(ax, figsize=(7.6, 3.4))
    _setup(ax, (0, 10.5), (0, 4.2), "Nuclear cavity QED (thin-film, grazing incidence)")
    layers = [("Pt (mirror)", "#c9c9c9", 0.5), ("C (guide)", "#f2e3c9", 0.7),
              ("$^{57}$Fe nuclei", "#ffb3b3", 0.35), ("C (guide)", "#f2e3c9", 0.7),
              ("Pt (mirror)", "#c9c9c9", 0.5)]
    y = 0.6
    for lbl, c, h in reversed(layers):
        ax.add_patch(Rectangle((3.0, y), 5.2, h, fc=c, ec="k", lw=0.8))
        ax.text(8.4, y + h / 2, lbl, fontsize=8, va="center")
        y += h
    _beam(ax, 0.3, 3.8, 3.0, 3.35, color="darkviolet", lw=3)
    _beam(ax, 3.0, 3.3, 0.5, 2.7, color="purple", lw=2)
    ax.text(0.4, 4.0, "X-ray in", color="darkviolet", fontsize=9)
    ax.text(0.4, 2.3, "reflection:\ncollective Lamb shift\n$Ng^2\\Delta_c/(\\Delta_c^2{+}\\kappa^2/4)$",
            fontsize=8, color="purple")
    return ax


def schematic_fel_spdc(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """FEL undulator + X-ray parametric down-conversion."""
    ax = _get_ax(ax, figsize=(9.2, 3.4))
    _setup(ax, (0, 13), (0, 4.2), "X-ray quantum optics: FEL source + SPDC")
    _arrow(ax, 0.3, 2.2, 1.6, 2.2, color="royalblue", lw=2, label="e$^-$")
    for k in range(6):
        c = "#d94f4f" if k % 2 == 0 else "#4f6fd9"
        ax.add_patch(Rectangle((1.8 + 0.62 * k, 2.55), 0.5, 0.55, fc=c, ec="k"))
        ax.add_patch(Rectangle((1.8 + 0.62 * k, 1.3), 0.5, 0.55, fc=c, ec="k"))
    xs = np.linspace(1.8, 5.5, 200)
    ax.plot(xs, 2.2 + 0.28 * np.sin(2 * np.pi * 3 * (xs - 1.8) / 3.7), "royalblue", lw=1.2)
    ax.text(3.6, 0.75, "undulator\nSASE: $g^{(2)}{=}1{+}1/M$; seeded: $g^{(2)}{=}1$",
            ha="center", fontsize=8)
    _beam(ax, 5.6, 2.2, 7.6, 2.2, color="darkviolet", lw=3)
    ax.add_patch(Polygon([[7.6, 1.7], [8.6, 2.2], [7.6, 2.7]], fc="#bfe3ff", ec="k"))
    ax.text(8.1, 1.3, "diamond\ncrystal", ha="center", fontsize=8)
    _arrow(ax, 8.6, 2.3, 11.4, 3.3, color="purple", label="signal $\\omega_s$")
    _arrow(ax, 8.6, 2.1, 11.4, 1.1, color="mediumvioletred", label="idler $\\omega_i$")
    ax.text(11.9, 2.2, "$\\omega_s+\\omega_i=\\omega_p$\n$\\eta\\sim10^{-11}$–$10^{-14}$",
            fontsize=8, ha="center")
    return ax


# ---------------------------------------------------------------------------
# theory concept diagrams
# ---------------------------------------------------------------------------

def schematic_sbe_bands(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """Two-band solid HHG: interband polarization + intraband Bloch motion."""
    ax = _get_ax(ax, figsize=(6.6, 4.2))
    _setup(ax, (-3.6, 3.6), (-2.4, 3.2), "Solid HHG: two-band SBE picture")
    k = np.linspace(-np.pi, np.pi, 200)
    ax.plot(k, 1.4 + 0.5 * (1 - np.cos(k)), "royalblue", lw=1.8)
    ax.plot(k, -0.8 - 0.3 * (1 - np.cos(k)), "seagreen", lw=1.8)
    ax.text(2.4, 2.75, "$\\varepsilon_c(\\kappa)$", color="royalblue", fontsize=10)
    ax.text(2.4, -1.85, "$\\varepsilon_v(\\kappa)$", color="seagreen", fontsize=10)
    _arrow(ax, 0.0, -0.8, 0.0, 1.4, color="darkviolet", label="interband $\\pi_k$")
    _arrow(ax, 0.15, 1.62, 1.5, 2.0, color="crimson", lw=1.8,
           label="intraband $\\kappa = k + aA(t)$")
    _arrow(ax, -0.15, 1.62, -1.5, 2.0, color="crimson", lw=1.8)
    ax.text(0, -2.25, "harmonics: $\\ddot P_{inter} + \\dot J_{intra}$",
            ha="center", fontsize=9)
    return ax


def schematic_hubbard_chain(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """Driven Fermi–Hubbard chain with hopping, U, and a doublon."""
    ax = _get_ax(ax, figsize=(7.6, 3.0))
    _setup(ax, (0, 10.5), (0, 3.6), "Driven Fermi–Hubbard chain (Mott HHG)")
    xs = [1.5, 3.5, 5.5, 7.5]
    for i, x in enumerate(xs):
        ax.add_patch(Circle((x, 1.6), 0.42, fc="#f0e6c9", ec="k"))
        if i != 2:
            ax.annotate("", (x - 0.07, 1.75), (x - 0.07, 1.45),
                        arrowprops=dict(arrowstyle="-|>", color="royalblue"))
        if i == 2:
            for dx in (-0.12, 0.12):
                ax.annotate("", (x + dx, 1.78 if dx < 0 else 1.42),
                            (x + dx, 1.42 if dx < 0 else 1.78),
                            arrowprops=dict(arrowstyle="-|>", color="crimson"))
            ax.text(x, 2.45, "doublon (+U)", ha="center", fontsize=8, color="crimson")
    for x in (2.5, 4.5, 6.5):
        _arrow(ax, x - 0.45, 1.6, x + 0.45, 1.6, color="gray", lw=1.2, style="<|-|>")
    ax.text(4.5, 0.9, "$-t_0\\, e^{iaA(t)} c^\\dagger_{i+1}c_i$ (Peierls)",
            ha="center", fontsize=9)
    _wave(ax, 8.6, 10.2, 1.6, amp=0.3, cycles=3, color="crimson", lw=1.6)
    ax.text(9.4, 2.4, "drive $A(t)$", color="crimson", fontsize=8)
    return ax


def schematic_sfpg(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """Strong-field pair generation energy diagram."""
    ax = _get_ax(ax, figsize=(6.2, 4.2))
    _setup(ax, (0, 8.5), (0, 6.2), "Strong-field pair generation (SFPG)")
    ax.plot([1.2, 4.2], [0.8, 0.8], "k", lw=1.8)
    ax.plot([1.2, 4.2], [5.2, 5.2], "k--", lw=1.2)
    for k in range(5):
        _arrow(ax, 1.9, 0.85 + 0.87 * k, 1.9, 0.85 + 0.87 * (k + 1),
               color="crimson", lw=1.4)
    ax.text(0.9, 3.0, "$q$ pump\nphotons", color="crimson", fontsize=9, ha="center")
    _arrow(ax, 3.1, 5.15, 3.1, 3.1, color="darkviolet", lw=1.8, label="$\\omega_s$")
    _arrow(ax, 3.1, 3.1, 3.1, 0.85, color="purple", lw=1.8, label="$\\omega_i$")
    ax.text(6.3, 3.0, "$\\omega_s + \\omega_i = q\\,\\omega_0$\nfrequency-\nentangled pair",
            fontsize=9, ha="center")
    return ax


def schematic_energy_ladder(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """Harmonic-mode / electron-sideband ladder with squeeze+number generator."""
    ax = _get_ax(ax, figsize=(5.8, 4.0))
    _setup(ax, (0, 8), (0, 5.4), "Fock-ladder processes in mode buildup")
    for n in range(5):
        ax.plot([1.2, 4.2], [0.6 + n, 0.6 + n], "k", lw=1.4)
        ax.text(0.7, 0.6 + n, f"$|{n}\\rangle$", fontsize=9, va="center")
    _arrow(ax, 2.0, 0.65, 2.0, 1.55, color="crimson", label="$a^\\dagger$ (C)")
    _arrow(ax, 3.0, 0.65, 3.0, 2.55, color="darkviolet", lw=2,
           label="$a^{\\dagger 2}$ (B: squeeze)")
    _arrow(ax, 3.8, 2.55, 3.8, 1.65, color="gray", label="$\\sqrt{\\kappa}a$")
    ax.text(5.9, 2.6, "$H = B a^{\\dagger 2} + B^* a^2$\n$\\quad + C a^\\dagger a + \\dots$\n+ loss $\\kappa$",
            fontsize=9, ha="center")
    return ax




# ---------------------------------------------------------------------------
# applications
# ---------------------------------------------------------------------------

def schematic_ghost_imaging(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """Ghost imaging: bucket on the object arm, resolution on the idler."""
    ax = _get_ax(ax, figsize=(8.8, 3.6))
    _setup(ax, (0, 12), (0, 4.6), "Ghost imaging with correlated pairs")
    _box(ax, 0.2, 1.8, 1.9, 1.0, "pair source\n(SPDC / SFPG /\nplasma FWM)", fc="#dcd0ff")
    _arrow(ax, 2.2, 2.6, 4.4, 3.5, color="darkviolet", label="signal")
    _arrow(ax, 2.2, 1.9, 4.4, 1.0, color="purple", label="idler")
    ax.add_patch(Rectangle((4.6, 3.0), 0.28, 1.2, fc="#c9f0c9", ec="k"))
    for yy in (3.25, 3.6, 3.95):
        ax.add_patch(Rectangle((4.6, yy), 0.28, 0.12, fc="k"))
    ax.text(4.75, 2.55, "object T(x)", ha="center", fontsize=8)
    _arrow(ax, 4.95, 3.6, 6.7, 3.6, color="darkviolet")
    _box(ax, 6.8, 3.2, 1.9, 0.85, "bucket detector\n(no resolution)", fc="#e6e6e6")
    _box(ax, 4.7, 0.4, 2.2, 0.9, "position-resolved\nidler camera", fc="#e6e6e6")
    _arrow(ax, 4.4, 1.0, 4.9, 1.0, color="purple", lw=1.0)
    _box(ax, 8.2, 1.4, 3.4, 1.3,
         "$G(x)=\\langle b\\,\\mathbf{1}_x\\rangle - \\langle b\\rangle\\langle\\mathbf{1}_x\\rangle$\nimage without imaging the object",
         fc="#fff3c4", fontsize=8)
    return ax


def schematic_squeezed_interferometer(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """Squeezed-light interferometer for sub-shot-noise phase sensing."""
    ax = _get_ax(ax, figsize=(8.2, 3.8))
    _setup(ax, (0, 11.5), (0, 5), "Squeezed-light phase sensing")
    _box(ax, 0.2, 3.4, 1.9, 0.9, "carrier $|\\alpha\\rangle$", fc="#ffe4c4")
    _box(ax, 0.2, 0.6, 1.9, 0.9, "squeezed vacuum\n(harmonic / plasma)", fc="#d0f0dc")
    _beam(ax, 2.2, 3.85, 4.4, 3.85, color="crimson", lw=4)
    _beam(ax, 2.2, 1.05, 4.4, 1.05, color="seagreen")
    _beam(ax, 4.4, 1.05, 4.4, 3.85, color="seagreen")
    ax.plot([4.05, 4.75], [3.5, 4.2], "k", lw=2)
    ax.text(4.15, 4.45, "BS", fontsize=8)
    _beam(ax, 4.4, 3.85, 6.4, 3.85, color="purple", lw=3)
    _box(ax, 6.4, 3.45, 1.4, 0.8, "phase $\\varphi$", fc="#dcd0ff")
    _beam(ax, 7.9, 3.85, 9.3, 3.85, color="purple", lw=3)
    _detector(ax, 9.5, 3.85, "homodyne")
    _box(ax, 7.6, 0.9, 3.6, 1.4,
         "$\\Delta\\varphi = e^{-r}/(|\\alpha|\\sqrt{M})$\nbeats shot noise by $e^{r}$",
         fc="#fff3c4", fontsize=9)
    return ax




def schematic_phase_matching(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """Phase matching: coherent buildup, dephasing, absorption limit."""
    ax = _get_ax(ax, figsize=(8.6, 3.8))
    _setup(ax, (0, 12), (0, 4.8), "Macroscopic HHG: phase matching and absorption")
    ax.add_patch(Rectangle((1.0, 1.4), 8.0, 1.4, fc="#e8f6e8", ec="k", alpha=0.8))
    ax.text(5.0, 0.95, "gas medium: $\\Delta k = \\Delta k_{at} + \\Delta k_{fe} + \\Delta k_{Gouy} + \\Delta k_{dip}$",
            ha="center", fontsize=8)
    _beam(ax, 0.2, 2.1, 1.0, 2.1, color="crimson", lw=4)
    zs = np.linspace(1.2, 8.8, 200)
    Lc, La = 2.2, 2.8
    buildup = np.abs(np.cumsum(np.exp(1j*np.pi*zs/Lc) * np.exp((zs-8.8)/(2*La))))**2
    buildup = 1.5 + 2.6*buildup/buildup.max()
    ax.plot(zs, buildup, "darkviolet", lw=1.8)
    ax.text(9.0, buildup[-1], "$|E_q(z)|^2$", color="darkviolet", fontsize=9, va="center")
    for k in range(1, 4):
        ax.axvline(1.2 + k*Lc, ymin=0.3, ymax=0.62, color="gray", ls=":", lw=0.9)
    ax.text(3.4, 4.4, "$L_{coh}=\\pi/|\\Delta k|$", fontsize=8, color="gray")
    _arrow(ax, 9.2, 2.1, 10.2, 2.1, color="darkviolet", lw=2)
    _box(ax, 10.3, 1.6, 1.5, 1.0, "detector\n(Constant\nlimit $4L_{abs}^2$)", fc="#dcd0ff", fontsize=7)
    return ax




def schematic_oam_pairs(ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """OAM-entangled harmonic pairs: vortex pump, conservation ridge."""
    ax = _get_ax(ax, figsize=(8.8, 3.6))
    _setup(ax, (0, 12), (0, 4.6), "OAM-entangled pairs: $\\ell_s + \\ell_i = q\\,\\ell_p$")
    th = np.linspace(0, 4*np.pi, 200)
    ax.plot(0.9 + 0.35*np.cos(th)*(th/12), 2.3 + 0.35*np.sin(th)*(th/12),
            color="crimson", lw=1.6)
    ax.text(0.9, 1.2, "vortex pump\n$\\ell_p$ per photon", ha="center", fontsize=8)
    _beam(ax, 1.8, 2.3, 4.4, 2.3, color="crimson", lw=4)
    ax.add_patch(Ellipse((5.0, 2.3), 1.1, 1.5, fc="#c9f0c9", ec="k"))
    ax.text(5.0, 2.3, "SFPG\nmedium", ha="center", fontsize=8)
    _arrow(ax, 5.6, 2.6, 7.6, 3.4, color="darkviolet", label="$\\ell_s$")
    _arrow(ax, 5.6, 2.0, 7.6, 1.2, color="purple", label="$\\ell_i$")
    for i in range(9):
        for j in range(9):
            if i + j == 8:
                w = np.exp(-((i-j)**2)/18)
                ax.add_patch(Rectangle((8.2+0.35*i, 0.6+0.35*j), 0.32, 0.32,
                                       fc=plt.cm.viridis(w), ec="none"))
    ax.text(9.7, 4.0, "spiral spectrum:\nanti-correlated ridge", ha="center", fontsize=8)
    return ax


# ---------------------------------------------------------------------------
# registry + dispatcher
# ---------------------------------------------------------------------------

SCHEMATICS = {
    "three_step": (schematic_three_step, "semiclassical",
                   "Three-step model: tunneling, excursion, recollision"),
    "hhg_beamline": (schematic_hhg_beamline, "experiment/drivers/media",
                     "Generic HHG beamline: driver -> focus -> medium -> XUV detection"),
    "quantum_ensemble": (schematic_quantum_ensemble, "qhhg",
                         "Quantum-driver theory: P(I)-weighted classical ensemble"),
    "squeezed_drivers": (schematic_squeezed_drivers, "drivers/states",
                         "Driver zoo in phase space: coherent, squeezed, BSV"),
    "qed_conditioning": (schematic_qed_conditioning, "qed",
                         "Displacement branches and conditioned optical cat"),
    "homodyne": (schematic_homodyne, "measure",
                 "Balanced homodyne quadrature detection"),
    "hom": (schematic_hom, "measure", "Hong-Ou-Mandel interferometer"),
    "kraken": (schematic_kraken, "measure.tomography",
               "KRAKEN photoelectron density-matrix beamline"),
    "rabbitt": (schematic_rabbitt, "expdesign",
                "RABBITT sideband two-path energy ladder"),
    "plasma_mirror": (schematic_plasma_mirror, "media.plasma",
                      "Relativistic plasma mirror (ROM/CWE)"),
    "plasma_fwm": (schematic_plasma_fwm, "media.plasma",
                   "Plasma four-wave mixing entangled pairs"),
    "pinem": (schematic_pinem, "dynamics",
              "PINEM electron-photon interaction and energy comb"),
    "electron_herald_cat": (schematic_electron_herald_cat, "dynamics",
                            "Free-electron heralded cat generation"),
    "cavity_hhg": (schematic_cavity_hhg, "dynamics",
                   "Cavity-QED-embedded HHG"),
    "nuclear_cavity": (schematic_nuclear_cavity, "xray_qo",
                       "Heeg-Evers thin-film Moessbauer cavity"),
    "fel_spdc": (schematic_fel_spdc, "xray_qo",
                 "FEL undulator + X-ray parametric down-conversion"),
    "sbe_bands": (schematic_sbe_bands, "theory.sbe_quantum",
                  "Two-band solid HHG: inter/intraband channels"),
    "hubbard_chain": (schematic_hubbard_chain, "theory.hubbard_hhg",
                      "Driven Fermi-Hubbard chain with doublon"),
    "sfpg": (schematic_sfpg, "theory.sfpg",
             "Strong-field pair generation energy diagram"),
    "energy_ladder": (schematic_energy_ladder, "dynamics",
                      "Fock-ladder squeeze+number buildup processes"),
    "ghost_imaging": (schematic_ghost_imaging, "applications.imaging",
                      "Ghost imaging with correlated photon pairs"),
    "squeezed_interferometer": (schematic_squeezed_interferometer,
                                "applications.sensing",
                                "Sub-shot-noise phase sensing layout"),
    "phase_matching": (schematic_phase_matching, "propagation",
                       "Macroscopic buildup: coherence zones + absorption"),
    "oam_pairs": (schematic_oam_pairs, "structured_light",
                  "Vortex-pumped OAM-entangled harmonic pairs"),
}


#: the fourteen setup-type names, drawn as setups (:mod:`ultrafastq.viz.schematic_setups`); the ten others are mechanism-type
#: drawings, drawn as computed mechanism views (``viz.schematic_setups.MECHANISM_VIEWS``)
REDRAWN: tuple = ("hhg_beamline", "homodyne", "hom", "kraken", "plasma_mirror", "plasma_fwm", "pinem",
                  "electron_herald_cat", "cavity_hhg", "nuclear_cavity", "fel_spdc", "ghost_imaging",
                  "squeezed_interferometer", "oam_pairs")


def _drawn_as(name: str) -> str:
    from .schematic_setups import MECHANISM_VIEWS
    if name in REDRAWN:
        return "setup"
    if name in MECHANISM_VIEWS:
        return f"view: {' + '.join(MECHANISM_VIEWS[name])}"
    return "drawing"


def list_schematics(verbose: bool = True):
    """Catalog of available schematics: name → (module, description).

    Returns the registry dict; prints a formatted table when ``verbose``, whose column "drawn as" says which names
    are drawn as setups (:data:`REDRAWN`) and which as computed mechanism views (``viz.schematic_setups.MECHANISM_VIEWS``).
    """
    if verbose:                       # columns as wide as their longest entry
        w = max(len(k) for k in SCHEMATICS) + 2
        wm = max(len(mod) for _, mod, _ in SCHEMATICS.values()) + 2
        kinds = {k: _drawn_as(k) for k in SCHEMATICS}
        wk = max(len(v) for v in kinds.values()) + 2
        print(f"{'name':<{w}}{'module':<{wm}}{'drawn as':<{wk}}description")
        print("-" * (w + wm + wk + max(len(desc) for _, _, desc in SCHEMATICS.values())))
        for name, (_, mod, desc) in SCHEMATICS.items():
            print(f"{name:<{w}}{mod:<{wm}}{kinds[name]:<{wk}}{desc}")
    return {k: (mod, desc) for k, (_, mod, desc) in SCHEMATICS.items()}


def show_schematic(name: str, ax: Optional["plt.Axes"] = None) -> "plt.Axes":
    """Draw a named schematic (see :func:`list_schematics` for the catalog).

    The fourteen setup-type names (:data:`REDRAWN`) are drawn as setups of the visual layer
    (:mod:`ultrafastq.viz.schematic_setups`): library objects with their cards' values, the rest grey and marked "not modelled",
    the caption naming the functions that compute the technique. The ten mechanism-type names are drawn as computed
    mechanism views (``viz.schematic_setups.MECHANISM_VIEWS``). The hand-drawn figures are reachable as ``SCHEMATICS[name][0]``.

    Parameters
    ----------
    name : str
        Registry key, e.g. ``"kraken"``, ``"three_step"``, ``"pinem"``.
    ax : matplotlib Axes, optional
        Compose into an existing layout; a new figure is created if omitted.

    Returns
    -------
    matplotlib.axes.Axes
    """
    _require_mpl()
    if name not in SCHEMATICS:
        import difflib

        close = difflib.get_close_matches(name, SCHEMATICS, n=3)
        hint = f"; did you mean {close}?" if close else ""
        raise KeyError(f"unknown schematic {name!r}{hint} "
                       f"(see list_schematics())")
    if name in REDRAWN:                # the setup types are drawn as setups (viz.schematic_setups)
        from .schematic_setups import draw_schematic_setup
        return draw_schematic_setup(name, ax)
    from .schematic_setups import MECHANISM_VIEWS, draw_schematic_mechanism
    if name in MECHANISM_VIEWS:        # the mechanism types are drawn as computed views
        return draw_schematic_mechanism(name, ax)
    fn, _, _ = SCHEMATICS[name]
    return fn(ax=ax)
