# SPDX-License-Identifier: MIT
"""Panels shared by the mechanism views, the result views and the result plots.

Each panel is written once: a Wigner function (``wigner_panel``), a photon-number distribution (``pn_panel``), an
intensity law (``intensity_law_panel``), spectra (``spectrum_panel``), a return-energy map (``return_map_panel``),
Schmidt weights (``schmidt_panel``), a buildup in time (``buildup_panel``), an energy ladder (``ladder_panel``), a
joint spectral amplitude (``jsa_panel``) and a sideband trace (``sideband_trace_panel``). They take computed arrays
and the call that computed them, and return :class:`~ultrafastq.viz.Plot` objects in one visual language: the colour
roles of the light and particles they show (quantum light ``quantum``, the driver ``driver``, harmonics ``harmonic``,
electrons ``electron``), a reference or closed form dashed in ``quiet``, a computed value as a dashed mark with its
value in italic, a signed quantity in the diverging map about zero, a density in the sequential map.

The result views add their own panels: covariance ellipses (``ellipse_panel``: the 1/e contour of each
Gaussian Wigner function, the vacuum's dashed), values with their errors (``value_panel``), diagnostics against
their thresholds (``diagnostic_panel``: each bar in the colour of its status, the threshold marked) and weighted
draws in phase space (``draws_panel``).
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from ..scene import Axis, Label, Mark, Plot, Series

__all__ = ["lab", "mark", "wigner_panel", "pn_panel", "intensity_law_panel", "spectrum_panel", "return_map_panel",
           "phase_ticks", "schmidt_panel", "buildup_panel", "ladder_panel", "jsa_panel", "sideband_trace_panel",
           "curve", "decimate", "ellipse_panel", "ellipse_points", "value_panel", "diagnostic_panel", "draws_panel",
           "rows_height", "STATUS_ROLE", "law_points", "density_matrix_panel", "kraken_panel", "tomogram_panel"]

#: points a curve holds at most (a view decimates, never the renderer, so that a test sees what is drawn)
MAX_POINTS = 600
#: the points of a spectrum drawn at its own sampling (its narrow minima and peaks keep their heights)
SPECTRUM_POINTS = 4000


#: drivers' names as figures print them: an acronym in capitals (``BSVDriver.name`` is ``"bsv"``)
_DRIVER_NAMES = {"bsv": "BSV"}


def driver_name(name: Any) -> str:
    """A driver's ``name`` as a figure prints it: ``"bsv"`` as BSV, any other name as it is."""
    text = str(name)
    return _DRIVER_NAMES.get(text, text)


def lab(text: str, source: str, *, anchor: str = "plot", provenance: str = "computed", value: Any = None,
        unit: Optional[str] = None) -> Label:
    """A label of a series or a mark: computed by ``source`` unless said otherwise."""
    return Label(text=text, value=value, unit=unit, source=source, provenance=provenance,  # type: ignore[arg-type]
                 anchor=anchor, role="param")


def mark(kind: str, at: Sequence[float], text: str, source: str, *, anchor: str = "plot", role: str = "ink",
         style: str = "dashed", value: Any = None, unit: Optional[str] = None) -> Mark:
    """A drawn value with its label (computed by ``source``)."""
    return Mark(kind=kind, at=tuple(float(v) for v in at), label=lab(text, source, anchor=anchor, value=value,  # type: ignore[arg-type]
                                                                     unit=unit), role=role, style=style)  # type: ignore[arg-type]


def decimate(x: np.ndarray, *ys: np.ndarray, n: int = MAX_POINTS) -> tuple[np.ndarray, ...]:
    """A curve thinned to at most about ``n`` points that keeps its extremes: in each bin of points the smallest and the
    largest value of the first ``y``, the first and the last point."""
    x = np.asarray(x)
    if x.size <= n:
        return (x,) + tuple(np.asarray(y) for y in ys)
    ref = np.asarray(ys[0], float) if ys else None
    if ref is None or ref.shape != x.shape:
        step = int(np.ceil(x.size / n))
        idx = np.unique(np.concatenate([np.arange(0, x.size, step), [x.size - 1]]))
        return (x[idx],) + tuple(np.asarray(y)[idx] for y in ys)
    step = int(np.ceil(2.0 * x.size / n))                    # two points kept per bin
    nb = int(np.ceil(x.size / step))
    pad = np.full(nb * step, np.nan)
    pad[:x.size] = np.where(np.isfinite(ref), ref, np.nan)
    bins = pad.reshape(nb, step)
    ok = ~np.all(np.isnan(bins), axis=1)
    base = np.arange(nb) * step
    lo = base[ok] + np.nanargmin(bins[ok], axis=1)
    hi = base[ok] + np.nanargmax(bins[ok], axis=1)
    idx = np.unique(np.concatenate([[0, x.size - 1], lo, hi, base[~ok]]))
    idx = idx[idx < x.size]
    return (x[idx],) + tuple(np.asarray(y)[idx] for y in ys)


def curve(x: Any, y: Any, source: str, *, role: str = "ink", label: Optional[str] = None, style: str = "solid",
          weight: str = "thin", anchor: str = "plot", n: int = MAX_POINTS) -> Series:
    """A line, decimated to at most ``n`` (:data:`MAX_POINTS`) points."""
    xs, ys = decimate(np.asarray(x, float), np.asarray(y, float), n=n)
    return Series("line", {"x": xs, "y": ys}, role, source,
                  label=None if label is None else lab(label, source, anchor=anchor), style=style,  # type: ignore[arg-type]
                  weight=weight)  # type: ignore[arg-type]


def wigner_panel(pid: str, x: Any, p: Any, W: Any, source: str, *, title: Optional[str] = "Wigner function",
                 vacuum: Optional[tuple[Any, str]] = None, marks: Sequence[Mark] = (), colorbar: str = "W(x, p)",
                 span: int = 1, xlabel: str = "x", ylabel: str = "p", reference: str = "vacuum (1/e)") -> Plot:
    """A Wigner function: ``W`` with one row per ``p`` and one column per ``x`` (rows = p, whatever the convention
    of the function that computed it), in the diverging map about zero, x and p to the same scale; ``vacuum`` = (the
    vacuum's W on the same grid, its source) draws the vacuum's 1/e contour dashed (``reference`` names it: another
    state's contour, such as the driver's input state)."""
    W = np.asarray(W, float)
    series = [Series("image", {"x": np.asarray(x, float), "y": np.asarray(p, float), "z": W}, "ink", source,
                     cmap="diverging", norm="symmetric")]
    if vacuum is not None:
        Wv = np.asarray(vacuum[0], float)
        # the 1/e contour of the reference's own peak, drawn only when the grid holds that peak: a grid about a bright
        # state holds the vacuum's far tail alone, whose maximum over e drew a spurious arc
        i, j = np.unravel_index(int(np.argmax(Wv)), Wv.shape)
        if 0 < i < Wv.shape[0] - 1 and 0 < j < Wv.shape[1] - 1:
            series.append(Series("contour", {"x": np.asarray(x, float), "y": np.asarray(p, float), "z": Wv,
                                             "levels": np.array([float(Wv.max()) / np.exp(1.0)])}, "quiet", vacuum[1],
                                 label=lab(reference, vacuum[1], anchor=pid), style="dashed"))
    return Plot(pid, tuple(series), Axis(xlabel), Axis(ylabel), marks=tuple(marks), aspect="equal", title=title,
                colorbar=colorbar, span=span, legend=False)


def pn_panel(pid: str, n: Any, pn: Any, source: str, *, title: Optional[str] = "photon-number distribution",
             role: str = "quantum", label: Optional[str] = None,
             reference: Optional[tuple[Any, Any, str, str]] = None, marks: Sequence[Mark] = (),
             xlabel: str = "photon number n", ylabel: str = "P(n)", log: bool = False, span: int = 1) -> Plot:
    """A number distribution as bars; ``reference`` = (n, P, source, label) a comparison law at the same integers, open
    points."""
    series = [Series("bars", {"x": np.asarray(n, float), "y": np.asarray(pn, float)}, role, source,
                     label=None if label is None else lab(label, source, anchor=pid))]
    if reference is not None:
        rn, rp, rsrc, rlab = reference
        series.append(Series("scatter", {"x": np.asarray(rn, float), "y": np.asarray(rp, float)}, "quiet", rsrc,
                             label=lab(rlab, rsrc, anchor=pid), style="dashed"))
    return Plot(pid, tuple(series), Axis(xlabel), Axis(ylabel, scale="log" if log else "linear"), marks=tuple(marks),
                title=title, span=span)


def law_points(x: Any, y: Any) -> tuple[np.ndarray, np.ndarray]:
    """An intensity law's points as drawn: from its first point above zero when it diverges at I = 0 (a gamma law of
    shape below one, tabulated with P(0) = 0 by ``states.intensity_distribution``)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size > 2 and x[0] == 0.0 and y[0] == 0.0 and y[1] > y[2] > 0.0:
        return x[1:], y[1:]
    return x, y


def intensity_law_panel(pid: str, curves: Sequence[tuple[Any, Any, str, str, str, str]], *,
                        title: Optional[str] = "intensity law", xlabel: str = "I/⟨I⟩", ylabel: str = "P(I/⟨I⟩)",
                        marks: Sequence[Mark] = (), log: bool = False, xmax: Optional[float] = None,
                        span: int = 1) -> Plot:
    """Intensity laws on one axis: ``curves`` = (x, P, source, label, role, style) each. A law that diverges at I = 0 (a
    gamma law of shape below one), whose tabulation sets P(0) = 0, is drawn from its first point above zero."""
    series = tuple(curve(*law_points(x, y), src, role=role, label=lb, style=st, anchor=pid)
                   for x, y, src, lb, role, st in curves)
    xlim = (0.0, float(xmax)) if xmax is not None else None
    return Plot(pid, series, Axis(xlabel, limits=xlim), Axis(ylabel, scale="log" if log else "linear"),
                marks=tuple(marks), title=title, span=span)


def spectrum_panel(pid: str, curves: Sequence[tuple[Any, Any, str, str, str, str, str]], *,
                   title: Optional[str] = "spectra", xlabel: str = "harmonic order",
                   ylabel: str = "intensity (arb. u.)", log: bool = True, marks: Sequence[Mark] = (),
                   xlim: Optional[tuple[float, float]] = None, ylim: Optional[tuple[float, float]] = None,
                   span: int = 1) -> Plot:
    """Spectra: ``curves`` = (x, y, source, label, role, style, weight) each; log intensity by default. A spectrum is
    drawn at its own sampling up to :data:`SPECTRUM_POINTS` points."""
    series = []
    for x, y, src, lb, role, st, wt in curves:
        xs, ys = decimate(np.asarray(x, float), np.asarray(y, float), n=SPECTRUM_POINTS)
        series.append(Series("line", {"x": xs, "y": ys}, role, src, label=None if not lb else lab(lb, src, anchor=pid),
                             style=st, weight=wt))  # type: ignore[arg-type]
    return Plot(pid, tuple(series), Axis(xlabel, limits=xlim), Axis(ylabel, scale="log" if log else "linear",
                                                                    limits=ylim),
                marks=tuple(marks), title=title, span=span)


def return_map_panel(pid: str, phase: Any, energy: Any, source: str, *, cutoff: Optional[tuple[float, str]] = None,
                     title: Optional[str] = "return energy against birth phase", xlabel: str = "birth phase ωt₀ (rad)",
                     ylabel: str = "E_ret / U_p", role: str = "electron", span: int = 1,
                     cutoff_text: Optional[str] = None) -> Plot:
    """Return energies against birth phase (points); ``cutoff`` = (value, source) a reference, quiet and dashed,
    labelled ``cutoff_text`` (by default the value with its unit, U_p, when the axis is in U_p). The phase axis is
    ticked at multiples of π/8 over the returning phases."""
    phase, energy = np.asarray(phase, float), np.asarray(energy, float)
    series = (Series("scatter", {"x": phase, "y": energy}, role, source),)
    marks: tuple[Mark, ...] = ()
    if cutoff is not None:
        unit = " U_p" if ("U_p" in ylabel or "Up" in ylabel) else ""
        text = cutoff_text or f"cutoff {cutoff[0]:.3g}{unit}"
        marks = (mark("hline", (cutoff[0],), text, cutoff[1], anchor=pid, role="quiet", style="dashed"),)
    return Plot(pid, series, Axis(xlabel, ticks=phase_ticks(phase[np.isfinite(energy)])), Axis(ylabel), marks=marks,
                title=title, span=span)


_PI_EIGHTHS = ("0", "π/8", "π/4", "3π/8", "π/2", "5π/8", "3π/4", "7π/8", "π", "9π/8", "5π/4", "11π/8", "3π/2",
               "13π/8", "7π/4", "15π/8", "2π")


def phase_ticks(phase: Any) -> tuple[tuple[float, str], ...]:
    """Named ticks at the multiples of π/8 that span the phases given (in radians, within 0 to 2π); none for phases
    outside that range or for fewer than two."""
    p = np.asarray(phase, float)
    p = p[np.isfinite(p)]
    if p.size < 2 or p.min() < -1e-9 or p.max() > 2.0 * np.pi + 1e-9:
        return ()
    lo = int(np.floor(p.min() / (np.pi / 8) + 1e-9))
    hi = int(np.ceil(p.max() / (np.pi / 8) - 1e-9))
    step = 1 if hi - lo <= 8 else 2
    return tuple((k * np.pi / 8, _PI_EIGHTHS[k]) for k in range(lo, hi + 1, step))


def schmidt_panel(pid: str, weights: Any, source: str, *, K: Optional[tuple[float, str]] = None,
                  title: Optional[str] = "Schmidt weights", label: Optional[str] = None,
                  reference: Optional[tuple[Any, Any, str, str]] = None, log: bool = False, role: str = "quantum",
                  span: int = 1) -> Plot:
    """Schmidt weights λ_k against k (bars, k from 0); ``K`` = (value, source) printed as a mark; ``reference`` = (k,
    λ, source, label) a comparison law at the same mode numbers, open points."""
    w = np.asarray(weights, float)
    k = np.arange(w.size, dtype=float)
    series = [Series("bars", {"x": k, "y": w}, role, source,
                     label=None if label is None else lab(label, source, anchor=pid))]
    if reference is not None:
        rk, rw, rsrc, rlab = reference
        series.append(Series("scatter", {"x": np.asarray(rk, float), "y": np.asarray(rw, float)}, "quiet", rsrc,
                             label=lab(rlab, rsrc, anchor=pid), style="dashed"))
    marks: tuple[Mark, ...] = ()
    if K is not None:
        marks = (mark("text", (0.45 * max(w.size - 1, 1), 0.85 * float(w.max()) if w.size else 1.0),
                      f"K = {K[0]:.4g}", K[1], anchor=pid),)
    ticks = tuple((float(i), str(i)) for i in range(w.size)) if 0 < w.size <= 16 else ()   # k is an integer
    return Plot(pid, tuple(series), Axis("mode number k", ticks=ticks), Axis("λ_k", scale="log" if log else "linear"),
                marks=marks, title=title, span=span)


def buildup_panel(pid: str, t: Any, curves: Sequence[tuple[Any, str, str, str, str]], *,
                  title: Optional[str] = "buildup", xlabel: str = "time", ylabel: str = "",
                  log: bool = False, marks: Sequence[Mark] = (), span: int = 1) -> Plot:
    """Quantities against time: ``curves`` = (y, source, label, role, style) each, on the times ``t``."""
    series = tuple(curve(t, y, src, role=role, label=lb, style=st, anchor=pid) for y, src, lb, role, st in curves)
    return Plot(pid, series, Axis(xlabel), Axis(ylabel, scale="log" if log else "linear"), marks=tuple(marks),
                title=title, span=span)


def ladder_panel(pid: str, k: Any, P: Any, source: str, *, title: Optional[str] = "energy ladder",
                 xlabel: str = "energy (ħω)", ylabel: str = "probability", role: str = "electron",
                 reference: Optional[tuple[Any, Any, str, str]] = None, span: int = 1) -> Plot:
    """An energy ladder: probabilities of the steps ``k`` (bars); ``reference`` open points."""
    return pn_panel(pid, k, P, source, title=title, role=role, reference=reference, xlabel=xlabel, ylabel=ylabel,
                    span=span)


def ridge_lines(x: Any, y: Any, source: str, ws: Any, wi: Any, z: Any, frac: float, *, label: Optional[str] = None,
                anchor: str = "plot") -> list[Series]:
    """A line over an image, broken where the image along it exceeds ``frac`` of its largest value (the line does not
    stripe the data), drawn dashed in ink on a paper halo (a wider paper line beneath). A line given by a few vertices
    is resampled along its length first, so that it can break; one that the data lie along over (nearly) all of its
    length is drawn whole, since broken it would vanish (a flat plateau along an energy-conservation line)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ws, wi, z = np.asarray(ws, float), np.asarray(wi, float), np.asarray(z, float)
    if x.size < 64:
        t = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])
        if t[-1] > 0:
            tt = np.linspace(0.0, float(t[-1]), 400)
            x, y = np.interp(tt, t, x), np.interp(tt, t, y)
    ix = np.clip(np.searchsorted(ws, x), 0, ws.size - 1)
    iy = np.clip(np.searchsorted(wi, y), 0, wi.size - 1)
    inside = (x >= ws.min()) & (x <= ws.max()) & (y >= wi.min()) & (y <= wi.max())
    hot = inside & (z[iy, ix] > frac * float(np.max(z) or 1.0))
    if inside.any() and float(np.mean(hot[inside])) > 0.95:
        hot = np.zeros_like(hot)
    yy = np.where(hot | ~inside, np.nan, y)
    return [Series("line", {"x": x, "y": yy}, "paper", source, style="solid", weight="thin"),
            Series("line", {"x": x, "y": yy}, "ink", source, label=None if label is None else lab(label, source,
                                                                                                  anchor=anchor),
                   style="dashed", weight="fine")]


def jsa_panel(pid: str, ws: Any, wi: Any, z: Any, source: str, *, title: Optional[str] = "joint spectral amplitude",
              ridge: Optional[tuple[Any, Any, str]] = None, xlabel: str = "ω_s", ylabel: str = "ω_i",
              colorbar: Optional[str] = "|F(ω_s, ω_i)|", span: int = 1, ridge_label: str = "energy ridge") -> Plot:
    """|F| of a joint spectral amplitude (rows = ω_i) in the sequential map; ``ridge`` = (x, y, source) dashed in ink
    on a paper halo (readable on either end of the map in every theme), drawn only outside the JSA's support (where
    |F| along it is below a tenth of the largest), so that the JSA's core stays unstriped."""
    zz = np.abs(np.asarray(z))
    series = [Series("image", {"x": np.asarray(ws, float), "y": np.asarray(wi, float), "z": zz}, "ink", source,
                     cmap="sequential")]
    if ridge is not None:
        series += ridge_lines(ridge[0], ridge[1], ridge[2], ws, wi, zz, 0.1, label=ridge_label, anchor=pid)
    return Plot(pid, tuple(series), Axis(xlabel), Axis(ylabel), aspect="equal", title=title, colorbar=colorbar,
                span=span, legend=False)


def sideband_trace_panel(pid: str, delays: Any, signal: Any, source: str, *,
                         title: Optional[str] = "sideband against delay", xlabel: str = "delay τ (fs)",
                         ylabel: str = "sideband signal", role: str = "electron",
                         reference: Optional[tuple[Any, Any, str, str]] = None, marks: Sequence[Mark] = (),
                         span: int = 1) -> Plot:
    """A sideband's signal against delay, in the electrons' colour (a photoelectron yield, in the mechanism view,
    the result view and the plot alike); ``reference`` dashed."""
    series = [curve(delays, signal, source, role=role, anchor=pid)]
    if reference is not None:
        series.append(curve(reference[0], reference[1], reference[2], role="quiet", label=reference[3],
                            style="dashed", anchor=pid))
    return Plot(pid, tuple(series), Axis(xlabel), Axis(ylabel), marks=tuple(marks), title=title, span=span)


# ---------------------------------------------------------------------------------------------------------------------
# the panels of the result views
# ---------------------------------------------------------------------------------------------------------------------

#: the colour role of a status: a bar of a diagnostic is drawn in its status's colour (its badge's)
STATUS_ROLE = {"inside": "good", "edge": "warning", "outside": "critical", "unknown": "quiet"}


def ellipse_points(mean: Any, cov: Any, n: int = 181) -> tuple[np.ndarray, np.ndarray]:
    """The 1/e contour of the Wigner function of a Gaussian of mean ``mean`` and covariance ``cov`` (2 × 2, vacuum
    variance ½): (r − μ)ᵀ V⁻¹ (r − μ) = 2, an ellipse whose semi-axes are √(2λ) for the eigenvalues λ of V (the
    vacuum's is the unit circle)."""
    V = np.asarray(cov, float).reshape(2, 2)
    V = 0.5 * (V + V.T)
    lam, U = np.linalg.eigh(V)
    t = np.linspace(0.0, 2.0 * np.pi, int(n))
    circ = np.vstack([np.cos(t), np.sin(t)])
    pts = U @ (np.sqrt(2.0 * np.clip(lam, 0.0, None))[:, None] * circ)
    mu = np.asarray(mean, float).reshape(2)
    return pts[0] + mu[0], pts[1] + mu[1]


def ellipse_panel(pid: str, ellipses: Sequence[tuple[Any, Any, str, Optional[str], str, str]], *,
                  title: Optional[str] = "covariance ellipses", vacuum: bool = True, xlabel: str = "x",
                  ylabel: str = "p", marks: Sequence[Mark] = (), span: int = 1) -> Plot:
    """Gaussian states as the 1/e contours of their Wigner functions: ``ellipses`` = (mean, covariance, source,
    label, role, style) each, x and p to the same scale; ``vacuum`` draws the vacuum's contour (the unit circle)
    dashed in ``quiet``."""
    series = []
    for mean, cov, src, lb, role, st in ellipses:
        x, y = ellipse_points(mean, cov)
        series.append(Series("line", {"x": x, "y": y}, role, src, label=None if lb is None else lab(lb, src, anchor=pid),
                             style=st))  # type: ignore[arg-type]
    if vacuum:
        x, y = ellipse_points((0.0, 0.0), 0.5 * np.eye(2))
        series.append(Series("line", {"x": x, "y": y}, "quiet", "closed form: vacuum covariance ½·1",
                             label=lab("vacuum", "closed form: vacuum covariance ½·1", anchor=pid), style="dashed",
                             weight="fine"))
    named = sum(1 for e in ellipses if e[3] is not None)
    ylim, xlim = None, None
    if named > 1:                                          # room above the contours for the legend (x and p to one
        xs = np.concatenate([np.asarray(s_.data["x"], float) for s_ in series])     # scale: the contours fill the
        ys = np.concatenate([np.asarray(s_.data["y"], float) for s_ in series])     # box, and a corner covered them)
        span_ = max(float(np.ptp(xs)), float(np.ptp(ys)), 1e-12)
        n_entries = named + int(vacuum)
        ylim = (float(ys.min()) - 0.06 * span_, float(ys.max()) + 0.06 * span_ + 0.13 * n_entries * span_)
        # a tall ellipse makes a narrow box, whose legend wraps over the contours: x is widened to 0.8 of the y range
        if float(np.ptp(xs)) < 0.8 * (ylim[1] - ylim[0]):
            cx, half = 0.5 * (float(xs.min()) + float(xs.max())), 0.4 * (ylim[1] - ylim[0])
            xlim = (cx - half, cx + half)
    return Plot(pid, tuple(series), Axis(xlabel, limits=xlim), Axis(ylabel, limits=ylim), marks=tuple(marks),
                aspect="equal", title=title, span=span, legend=named > 1)


def value_panel(pid: str, items: Sequence[tuple[str, float, Optional[float], Optional[float], str, str]], *,
                title: Optional[str] = "value", xlabel: str = "value", log: bool = False,
                marks: Sequence[Mark] = (), span: int = 1) -> Plot:
    """Values with their errors, one row each: ``items`` = (name, value, low, high, source, role), the error bar
    from low to high (``None``: no bar); the rows' names as the y ticks, the first row at the top; ``marks`` (a
    closed form, a truth) as dashed lines."""
    series: list[Series] = []
    ticks = []
    n = len(items)
    for i, (name, value, lo, hi, src, role) in enumerate(items):
        y = float(n - 1 - i)
        ticks.append((y, name))
        if lo is not None and hi is not None:
            series.append(Series("segments", {"x0": np.array([float(lo)]), "y0": np.array([y]),
                                              "x1": np.array([float(hi)]), "y1": np.array([y])}, role, src,
                                 weight="thin"))
        series.append(Series("scatter", {"x": np.array([float(value)]), "y": np.array([y])}, role, src))
    pad = 0.6
    return Plot(pid, tuple(series), Axis(xlabel, scale="log" if log else "linear"),
                Axis("", limits=(-pad, n - 1 + pad), ticks=tuple(ticks)), marks=tuple(marks), title=title, span=span,
                legend=False, height=rows_height(n))


def rows_height(n: int) -> float:
    """The height (inches, at the notebook theme) of a panel of ``n`` rows of values."""
    return 0.30 + 0.30 * max(int(n), 1)


def diagnostic_panel(pid: str, rows: Sequence[tuple[str, float, Optional[float], str, str]], *,
                     title: Optional[str] = "diagnostics", xlabel: str = "value", log: Optional[bool] = None,
                     span: int = 1) -> Plot:
    """Diagnostics against their thresholds, one row each: ``rows`` = (name, value, threshold, status, source); each
    value in the colour of its status (good, warning, critical, quiet for unknown), the threshold a short ink tick; a
    log axis when the values span more than two decades (``log`` forces it). On a linear axis a value is a bar from
    zero; on a log axis, which has no zero, it is a point, and a zero is printed at the axis' left end without a point."""
    vals = [abs(float(v)) for _, v, _, _, _ in rows] + [abs(float(t)) for _, _, t, _, _ in rows if t is not None]
    pos = [v for v in vals if v > 0 and np.isfinite(v)]
    if log is None:
        log = bool(pos) and max(pos) / max(min(pos), 1e-300) > 100.0
    if log and not pos:
        log = False
    base = (min(pos) / 10.0) if log else 0.0
    n = len(rows)
    series: list[Series] = []
    marks: list[Mark] = []
    ticks = []
    for i, (name, value, thr, status, src) in enumerate(rows):
        y = float(n - 1 - i)
        ticks.append((y, name))
        raw = float(value)
        v = abs(raw) if log else raw
        zero = False
        if log:
            if v > 0:
                series.append(Series("scatter", {"x": np.array([v]), "y": np.array([y])},
                                     STATUS_ROLE.get(status, "quiet"), src))
            else:
                # a zero on a log axis: an arrow off the axis' left end, its value printed
                v, zero = base, True
                marks.append(mark("arrow", (base * 8.0, y, base * 1.02, y), "", src, anchor=pid,
                                  role=STATUS_ROLE.get(status, "quiet")))
        else:
            series.append(Series("segments", {"x0": np.array([0.0]), "y0": np.array([y]), "x1": np.array([v]),
                                              "y1": np.array([y])}, STATUS_ROLE.get(status, "quiet"), src,
                                 weight="beam"))
        if thr is not None:
            t = abs(float(thr)) if log else float(thr)
            series.append(Series("segments", {"x0": np.array([t]), "y0": np.array([y - 0.32]), "x1": np.array([t]),
                                              "y1": np.array([y + 0.32])}, "ink", src, weight="thin"))
        marks.append(mark("text", (v, y + 0.48), _short(raw) + (", off the log axis" if zero else ""), src,
                          anchor=pid, value=raw))                                          # above the tick
    # room on the right for the largest value's label, which ran across the frame
    top = max(pos) if pos else 1.0
    xlim = (base, top * 12.0) if log else (min(0.0, min((float(r[1]) for r in rows), default=0.0)),
                                           1.25 * max(top, 1e-300))
    return Plot(pid, tuple(series), Axis(xlabel, scale="log" if log else "linear", limits=xlim),
                Axis("", limits=(-0.7, n - 0.2), ticks=tuple(ticks)), marks=tuple(marks), title=title, span=span,
                legend=False, height=rows_height(n))


def _short(v: float) -> str:
    """A value as printed beside its bar."""
    if v == 0 or not np.isfinite(v):
        return f"{v:g}"
    return f"{v:.3g}" if 1e-3 <= abs(v) < 1e4 else f"{v:.2e}".replace("e-0", "e-").replace("e+0", "e")


def draws_panel(pid: str, x: Any, y: Any, weights: Any, source: str, *, title: Optional[str] = "draws",
                xlabel: str = "Re α", ylabel: str = "Im α", colorbar: str = "weight", span: int = 1,
                aspect: str = "auto") -> Plot:
    """Weighted draws in a plane, each coloured by its weight in the sequential map (``aspect="equal"`` draws x and
    y to the same scale; a squeezed state's draws lie along a line, which an equal scale would flatten)."""
    s = Series("scatter", {"x": np.asarray(x, float), "y": np.asarray(y, float), "c": np.asarray(weights, float)},
               "ink", source, cmap="sequential")
    return Plot(pid, (s,), Axis(xlabel), Axis(ylabel), aspect=aspect, title=title, colorbar=colorbar,  # type: ignore[arg-type]
                span=span, legend=False)


def density_matrix_panel(pid: str, energies: Any, rho: Any, source: str, *,
                         title: Optional[str] = "density matrix", colorbar: str = "|ρ(ε, ε′)|", xlabel: str = "ε′",
                         ylabel: str = "ε", span: int = 1) -> Plot:
    """|ρ| of a density matrix on an energy grid, in the sequential map, both axes to the same scale."""
    e = np.asarray(energies, float)
    z = np.abs(np.asarray(rho))
    s = Series("image", {"x": e, "y": e, "z": z}, "ink", source, cmap="sequential")
    return Plot(pid, (s,), Axis(xlabel), Axis(ylabel), aspect="equal", title=title, colorbar=colorbar, span=span,
                legend=False)


def kraken_panel(pid: str, delays: Any, energies: Any, S: Any, source: str, *,
                 title: Optional[str] = "KRAKEN trace", colorbar: str = "sideband signal",
                 xlabel: str = "pump–probe delay", ylabel: str = "energy ε", span: int = 1) -> Plot:
    """A KRAKEN sideband signal S(ε, τ) (rows = ε, one column per delay; non-negative) in the sequential map."""
    Sz = np.asarray(S, float)
    s = Series("image", {"x": np.asarray(delays, float), "y": np.asarray(energies, float)[:Sz.shape[0]], "z": Sz},
               "ink", source, cmap="sequential")
    return Plot(pid, (s,), Axis(xlabel), Axis(ylabel), title=title, colorbar=colorbar, span=span, legend=False)


def tomogram_panel(pid: str, phases: Any, x: Any, M: Any, source: str, *,
                   title: Optional[str] = "homodyne tomogram", colorbar: str = "P(x_θ)",
                   xlabel: str = "LO phase θ (rad)", ylabel: str = "x_θ", span: int = 1) -> Plot:
    """A homodyne tomogram P(x_θ) (rows = x_θ, one column per phase θ) in the sequential map."""
    s = Series("image", {"x": np.asarray(phases, float), "y": np.asarray(x, float), "z": np.asarray(M, float)},
               "ink", source, cmap="sequential")
    return Plot(pid, (s,), Axis(xlabel), Axis(ylabel), title=title, colorbar=colorbar, span=span, legend=False)
