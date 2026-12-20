# SPDX-License-Identifier: MIT
"""The views of the eighteen result and report classes: driver draws and estimates, unfolding, Gaussian mixtures and
channel chains, response batches, validity reports and route results, observables, open-system results and reports,
hybrid diagnostics, mode compatibility, inference objects and detector models.

Each view draws what the object holds, read field by field. Where a planned drawing needs more than the object keeps,
the view takes it as an option and says so: the Schmidt weights of a hybrid state (``state=``), the two mode specs of
a compatibility report (``specs=``), the data an amortized posterior is applied to (``data=``, ``truth=``), the POVM
of a detector model (``povm=``), the poles' data (``x=``, ``y=``)."""

from __future__ import annotations

import math
import re
from dataclasses import replace
from typing import Any, Optional, Sequence

import numpy as np

from ..mechanisms.panels import (
    SPECTRUM_POINTS,
    buildup_panel,
    decimate,
    diagnostic_panel,
    draws_panel,
    ellipse_panel,
    ellipse_points,
    lab,
    mark,
    pn_panel,
    schmidt_panel,
    spectrum_panel,
    value_panel,
)
from ..scene import Axis, Card, Edge, Graph, Label, Node, Plot, Series
from .common import ResultParts, computed, fmt, param

__all__ = ["drive_samples", "drive_estimate", "unfolding", "mixture_moments", "propagation_result", "response_batch",
           "validity_report", "route_result", "observable_result", "markov_report", "open_result", "few_mode_fit",
           "mqed_report", "hybrid_diagnostics", "compatibility", "amortized_gaussian", "inverse_problem",
           "detector_model", "statement_card", "outcome_names", "REPRESENTATION_NAMES", "TAIL_TOLERANCE"]


def statement_card(cid: str, title: str, lines: Sequence[tuple[str, str]], kind: str = "statement") -> Card:
    """A card of statements: (text, source) lines, stated by the object (a report's reasons, its note)."""
    return Card(kind=kind, title=title, id=cid,  # type: ignore[arg-type]
                lines=tuple(Label(text=t, value=None, unit=None, source=s, provenance="stated", anchor=cid, role="note")
                            for t, s in lines))


def _real(v: Any) -> float:
    c = complex(np.asarray(v).reshape(-1)[0]) if np.size(v) else complex("nan")
    return float(c.real)


def _scalar(v: Any) -> Optional[complex]:
    a = np.asarray(getattr(v, "value", v))
    if a.size != 1:
        return None
    return complex(a.reshape(-1)[0])


# ---------------------------------------------------------------------------------------------------------------------
# drivers
# ---------------------------------------------------------------------------------------------------------------------

_SUPERSCRIPT = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")
#: the weighted mean of |α|² over draws of each ordering, in terms of the mean photon number n̄
_ORDER_MEAN = {"symmetric": "n̄ + ½", "antinormal": "n̄ + 1", "normal": "n̄"}
#: the representations draws are made in, as printed
_DRAW_NAMES = {"wigner": "Wigner", "husimi": "Husimi", "P": "P", "positive-p": "positive P",
               "temporal-mode": "temporal-mode"}
_ORDERED = {"normal": "normally ordered", "antinormal": "antinormally ordered", "symmetric": "symmetrically ordered"}


#: the most draws a drive_samples view draws
DRAWS_SHOWN = 3000


def drive_samples(samples: Any, *, mode: int = 0, bins: int = 40, quantile: float = 0.999) -> ResultParts:
    """A driver's weighted draws: the amplitudes of mode ``mode`` in phase space, coloured by weight, with the 1/e
    contour of their weighted covariance dashed (the axes take the draws' own scales, so the contour's widths are
    printed with their ratio); and the weighted density of the intensities up to the ``quantile`` of the weight (the
    far nodes of a quadrature carry weights down to 10⁻²⁰ and would stretch the axis: the weight beyond is printed),
    with the weighted mean, which is the moment of the draws' ordering (n̄ + ½ for Wigner draws)."""
    pts = np.asarray(samples.points)
    a = pts[:, mode] if pts.ndim == 2 else pts
    w = np.asarray(samples.weights, float)
    wn = w / w.sum() if w.sum() > 0 else w
    inten = np.real(np.asarray(samples.intensities))          # a positive-P draw's α β is complex: its real part
    rep = str(samples.representation)
    order = str(samples.ordering)
    # a positive-P draw is a pair (α, β): its quadratures x = (α + β)/2 and y = (α − β)/2i, x real and y purely
    # imaginary for a squeezed vacuum in the minimal gauge
    conj = getattr(samples, "conjugate", None)
    if rep == "positive-p" and conj is not None:
        b = np.asarray(conj)
        b = b[:, mode] if b.ndim == 2 else b
        qx, qy = 0.5 * (a + b), (a - b) / 2j
        xs, ys = np.real(qx), np.imag(qy)
        xlabel, ylabel, what = "x = (α + β)/2", "Im y, y = (α − β)/2i", "positive-P quadratures"
    else:
        xs, ys = np.real(a), np.imag(a)
        xlabel, ylabel, what = "Re α", "Im α", f"α ({_DRAW_NAMES.get(rep, rep)})"
    # at most DRAWS_SHOWN draws are drawn, evenly through the sample (the statistics use them all); draws of equal
    # weight take one colour, without a weight bar that would say nothing
    shown = np.unique(np.linspace(0, a.size - 1, min(a.size, DRAWS_SHOWN)).astype(int)) if a.size else np.arange(0)
    title = f"draws of {what}" + (f", {shown.size} of {a.size} drawn" if shown.size < a.size else "")
    equal = bool(w.size) and float(np.ptp(w)) <= 1e-12 * max(float(np.max(np.abs(w))), 1e-300)
    real = bool(xs.size) and float(np.max(np.abs(ys))) <= 1e-12 * max(float(np.max(np.abs(xs))), 1e-300)
    if real:                     # real amplitudes (degenerate temporal-mode draws): each draw's weight at its value,
        # which shows the design
        p1 = Plot("draws", (Series("scatter", {"x": xs[shown].astype(float), "y": w[shown].astype(float)}, "quantum",
                                   f"drivers.sample_drive ({rep}, {samples.method})"),),
                  Axis("α (real draws)"), Axis("weight", limits=(0.0, 1.15 * float(np.max(w)))),
                  title=f"draws of {what}: real, with their weights" + (f" ({shown.size} of {a.size})"
                                                                         if shown.size < a.size else ""), legend=False)
    elif equal:
        p1 = Plot("draws", (Series("scatter", {"x": xs[shown].astype(float), "y": ys[shown].astype(float)}, "quantum",
                                   f"drivers.sample_drive ({rep}, {samples.method})"),),
                  Axis(xlabel), Axis(ylabel), title=title, legend=False)
    else:
        p1 = draws_panel("draws", xs[shown], ys[shown], w[shown], f"drivers.sample_drive ({rep}, {samples.method})",
                         title=title, xlabel=xlabel, ylabel=ylabel)
    xr, xi = np.asarray(xs, float), np.asarray(ys, float)
    mu = (float(np.sum(wn * xr)), float(np.sum(wn * xi)))
    cxy = float(np.sum(wn * (xr - mu[0]) * (xi - mu[1])))
    C = np.array([[float(np.sum(wn * (xr - mu[0]) ** 2)), cxy], [cxy, float(np.sum(wn * (xi - mu[1]) ** 2))]])
    widths = np.sqrt(np.clip(np.linalg.eigvalsh(C), 0.0, None))
    csrc = "DriveSamples.points and .weights (the weighted covariance)"
    if not real:
        ex, ey = ellipse_points(mu, C)
        # headroom above the draws and the ellipse for the legend
        yy = np.concatenate([xi, np.asarray(ey, float)])
        y_lo, y_hi = float(np.min(yy)), float(np.max(yy))
        pad = 0.08 * max(y_hi - y_lo, 1e-12)
        p1 = replace(p1, series=p1.series + (Series("line", {"x": ex, "y": ey}, "ink", csrc,
                                                     label=lab("1/e of the weighted covariance", csrc, anchor="draws"),
                                                     style="dashed", weight="thin"),), legend=True,
                     y=replace(p1.y, limits=(y_lo - pad, y_hi + 0.45 * (y_hi - y_lo) + pad)))
    srt = np.argsort(inten)
    k = min(int(np.searchsorted(np.cumsum(wn[srt]), float(quantile))), max(inten.size - 1, 0))
    x_hi = float(inten[srt][k]) if inten.size else 1.0
    if not x_hi > 0:
        x_hi = float(np.max(inten)) if inten.size and float(np.max(inten)) > 0 else 1.0
    x_lo = min(0.0, float(np.min(inten))) if inten.size else 0.0
    beyond = float(np.sum(wn[inten > x_hi]))
    hist, edges = np.histogram(inten, bins=int(bins), range=(x_lo, x_hi), weights=wn)
    dens = hist / np.diff(edges)
    mean_i = float(np.sum(wn * inten))
    src = "numpy.histogram of DriveSamples.intensities (weighted)"
    bars = Series("bars", {"x": 0.5 * (edges[1:] + edges[:-1]), "y": dens, "width": np.diff(edges) * 0.9}, "driver",
                  src, label=lab("weighted draws", src, anchor="intensities"))
    meaning = _ORDER_MEAN.get(order)
    # a positive-P draw's intensity is Re βα, the normally ordered estimator, which is negative for some draws
    sym, wsym = (("Re βα", "Σwᵢ Re βᵢαᵢ") if rep == "positive-p" and conj is not None else ("|α|²", "Σwᵢ|αᵢ|²"))
    mtext = f"{wsym} = {fmt(mean_i)}" + (f" ({order} order: {meaning})" if meaning else "")
    p2 = Plot("intensities", (bars,), Axis(f"intensity {sym}" + (" (normally ordered)" if sym == "Re βα" else "")),
              Axis("density"),
              title=f"intensity of the draws ({fmt(100.0 * float(quantile), 4)} % of the weight)",
              marks=(mark("vline", (mean_i,), mtext, "DriveSamples.weights, .intensities", anchor="intensities",
                          role="ink", value=mean_i),), legend=False)
    ratio = float(widths[1] / widths[0]) if widths[0] > 0 else float("inf")
    params = [param(f"draws = {samples.n}", int(samples.n), "DriveSamples.points", provenance="stated"),
              param(f"representation = {_DRAW_NAMES.get(rep, rep)}", rep, "DriveSamples.representation",
                    provenance="stated"),
              param(f"method = {samples.method}", str(samples.method), "DriveSamples.method", provenance="stated"),
              param(f"ordering = {order}", order, "DriveSamples.meta", provenance="stated"),
              computed(f"Σwᵢ = {fmt(float(w.sum()), 12)}", float(w.sum()), "DriveSamples.weights"),
              computed(f"effective sample size = {fmt(float(samples.ess))}", float(samples.ess), "DriveSamples.ess"),
              (computed(f"width of the draws σ = {fmt(float(widths[1]), 4)}", float(widths[1]), csrc) if real else
               computed(f"widths of the draws σ = {fmt(float(widths[1]), 4)} and {fmt(float(widths[0]), 4)}"
                        + (f" (ratio {fmt(ratio, 3)}: the axes are not to one scale)" if ratio > 2 else ""),
                        ratio, csrc)),
              computed(f"weight beyond {sym} = {fmt(x_hi, 3)}: {fmt(beyond, 2)} (not drawn)", beyond,
                       "DriveSamples.weights")]
    desc = (f"{samples.n} weighted draws of a driver ({samples.meta.get('label', 'driver')}) in the "
            f"{_DRAW_NAMES.get(rep, rep)} representation by {samples.method}: the amplitudes in phase space and the "
            f"intensity density, weighted mean {fmt(mean_i)}" + (f" ({meaning})." if meaning else "."))
    return ResultParts((p1, p2), desc, title="a driver's draws", parameters=tuple(params))


def _moment_name(moment: Any) -> str:
    """A normally ordered moment as printed: ⟨a†a⟩, ⟨a†²a²⟩ (``p`` creation, ``q`` annihilation operators)."""
    p, q = moment.get("p"), moment.get("q")
    if isinstance(p, int) and isinstance(q, int):
        def power(op: str, k: int) -> str:
            return "" if k == 0 else op + ("" if k == 1 else str(k).translate(_SUPERSCRIPT))
        return f"⟨{(power('a†', p) + power('a', q)) or '1'}⟩"
    return f"⟨a†^{p} a^{q}⟩"


def drive_estimate(est: Any, *, reference: Optional[float] = None, reference_label: str = "reference") -> ResultParts:
    """An estimate: its value, named by the moment it estimates (⟨a†a⟩) when the estimate records it, with the
    standard error (a bar of ± one standard error; a deterministic quadrature gives none, and the title says so), the
    effective sample size printed, and the ordering of the draws told apart from that of the moment; ``reference`` (a
    closed form the caller knows) dashed."""
    v = np.asarray(est.value)
    se = np.asarray(est.standard_error)
    moment = dict(est.meta.get("moment") or {})
    base = _moment_name(moment) if moment else "estimate"
    vals = v.reshape(-1)[:8]
    ses = np.broadcast_to(se, v.shape).reshape(-1)[:8] if se.size else np.full(vals.shape, np.nan)
    rows = []
    for i, (x, s_) in enumerate(zip(vals, ses)):
        name = base if vals.size == 1 else f"{base}[{i}]"
        xr = float(np.real(x))
        lo, hi = (xr - float(s_), xr + float(s_)) if np.isfinite(s_) else (None, None)
        rows.append((name, xr, lo, hi, "DriveEstimate.value", "ink"))
        if abs(complex(x).imag) > 1e-12 * max(abs(complex(x)), 1.0):
            rows.append((f"{name} (imag)", float(np.imag(x)), None, None, "DriveEstimate.value", "quiet"))
    has_se = bool(np.any(np.isfinite(ses)))
    design = str(est.meta.get("design", ""))
    title = ("estimate ± standard error" if has_se else
             "estimate (no standard error: a deterministic quadrature)" if design == "quadrature" else
             "estimate (no standard error)")
    marks = ()
    if reference is not None:
        marks = (mark("vline", (float(reference),), f"{reference_label} {fmt(float(reference))}",
                      "the caller's reference", anchor="estimate", role="quiet"),)
    panel = value_panel("estimate", rows, title=title, xlabel="value", marks=marks)
    x0 = complex(vals[0]) if vals.size else complex("nan")
    params = [computed(f"{base} = {fmt(x0.real, 6)}"
                       + (f" ± {fmt(float(ses[0]), 2)}" if ses.size and np.isfinite(ses[0]) else ""),
                       float(x0.real), "DriveEstimate.value"),
              param(f"error method = {est.error_method}", str(est.error_method), "DriveEstimate.error_method",
                    provenance="stated"),
              computed(f"effective sample size = {fmt(float(est.n_eff))}", float(est.n_eff), "DriveEstimate.n_eff")]
    ordering = est.meta.get("ordering")
    if ordering is not None:
        rep = est.meta.get("representation")
        drawn = f"{_DRAW_NAMES.get(str(rep), str(rep))} ({ordering} order)" if rep else f"{ordering} order"
        mo = moment.get("ordering")
        params.append(param(f"draws: {drawn}" + (f"; moment: {_ORDERED.get(str(mo), str(mo))}" if mo else ""),
                            str(ordering), "DriveEstimate.meta", provenance="stated"))
    for k in ("design", "n"):
        if k in est.meta:
            params.append(param(f"{k} = {est.meta[k]}", str(est.meta[k]), "DriveEstimate.meta", provenance="stated"))
    desc = (f"An estimate over a driver's draws: {base} = {fmt(x0.real)}"
            f"{' ± ' + fmt(float(ses[0])) if ses.size and np.isfinite(ses[0]) else ''} ({est.error_method}), "
            f"effective sample size {fmt(float(est.n_eff))}.")
    return ResultParts((panel,), desc, title="an estimate", parameters=tuple(params), ncols=1)


# ---------------------------------------------------------------------------------------------------------------------
# measurement, channels, responses
# ---------------------------------------------------------------------------------------------------------------------

def unfolding(rep: Any, *, truth: Any = None, truth_label: str = "truth") -> ResultParts:
    """An unfolding: the measured distribution (light bars) and the unfolded one (points), with the truth the caller
    knows dashed (``truth=``, a distribution on the same outcomes), and its condition number, regularization (as the
    report states it) and residual printed."""
    params = [param(f"method = {rep.method}", str(rep.method), "UnfoldingReport.method", provenance="stated"),
              computed(f"condition number = {fmt(float(rep.condition_number), 4)}", float(rep.condition_number),
                       "UnfoldingReport.condition_number"),
              param(f"regularization λ = {fmt(float(rep.regularization), 3)}", float(rep.regularization),
                    "UnfoldingReport.regularization", provenance="stated"),
              computed(f"residual = {fmt(float(rep.residual), 3)}", float(rep.residual), "UnfoldingReport.residual")]
    if rep.measured is None or rep.unfolded is None:
        card = statement_card("unfolding", "an unfolding without its distributions",
                              [(rep.note or "the report holds its diagnostics only", "UnfoldingReport.note")])
        return ResultParts((card,), "An unfolding report without the distributions it reported on: its "
                           "diagnostics.", title="an unfolding", parameters=tuple(params), ncols=1)
    m, x = np.asarray(rep.measured, float), np.asarray(rep.unfolded, float)
    n = np.arange(max(m.size, x.size), dtype=float)
    series = [Series("bars", {"x": n[:m.size], "y": m}, "quantum", "UnfoldingReport.measured",
                     label=lab("measured", "UnfoldingReport.measured", anchor="distributions"), style="dashed"),
              Series("scatter", {"x": n[:x.size], "y": x}, "quantum", "UnfoldingReport.unfolded",
                     label=lab("unfolded", "UnfoldingReport.unfolded", anchor="distributions"))]
    if truth is not None:
        t = np.asarray(truth, float).reshape(-1)
        series.append(Series("line", {"x": np.arange(t.size, dtype=float), "y": t}, "quiet", "the caller's truth",
                             label=lab(truth_label, "the caller's truth", anchor="distributions"), style="dashed"))
        k = min(t.size, x.size)
        dev = float(np.max(np.abs(x[:k] - t[:k]))) if k else float("nan")
        params.append(computed(f"largest |unfolded − truth| = {fmt(dev, 3)}", dev,
                               "UnfoldingReport.unfolded and the caller's truth"))
    panel = Plot("distributions", tuple(series), Axis("outcome n"), Axis("probability"),
                 title="measured and unfolded" + (" against the truth" if truth is not None else ""))
    desc = (f"A {rep.method} unfolding of a {m.size}-outcome distribution: the measured and the unfolded "
            f"probabilities" + (f" against the truth ({truth_label})" if truth is not None else "") + ", condition "
            f"number {fmt(float(rep.condition_number), 4)}, residual {fmt(float(rep.residual), 3)}.")
    return ResultParts((panel,), desc, title="an unfolding", parameters=tuple(params), ncols=1)


def _mode_block(mean: np.ndarray, cov: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(mean, float)[2 * k:2 * k + 2], np.asarray(cov, float)[2 * k:2 * k + 2, 2 * k:2 * k + 2]


def mixture_moments(m: Any, *, mode: int = 0) -> ResultParts:
    """A Gaussian mixture's moments for mode ``mode``: the covariance a measurement sees (the moment-matched Gaussian
    about the mixture's mean, not the mixture's shape: a phase-diffused coherent state is an arc), and the members'
    average covariance dashed at the members' rms distance √E|μ|² along the mean, where a member sits (the mixture's
    mean, where none does, misplaced it); the vacuum's dashed."""
    mean, cov = _mode_block(m.mean, m.cov, mode)
    _, internal = _mode_block(m.mean, m.internal, mode)
    _, second = _mode_block(m.mean, m.second, mode)
    r_rms = float(np.sqrt(max(float(np.trace(second)), 0.0)))
    nm = float(np.hypot(*mean))
    at = mean * (r_rms / nm) if nm > 1e-12 else np.zeros(2)
    panel = ellipse_panel("mixture", [(mean, cov, "MixtureMoments.cov", "mixture covariance (moments)", "quantum",
                                       "solid"),
                                      (at, internal, "MixtureMoments.internal and .second",
                                       "a member's covariance (average)", "quantum", "dashed")],
                          title=f"mode {mode}: the mixture's moments")
    lam = np.linalg.eigvalsh(0.5 * (cov + cov.T))
    params = [computed(f"|mean| = {fmt(nm, 6)}", nm, "MixtureMoments.mean"),
              computed(f"members' rms distance √E|μ|² = {fmt(r_rms, 6)}", r_rms, "MixtureMoments.second"),
              computed(f"minimum variance = {fmt(float(lam[0]), 6)}", float(lam[0]), "MixtureMoments.cov")]
    desc = (f"The first and second moments of a Gaussian mixture (mode {mode} of {len(m.mean) // 2}): the covariance "
            f"a measurement sees, minimum variance {fmt(float(lam[0]), 4)}, against a member's average covariance at "
            f"the members' rms distance {fmt(r_rms, 4)}.")
    return ResultParts((panel,), desc, title="a Gaussian mixture", parameters=tuple(params), ncols=1)


def propagation_result(r: Any, *, mode: int = 0) -> ResultParts:
    """The state after a channel chain (the chain is the strip): its covariance ellipse for mode ``mode``, the vacuum's
    dashed; the channel bounds the composition states, printed."""
    st = r.state
    mean = np.asarray(st.mean, float)
    cov = np.asarray(st.cov() if callable(getattr(st, "cov", None)) else st.cov, float)
    mu, V = _mode_block(mean, cov, mode)
    panel = ellipse_panel("output", [(mu, V, "PropagationResult.state", "output state", "quantum", "solid")],
                          title=f"mode {mode} after the chain")
    lam = np.linalg.eigvalsh(0.5 * (V + V.T))
    params = [param(f"sources = {r.n_sources}", int(r.n_sources), "PropagationResult.n_sources", provenance="stated"),
              param(f"channels = {r.n_channels}", int(r.n_channels), "PropagationResult.n_channels",
                    provenance="stated"),
              computed(f"minimum variance = {fmt(float(lam[0]), 6)}", float(lam[0]), "PropagationResult.state")]
    for k, v in dict(r.bounds or {}).items():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            params.append(computed(f"{k} = {fmt(float(v), 4)}", float(v), f"GaussianChannel.bounds['{k}']"))
    desc = (f"A state after a chain of {r.n_sources} source{'s' if r.n_sources != 1 else ''} and {r.n_channels} "
            f"channel{'s' if r.n_channels != 1 else ''}{' (a mixture)' if r.is_mixture else ''}: mode {mode}'s "
            f"covariance ellipse, minimum variance {fmt(float(lam[0]), 4)}.")
    return ResultParts((panel,), desc, title="a channel chain's output", parameters=tuple(params), ncols=1)


def response_batch(batch: Any, *, observable: Optional[str] = None, max_samples: int = 24,
                   mean: bool = True) -> ResultParts:
    """Per-sample spectra of a response batch on the batch's harmonics: one line per field sample (the first
    ``max_samples``), with a point at each order when the samples and the orders are few, and their unweighted mean
    dashed in ink. Two samples are told apart (solid and dotted) and named in the legend in the batch's order.
    ``mean=False`` leaves the mean out: a batch of distinct fields (a scan) has no ensemble mean, and a batch carries
    no weights, so for a weighted design the mean is not the ensemble average either."""
    keys = list(batch.data)
    orders = batch.meta.get("orders") or batch.meta.get("harmonics")

    def on_orders(k: str) -> bool:
        d = np.asarray(batch.data[k])
        return d.ndim == 2 and orders is not None and d.shape[1] == np.size(orders)

    # every observable on the batch's harmonics gets a panel, at most three; one value per sample is printed
    if observable:
        names = [observable]
    else:
        names = [k for k in keys if on_orders(k)][:3] or \
            ["harmonic_intensities" if "harmonic_intensities" in keys else keys[0]]
    panels = []
    n_samples, width = 0, 0
    for i, name in enumerate(names):
        data = np.abs(np.asarray(batch.data[name]))
        if data.ndim == 1:
            data = data[:, None]
        n_samples, width = int(data.shape[0]), int(data.shape[1])
        x = np.asarray(orders, float) if orders is not None and np.size(orders) == data.shape[1] else \
            np.arange(1, data.shape[1] + 1, dtype=float)
        src = f"ResponseBatch.data['{name}']"
        pid = f"samples{i}" if i else "samples"
        shown = data[:max_samples]
        # the orders are points (ticks at each when they are few), and two samples are named
        two = shown.shape[0] <= 2
        dots = orders is not None and width <= 30 and shown.shape[0] <= 6
        series = []
        for j, row in enumerate(shown):
            xs, ys = (x, row) if dots else decimate(x, row, n=SPECTRUM_POINTS)
            series.append(Series("line", {"x": xs, "y": ys}, "harmonic", src,
                                 label=lab(f"sample {j + 1}", src, anchor=pid) if two and i == 0 else None,
                                 style="dotted" if two and j == 1 else "solid", weight="thin" if two else "fine"))
            if dots:
                series.append(Series("scatter", {"x": x, "y": row}, "harmonic", src))
        if mean:
            xs, ys = (x, data.mean(axis=0)) if dots else decimate(x, data.mean(axis=0), n=SPECTRUM_POINTS)
            series.append(Series("line", {"x": xs, "y": ys}, "ink", src,
                                 label=lab("unweighted mean of the samples", src, anchor=pid) if i == 0 else None,
                                 style="dashed", weight="thin"))
        log = bool(np.all(data > 0)) and data.max() / max(data.min(), 1e-300) > 100.0
        nice = name.replace("_", " ")
        ticks = tuple((float(o), f"{o:g}") for o in x) if dots and x.size <= 13 else ()
        panels.append(Plot(pid, tuple(series), Axis("harmonic order" if orders is not None else "index", ticks=ticks),
                           Axis(f"{nice} (arb. u.)", scale="log" if log else "linear"),
                           title=f"{nice}: one line per sample"))
    params = [param(f"samples = {n_samples}", n_samples, "ResponseBatch.data", provenance="stated"),
              param(f"observables = {', '.join(keys)}", ", ".join(keys), "ResponseBatch.data", provenance="stated")]
    for k in keys:
        d = np.asarray(batch.data[k])
        if k not in names and d.ndim == 1 and d.size == n_samples and np.isrealobj(d):
            shown = ", ".join(fmt(float(v), 3) for v in d[:6]) + (", …" if d.size > 6 else "")
            params.append(computed(f"{k.replace('_', ' ')} = {shown}", float(d[0]), f"ResponseBatch.data['{k}']"))
    drawn = " and ".join(n.replace("_", " ") for n in names)
    desc = (f"A response batch of {n_samples} field samples: {drawn} on {width} "
            f"{'harmonics' if orders is not None else 'points'}, one line per sample"
            + (" and their unweighted mean." if mean else "."))
    notes = ("The batch carries no weights: its mean is unweighted, the ensemble average only for equal-weight draws.",) \
        if mean else ()
    return ResultParts(tuple(panels), desc, title="a response batch", parameters=tuple(params), notes=notes,
                       ncols=len(panels))


# ---------------------------------------------------------------------------------------------------------------------
# validity and routes
# ---------------------------------------------------------------------------------------------------------------------

def _limit(v: float) -> str:
    """A limit as printed in a row's name: 0.1, 0.01, 1e-6."""
    return f"{float(v):.3g}".replace("e-0", "e-").replace("e+0", "e")


def _diag_rows(diagnostics: Any, source: str) -> tuple[list[tuple[str, float, Optional[float], str, str]],
                                                       list[tuple[str, str]]]:
    """A report's numeric diagnostics as rows (named as a reader names them, with their limit), its others (words,
    flags) as statements."""
    from .validity import diagnostic_name
    rows, words = [], []
    for key, d in dict(diagnostics or {}).items():
        try:
            value, threshold, ok = d
        except (TypeError, ValueError):
            value, threshold, ok = d, None, None
        status = "unknown" if ok is None else ("inside" if bool(ok) else "outside")
        name = diagnostic_name(key)
        if isinstance(value, (bool, np.bool_)):
            words.append((f"{name}: {'yes' if value else 'no'}", source))
            continue
        try:
            v = float(value)
            t = None if threshold is None or isinstance(threshold, (bool, np.bool_)) else float(threshold)
            if not math.isfinite(v):
                raise ValueError
            rows.append((name + (f" (limit {_limit(t)})" if t is not None else ""), v, t, status, source))
        except (TypeError, ValueError):
            words.append((f"{name}: {value}" + (f" (against {threshold})" if threshold is not None else ""), source))
    return rows, words


def validity_report(r: Any) -> ResultParts:
    """A validity report: its numeric diagnostics against their limits (each in its status's colour; a point on a log
    axis), its other diagnostics and its note stated; the badge is the report itself."""
    rows, words = _diag_rows(r.diagnostics, "qo_core.ValidityReport.diagnostics")
    panels: list[Any] = []
    if rows:
        panels.append(diagnostic_panel("diagnostics", rows, title=f"diagnostics (verdict: {r.verdict})"))
    lines = words + ([(r.note, "qo_core.ValidityReport.note")] if r.note else [])
    if not rows:
        lines = lines or [(f"verdict {r.verdict}, with no diagnostics", "qo_core.ValidityReport.verdict")]
    if lines:
        panels.append(statement_card("statement", f"verdict: {r.verdict}", lines))
    desc = (f"A validity report: verdict {r.verdict}, {len(dict(r.diagnostics or {}))} diagnostic"
            f"{'s' if len(dict(r.diagnostics or {})) != 1 else ''}.")
    return ResultParts(tuple(panels), desc, title="a validity report", ncols=1)


def route_result(r: Any, *, reference: Optional[float] = None, reference_label: str = "reference") -> ResultParts:
    """A route's value: a scalar, with the closed form the caller knows dashed (``reference``), and its corrections by
    order, signed on a linear axis (the terms add up to the value: 24 − 12 + 2 = 14), or their magnitudes on a log
    axis when they span more than two decades (a negative term named so), the next term marking the truncation; its
    budget printed. An array (an ensemble route's spectrum) as a curve."""
    v = np.asarray(getattr(r.value, "value", r.value))
    panels: list[Any] = []
    params = [param(f"route = {r.route}", str(r.route), "RouteResult.route", provenance="stated"),
              param(f"ordering = {r.ordering}", str(r.ordering), "RouteResult.ordering", provenance="stated")]
    corr = {k: np.asarray(c) for k, c in dict(r.corrections or {}).items()}
    if v.size <= 4:
        vals = v.reshape(-1)
        err = getattr(r.value, "error", None) or getattr(r.value, "uncertainty", None)
        e = np.asarray(err, float).reshape(-1) if err is not None else None
        rows = []
        for i, x in enumerate(vals):
            xr = float(np.real(x))
            lo = hi = None
            if e is not None and e.size == vals.size and np.isfinite(e[i]):
                lo, hi = xr - float(e[i]), xr + float(e[i])
            rows.append(("value" if vals.size == 1 else f"value[{i}]", xr, lo, hi, "RouteResult.value", "ink"))
        ref_marks = () if reference is None else (
            mark("vline", (float(reference),), f"{reference_label} {fmt(float(reference))}", "the caller's reference",
                 anchor="value", role="quiet"),)
        panels.append(value_panel("value", rows, title=f"{r.route}: value ({r.ordering} order)", marks=ref_marks))
        terms = [(k, float(np.real(complex(c.reshape(-1)[0])))) for k, c in corr.items() if c.size]
        mags = [abs(t) for _, t in terms if t != 0]
        if mags:
            log = max(mags) / min(mags) > 100.0
            pts = []
            for k, t in terms:
                if log and t == 0:
                    continue
                name = k.replace("_", " ") + (" (negative)" if log and t < 0 else "")
                pts.append((name, abs(t) if log else t, None, None, f"RouteResult.corrections['{k}']",
                            "quiet" if k == "next" else "ink"))
            zero = () if log else (mark("vline", (0.0,), "0", "zero", anchor="corrections", role="quiet",
                                        style="dotted"),)
            panels.append(value_panel("corrections", pts,
                                      title="corrections by order" + (" (magnitudes)" if log else " (signed)"),
                                      xlabel="|correction|" if log else "correction", log=log, marks=zero))
        params.append(computed(f"value = {fmt(float(np.real(vals[0])), 12)}", float(np.real(vals[0])),
                               "RouteResult.value"))
        if reference is not None:
            params.append(computed(f"value − the reference = {fmt(float(np.real(vals[0])) - float(reference), 3)}",
                                   float(np.real(vals[0])) - float(reference), "RouteResult.value"))
    else:
        native = dict(r.extra or {}).get("native")
        h = np.asarray(native.get("harmonics"), float) if isinstance(native, dict) and \
            native.get("harmonics") is not None and np.size(native.get("harmonics")) == v.size else \
            np.arange(v.size, dtype=float)
        y = np.abs(v.reshape(-1)).astype(float)
        scale = float(y.max()) or 1.0
        panels.append(spectrum_panel("value", [(h, np.maximum(y / scale, 1e-12), "RouteResult.value", None, "harmonic",
                                                "solid", "thin")],
                                     title=f"{r.route}: value", ylabel="value (to its peak)",
                                     xlabel="harmonic order" if isinstance(native, dict) else "index"))
    if r.budget is not None:
        for k in ("total", "statistical", "truncation", "systematic"):
            b = getattr(r.budget, k, None)
            if isinstance(b, (int, float)) and not isinstance(b, bool):
                params.append(computed(f"budget {k} = {fmt(float(b), 3)}", float(b), f"RouteResult.budget.{k}"))
    desc = (f"The value of the route {r.route} ({r.ordering} order"
            + (f"): {fmt(float(np.real(v.reshape(-1)[0])), 6)}" if v.size <= 4 else f"): an array of {v.size} values")
            + (f", with {len(corr)} correction terms." if corr else "."))
    return ResultParts(tuple(panels), desc, title="a route's result", parameters=tuple(params))


#: the representations of :func:`ultrafastq.states.convert.representation_of`, as printed
REPRESENTATION_NAMES = {"G": "Gaussian", "L": "linear combination of Gaussians", "H": "hybrid matter–field",
                        "E": "ensemble", "K": "cumulants", "F": "Fock (QuTiP)"}


def observable_result(o: Any, *, reference: Optional[float] = None, reference_label: str = "closed form") -> ResultParts:
    """An observable's value with its representation: a scalar as a point (``reference``, a closed form the caller
    knows, dashed; a quadrature variance with the vacuum's ½ dotted and its squeezing in dB printed), an array as a
    curve."""
    v = np.asarray(o.value)
    rep = str(o.representation)
    params = [param(f"representation: {REPRESENTATION_NAMES.get(rep, rep)}", rep, "ObservableResult.representation",
                    provenance="stated")]
    if v.size == 1:
        x = complex(v.reshape(-1)[0])
        marks = [] if reference is None else [mark("vline", (float(reference),), f"{reference_label} {fmt(reference)}",
                                                   "the caller's reference", anchor="value", role="quiet")]
        variance = str(o.name).endswith("variance")
        if variance:
            marks.append(mark("vline", (0.5,), "vacuum ½", "closed form: the vacuum's quadrature variance ½",
                              anchor="value", role="quiet", style="dotted", value=0.5))
        rows = [(o.name, float(x.real), None, None, "observables.evaluate", "quantum")]
        if abs(x.imag) > 1e-12 * max(abs(x), 1.0):
            rows.append((f"{o.name} (imag)", float(x.imag), None, None, "observables.evaluate", "quiet"))
        panel: Any = value_panel("value", rows, title=o.name, marks=marks)
        params.append(computed(f"{o.name} = {fmt(float(x.real), 10)}", float(x.real), "observables.evaluate"))
        if variance and x.real > 0:
            db = 10.0 * math.log10(float(x.real) / 0.5)
            params.append(computed(f"10 log₁₀(V/½) = {db:+.3f} dB", db, "observables.evaluate"))
        desc = f"The observable {o.name} in the {REPRESENTATION_NAMES.get(rep, rep)} representation: {fmt(float(x.real), 8)}."
    else:
        y = np.real(v.reshape(-1)).astype(float)
        panel = buildup_panel("value", np.arange(y.size, dtype=float), [(y, "observables.evaluate", o.name, "quantum",
                                                                          "solid")],
                              title=o.name, xlabel="index", ylabel=o.name)
        desc = f"The observable {o.name} in the {REPRESENTATION_NAMES.get(rep, rep)} representation: {y.size} values."
    for k, val in dict(o.meta or {}).items():
        if isinstance(val, (int, float, str)) and not isinstance(val, bool):
            params.append(param(f"{k} = {val}", val, "ObservableResult.meta", provenance="stated"))
    return ResultParts((panel,), desc, title="an observable", parameters=tuple(params), ncols=1)


# ---------------------------------------------------------------------------------------------------------------------
# open systems
# ---------------------------------------------------------------------------------------------------------------------

def markov_report(r: Any) -> ResultParts:
    """A Markov report: the ratio of the bath's correlation time to the system's timescale, and the bath's spectral
    flatness when the bath model supplied it, against the threshold its note states (a flatness not supplied is said
    so: a flat bath assumed, not checked); an unchecked report says the form was assumed."""
    from ..mechanisms.validity import check
    from .validity import _markov_threshold
    if not bool(getattr(r, "checked", True)):
        card = statement_card("markov", "Markov form assumed", [(r.note or "no bath model supplied", "MarkovReport.note"),
                                                                 ("not checked: give the bath "
                                                                  "(MarkovReport.from_bath) to check it",
                                                                  "MarkovReport.checked")])
        return ResultParts((card,), "A Markov report that checked nothing: the Born–Markov form was assumed.",
                           title="a Markov report", ncols=1)
    thr = _markov_threshold(r)
    src = "open_systems.MarkovReport"
    ratio = float(r.ratio)
    rows = [(f"τ_bath/τ_system (limit {_limit(thr)})", ratio, thr, check("ratio", ratio, (0.0, thr), src).status,
             "MarkovReport.ratio")]
    flat = float(r.bandwidth_flatness)
    if math.isfinite(flat):
        rows.append((f"spectral flatness (limit {_limit(thr)})", flat, thr,
                     check("flatness", flat, (0.0, thr), src).status, "MarkovReport.bandwidth_flatness"))
    panel = diagnostic_panel("markov", rows, title="Born–Markov condition")
    params: list[Label] = [param(f"τ_bath = {fmt(float(r.bath_correlation_time))}", float(r.bath_correlation_time),
                                 "MarkovReport.bath_correlation_time", provenance="stated"),
                           param(f"τ_system = {fmt(float(r.system_timescale))}", float(r.system_timescale),
                                 "MarkovReport.system_timescale", provenance="stated")]
    notes = () if math.isfinite(flat) else (
        "The bath's spectral flatness was not supplied: a flat (white) bath is assumed, not checked.",)
    desc = (f"A Markov report: τ_bath/τ_system = {fmt(ratio, 3)} against the threshold {fmt(thr)}"
            + (f", spectral flatness {fmt(flat, 3)}" if math.isfinite(flat) else ", the flatness not supplied")
            + f"; {'valid' if r.valid else 'not valid'}"
            + (" under the assumed flat bath" if r.valid and not math.isfinite(flat) else "") + ".")
    return ResultParts((panel,), desc, title="a Markov report", parameters=tuple(params), notes=notes, ncols=1)


_STYLES = ("solid", "dashed", "dotted")


def open_result(r: Any, *, observables: Optional[Sequence[str]] = None, time_unit: Optional[str] = None,
                ylabel: Optional[str] = None) -> ResultParts:
    """Expectation values in time (their real parts), one line each in the quantum colour told apart by line style,
    with a band of ± one sampling error where the result reports one (a trajectory unravelling); ``time_unit`` names
    the unit of the times, ``ylabel`` the quantity (⟨O⟩ of the observable's name by default)."""
    t = np.asarray(r.t, float)
    names = list(observables) if observables is not None else list(r.expect)
    series: list[Series] = []
    errs = dict(r.sampling_error or {})
    for i, name in enumerate(names):
        y = np.real(np.asarray(r.expect[name])).astype(float)
        src = f"OpenResult.expect['{name}']"
        err = dict(errs.get("standard_error", {}) or {}).get(name, errs.get(name))
        if err is not None:
            e = np.abs(np.asarray(err, float))
            series.append(Series("fill", {"x": t, "lower": y - e, "upper": y + e}, "quantum",
                                 f"OpenResult.sampling_error['{name}']"))
        series.append(Series("line", {"x": t, "y": y}, "quantum", src, label=lab(f"⟨{name}⟩", src, anchor="expect"),
                             style=_STYLES[i % len(_STYLES)]))  # type: ignore[arg-type]
    ytext = ylabel or (f"⟨{names[0]}⟩" if len(names) == 1 else "expectation value")
    panel = Plot("expect", tuple(series), Axis(f"t ({time_unit})" if time_unit else "t"), Axis(ytext),
                 title="expectation values" + (" ± sampling error" if errs else ""), legend=len(names) > 1)
    params = [param(f"backend = {r.backend}", str(r.backend), "OpenResult.backend", provenance="stated")]
    if r.n_trajectories:
        params.append(param(f"trajectories = {r.n_trajectories}", int(r.n_trajectories), "OpenResult.n_trajectories",
                            provenance="stated"))
    for name in names:
        y = np.real(np.asarray(r.expect[name])).astype(float)
        if y.size:
            params.append(computed(f"⟨{name}⟩ at t = {fmt(float(t[-1]), 4)}: {fmt(float(y[-1]), 4)}", float(y[-1]),
                                   f"OpenResult.expect['{name}']"))
    desc = (f"An open system in time ({r.backend}{', ' + str(r.n_trajectories) + ' trajectories' if r.n_trajectories else ''}): "
            f"{', '.join(names)} on {t.size} times"
            + (", with their sampling errors." if r.sampling_error else "."))
    return ResultParts((panel,), desc, title="an open-system evolution", parameters=tuple(params), ncols=1)


def _lorentz(rep: Any, x: np.ndarray) -> np.ndarray:
    """The fitted response: the baseline plus a·(w/2)²/((x − x₀)² + (w/2)²) per pole, as ``few_mode_fit`` fits it."""
    y = np.full_like(x, float(rep.baseline))
    for x0, w, a in zip(rep.frequencies, rep.widths, rep.amplitudes):
        y = y + float(a) * (0.5 * float(w)) ** 2 / ((x - float(x0)) ** 2 + (0.5 * float(w)) ** 2)
    return y


def few_mode_fit(rep: Any, *, x: Any = None, y: Any = None) -> ResultParts:
    """The fitted sum of Lorentzian poles, each pole marked at its frequency, against the data (points, ``x``, ``y``,
    when given; without them the curve spans four widths around the poles); the poles' widths (FWHM) and amplitudes
    printed, and the residual of each pole count the fit tried (``FewModeReport.history``), which justifies the
    count, drawn beside it."""
    if x is not None:
        xs = np.asarray(x, float)
    else:
        f, w = np.asarray(rep.frequencies, float), np.asarray(rep.widths, float)
        lo, hi = float(np.min(f - 4 * w)), float(np.max(f + 4 * w))
        xs = np.linspace(lo, hi, 400)
    fine = np.linspace(float(xs.min()), float(xs.max()), max(400, xs.size))
    curves = [(fine, _lorentz(rep, fine), "open_systems.io_modes.few_mode_fit (the fitted model)",
               f"{rep.n_modes}-pole fit", "quantum", "solid", "thin")]
    marks = [mark("vline", (float(f),), f"pole {i + 1}", "FewModeReport.frequencies", anchor="fit", role="ink",
                  style="dotted", value=float(f)) for i, f in enumerate(rep.frequencies)]     # the values printed
    panel = spectrum_panel("fit", curves, title="few-mode fit", xlabel="detuning", ylabel="response", log=False,
                           marks=marks)
    if x is not None and y is not None:
        data = Series("scatter", {"x": xs, "y": np.asarray(y, float)}, "quiet", "the caller's data",
                      label=lab("data", "the caller's data", anchor="fit"))
        panel = replace(panel, series=(data,) + panel.series)
    panels: list[Any] = [panel]
    hist = [(int(n), float(res)) for n, res in (getattr(rep, "history", ()) or ())]
    if len(hist) > 1:
        ns = np.array([h[0] for h in hist], float)
        rs = np.array([max(h[1], 1e-300) for h in hist], float)
        panels.append(Plot("history", (Series("scatter", {"x": ns, "y": rs}, "quantum", "FewModeReport.history"),),
                           Axis("poles", ticks=tuple((float(n), str(int(n))) for n in ns)),
                           Axis("residual", scale="log"),
                           marks=(mark("vline", (float(rep.n_modes),), f"chosen: {rep.n_modes}", "FewModeReport.n_modes",
                                       anchor="history", role="ink", style="dotted", value=int(rep.n_modes)),),
                           title="residual by pole count", legend=False))
    params = [param(f"poles = {rep.n_modes}", int(rep.n_modes), "FewModeReport.n_modes", provenance="stated"),
              computed(f"residual = {fmt(float(rep.residual), 3)}", float(rep.residual), "FewModeReport.residual"),
              computed(f"baseline = {fmt(float(rep.baseline), 4)}", float(rep.baseline), "FewModeReport.baseline")]
    for i, (f0, w0, a0) in enumerate(zip(rep.frequencies, rep.widths, rep.amplitudes)):
        params.append(computed(f"pole {i + 1}: at {fmt(float(f0), 4)}, FWHM {fmt(float(w0), 4)}, amplitude "
                               f"{fmt(float(a0), 4)}", float(f0), "FewModeReport.frequencies, .widths, .amplitudes"))
    if len(hist) > 1:
        params.append(computed("residual by pole count: " + ", ".join(f"{n}: {fmt(res, 2)}" for n, res in hist),
                               hist[-1][1], "FewModeReport.history"))
    desc = (f"A fit of {rep.n_modes} Lorentzian pole{'s' if rep.n_modes != 1 else ''} to a response, residual "
            f"{fmt(float(rep.residual), 3)}, poles at {', '.join(fmt(float(f), 3) for f in rep.frequencies)}.")
    return ResultParts(tuple(panels), desc, title="a few-mode fit", parameters=tuple(params),
                       ncols=len(panels))


def mqed_report(r: Any) -> ResultParts:
    """A macroscopic-QED loss channel at its centre frequency: what the report tests, the added noise's deviation from
    the phenomenological (1 − η)/2 across the band and the dispersion of the loss 1 − η over it, against its tolerance;
    and the channel itself, the loss 1 − η beside its added noise (1 − η)(½ + n̄). What the caller states (a homogeneous
    slab, the far field) the badge's model names as assumed: neither is tested."""
    from ..mechanisms.validity import check
    src = "open_systems.MQEDReport"
    tol = float(getattr(r, "tolerance", 1e-2))
    dev, disp = float(r.deviation), float(getattr(r, "dispersion", 0.0))
    rows = [(f"added-noise deviation (tolerance {_limit(tol)})", dev, tol,
             check("deviation", dev, (0.0, tol), src).status, "MQEDReport.deviation"),
            (f"dispersion of 1 − η (tolerance {_limit(tol)})", disp, tol,
             check("dispersion", disp, (0.0, tol), src).status, "MQEDReport.dispersion")]
    tests = diagnostic_panel("tests", rows, title="what the report tests")
    eta, n_th = float(r.transmissivity), float(r.thermal_occupation)
    loss, added = 1.0 - eta, float(r.added_noise)
    chan = value_panel("channel", [("loss 1 − η", loss, None, None, "MQEDReport.transmissivity", "quantum"),
                                   ("added noise", added, None, None, "MQEDReport.added_noise", "quantum")],
                       title="the channel at its centre frequency", xlabel="value")
    chan = replace(chan, x=replace(chan.x, limits=(0.0, 1.15 * max(loss, added, 1e-300))))
    params = [computed(f"η = {fmt(eta, 6)}", eta, "MQEDReport.transmissivity"),
              computed(f"n̄_th = {fmt(n_th, 3)}", n_th, "MQEDReport.thermal_occupation"),
              param(f"tolerance = {_limit(tol)}", tol, "MQEDReport.tolerance", provenance="stated")]
    desc = (f"A macroscopic-QED loss channel: loss 1 − η = {fmt(loss, 3)}, added noise {fmt(added, 3)}; the added "
            f"noise's deviation {fmt(dev, 3)} and the loss's dispersion {fmt(disp, 3)} against the tolerance "
            f"{_limit(tol)}, {'valid' if r.valid else 'not valid'}.")
    return ResultParts((tests, chan), desc, title="a macroscopic-QED channel", parameters=tuple(params), ncols=1)


# ---------------------------------------------------------------------------------------------------------------------
# hybrid states and modes
# ---------------------------------------------------------------------------------------------------------------------

def hybrid_diagnostics(d: Any, *, state: Any = None) -> ResultParts:
    """The truncation evidence of a matter-field state: the top Fock population against 10⁻⁶, the step convergence
    against its tolerance, and the rank and frame residuals when they are not zero, as points on a log axis (an exact
    zero, which a log axis cannot show, printed); with ``state=``, the Schmidt weights across the matter|field cut
    (``HybridState.schmidt``)."""
    from .validity import TRUNCATION_TOLERANCE
    top = max(float(d.field_top_population), 0.0)
    rows = [(f"top Fock population (limit {_limit(TRUNCATION_TOLERANCE)})", top, TRUNCATION_TOLERANCE,
             "inside" if top <= 0.9 * TRUNCATION_TOLERANCE else "edge" if top <= TRUNCATION_TOLERANCE else "outside",
             "HybridDiagnostics.field_top_population")]
    zeros = []
    rank_res = float(d.matter_rank_residual)
    if np.isfinite(rank_res) and rank_res > 0:
        rows.append(("rank residual", rank_res, None, "unknown", "HybridDiagnostics.matter_rank_residual"))
    elif np.isfinite(rank_res):
        zeros.append(("rank residual", "HybridDiagnostics.matter_rank_residual"))
    if float(d.frame_residual) > 0:
        rows.append(("frame residual", float(d.frame_residual), None, "unknown", "HybridDiagnostics.frame_residual"))
    conv = getattr(d, "step_convergence", None)
    if conv is not None and np.isfinite(float(getattr(conv, "change", float("nan")))):
        ok = bool(conv.converged)
        rows.append((f"step change (tolerance {_limit(float(conv.tolerance))})", abs(float(conv.change)),
                     float(conv.tolerance), "inside" if ok else "outside", "hybrid.propagate_converged"))
    panels: list[Any] = [diagnostic_panel("truncation", rows, title="truncation evidence", log=True)]
    if state is not None:
        w = np.asarray(state.schmidt(), float)
        k = int(np.count_nonzero(w > 1e-12)) or 1
        panels.append(replace(schmidt_panel("schmidt", w[:max(k, 2)], "hybrid.HybridState.schmidt",
                                            title="Schmidt weights across matter|field"), height=1.7))
    params = [param(f"backend = {d.backend}", str(d.backend), "HybridDiagnostics.backend", provenance="stated"),
              computed(f"Schmidt rank = {d.matter_rank}", int(d.matter_rank), "HybridDiagnostics.matter_rank")]
    params += [computed(f"{name} = 0 (exact)", 0.0, src) for name, src in zeros]
    if conv is not None and getattr(conv, "history", None):
        params.append(computed("time steps tried: " + ", ".join(str(int(h[0])) for h in conv.history),
                               int(conv.history[-1][0]), "hybrid.propagate_converged"))
    desc = (f"The truncation evidence of a matter-field state ({d.backend}): top Fock population {fmt(top, 3)} "
            f"against 1e-6, Schmidt rank {d.matter_rank}"
            + (", with the Schmidt weights." if state is not None else "."))
    return ResultParts(tuple(panels), desc, title="hybrid diagnostics", parameters=tuple(params), ncols=1)


def _mode_text(m: Any, i: int) -> str:
    """A mode as printed: its index (as the report counts, from 0), carrier and label, and its basis when set."""
    text = f"mode {i}: {getattr(m, 'carrier', 'mode')} {getattr(m, 'label', i)}"
    basis = getattr(m, "basis", None)
    return text + (f", {basis} basis" if basis else "")


def compatibility(r: Any, *, specs: Any = None) -> ResultParts:
    """A compatibility report: with ``specs=(a, b)``, the two mode specs as columns, the first on the left, each pair
    of modes joined and a pair the report names as differing (its reasons, which compare carrier, label and basis)
    dashed in the critical colour; without the specs, the report's reasons stated."""
    reasons = [str(x) for x in (r.reasons or ())]
    differ = {int(mm.group(1)) for x in reasons if (mm := re.match(r"mode (\d+):", x))}
    uncompared = any(x.startswith("mode count") for x in reasons)
    if specs is not None:
        a, b = specs
        a, b = tuple(a or ()), tuple(b or ())
        nodes, edges, pos = [], [], {}
        for side, modes, x in (("a", a, 0.0), ("b", b, 1.0)):
            for i, m in enumerate(modes):
                nid = f"{side}{i}"
                nodes.append(Node(nid, Label(text=_mode_text(m, i), value=None, unit=None, source="modes.Mode",
                                             provenance="stated", anchor=nid, role="param"), "mode", role="quantum"))
                pos[nid] = (x, -float(i))
        for i in range(min(len(a), len(b))):
            if uncompared:
                edges.append(Edge(f"a{i}", f"b{i}", "not compared", role="quiet", style="dotted"))
            else:
                same = i not in differ
                edges.append(Edge(f"a{i}", f"b{i}", "match" if same else "mismatch",
                                  role="good" if same else "critical", style="solid" if same else "dashed"))
        panel: Any = Graph("specs", tuple(nodes), tuple(edges), layout="given", positions=pos,
                           title="mode specs: the first (left) against the second (right)")
    else:
        lines = [(x, "modes.CompatibilityReport.reasons") for x in reasons] or \
                [("compatible" if r.compatible else "incompatible", "modes.CompatibilityReport.compatible")]
        panel = statement_card("reasons", "compatible" if r.compatible else "incompatible", lines)
    desc = (f"A mode-spec compatibility report: {'compatible' if r.compatible else 'incompatible'}"
            + ("" if getattr(r, "checked", True) else ", allowed without a check (one side carries no spec)")
            + (f"; {'; '.join(reasons)}." if reasons else "."))
    return ResultParts((panel,), desc, title="mode compatibility", ncols=1)


# ---------------------------------------------------------------------------------------------------------------------
# inference and detectors
# ---------------------------------------------------------------------------------------------------------------------

def _parameter_panels(pid: str, names: Sequence[str], centres: Any, half: Any, source: str, *,
                      truth: Any = None) -> list[Plot]:
    """One small panel per parameter, each on its own axis (parameters of different units and scales on one shared
    axis hid the narrow ones), its value with a bar of ± ``half``, the truth the caller knows dashed in the
    reference colour."""
    out = []
    c, h = np.asarray(centres, float).reshape(-1), np.asarray(half, float).reshape(-1)
    t = None if truth is None else np.asarray(truth, float).reshape(-1)
    for i, name in enumerate(names[:c.size]):
        marks = () if t is None or i >= t.size else (
            mark("vline", (float(t[i]),), f"truth {fmt(float(t[i]), 4)}", "the caller's truth", anchor=f"{pid}{i}",
                 role="quiet"),)
        out.append(value_panel(f"{pid}{i}", [(str(name), float(c[i]), float(c[i] - h[i]), float(c[i] + h[i]), source,
                                              "ink")], title=None, xlabel="", marks=marks))
    return out


def amortized_gaussian(a: Any, *, data: Any = None, truth: Any = None, names: Optional[Sequence[str]] = None
                       ) -> ResultParts:
    """A fitted amortized Gaussian posterior: applied to ``data``, its mean ± 2σ per parameter, each on its own axis
    (``truth`` dashed in the reference colour when given, and the pulls (mean − truth)/σ printed); without data, its
    widths ±2σ, the same for every data set."""
    cov = np.asarray(a.cov, float)
    std = np.sqrt(np.diag(cov))
    labels = list(names) if names is not None else [f"θ{i}" for i in range(std.size)]
    if data is not None:
        post = a.posterior(np.asarray(data))
        mean = np.asarray(post["mean"], float).reshape(-1)
        panels = _parameter_panels("posterior", labels, mean, 2 * std, "analysis.AmortizedGaussian.posterior",
                                   truth=truth)
    else:
        mean = None
        panels = _parameter_panels("posterior", labels, np.zeros(std.size), 2 * std, "analysis.AmortizedGaussian.cov")
    params = [param(f"training simulations = {getattr(a, 'n_train', '?')}", getattr(a, "n_train", None),
                    "AmortizedGaussian.n_train", provenance="stated"),
              param(f"quadratic features = {a.quadratic}", str(a.quadratic), "AmortizedGaussian.quadratic",
                    provenance="stated")]
    short = [str(n).split(" (")[0] for n in labels]                     # the names without their units
    params += [computed(f"σ({short[i]}) = {fmt(float(s_), 4)}", float(s_), "AmortizedGaussian.cov")
               for i, s_ in enumerate(std[:6])]
    if mean is not None and truth is not None:
        t = np.asarray(truth, float).reshape(-1)
        k = min(t.size, std.size)
        pulls = [(mean[i] - t[i]) / std[i] if std[i] > 0 else float("nan") for i in range(k)]
        params.append(computed("pulls (mean − truth)/σ: " + ", ".join(f"{short[i]} {pulls[i]:+.2f}" for i in range(k)),
                               float(np.nanmax(np.abs(pulls))) if k else float("nan"),
                               "analysis.AmortizedGaussian.posterior and the caller's truth"))
    desc = (f"An amortized Gaussian posterior over {std.size} parameters, trained on {getattr(a, 'n_train', '?')} "
            f"simulations" + (": its mean ± 2σ for the data given, each parameter on its own axis." if data is not None
                              else ": its widths."))
    title = "an amortized posterior" + (": mean ± 2σ" if data is not None else ": widths ±2σ (any data set)")
    return ResultParts(tuple(panels), desc, title=title, parameters=tuple(params), ncols=2)


def inverse_problem(p: Any, *, theta0: Any = None, fit: Any = None, x: Any = None, xlabel: Optional[str] = None,
                    ylabel: Optional[str] = None) -> ResultParts:
    """An inverse problem at its posterior mode: the data against the forward model there, one trace per block of the
    model's output (a line does not join one block to the next), and each parameter's mode ± 2σ (the Laplace
    approximation) on its own axis. ``fit=`` a map already computed (``InverseProblem.map``); without it the view runs
    the map from ``theta0`` (the prior mean by default) and says so. ``x``, ``xlabel`` and ``ylabel``: what the data are
    measured at and what they are, ``x`` one value per data point of a block."""
    ran = fit is None
    start = np.asarray(p.prior_mean if theta0 is None else theta0, float)
    res = fit if fit is not None else p.map(start)
    theta = np.asarray(res["theta"], float)
    std = np.asarray(res["std"], float)
    model = np.asarray(p.forward(theta), float)
    flat = np.asarray(p.data, float).reshape(-1)
    shape = model.shape if model.size == flat.size else np.asarray(p.data).shape
    blocks = flat.reshape(-1, shape[-1]) if len(shape) > 1 else flat[None, :]
    mblocks = model.reshape(blocks.shape)
    series: list[Series] = []
    at = 0
    xs = None if x is None else np.asarray(x, float).reshape(-1)
    for i, (row, mrow) in enumerate(zip(blocks, mblocks)):
        if xs is not None and xs.size == row.size:
            xb = xs
        elif xs is not None and xs.size == flat.size:
            xb = xs[at:at + row.size]
        else:
            xb = np.arange(at, at + row.size, dtype=float)
        at += row.size
        x_ = xb
        series.append(Series("scatter", {"x": x_, "y": row}, "quiet", "InverseProblem.data",
                             label=lab("data", "InverseProblem.data", anchor="data") if i == 0 else None))
        series.append(Series("line", {"x": x_, "y": mrow}, "ink", "InverseProblem.forward at θ_MAP",
                             label=lab("forward model at the mode", "InverseProblem.forward at θ_MAP", anchor="data")
                             if i == 0 else None))
    lo = float(min(blocks.min(), mblocks.min()))
    hi = float(max(blocks.max(), mblocks.max()))
    span_ = (hi - lo) or 1.0
    data_panel = Plot("data", tuple(series),
                      Axis(xlabel or ("data point (block by block)" if blocks.shape[0] > 1 else "data point")),
                      Axis(ylabel or "value", limits=(lo - 0.05 * span_, hi + 0.35 * span_)),
                      title="data against the model",
                      span=2)
    names = list(res.get("names") or []) or [f"θ{i}" for i in range(theta.size)]
    panels: list[Any] = [data_panel] + _parameter_panels("parameters", names, theta, 2 * std,
                                                         "analysis.InverseProblem.map")
    chi2 = float(res["chi2"])
    params = [computed(f"χ² = {fmt(chi2, 8)}", chi2, "analysis.InverseProblem.map"),
              computed(f"dof = {res['dof']}", int(res["dof"]), "analysis.InverseProblem.map"),
              param(f"converged = {res.get('success')}", str(res.get("success")), "InverseProblem.map",
                    provenance="stated")]
    notes = (("The view found the posterior mode: InverseProblem.map from θ₀ = ("
              + ", ".join(fmt(float(v), 3) for v in start.reshape(-1)) + ")."),) if ran else \
        ("The posterior mode given to the view (fit=).",)
    desc = (f"An inverse problem of {theta.size} parameters on {flat.size} data points at its posterior mode: the data "
            f"against the forward model there, χ² = {fmt(chi2, 5)} for {res['dof']} degrees of freedom, each parameter "
            f"± 2σ on its own axis.")
    return ResultParts(tuple(panels), desc, title="an inverse problem", parameters=tuple(params), notes=notes)


#: the probes' Poisson tail beyond the Fock cutoff above which their predicted probabilities are marked
TAIL_TOLERANCE = 1e-6


def outcome_names(outcomes: Any, n: int) -> list[str]:
    """The outcomes of a POVM as printed: their labels (a click detector's "no click", "click"), else "outcome k"."""
    labels = getattr(outcomes, "labels", None)
    return [str(labels[k]) if labels and k < len(labels) else f"outcome {k}" for k in range(n)]


def detector_model(m: Any, *, povm: Any = None) -> ResultParts:
    """A detector model: its coherent probes against their photon number |α|² (as ``detector_reconstruction`` draws
    them); with ``povm=``, the outcome probabilities the POVM predicts for each probe (its Fock-diagonal elements on
    the probe's Poisson distribution up to ``n_max``), in the quantum colour told apart by line style, and the probes
    whose Poisson tail beyond ``n_max`` exceeds 10⁻⁶ marked: their predictions miss that tail."""
    alphas = np.asarray(m.alphas, float)
    nbar = alphas ** 2
    panels: list[Any] = []
    params = [param(f"probes = {m.n_probes}", int(m.n_probes), "DetectorModel.n_probes", provenance="stated"),
              param(f"Fock cutoff n_max = {m.n_max}", int(m.n_max), "DetectorModel.n_max", provenance="stated"),
              param(f"outcomes: {getattr(m.outcomes, 'kind', '?')}, {getattr(m.outcomes, 'size', '?')}",
                    str(getattr(m.outcomes, "kind", "?")), "DetectorModel.outcomes", provenance="stated")]
    if povm is not None:
        from ...states import coherent_pn
        E = np.asarray(povm.elements(int(m.n_max)), float)                  # outcomes x (n_max + 1)
        P = np.array([np.asarray(coherent_pn(float(a), int(m.n_max)), float)[:E.shape[1]] for a in alphas])
        tails = np.clip(1.0 - P.sum(axis=1), 0.0, None)
        pred = P @ E.T                                                      # probes x outcomes
        order = np.argsort(nbar)
        names = outcome_names(getattr(povm, "outcomes", m.outcomes), pred.shape[1])
        src = "povm.POVM.elements and states.coherent_pn"
        series = [Series("line", {"x": nbar[order], "y": pred[order, k]}, "quantum", src,
                         label=lab(names[k], src, anchor="predicted"), style=_STYLES[k % len(_STYLES)])  # type: ignore[arg-type]
                  for k in range(pred.shape[1])]
        marks = []
        over = np.flatnonzero(tails[order] > TAIL_TOLERANCE)
        if over.size:
            x_tail = float(nbar[order][over[0]])
            marks.append(mark("vline", (x_tail,), f"Poisson tail beyond n = {m.n_max} > 10⁻⁶ from here",
                              "states.coherent_pn", anchor="predicted", role="warning", style="dotted", value=x_tail))
        panels.append(Plot("predicted", tuple(series), Axis("probe photon number |α|²"), Axis("probability"),
                           marks=tuple(marks), title="predicted outcome probabilities"))
        params.append(computed(f"largest Poisson tail beyond n_max = {fmt(float(tails.max()), 2)} (at |α|² = "
                               f"{fmt(float(nbar[int(np.argmax(tails))]), 3)})", float(tails.max()),
                               "states.coherent_pn"))
    else:
        panels.append(pn_panel("probes", np.arange(alphas.size, dtype=float), nbar, "DetectorModel.alphas",
                               title="coherent probes", xlabel="probe", ylabel="|α|²", role="quantum"))
    desc = (f"A detector model to be reconstructed ({m.name}): {m.n_probes} coherent probes up to "
            f"|α|² = {fmt(float(np.max(nbar)) if nbar.size else 0.0)}"
            + (", with the outcome probabilities its POVM predicts." if povm is not None else "."))
    return ResultParts(tuple(panels), desc, title="a detector model", parameters=tuple(params), ncols=1)
