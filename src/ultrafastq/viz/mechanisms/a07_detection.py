# SPDX-License-Identifier: MIT
"""Area 7, detection, inference and evidence: the elements of a detector's POVM. The two other views of the area compute
with packages of layer 4 and are provided by them: ``inference_chain`` by :mod:`ultrafastq.expdata` and
``evidence_graph`` by :mod:`ultrafastq.benchmarks`."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..scene import Axis, Plot, Series
from .panels import curve
from .registry import MechanismView, ViewParam, register_mechanism
from .resolve import Context, Drawn
from .validity import check, deviation_check

_MOD = "ultrafastq.viz.mechanisms.a07_detection"
_STYLES = ("solid", "dashed", "dotted")


def _povm_of(ctx: Context) -> tuple[Any, str]:
    """The POVM drawn and its description: the object's own, the one of a detector object, or one built from the
    parameters."""
    obj, n_max = ctx.obj, int(ctx["n_max"])
    if obj is not None and isinstance(obj, ctx.fn("povm.POVM")):
        return obj, f"{obj.name!r}"
    if obj is not None and isinstance(obj, ctx.fn("measure.ClickDetector")):
        nd = int(ctx["n_detectors"])
        ctx["efficiency"], ctx["dark_count_prob"]                    # listed with the object's provenance
        return ctx.call("povm.from_click_detector", obj, nd), f"{nd} click detector{'s' if nd > 1 else ''}"
    if obj is not None and isinstance(obj, ctx.fn("measure.PNRDetector")):
        ctx["efficiency"], ctx["resolution_sigma"]
        return ctx.call("povm.from_pnr", obj, n_max), "a photon-number-resolving detector"
    kind = str(ctx["detector"])
    eta = float(ctx["efficiency"])
    if kind == "click":
        nd = int(ctx["n_detectors"])
        det = ctx.call("measure.ClickDetector", efficiency=eta, dark_count_prob=float(ctx["dark_count_prob"]))
        return ctx.call("povm.from_click_detector", det, nd), f"{nd} click detector{'s' if nd > 1 else ''}"
    if kind == "pnr":
        det = ctx.call("measure.PNRDetector", efficiency=eta, resolution_sigma=float(ctx["resolution_sigma"]))
        return ctx.call("povm.from_pnr", det, n_max), "a photon-number-resolving detector"
    return (ctx.call("povm.from_electron_counter", n_max, efficiency=eta),
            "an electron (or photon) counter")


def _homodyne(ctx: Context) -> Drawn:
    obj = ctx.obj
    theta = float(obj.meta.get("theta", 0.0)) if obj is not None else float(ctx["theta"])
    eta = float(obj.meta.get("efficiency", 1.0)) if obj is not None else float(ctx["efficiency"])
    r = float(ctx["r"])
    if obj is not None:
        ctx.computed("θ", theta, "povm.POVM.meta", unit="rad", fmt=".3g")
        ctx.computed("η", eta, "povm.POVM.meta", fmt=".3g")
    vac = ctx.call("states.GaussianState.vacuum")
    sq = ctx.call("states.GaussianState.squeezed_vacuum", r)
    # the densities against the loss formula, Var = η_eff V_θ + (1 − η_eff)/2 (+ half the excess noise): a homodyne
    # POVM of povm.from_homodyne, or the view's own
    meta = dict(getattr(obj, "meta", {}) or {}) if obj is not None else {}
    ours = obj is None or str(getattr(obj, "name", "")).startswith("homodyne[")
    eff = float(meta.get("effective_efficiency", eta)) if obj is not None else eta
    excess = float(meta.get("excess_noise", 0.0))
    worst = 0.0
    panels = []
    for k, th in enumerate((theta,) if obj is not None else (theta, theta + np.pi / 2)):
        hd = obj if obj is not None else ctx.call("povm.from_homodyne", th, efficiency=eta)
        x = np.asarray(hd.outcomes.grid, float)
        p_vac = np.asarray(ctx.method(hd, "probability")(vac), float)
        p_sq = np.asarray(ctx.method(hd, "probability")(sq), float)
        if ours:
            v_sq = 0.5 * (np.exp(-2.0 * r) * np.cos(th) ** 2 + np.exp(2.0 * r) * np.sin(th) ** 2)
            for p, v in ((p_sq, v_sq), (p_vac, 0.5)):
                var = eff * v + 0.5 * (1.0 - eff) + 0.5 * excess
                g = np.exp(-x ** 2 / (2.0 * var)) / np.sqrt(2.0 * np.pi * var)
                worst = max(worst, float(np.max(np.abs(p - g)) / max(float(np.max(p)), 1e-300)))
        pid = f"theta{k}"
        panels.append(Plot(pid, (curve(x, p_sq, "povm.from_homodyne", role="quantum",
                                       label=f"squeezed vacuum, r = {r:g}", anchor=pid),
                                 curve(x, p_vac, "povm.from_homodyne", role="quiet", label="vacuum",
                                       style="dashed", anchor=pid)),
                           Axis(f"quadrature x_θ, θ = {th:.3g} rad"),
                           Axis("outcome density p(x_θ)", limits=(0.0, 1.35 * float(max(p_sq.max(), p_vac.max())))),
                           title="along the squeezed quadrature" if k == 0 else "along the antisqueezed one"))
    proj = ("the projectors |x_θ⟩⟨x_θ|" if eta >= 1.0 else
            f"the projectors |x_θ⟩⟨x_θ| smeared by the loss 1 − η = {1.0 - eta:.3g} into Gaussians")
    desc = (f"Balanced homodyne detection with efficiency {eta:g} at the local-oscillator phases {theta:.3g} and "
            f"{theta + np.pi / 2:.3g} rad: the outcome densities of the quadrature for vacuum and for squeezed vacuum "
            f"(r = {r:g}); its elements, {proj}, are not Fock-diagonal, so the densities stand for them.")
    checks = (deviation_check("|p(x_θ) − N(0, η V_θ + (1 − η)/2)| / peak", worst, 0.0, 1e-6, "povm.from_homodyne"),) \
        if ours else ()
    return Drawn(tuple(panels), "homodyne POVM on Gaussian states: loss η ξ² as a pre-channel, then the quadrature "
                 "distribution (povm.from_homodyne)", desc, checks=checks,
                 title="homodyne detection: outcome densities", ncols=2)


def _time_binned(ctx: Context, povm: Any) -> Drawn:
    """A time-binned click POVM (``povm.time_binned_click_povm``): its outcomes are the click probabilities of its bins,
    not Fock-diagonal elements, so the view draws what its probability gives for a coherent pulse in the first bin and
    vacuum in the others, against the pulse's mean photon number: the clicks that the timing jitter carries into the
    next bins, and their order of pre-channels."""
    n_bins = int(povm.outcomes.shape[0])
    prob = ctx.method(povm, "probability")
    coh = ctx.fn("states.coherent_pn")
    n_max = int(ctx["n_max"])
    nbars = np.geomspace(0.01, 20.0, 41)
    empty = np.zeros(n_max + 1)
    empty[0] = 1.0
    P = np.array([np.asarray(prob([np.asarray(coh(np.sqrt(nb), n_max), float)] + [empty] * (n_bins - 1)), float)
                  for nb in nbars])
    src = "povm.POVM.probability"
    styles = ("solid", "dashed", "dotted", "dashdot")
    curves = [curve(nbars, P[:, j], src, role="quantum" if j == 0 else "ink", label=f"bin {j}",
                    style=styles[j % 4], weight="thin" if j == 0 else "fine", anchor="bins") for j in range(n_bins)]
    plot = Plot("bins", tuple(curves), Axis("n̄ of the pulse in bin 0", scale="log"),
                Axis("click probability", limits=(0.0, 1.05)), title="the clicks of each bin")
    pre = " → ".join(ch.name for ch in getattr(povm, "pre", ())) or "none"
    on_clicks = bool(dict(getattr(povm, "meta", {}) or {}).get("jitter_on_clicks", False))
    ctx.computed("bins", n_bins, "povm.POVM.outcomes")
    ctx.computed("pre-channels", pre, "povm.POVM.pre", text=f"pre-channels: {pre} (then the threshold)"
                 + (" · jitter on the clicks" if on_clicks else ""))
    ctx.computed("leak to bin 1 at n̄ = 4", float(np.interp(4.0, nbars, P[:, 1])) if n_bins > 1 else 0.0, src)
    desc = (f"The time-binned click POVM {povm.name!r}: the click probability of each of its {n_bins} bins for a "
            f"coherent pulse in bin 0 and vacuum in the others, against the pulse's mean photon number (0.01 to 20); "
            f"its pre-channels {pre}.")
    outside = max(0.0, float(np.max(P)) - 1.0) + max(0.0, -float(np.min(P)))
    checks = (deviation_check("a probability outside [0, 1]", outside, 0.0, 1e-9, "function:povm.POVM.probability"),)
    return Drawn((plot,), "time-binned click detection: the detector's pre-channels on the photons of each bin, then "
                 "its threshold (POVM.probability)", desc, checks=checks, title=f"the POVM {povm.name!r}", ncols=1)


def povm_elements(ctx: Context) -> Drawn:
    obj = ctx.obj
    if obj is None and str(ctx["detector"]) == "homodyne":
        return _homodyne(ctx)
    if obj is not None and isinstance(obj, ctx.fn("povm.POVM")) and obj.outcomes.kind == "continuous":
        return _homodyne(ctx)                                     # a homodyne POVM: its outcome densities
    if obj is not None and isinstance(obj, ctx.fn("povm.POVM")) and obj.outcomes.kind == "array" \
            and obj.outcomes.shape:
        return _time_binned(ctx, obj)                             # a time-binned POVM: the clicks of its bins
    n_max = int(ctx["n_max"])
    povm, what = _povm_of(ctx)
    elements = ctx.method(povm, "elements")
    try:
        E = np.asarray(elements(n_max), float)                              # rows: outcomes k, columns: photons n
    except ValueError:
        if not povm.outcomes.size or povm.outcomes.size - 1 >= n_max:
            raise
        n_max = int(povm.outcomes.size) - 1                                 # a POVM with a smaller Fock cutoff
        E = np.asarray(elements(n_max), float)
        ctx.computed("n drawn to", n_max, "povm.POVM.outcomes", text=f"n drawn to {n_max} (the POVM's own cutoff)")
    n = np.arange(E.shape[1], dtype=float)
    k = np.arange(E.shape[0], dtype=float)
    total = E.sum(axis=0)
    dev = float(np.max(np.abs(total - 1.0)))
    ctx.computed("outcomes", int(E.shape[0]), "povm.POVM.elements")
    ctx.computed("max |Σ_k Π_k(n) − 1|", dev, "povm.POVM.elements", fmt=".2g")
    src = "povm.POVM.elements"

    def ticks(m: int) -> tuple[tuple[float, str], ...]:
        step = 1 if m <= 7 else 2 if m <= 15 else 5 if m <= 40 else \
            next((s for s in (10, 20, 50, 100, 200, 500, 1000) if m / s <= 8), 1000)
        return tuple((float(v), str(v)) for v in range(0, m, step))
    # the outcomes the drawn photon numbers reach
    reach = np.flatnonzero(E.max(axis=1) > 1e-9)
    k_top = int(reach.max()) if reach.size else E.shape[0] - 1
    if k_top + 1 < E.shape[0]:
        ctx.computed("outcomes drawn", k_top + 1, src,
                     text=f"outcomes drawn to k = {k_top}: the {E.shape[0] - k_top - 1} above it have probabilities "
                          f"below 1e-9 for n ≤ {n_max}")
    # what the detector counts
    who = "electrons" if "electron" in str(getattr(povm, "name", "")) else "photons"
    img = Plot("matrix", (Series("image", {"x": n, "y": k[: k_top + 1], "z": E[: k_top + 1]}, "ink", src,
                                 cmap="sequential"),),
               Axis(f"{who} n", ticks=ticks(n.size)), Axis("outcome k", ticks=ticks(k_top + 1)),
               title="Π_k(n) = ⟨n|Π_k|n⟩", colorbar="Π_k(n)", legend=False)
    # the curves: every outcome of a POVM with up to four, else four spread over the outcomes that carry the counts
    carry = np.flatnonzero(E.max(axis=1) >= 0.05)
    k_main = int(carry.max()) if carry.size else k_top
    picks = list(range(E.shape[0])) if E.shape[0] <= 4 else \
        sorted({int(round(v)) for v in np.linspace(0.0, max(k_main, 3), 4)})
    curves = [curve(n, E[i], src, role="quantum", label=f"Π_{i}(n)", style=_STYLES[j % 3],
                    weight="thin" if j < 3 else "fine", anchor="elements") for j, i in enumerate(picks)]
    curves += [Series("scatter", {"x": n, "y": E[i]}, "quantum", src) for i in picks]   # n is an integer
    # the sum's entry short: the title says over how many outcomes
    curves.append(curve(n, total, src, role="ink", label="Σ_k Π_k(n)", style="dotted", anchor="elements"))
    first = picks == list(range(len(picks)))
    rest = "" if len(picks) == E.shape[0] else \
        f" (the first {len(picks)} of {E.shape[0]})" if first else f" ({len(picks)} of {E.shape[0]})"
    lines = Plot("elements", tuple(curves), Axis(f"{who} n"), Axis("Π_k(n)", limits=(0.0, 1.32)),
                 title=f"the elements{rest} and the sum over all {E.shape[0]} outcomes"
                 if len(picks) < E.shape[0] else "the elements and their sum")
    checks = (check("max |Σ_k Π_k(n) − 1|", dev, (0.0, 1e-9), "function:povm.POVM.elements"),)
    drawn = "the first outcomes" if first else "outcomes " + ", ".join(str(i) for i in picks)
    desc = (f"The POVM {what if what.startswith(chr(39)) else 'of ' + what + ', ' + repr(povm.name)}: its Fock-diagonal elements Π_k(n), the probability of outcome k for "
            f"n incident {who}, for n up to {n_max}, as a matrix and as curves of {drawn}, whose sum over "
            f"the {E.shape[0]} outcomes is one for every n (largest deviation {dev:.1g}).")
    return Drawn((img, lines), "Fock-diagonal elements of a phase-insensitive POVM: the outcome distribution of each "
                 "Fock state through the detector's pre-channels and kernel (POVM.elements)", desc, checks=checks,
                 title=(f"the POVM {what}" if what.startswith("'") else f"the POVM of {what}"), ncols=2)


register_mechanism(MechanismView(
    name="povm_elements", area=7, title="the elements of a detector's POVM",
    applies_to=("povm.POVM", "measure.ClickDetector", "measure.PNRDetector", "scenario:detector/click",
                "scenario:detector/pnr", "scenario:detector/electron_counter", "scenario:detector/homodyne"),
    computes_with=("povm.POVM", "povm.POVM.elements", "povm.POVM.probability", "measure.ClickDetector",
                   "measure.PNRDetector", "povm.from_click_detector", "povm.from_pnr", "povm.from_electron_counter",
                   "povm.from_homodyne", "states.GaussianState.vacuum", "states.GaussianState.squeezed_vacuum",
                   "states.coherent_pn"),
    builder=f"{_MOD}:povm_elements",
    params=(ViewParam("detector", "click", choices=("click", "pnr", "electron_counter", "homodyne"),
                      sources=("scenario:detector.kind",)),
            ViewParam("efficiency", 0.6, bounds=(0.3, 1.0), symbol="η",
                      sources=("efficiency", "scenario:detector.params.efficiency")),
            ViewParam("dark_count_prob", 0.01, bounds=(0.0, 0.05), symbol="p_dark",
                      sources=("dark_count_prob", "scenario:detector.params.dark_count_prob")),
            ViewParam("n_detectors", 1, bounds=(1, 8), symbol="detectors",
                      sources=("scenario:detector.params.n_detectors",)),
            ViewParam("resolution_sigma", 0.3, bounds=(0.0, 0.5), symbol="σ_res",
                      sources=("resolution_sigma", "scenario:detector.params.resolution_sigma")),
            ViewParam("n_max", 12, bounds=(4, 20), symbol="n up to"),
            ViewParam("theta", 0.0, unit="rad", symbol="θ", sources=("scenario:detector.params.theta",)),
            ViewParam("r", 0.5, bounds=(0.1, 1.0), symbol="r", doc="the squeezing of the homodyne example state")),
    validity=("function:povm.POVM.elements", "model:phase-insensitive POVM, diagonal in the Fock basis"),
    equations=(r"$\Pi_k(n) = \langle n|\Pi_k|n\rangle = P(k\,|\,n),\quad \sum_k \Pi_k(n) = 1$",
               r"${\rm click:}\ \Pi_0(n) = (1 - p_d)(1 - \eta)^n$",
               r"${\rm PNR:}\ \Pi_k(n) = \sum_m A_{mk}\binom{n}{m}\eta^m(1-\eta)^{n-m}$"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_povm_elements_closed_forms", release="2.33.0",
    notebooks=('0.6', '2.10', '3.4', '6.9', '7.1', '7.2'), cold_ms=11.0))
