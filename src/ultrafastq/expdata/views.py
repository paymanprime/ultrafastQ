# SPDX-License-Identifier: MIT
"""The views this package provides to the visual layer: the mechanism view ``inference_chain`` and the result views
``detector_reconstruction`` and ``inference_result``.

The visual layer (layer 3) may not import this package (layer 4), so it defines its views here and registers them
with :func:`ultrafastq.viz.register_mechanism` and :func:`ultrafastq.viz.register_result_view` when it is imported
(``viz.result_views.PROVIDED`` lists the two result views before). The builders return plain data: a quantum-streaking
certification from the data to the certificate; a detector reconstruction (``reconstruct_detector``'s report, with
its POVM elements and the probes' frequencies when given); a posterior of ``posterior_sample`` against the fit and
the truth when given. Registering imports no matplotlib.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

__all__ = ["inference_chain", "VIEW", "detector_reconstruction", "inference_result", "RESULT_VIEWS"]

_AU_FS = 2.4188843265857e-2


def inference_chain(ctx: Any) -> Any:
    """Data → model → posterior → certificate for the squeezing of a streaked IR mode: the electrons of each delay
    drawn from the exact spectrogram, the exact-likelihood fit and its posterior, and the certificate's z test.

    A generic chain (``analysis.bayesian_inference``, ``uq.converge``) on a linear-Gaussian toy problem is not
    drawn: its data would be made up by the view, and the views draw only what the library computes.
    Its anchor, the grid posterior equal to the analytic one (1.7 × 10⁻¹⁶), is a library test
    (``tests/test_bayes_linear_gaussian.py``)."""
    from ..viz.mechanisms import Drawn
    from ..viz.mechanisms.panels import curve, lab, mark
    from ..viz.mechanisms.validity import capability_check, verdict_check
    from ..viz.scene import Axis, Plot, Series
    omega, kappa, s0 = float(ctx["omega"]), float(ctx["coupling"]), float(ctx["sigma0_sq"])
    n_e, conf = int(ctx["electrons_per_delay"]), float(ctx["confidence"])
    if ctx.obj is not None:
        state = ctx.obj
        what = "the given state"
    else:
        r, alpha = float(ctx["r"]), float(ctx["alpha"])
        state = ctx.method(ctx.call("states.GaussianState.squeezed_vacuum", r), "displaced")(alpha)
        what = f"a displaced squeezed state (r = {r:g}, α = {alpha:g})"
    truth = float(ctx.call("observables.evaluate", "min_variance", state).value)
    delays = np.linspace(0.0, float(ctx["n_periods"]) * 2.0 * np.pi / omega, int(ctx["n_delays"]))
    exact = ctx.call("quantum_streaking.streaking_trace", state, delays, omega=omega, coupling=kappa, sigma0_sq=s0)
    data = ctx.call("expdata.sample_streaking_counts", exact, n_e, np.random.default_rng(int(ctx["seed"])))
    fit = ctx.call("expdata.mle_fit", data, conf)
    post = ctx.call("expdata.posterior_sample", data, n_samples=int(ctx["n_samples"]), burn=int(ctx["burn"]),
                    rng=np.random.default_rng(int(ctx["seed"]) + 1))
    cert = ctx.call("expdata.certify_squeezing_with_confidence", data, confidence=conf)
    reg = ctx.call("quantum_streaking.certification_regime", kappa, s0, omega)
    rho = float(reg["vacuum_to_width_ratio"])
    # the impulsive model's own limit: a photoelectron of width σ₀ lasts at least τ = 1/(2 p₀ σ₀) (transform limit);
    # the library's release-time model at that duration gives the V_min such an electron would see
    p0 = 2.0                                                          # streaking_trace's p₀
    tau_tl = 1.0 / (2.0 * p0 * np.sqrt(s0))
    smear = ctx.call("quantum_streaking.streaking_trace", state, delays, omega=omega, coupling=kappa, sigma0_sq=s0,
                     wavepacket={"tau_e": tau_tl})
    v_tl = float(np.min((np.asarray(smear["var_p"], float) - s0) / kappa**2))
    bias = (v_tl - truth) / truth
    vmin, se = float(fit["v_min"]), float(fit["se_v_min"])
    lo, hi = (float(v) for v in post["v_min_ci_95"])
    ctx.computed("V_min (MLE)", vmin, "expdata.mle_fit", fmt=".4f", text=f"V_min = {vmin:.4f} ± {se:.4f} (MLE)")
    ctx.computed("95 % posterior interval", (lo, hi), "expdata.posterior_sample", fmt=".4f",
                 text=f"posterior 95 %: [{lo:.4f}, {hi:.4f}] ({int(ctx['n_samples'])} draws, effective sample size "
                      f"{float(post['ess_v_min']):.0f})")
    ctx.computed("true V_min", truth, "observables.evaluate", fmt=".4f", text=f"true V_min = {truth:.4f}")
    ctx.computed("ρ = κ²/2σ₀²", rho, "quantum_streaking.certification_regime", fmt=".3g")
    ctx.computed("V_min at the transform limit", v_tl, "quantum_streaking.streaking_trace", fmt=".4f",
                 text=f"V_min seen by a transform-limited photoelectron (τ_e = {tau_tl * _AU_FS * 1e3:.0f} as): "
                      f"{v_tl:.4f}, {100 * bias:+.1f} % from the truth")
    ctx.computed("certified", bool(cert["certified"]), "expdata.certify_squeezing_with_confidence",
                 text=f"certified at a nominal {100 * conf:.0f} %: {bool(cert['certified'])} (z = {float(cert['z']):.1f}; "
                      f"its moment fit V_min = {float(cert['var_min']):.4f} ± {float(cert['se_var_min']):.4f})")

    d_fs = np.asarray(data["delays"], float) * _AU_FS
    pd = Plot("data",
              (Series("scatter", {"x": d_fs, "y": np.asarray(data["var_p"], float)}, "electron",
                      "expdata.sample_streaking_counts",
                      label=lab(f"sample variance, {n_e} electrons per delay", "expdata.sample_streaking_counts",
                                anchor="data")),
               curve(np.asarray(exact["delays"], float) * _AU_FS, exact["var_p"], "quantum_streaking.streaking_trace",
                     role="quantum", label="the exact spectrogram's variance", style="dashed", anchor="data")),
              Axis("delay τ (fs)"), Axis("momentum variance (a.u.)",
                                         limits=(0.0, 1.45 * float(np.max(data["var_p"])))),
              title="1 · data: electrons drawn at each delay", span=2)
    v = np.asarray(post["v_min"], float)
    edges = np.linspace(min(v.min(), truth) - 0.004, max(v.max(), truth) + 0.004, int(ctx["n_bins"]) + 1)
    h, _ = np.histogram(v, bins=edges, density=True)
    mid = 0.5 * (edges[1:] + edges[:-1])
    pp = Plot("posterior",
              (Series("bars", {"x": mid, "y": h, "width": np.full(mid.size, 0.92 * (edges[1] - edges[0]))}, "electron",
                      "expdata.posterior_sample"),),
              Axis("minimum quadrature variance V_min"), Axis("posterior density", limits=(0.0, 1.5 * float(h.max()))),
              marks=(mark("span", (lo, hi), "95 %", "expdata.posterior_sample", anchor="posterior", role="electron"),
                     mark("vline", (truth,), f"true {truth:.4f}", "observables.evaluate", anchor="posterior",
                          role="quantum"),
                     mark("point", (vmin, 0.08 * float(h.max())), f"MLE {vmin:.4f}", "expdata.mle_fit",
                          anchor="posterior", role="ink", style="solid")),
              title="2 · fit and posterior", legend=False)
    db = float(cert["db_below_shot_noise"])
    db_lo = float(cert["db_lower_bound"])
    to_db = lambda x: 10.0 * np.log10(0.5 / x)                         # noqa: E731  (vacuum ½: the shot noise)
    rows = Plot("certificate",
                (Series("segments", {"x0": np.array([db_lo, to_db(hi)]), "y0": np.array([2.0, 1.0]),
                                     "x1": np.array([db, to_db(lo)]), "y1": np.array([2.0, 1.0])}, "electron",
                        "expdata.certify_squeezing_with_confidence"),
                 Series("scatter", {"x": np.array([db, to_db(float(post["v_min_median"])), to_db(truth)]),
                                    "y": np.array([2.0, 1.0, 0.0])}, "electron",
                        "expdata.certify_squeezing_with_confidence")),
                Axis("squeezing below shot noise (dB)", limits=(-0.4, 1.35 * max(db, to_db(lo), to_db(truth)))),
                Axis("", limits=(-0.6, 2.6), ticks=((2.0, f"z test, nominal {100 * conf:.0f} %: ≥ {db_lo:.2f} dB"),
                                                     (1.0, "posterior 95 %"), (0.0, "truth"))),
                marks=(mark("vline", (0.0,), "shot noise", "expdata.certify_squeezing_with_confidence",
                            anchor="certificate", role="quiet"),),
                title="3 · certificate", legend=False)
    from ..viz.mechanisms.validity import check
    checks = (capability_check("quantum_streaking.streaking_trace", "rho", rho, name="ρ"),
              check("V_min bias at the transform limit", bias, (-0.1, 0.1),
                    "function:quantum_streaking.streaking_trace"),
              verdict_check("z test", "anticonservative at small counts", "function:expdata.certify_squeezing_with_confidence",
                            {"anticonservative at small counts": "edge"}))
    desc = (f"A squeezing certificate from quantum streaking of {what}: {n_e} electrons drawn at each of "
            f"{int(ctx['n_delays'])} delays from the exact spectrogram, the exact-likelihood fit V_min = {vmin:.4f} ± "
            f"{se:.4f} against the true {truth:.4f}, its posterior with the 95 % interval [{lo:.4f}, {hi:.4f}], and "
            f"the z test's certificate from its own moment fit, {db:.2f} dB below shot noise with a nominal "
            f"{100 * conf:.0f} % lower bound of {db_lo:.2f} dB. A transform-limited photoelectron of this width "
            f"(τ_e = {tau_tl * _AU_FS * 1e3:.0f} as) would see V_min = {v_tl:.4f}.")
    notes = (f"The certificate's own warning: {cert['calibration_note']}.",)
    return Drawn((pd, pp, rows), "impulsive single-mode streaking, which needs the photoelectron short against 1/ω "
                 "(checked at its transform limit); Gaussian per-delay momenta; the exact likelihood of the sample "
                 "variances; a flat prior on the physical region", desc, checks=checks,
                 title="from data to a certificate", ncols=2, notes=notes)


def _register() -> Any:
    from ..viz.mechanisms import MechanismView, ViewParam, register_mechanism
    view = MechanismView(
        name="inference_chain", area=7, title="from data to a certificate", applies_to=("states.GaussianState",),
        computes_with=("states.GaussianState.squeezed_vacuum", "states.GaussianState.displaced",
                       "observables.evaluate", "quantum_streaking.streaking_trace", "expdata.sample_streaking_counts",
                       "expdata.mle_fit", "expdata.posterior_sample", "expdata.certify_squeezing_with_confidence",
                       "quantum_streaking.certification_regime"),
        builder="ultrafastq.expdata.views:inference_chain",
        params=(ViewParam("r", 0.3, bounds=(0.1, 0.6), symbol="r"),
                ViewParam("alpha", 0.5, bounds=(0.2, 1.0), symbol="α",
                          doc="a small coherent amplitude: a bright mean field blurs the variance over the release "
                              "times of a finite photoelectron"),
                ViewParam("omega", 0.057, unit="a.u.", symbol="ω"),
                ViewParam("coupling", 0.08, bounds=(0.06, 0.1), symbol="κ"),
                ViewParam("sigma0_sq", 0.01, symbol="σ₀²",
                          doc="the intrinsic photoelectron width: ρ = κ²/2σ₀² = 0.32, the case study of "
                              "certification_regime and of the paper; a transform-limited photoelectron that wide lasts "
                              "2.5 a.u. (60 as), short against 1/ω, as the impulsive model needs"),
                ViewParam("n_delays", 96, symbol="delays"), ViewParam("n_periods", 4.0, symbol="IR periods"),
                ViewParam("electrons_per_delay", 300, bounds=(200, 2000), symbol="electrons per delay"),
                ViewParam("seed", 1, symbol="seed"),
                ViewParam("n_samples", 1500, symbol="posterior samples"), ViewParam("burn", 400, symbol="burn-in"),
                ViewParam("confidence", 0.95, symbol="confidence"), ViewParam("n_bins", 30, symbol="bins")),
        validity=("capability:quantum_streaking.streaking_trace", "function:quantum_streaking.streaking_trace",
                  "function:expdata.certify_squeezing_with_confidence",
                  "model:impulsive single-mode streaking, Gaussian momenta, exact likelihood"),
        equations=(r"$(n_i - 1)s_i^2/V_i \sim \chi^2_{n_i - 1},\quad V_i = \sigma_0^2 + \kappa^2 f_i^2\,"
                   r"(c_0 + c_2\cos 2\omega\tau_i + s_2\sin 2\omega\tau_i)$",
                   r"$V_{\min} = (c_0 - |c_{2\omega}|)/\kappa^2,\quad z = (\frac{1}{2} - \hat V_{\min})/{\rm SE}$",
                   r"$\tau_e \geq 1/(2p_0\sigma_0):\ $ the $2\omega$ modulation keeps $e^{-2\omega^2\tau_e^2}$"),
        anchor="tests/test_viz_mechanisms_anchors.py::test_inference_chain_recovers_the_squeezing",
        release="2.33.0", provider="ultrafastq.expdata", notebooks=('3.10', '7.8', '7.9'), cold_ms=69.0)
    register_mechanism(view)
    return view


VIEW = _register()


# ---------------------------------------------------------------------------------------------------------------------
# result views
# ---------------------------------------------------------------------------------------------------------------------

_STYLES = ("solid", "dashed", "dotted")


def detector_reconstruction(report: Any, *, theta: Any = None, alphas: Any = None, frequencies: Any = None,
                            model: Any = None) -> Any:
    """A detector reconstructed from coherent probes (``reconstruct_detector``, ``reconstruct_povm``): its report's
    diagnostics on a log axis, each against its own criterion as the badge checks it (the condition number against the
    refusal at 10¹⁰, the rank against the parameters per element, 1 − the fidelity to a model against 0.05; the data
    misfit has none); with ``theta=`` its POVM elements θ_kn against n, and with ``model=`` (the elements the fidelity
    was computed against) those quiet and dashed beside them; with ``alphas=`` and ``frequencies=`` the measured
    frequencies of each probe (points) beside those the reconstruction predicts (lines), the outcomes named (a click
    detector's "no click", "click") and told apart by line style."""
    from ..viz.mechanisms.panels import diagnostic_panel, lab
    from ..viz.mechanisms.validity import check
    from ..viz.result_views.common import ResultParts, computed, param
    from ..viz.scene import Axis, Plot, Series
    from .detector_tomography import probe_matrix
    src = "expdata.detector_tomography.TomographyReport"
    n_par = None if theta is None else int(np.asarray(theta).shape[1])
    cond = max(float(report.condition_number), 1.0)
    rows = [("residual (rms)", float(report.residual), None, "unknown", f"{src}.residual"),
            ("condition number (refusal 1e10)", cond, 1e10,
             check("log10 condition number", float(np.log10(cond)), (0.0, 10.0), src).status,
             f"{src}.condition_number"),
            ("rank of the probes" + (f" (needs {n_par})" if n_par else ""), float(report.rank),
             float(n_par) if n_par else None, "inside" if report.identified else "outside", f"{src}.rank")]
    if report.fidelity_to_model is not None:
        inf = max(1.0 - float(report.fidelity_to_model), 0.0)
        rows.append(("1 − fidelity to the model (limit 0.05)", inf, 0.05,
                     check("1 − fidelity", inf, (0.0, 0.05), src).status, f"{src}.fidelity_to_model"))
    panels: list[Any] = [diagnostic_panel("diagnostics", rows, title="the reconstruction's report", log=True)]
    params = [param(f"{report.n_probes} probes", int(report.n_probes), f"{src}.n_probes", provenance="stated"),
              param(f"regularization λ = {report.regularization:g}", float(report.regularization),
                    f"{src}.regularization", provenance="stated"),
              param("identified by the data" if report.identified else "NOT identified: completed by the prior",
                    bool(report.identified), f"{src}.identified", provenance="stated")]
    if theta is not None:
        T = np.asarray(theta, float)
        n = np.arange(T.shape[1], dtype=float)
        labels = tuple(getattr(report, "outcome_labels", ()) or ())
        names = [labels[k] if k < len(labels) else f"outcome {k}" for k in range(T.shape[0])]
        series = tuple(Series("line", {"x": n, "y": T[k]}, "quantum", "expdata.reconstruct_detector",
                              label=lab(f"{names[k]} (reconstructed)", "expdata.reconstruct_detector",
                                        anchor="elements"),
                              style=_STYLES[k % len(_STYLES)])  # type: ignore[arg-type]
                       for k in range(T.shape[0]))
        if model is not None:
            Mo = np.asarray(model, float)
            if Mo.shape == T.shape:
                series += tuple(Series("line", {"x": n, "y": Mo[k]}, "quiet", "the model's elements",
                                       label=lab("the model", "the model's elements", anchor="elements")
                                       if k == 0 else None, style="dashed", weight="fine")  # type: ignore[arg-type]
                                for k in range(Mo.shape[0]))
                params.append(computed(f"largest |θ − model| = {float(np.max(np.abs(T - Mo))):.2g}",
                                       float(np.max(np.abs(T - Mo))), "expdata.reconstruct_detector"))
        panels.append(Plot("elements", series, Axis("photon number n"), Axis("θ_kn = P(outcome k | n)",
                                                                             limits=(-0.02, 1.05)),
                           title="the reconstructed POVM elements"))
        params.append(computed(f"{T.shape[0]} outcomes, n ≤ {T.shape[1] - 1}", int(T.shape[0]),
                               "expdata.reconstruct_detector"))
        if alphas is not None and frequencies is not None:
            a = np.abs(np.asarray(alphas, complex)).astype(float)
            F = np.asarray(frequencies, float)
            pred = probe_matrix(a, T.shape[1] - 1) @ T.T
            order = np.argsort(a)
            series_l: list[Any] = []
            for k in range(F.shape[1]):
                series_l.append(Series("scatter", {"x": a[order] ** 2, "y": F[order, k]}, "quiet",
                                       "the measured frequencies",
                                       label=lab("measured", "the measured frequencies", anchor="fit") if k == 0
                                       else None))
                series_l.append(Series("line", {"x": a[order] ** 2, "y": pred[order, k]}, "quantum",
                                       "expdata.detector_tomography.probe_matrix",
                                       label=lab(f"{names[k]} (reconstructed)",
                                                 "expdata.detector_tomography.probe_matrix", anchor="fit"),
                                       style=_STYLES[k % len(_STYLES)]))  # type: ignore[arg-type]
            panels.append(Plot("fit", tuple(series_l), Axis("probe photon number |α|²"), Axis("frequency"),
                               title="the probes: measured and reconstructed"))
            params.append(computed(f"largest |measured − reconstructed| = {float(np.max(np.abs(F - pred))):.2g}",
                                   float(np.max(np.abs(F - pred))), "expdata.detector_tomography.probe_matrix"))
    desc = (f"A detector reconstructed from {report.n_probes} coherent probes: residual {report.residual:.3g}, "
            f"condition number {report.condition_number:.3g}, rank {report.rank}"
            + ("" if report.identified else " (not identified: the prior completes the elements)")
            + (f", fidelity {report.fidelity_to_model:.4f} to the model" if report.fidelity_to_model is not None else "")
            + ".")
    return ResultParts(tuple(panels), desc, title="a reconstructed detector", parameters=tuple(params),
                       notes=(report.note,) if report.note else (), ncols=2 if len(panels) > 1 else 1)


def inference_result(post: Any, *, fit: Any = None, truth: Optional[float] = None, data: Any = None) -> Any:
    """A posterior of ``posterior_sample``: the distribution of V_min with its median and 95 % interval, the vacuum's
    1/2 that squeezing falls below; with ``fit=`` (``mle_fit``) the maximum-likelihood value and its Fisher interval,
    an error bar under the posterior (it lies within a hair of the median: a second line beside it could not be told
    apart); with ``truth=`` the true value; with ``data=`` (the streaking counts) the sample variances against delay,
    with the fitted variance σ₀² + c₀ f² + f² (c₂ cos 2ωτ + s₂ sin 2ωτ) when the fit is given."""
    from ..viz.mechanisms.panels import lab, mark
    from ..viz.result_views.common import ResultParts, computed, param
    from ..viz.scene import Axis, Plot, Series
    src = "expdata.posterior_sample"
    v = np.asarray(post["v_min"], float)
    lo, hi = (float(x) for x in post["v_min_ci_95"])
    med = float(post["v_min_median"])
    hist, edges = np.histogram(v, bins=30, density=True)
    top = float(hist.max()) if hist.size else 1.0
    series: list[Any] = [Series("bars", {"x": 0.5 * (edges[1:] + edges[:-1]), "y": hist,
                                         "width": np.diff(edges) * 0.92}, "quantum", src,
                                label=lab("posterior of V_min", src, anchor="posterior"))]
    # the median a line up to just above the histogram, its label beside its top, so that the interval's label at
    # the top of the panel stays clear
    series.append(Series("segments", {"x0": np.array([med]), "y0": np.array([0.0]), "x1": np.array([med]),
                                      "y1": np.array([1.12 * top])}, "ink", src, weight="thin"))
    marks = [mark("span", (lo, hi), f"95 %: [{lo:.3f}, {hi:.3f}]", src, anchor="posterior", role="quantum"),
             mark("text", (med, 1.18 * top), f" median {med:.3f}", src, anchor="posterior", role="ink", value=med),
             mark("vline", (0.5,), "vacuum 1/2", "closed form: the vacuum's quadrature variance", anchor="posterior",
                  role="quiet", style="dotted", value=0.5)]
    ess = float(post["ess_v_min"])
    params = [computed(f"acceptance {float(post['acceptance']):.2f}", float(post["acceptance"]), f"{src}['acceptance']"),
              computed(f"effective sample size of V_min {ess:.0f}", ess, f"{src}['ess_v_min']"),
              param(f"prior: {post.get('prior', 'flat')}", str(post.get("prior", "flat")), "posterior_sample.prior",
                    provenance="assumed")]
    y_lo = 0.0
    if fit is not None:
        f_lo, f_hi = (float(x) for x in fit["v_min_ci_fisher"])
        # the error bar is the 95 % Fisher interval, labelled so, beside the posterior's 95 %, its label below the bar,
        # clear of the histogram
        y_e = -0.10 * top
        y_lo = -0.32 * top
        series.append(Series("segments", {"x0": np.array([f_lo]), "y0": np.array([y_e]), "x1": np.array([f_hi]),
                                          "y1": np.array([y_e])}, "ink", "expdata.mle_fit", weight="thin"))
        series.append(Series("scatter", {"x": np.array([float(fit["v_min"])]), "y": np.array([y_e])}, "ink",
                             "expdata.mle_fit"))
        marks.append(mark("text", (f_lo, -0.24 * top), f"MLE {float(fit['v_min']):.3f}, 95 % Fisher: "
                          f"[{f_lo:.3f}, {f_hi:.3f}]", "expdata.mle_fit", anchor="posterior", role="ink",
                          value=float(fit["v_min"])))
        params.append(computed(f"Fisher interval [{f_lo:.4f}, {f_hi:.4f}]", float(fit["v_min"]),
                               "expdata.mle_fit['v_min_ci_fisher']"))
    if truth is not None:
        marks.append(mark("vline", (float(truth),), f"truth {float(truth):.3f}", "the true value given",
                          anchor="posterior", role="quiet", style="dashed", value=float(truth)))
    panels: list[Any] = [Plot("posterior", tuple(series), Axis("V_min"),
                              Axis("density", limits=(y_lo, 1.55 * top)), marks=tuple(marks),
                              title="the posterior of the minimum variance", legend=False)]
    if data is not None:
        d = np.asarray(data["delays"], float) * _AU_FS
        dseries: list[Any] = [Series("scatter", {"x": d, "y": np.asarray(data["var_p"], float)}, "electron",
                                     "expdata.sample_streaking_counts",
                                     label=lab("sample variance per delay", "expdata.sample_streaking_counts",
                                               anchor="data"))]
        if fit is not None:
            from .inference import _design
            model = _design(data) @ np.asarray(fit["beta"], float) + float(data["sigma0_sq"])
            dseries.append(Series("line", {"x": d, "y": model}, "ink", "expdata.mle_fit (the fitted variance)",
                                  label=lab("fitted variance (MLE)", "expdata.mle_fit (the fitted variance)",
                                            anchor="data")))
        yv = np.asarray(data["var_p"], float)
        span_ = float(np.ptp(yv)) or 1.0
        panels.append(Plot("data", tuple(dseries), Axis("delay (fs)"),
                           Axis("var p (a.u.)", limits=(float(yv.min()) - 0.05 * span_, float(yv.max()) + 0.32 * span_)),
                           title="the data", legend=fit is not None))
    desc = (f"The posterior of V_min from {v.size} samples (effective sample size {ess:.0f}): median {med:.4f}, "
            f"95 % interval [{lo:.4f}, {hi:.4f}]"
            + (f", the MLE {float(fit['v_min']):.4f}" if fit is not None else "")
            + (f", the truth {float(truth):.4f}" if truth is not None else "") + ".")
    return ResultParts(tuple(panels), desc, title="an inference's posterior", parameters=tuple(params),
                       ncols=2 if len(panels) > 1 else 1)


#: the examples of the two result views: the producer's call, then the view drawn, as the gallery prints them and the
#: baselines ``res_<view>`` draw them (``ultrafastq.viz.snippets``)
_DETECTOR_EXAMPLE = '''from ultrafastq.expdata import reconstruct_detector
from ultrafastq.expdata.detector_tomography import click_povm_model, probe_matrix
from ultrafastq.measure import ClickDetector
from ultrafastq.povm import from_click_detector

# a click detector of efficiency 0.6 reconstructed from 40 coherent probes (|α|² from 0.05 to 6); the frequencies of
# the true detector are computed to n = 60, so that the reconstruction on n ≤ 12 meets its own truncation
povm = from_click_detector(ClickDetector(efficiency=0.6))
alphas = np.sqrt(np.linspace(0.05, 6.0, 40))
F = probe_matrix(alphas, 60) @ click_povm_model(0.6, 60).T
model = click_povm_model(0.6, 12)
T, report = reconstruct_detector(povm.adjoint(alphas, 12), F, model=model)
viz.draw(report, theta=T, alphas=alphas, frequencies=F, model=model)'''

_INFERENCE_EXAMPLE = '''from ultrafastq import quantum_streaking as Q
from ultrafastq.expdata import mle_fit, posterior_sample, sample_streaking_counts
from ultrafastq.states import GaussianState

# a displaced squeezed state (r = 0.3, α = 0.5) streaked with σ₀² = 0.01: 300 electrons at each of 96 delays drawn
# from the exact spectrogram, the posterior of V_min, the maximum-likelihood fit and the true e⁻²ʳ/2
state = GaussianState.squeezed_vacuum(0.3).displaced(0.5)
delays = np.linspace(0, 4 * 2 * np.pi / 0.057, 96)
trace = Q.streaking_trace(state, delays, omega=0.057, coupling=0.08, sigma0_sq=0.01)
data = sample_streaking_counts(trace, 300, np.random.default_rng(1))
posterior = posterior_sample(data, n_samples=1500, burn=400, rng=np.random.default_rng(2))
viz.draw(posterior, fit=mle_fit(data), truth=float(np.exp(-0.6) / 2.0), data=data)'''


def _register_results() -> tuple[Any, ...]:
    from ..viz.result_views import ResultView, register_result_view
    views = (
        ResultView(name="detector_reconstruction", applies_to=("expdata.detector_tomography.TomographyReport",),
                   producers=("expdata.reconstruct_detector", "expdata.reconstruct_povm"),
                   builder="ultrafastq.expdata.views:detector_reconstruction",
                   panels=("diagnostic_panel",), validity="statement",
                   anchor="tests/test_viz_result_views.py::test_expdata_provides_its_views",
                   provider="ultrafastq.expdata", group="report",
                   title="a detector reconstructed from its probes: the POVM elements and their fidelity",
                   example=_DETECTOR_EXAMPLE),
        ResultView(name="inference_result", applies_to=("dict:expdata.posterior_sample",),
                   producers=("expdata.posterior_sample",),
                   keys=frozenset(("beta_samples", "v_min", "ess_v_min", "v_min_ci_95")),
                   builder="ultrafastq.expdata.views:inference_result", panels=(),
                   anchor="tests/test_viz_result_views.py::test_expdata_provides_its_views",
                   provider="ultrafastq.expdata", group="function",
                   title="an inference's posterior against its data", example=_INFERENCE_EXAMPLE),
    )
    for v in views:
        register_result_view(v)
    return views


RESULT_VIEWS = _register_results()
