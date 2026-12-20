# SPDX-License-Identifier: MIT
"""The clamp questions: the ensemble cutoff of a quantum-driven harmonic spectrum (the observable of the paper's clamp).

``ensemble_cutoff`` averages the single-emitter response over the driver's quantum state
(:func:`ultrafastq.experiment.run_experiment`) and reads the −25 dB end of the ensemble spectrum.

**Value.** The end (harmonic order) as the scenario's detector records it. With a spectrometer, its response,
resolution and dynamic range act on the ensemble spectrum and on every bootstrap replica, then the same measure is
applied. Without a detector, the ideal spectrum is used. When the spectrometer's floor (its dynamic range below the
maximum) lies above the −25 dB level, the measure cannot be read on the record. The answer then gives the end by the
spectrometer's own criterion (where the record meets its floor), with the status ``detector-limited``.

**Uncertainty.**
* **statistical:** the central bootstrap interval of the end over resampled shots (the ensemble estimators; coverage 68 %
  by default);
* **definition:** the end at −20 and at −30 dB against the −25 dB end. It is a range, never combined: it states
  how much the threshold choice moves the number. A threshold end is used only where it is readable (end status
  ``ok``); behind a detector floor the deeper threshold may not be;
* **numerical** (with ``certify=True``): the change of the end between the two finest time samplings of a schedule
  of samples per cycle, run with common random numbers (the same seed), so the change is the discretization alone; and,, the shot certificate of the certificate policy (``certify_seeds`` seeds at n and 2n shots).

**Validity diagnostics.**
* the effective sample size of the weighted shots;
* the estimator: the midpoint nodes (``"nodes"``) are biased low in the tail and give no interval;
* the status of the end: ``ok``; ``capped`` means within reach of the top of the sampled range. Without a
  given ``pts_per_cycle`` the sampling starts at the headroom for the cutoff at three times the mean intensity and
  is raised 1.5-fold while the end is capped (up to ``max_pts_per_cycle``); the history is in the provenance;
* the operator-ordering validity of the average for the driver (``run_experiment``'s ``validity``).

**Route.** ``auto`` takes the trajectory level for multimode BSV, which samples the temporal modes; the intensity level
keeps only the total-intensity law. It takes the intensity level otherwise, which samples the exact intensity law of
single-mode or classical-statistics drivers.
"""
from __future__ import annotations

import numpy as np

from ..scenario import Param
from ..uq import Contribution
from .core import Question, QuestionRoute, register_question, register_question_route, requirement

__all__ = ["ensemble_cutoff_question"]

_ROUTES = ("ensemble-intensity", "ensemble-trajectory")


def _choose_route(sc, vals, model):
    d = sc.driver
    if d.kind == "bsv" and int(d.param("n_modes")) > 1:
        return ("ensemble-trajectory", "multimode BSV: the trajectory level samples the temporal modes; the intensity level keeps "
                                       "only the total-intensity law")
    return ("ensemble-intensity", "single-mode or classical-statistics driver: the intensity level samples the exact intensity law")


def _cutoff_order(sc) -> float:
    d = sc.driver
    return (sc.target.ionization_potential + 3.17 * d.ponderomotive_au) / d.omega_au


def _run(sc, vals, route, pts_per_cycle):
    from ..ensembles.estimators import end_with_uncertainty
    from ..experiment import _gamma_shape, run_experiment
    from ..semiclassical.sfa import spectrum_cutoff
    built = sc.build()
    mode = "intensity" if route == "ensemble-intensity" else "trajectory"
    est = None if vals["estimator"] == "nodes" else {"method": vals["estimator"], "kappa": vals["kappa"], "n_boot": vals["n_boot"]}
    degenerate_bsv = type(built.driver).__name__ == "BSVDriver" and getattr(built.driver, "statistics", "degenerate") == "degenerate"
    if est is not None and ((mode == "intensity" and _gamma_shape(built.driver) is None) or (mode == "trajectory" and not degenerate_bsv)):
        est = None                    # the estimators sample a Gamma law (intensity level) or degenerate BSV waveforms (trajectory
        # level): other drivers take the node quadrature
    if est is not None and est["kappa"] is None:
        del est["kappa"]
    res = run_experiment(built.driver, built.medium, built.E0_au, built.omega_au, n_samples=vals["n_samples"], mode=mode,
                         rng=np.random.default_rng(vals["seed"]), estimator=est, n_cycles=sc.driver.n_cycles, pts_per_cycle=pts_per_cycle)
    h = np.asarray(res["harmonics"], float)
    S = np.asarray(res["spectrum"], float)
    reps = None if est is None else np.asarray(res["estimate"]["replicas"], float)
    band = (11.0, max(_cutoff_order(sc), 12.0))
    spectro = getattr(built.detector, "record", None) if built.detector is not None else None
    ideal_end, ideal_iv, ideal_status = end_with_uncertainty(h, S, reps, plateau_band=band, coverage=vals["coverage"])
    detector_end, detector_iv = None, (float("nan"), float("nan"))
    if spectro is not None:
        rec = spectro(h, S)
        S_used = np.asarray(rec["recorded"], float)
        rec_reps = None if reps is None else [spectro(h, r) for r in reps]
        reps_used = None if rec_reps is None else np.array([np.asarray(x["recorded"], float) for x in rec_reps])
        detector_end = float(rec["end_order"])
        if rec_reps is not None:
            de = np.array([float(x["end_order"]) for x in rec_reps])
            detector_iv = tuple(float(v) for v in np.nanquantile(de, [(1 - vals["coverage"]) / 2, (1 + vals["coverage"]) / 2]))
    else:
        S_used, reps_used = S, reps
    end, (lo, hi), status = end_with_uncertainty(h, S_used, reps_used, plateau_band=band, coverage=vals["coverage"])
    if spectro is not None and ideal_status == "ok" and status == "capped":
        # the detector's floor (dynamic range) lies above the -25 dB level: the measure cannot be read on the record;
        # the end is the detector's own (where the record meets its floor), flagged
        end, (lo, hi), status = detector_end, detector_iv, "detector-limited"
    from ..semiclassical.sfa import measured_end
    m20 = measured_end(h, S_used, plateau_band=band, drop_db=20.0)
    m30 = measured_end(h, S_used, plateau_band=band, drop_db=30.0)
    e20 = float(m20.value) if m20.status == "ok" else float("nan")        # a threshold end is used only where readable
    e30 = float(m30.value) if m30.status == "ok" else float("nan")
    coh = built.medium.response(built.E0_au, built.omega_au, n_cycles=sc.driver.n_cycles, pts_per_cycle=pts_per_cycle)
    hc, Sc = np.asarray(coh["harmonics"], float), np.asarray(coh["spectrum"], float)
    Sc_used = np.asarray(spectro(hc, Sc)["recorded"], float) if spectro is not None else Sc
    coh_end = float(spectrum_cutoff(hc, Sc_used, plateau_band=band))
    return {"res": res, "end": float(end), "interval": (float(lo), float(hi)), "status": status, "e20": e20, "e30": e30,
            "threshold_status": {"-20 dB": m20.status, "-30 dB": m30.status},
            "ideal_end": float(ideal_end), "ideal_interval": ideal_iv, "ideal_status": ideal_status, "detector_end": detector_end,
            "coherent_end": coh_end, "band": band, "mode": mode, "estimator": est}


def _initial_pts_per_cycle(sc) -> int:
    """The headroom for the three-step cutoff at three times the mean intensity (a start for the adaptation)."""
    from ..semiclassical.sfa import headroom_pts_per_cycle
    d = sc.driver
    nc3 = (sc.target.ionization_potential + 3.17 * 3.0 * d.ponderomotive_au) / d.omega_au
    return headroom_pts_per_cycle(nc3)


def _answer(sc, vals, route, model):
    ppc = vals["pts_per_cycle"]
    auto = ppc is None
    if auto:
        ppc = _initial_pts_per_cycle(sc)
    r = _run(sc, vals, route, ppc)
    history = [(ppc, r["ideal_status"])]
    while auto and r["ideal_status"] == "capped" and ppc < vals["max_pts_per_cycle"]:   # sampling headroom: the computed spectrum
        ppc = min(int(vals["max_pts_per_cycle"]), int(np.ceil(1.5 * ppc / 2)) * 2)
        r = _run(sc, vals, route, ppc)
        history.append((ppc, r["ideal_status"]))
    end, (lo, hi) = r["end"], r["interval"]
    contributions = []
    if np.isfinite(lo) and np.isfinite(hi):
        contributions.append(Contribution("ensemble sampling", "statistical", max(end - lo, 0.0), max(hi - end, 0.0),
                                          note=f"central {100 * vals['coverage']:.0f} % bootstrap interval over resampled shots"))
    readable = [e for e in (r["e20"], r["e30"]) if np.isfinite(e)]
    if r["status"] != "detector-limited" and readable:
        unread = [k for k, st in r["threshold_status"].items() if st != "ok"]
        contributions.append(Contribution("end threshold (−20 to −30 dB)", "definition", max(end - min(readable + [end]), 0.0),
                                          max(max(readable + [end]) - end, 0.0),
                                          note="the −25 dB end against the readable ends at −20 and −30 dB"
                                               + (f"; not readable: {', '.join(unread)}" if unread else "")))
    est = r["res"].get("estimate") if isinstance(r["res"], dict) else None
    ess = float(est["ess"]) if est is not None else float("nan")
    order_validity = r["res"].get("validity", {}) if isinstance(r["res"], dict) else {}
    diagnostics = {
        "effective_sample_size": (ess, vals["min_ess"], bool(np.isfinite(ess) and ess >= vals["min_ess"]) or sc.driver.kind == "coherent"),
        "unbiased_estimator": (r["estimator"]["method"] if r["estimator"] else "nodes", "importance, stratified, qmc or plain (or a coherent driver)",
                               r["estimator"] is not None or sc.driver.kind == "coherent"),
        "end_status": (r["status"], "ok", r["status"] == "ok"),
        "sampling_headroom": (r["ideal_status"], "ok", r["ideal_status"] == "ok"),
        "operator_ordering": (order_validity.get("status", "unknown"), "exact or bright-limit",
                              order_validity.get("status") in ("exact", "bright-limit")),
    }
    note = "; ".join(order_validity.get("notes", [])) if order_validity else ""
    return {"value": end, "contributions": tuple(contributions), "diagnostics": diagnostics, "validity_note": note,
            "verdict": "invalid" if r["status"] == "undefined" else None,
            "extra": {"interval": r["interval"], "end_status": r["status"], "ideal_end": r["ideal_end"],
                      "ideal_interval": r["ideal_interval"], "detector_end_order": r["detector_end"], "coherent_end": r["coherent_end"],
                      "extension_over_coherent": end - r["coherent_end"], "end_minus20db": r["e20"], "end_minus30db": r["e30"],
                      "threshold_status": r["threshold_status"],
                      "cutoff_order_mean_field": r["band"][1], "effective_sample_size": ess,
                      "kappa": None if est is None else est.get("kappa"), "ordering": order_validity},
            "provenance": {"n_samples": vals["n_samples"], "pts_per_cycle": ppc, "sampling_history": history,
                           "sampling": "adaptive (raised while the end was capped)" if auto else "fixed by the caller",
                           "seed": vals["seed"], "level": r["mode"],
                           "estimator": r["estimator"] or "nodes (midpoint)", "plateau_band": r["band"]}}


def _certify(sc, vals, route, model, parts):
    """Two certificates: the time sampling (common random numbers at every sampling) and, the Monte Carlo over shots
    that the certificate policy asks of the ensemble end (trajectory_mc: 4 seeds at n and 2n shots; the mean end over
    the seeds may move by at most ``tolerance_orders`` and its standard error at 2n must stay within it). A coherent
    driver has one node and no Monte Carlo."""
    from ..uq import converge
    from ..uq.core import Certificate
    p0 = int(parts["provenance"]["pts_per_cycle"])
    schedule = tuple(int(round(p0 * f / 2)) * 2 for f in (1.0, 1.5, 2.0))
    _, cert = converge(lambda ppc: _run(sc, vals, route, int(ppc))["end"], "pts_per_cycle", schedule, vals["tolerance_orders"],
                       note="common random numbers (same seed) at every sampling")
    change = cert.last_change if np.isfinite(cert.last_change) else 0.0
    certs = [cert]
    contribs = [Contribution.symmetric("time sampling", "numerical", change, note=f"last change over {schedule}")]
    k = int(vals["certify_seeds"])
    if k >= 2 and parts["provenance"]["estimator"] != "nodes (midpoint)" and sc.driver.kind != "coherent":
        n = int(vals["n_samples"])
        seeds = [int(vals["seed"]) + 1000 * i for i in range(k)]
        ends = {}
        for m in (n, 2 * n):
            ends[m] = [float(parts["value"]) if (m == n and s == int(vals["seed"])) else
                       _run(sc, {**vals, "n_samples": m, "seed": s}, route, p0)["end"] for s in seeds]
        mean = {m: float(np.mean(e)) for m, e in ends.items()}
        se = float(np.std(ends[2 * n], ddof=1) / np.sqrt(k))
        spread = float(np.std(ends[n], ddof=1))                   # of a single answer at the answer's shots
        tol = float(vals["tolerance_orders"])
        ok = abs(mean[2 * n] - mean[n]) <= tol and se <= tol
        certs.append(Certificate("n_samples", (n, 2 * n), (mean[n], mean[2 * n]), tol, bool(ok),
                                 note=f"the mean end over {k} seeds; at {2 * n} shots: " + ", ".join(f"{x:.2f}" for x in ends[2 * n])
                                      + f" (standard error {se:.2f}); at {n} shots: " + ", ".join(f"{x:.2f}" for x in ends[n])
                                      + f" (spread {spread:.2f})"))
        # the answer is one seed at n shots: its Monte Carlo error is the spread of single answers over the seeds
        contribs.append(Contribution.symmetric("shots (seeds)", "statistical", max(abs(mean[2 * n] - mean[n]), spread),
                                               note=f"the spread of single answers over {k} seeds at {n} shots (the mean moves by "
                                                    f"{abs(mean[2 * n] - mean[n]):.2f} from {n} to {2 * n})"))
    return tuple(certs), tuple(contribs)


ensemble_cutoff_question = register_question(Question(
    name="ensemble_cutoff", direction="clamp",
    summary="the −25 dB end of the ensemble harmonic spectrum of a quantum-driven emitter, as recorded",
    answer=_answer, certify=_certify, choose_route=_choose_route, routes=_ROUTES,
    models=("atom/sfa", "atom/tdse1d", "atom/tdse3d"),
    requires=(requirement("atomic target", lambda sc: sc.target.kind == "atom", "the ensemble cutoff is defined for atomic emitters"),
              requirement("single emitter", lambda sc: sc.medium is None,
                          "a macroscopic medium needs the collective questions; this one is single-emitter"),
              requirement("detector", lambda sc: sc.detector is None or sc.detector.kind == "spectrometer",
                          "the harmonic end is recorded by a spectrometer (or ideally)")),
    inputs={"estimator": Param(str, "importance", choices=("importance", "stratified", "qmc", "plain", "nodes")),
            "n_samples": Param(int, 128, bounds=(8, None)), "kappa": Param(float, None, optional=True, bounds=(1.0, None)),
            "n_boot": Param(int, 200, bounds=(20, None)), "seed": Param(int, 0, bounds=(0, None)),
            "pts_per_cycle": Param(int, None, optional=True, bounds=(40, None)), "max_pts_per_cycle": Param(int, 2000, bounds=(80, None)),
            "coverage": Param(float, 0.68, bounds=(0.5, 0.99)),
            "min_ess": Param(float, 20.0, bounds=(1.0, None)), "tolerance_orders": Param(float, 0.5, bounds=(0.0, None)),
            "certify_seeds": Param(int, 4, bounds=(0, None), doc="seeds of the shot certificate (0 or 1: none)")},
    evidence=("lewenstein1994", "ppt1966", "rasputnyi2024", "tdse3d_hydrogen", "tdse3d_clamp_factor", "clamp_factor_estimators",
              "cutoff_fluctuations2026"),
    output="ensemble −25 dB end (harmonic order), with the coherent end and the extension", units="harmonic order"))


# ------------------------------------------------------------------------------------------- routes
def _temporal_modes(sc, vals, parts):
    """The intensity level keeps the total-intensity law: one temporal mode, or a driver without temporal modes."""
    d = sc.driver
    if d.kind == "bsv_schmidt":
        return ("unequal Schmidt weights", "one temporal mode", False)
    if d.kind == "bsv" or (d.kind == "two_colour" and d.param("base") == "bsv"):
        M = int(d.param("n_modes"))
        return (M, 1, M == 1)
    return None


def _two_colour_phase(sc, vals, parts):
    if sc.driver.kind != "two_colour" or sc.driver.param("base") == "coherent":
        return None
    return ("the shots scale both colours", "the trajectory level", False)


_SINGLE_EMITTER = ("one emitter of the target model, which does not deplete the driver; no propagation",)
register_question_route(QuestionRoute(
    "ensemble-intensity", "run_experiment at the intensity level: the classical response averaged over the driver's intensity law",
    drivers=("coherent", "thermal", "bsv", "bsv_schmidt", "amplitude_squeezed", "phase_squeezed", "heavy_tail", "two_colour"),
    average="phase-space", photon_order=lambda sc, vals, parts: float(parts["value"]),
    conditions=(("single temporal mode (the intensity level keeps the total-intensity law)", _temporal_modes, "marginal"),
                ("two-colour phase (a fluctuating first colour moves the phase between the colours)", _two_colour_phase, "marginal")),
    assumptions=_SINGLE_EMITTER, engine_route="ensemble-intensity",
    checks=("lewenstein1994", "cutoff_fluctuations2026", "rasputnyi2024")))
register_question_route(QuestionRoute(
    "ensemble-trajectory", "run_experiment at the trajectory level: the driver's own sampled waveforms (temporal modes and phases)",
    drivers=("coherent", "thermal", "bsv", "bsv_schmidt", "two_colour"),
    average="phase-space", photon_order=lambda sc, vals, parts: float(parts["value"]),
    assumptions=_SINGLE_EMITTER, engine_route="ensemble-trajectory", checks=("cutoff_fluctuations2026", "clamp_factor_estimators")))

