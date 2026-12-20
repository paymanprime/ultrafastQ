# SPDX-License-Identifier: MIT
"""The views of the eight typed schemas of :mod:`ultrafastq.results`; ``spectrum`` also draws the dict of
``run_experiment`` (the view ``experiment``), so that a run and its typed result draw the same figure. Each view draws
what the result holds, read field by field, through the shared panels."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Literal

import numpy as np

from ..mechanisms.panels import (
    buildup_panel,
    driver_name,
    ellipse_panel,
    lab,
    mark,
    spectrum_panel,
    value_panel,
)
from ..scene import Axis, Plot, Series
from .common import ResultParts, computed, fmt, get, param

__all__ = ["spectrum", "gaussian_result", "certification", "design_estimate", "helicity_spectrum", "chain_response",
           "propagation_record", "mode_spectrum", "joint_scale"]


def _arr(v: Any) -> np.ndarray:
    return np.asarray(v, dtype=float)


def joint_scale(*curves: np.ndarray) -> float:
    """The joint normalization of curves: the largest value among them (1 when they are all zero)."""
    m = max((float(np.max(c)) for c in curves if np.size(c)), default=0.0)
    return m if m > 0 else 1.0


# ---------------------------------------------------------------------------------------------------------------------
# spectrum: results.Spectrum and the dict of run_experiment
# ---------------------------------------------------------------------------------------------------------------------

def _finite(v: Any) -> bool:
    return v is not None and np.isfinite(float(v))


def _knee_reading(result: Any) -> dict[str, Any]:
    """Which knees of a run's spectra end a plateau, by the rules the ``spectrum`` view draws them with (and
    ``plot_experiment`` titles them with), so that a title never quotes a knee the panel does not mark.

    ``knee`` is the ensemble's (or the single run's) two-segment knee, None where it ends no plateau: ``open_end``,
    an ensemble's fall-off runs to the end of the computed range (``cutoff_at_range_end``), or ``knee_past``, the knee
    lies past its own −25 dB end. ``cknee`` is the coherent drive's knee, ``same`` says the two agree (a coherent
    run), ``single`` that the result is a single run (no driver, no nodes)."""
    w_rec = get(result, "weights")
    single = get(result, "driver") is None and (w_rec is None or np.size(w_rec) <= 1) and \
        str(get(result, "mode") or "single") == "single"
    cut = get(result, "cutoff")
    knee, cknee = get(result, "cutoff_knee"), get(result, "classical_cutoff_knee")
    same = _finite(knee) and _finite(cknee) and abs(float(knee) - float(cknee)) < 0.05   # a coherent run
    # an ensemble's knee where its fall-off runs to the end of the range is no plateau's end
    open_end = bool(get(result, "cutoff_at_range_end")) and not single and not same
    # a knee past its own −25 dB end ends no plateau: the spectrum falls off from its start
    knee_past = _finite(knee) and _finite(cut) and float(knee) > float(cut) + 0.05 and not open_end
    return {"knee": float(knee) if _finite(knee) and not open_end and not knee_past else None,
            "cknee": float(cknee) if _finite(cknee) else None,
            "same": bool(same), "single": bool(single), "open_end": bool(open_end), "knee_past": bool(knee_past)}


def spectrum(result: Any, *, normalize: Literal["joint", "each", "none"] = "joint", floor: float = 1e-10,
             xlim: Any = None) -> ResultParts:
    """The spectra of a run: the ensemble average (harmonic colour) and the mean-field spectrum (quiet, dashed),
    normalized jointly by default so that their ratio is kept (``normalize="each"``: each to its own peak; ``"none"``:
    as computed), their cutoffs (the −25 dB ends of the fall-off that ``run_experiment`` returns, named so beside the
    three-step law's Ip + 3.17 Up) marked in the driver's colour, and, for an ensemble of more than one node, the nodes'
    weights against their intensity. A single run (no driver, no nodes: a medium's response as ``Spectrum.from_run``
    keeps it) is drawn as the run's spectrum with its knee and its −25 dB end; a result that records
    ``three_step_cutoff`` (an order, (Ip + 3.17 Up)/ω) has it marked, dotted. An ensemble whose fall-off does not reach
    −25 dB within the computed range (``cutoff_at_range_end``) has no knee marked: its two-segment fit there is not the
    end of a plateau."""
    typed = not isinstance(result, dict)
    src = "results.Spectrum" if typed else "experiment.run_experiment"
    h = _arr(get(result, "harmonics"))
    S = _arr(get(result, "spectrum"))
    C_raw = get(result, "classical_spectrum")
    C = _arr(C_raw) if C_raw is not None else None
    if normalize == "joint":
        scale_s = scale_c = joint_scale(S, *(() if C is None else (C,)))
        ylabel = "intensity (joint normalization)"
    elif normalize == "each":
        scale_s = joint_scale(S)
        scale_c = joint_scale(C) if C is not None else 1.0
        ylabel = "intensity (each to its peak)"
    elif normalize == "none":
        scale_s = scale_c = 1.0
        ylabel = "intensity (a.u.)"
    else:
        raise ValueError(f"normalize is 'joint', 'each' or 'none', not {normalize!r}")
    # a single run (a medium's response: no driver, no nodes) is drawn as such
    reading = _knee_reading(result)
    single = reading["single"]
    driver = driver_name(get(result, "driver") or "quantum")
    curves = [(h, np.maximum(S / scale_s, floor), f"{src}['spectrum']" if not typed else "Spectrum.spectrum",
               "the run's spectrum" if single else f"ensemble average ({driver})", "harmonic", "solid", "thin")]
    if C is not None:
        curves.append((h, np.maximum(C / scale_c, floor),
                       f"{src}['classical_spectrum']" if not typed else "Spectrum.extra['classical_spectrum']",
                       "coherent drive, same ⟨I⟩", "quiet", "dashed", "thin"))
    # the cutoffs: the knees of the fall-off (the plateau's end, the reading Ip + 3.17 Up predicts), with the −25 dB
    # ends printed beside them
    marks = []
    cut, ccut = get(result, "cutoff"), get(result, "classical_cutoff")
    knee, cknee = get(result, "cutoff_knee"), get(result, "classical_cutoff_knee")
    finite = _finite
    same, open_end, knee_past = reading["same"], reading["open_end"], reading["knee_past"]   # _knee_reading's rules
    if knee_past:
        knee = None
    if finite(knee) and not open_end:
        marks.append(mark("vline", (float(knee),), f"H{float(knee):.1f} knee" + ("" if single else
                                                                                  ", ensemble = coherent" if same else
                                                                                  ", ensemble"),
                          f"{src}['cutoff_knee']", anchor="spectra", role="driver", style="solid",
                          value=float(knee)))
    if finite(cknee) and not same:
        marks.append(mark("vline", (float(cknee),), f"H{float(cknee):.1f} knee, coherent",
                          f"{src}['classical_cutoff_knee']", anchor="spectra", role="driver", style="dashed",
                          value=float(cknee)))
    if single and finite(cut) and marks:                 # a single run's −25 dB end beside its knee
        marks.append(mark("vline", (float(cut),), f"H{float(cut):.1f}, −25 dB end", f"{src}['cutoff']",
                          anchor="spectra", role="driver", style="dashed", value=float(cut)))
    tsc = get(result, "three_step_cutoff")
    if finite(tsc):
        marks.append(mark("vline", (float(tsc),), f"H{float(tsc):.1f} Ip + 3.17 Up", f"{src}['three_step_cutoff']",
                          anchor="spectra", role="quiet", style="dotted", value=float(tsc)))
    if not [m for m in marks if m.role == "driver"] and not open_end:  # no knees recorded: the −25 dB ends, named so
        if finite(cut):
            marks.append(mark("vline", (float(cut),), f"H{float(cut):.1f} end of fall-off (−25 dB)",
                              f"{src}['cutoff']", anchor="spectra", role="driver", style="solid", value=float(cut)))
        if finite(ccut) and not (finite(cut) and abs(float(cut) - float(ccut)) < 0.05):
            marks.append(mark("vline", (float(ccut),), f"H{float(ccut):.1f} end of fall-off (−25 dB), coherent",
                              f"{src}['classical_cutoff']", anchor="spectra", role="driver", style="dashed",
                              value=float(ccut)))
    positives = [float(np.min(c[1][c[1] > floor])) for c in curves if np.any(c[1] > floor)]
    lo = min(positives) if positives else floor
    if xlim is not None:
        xl = (float(xlim[0]), float(xlim[1]))
    else:
        # the axis ends where the spectra do, past the marks: the last order a curve holds a decade above the floor
        held = [np.asarray(c[0], float)[np.asarray(c[1], float) > 10.0 * floor] for c in curves]
        ends = [float(x.max()) for x in held if x.size] + [float(m.at[0]) for m in marks]
        end = max(ends) if ends else float(h.max())
        xl = (float(h.min()), min(float(h.max()), end + max(0.1 * (end - float(h.min())), 2.0)))
    # headroom above the plateau for the marks' labels, which stack at the top
    panels: list[Any] = [spectrum_panel("spectra", curves, title="harmonic spectra", ylabel=ylabel, marks=marks,
                                        xlim=xl if xl[1] > xl[0] else None,
                                        ylim=(max(lo, floor), 300.0 if marks else 3.0), span=2)]
    weights = get(result, "weights")
    nodes = get(result, "amplitude_nodes") if not typed else get(result, "nodes")
    params = []
    if weights is not None and nodes is not None and np.size(weights) > 1:
        w, a = _arr(weights).ravel(), np.abs(np.asarray(nodes)).ravel().astype(float)
        inputs = get(result, "inputs") or {}
        e0 = inputs.get("mean_E0_au") if isinstance(inputs, dict) else None
        ref = float(e0) ** 2 if e0 else float(np.sum(w * a ** 2)) or 1.0
        x = a ** 2 / ref
        nsrc = f"{src}['amplitude_nodes'], ['weights']" if not typed else "Spectrum.nodes, Spectrum.weights"
        stems = (Series("segments", {"x0": x, "y0": np.zeros_like(x), "x1": x, "y1": w}, "driver", nsrc,
                        weight="thin"),
                 Series("scatter", {"x": x, "y": w}, "driver", nsrc, label=lab("node weight", nsrc, anchor="nodes")))
        panels.append(Plot("nodes", stems, Axis("I/⟨I⟩"), Axis("weight", limits=(0.0, 1.15 * float(w.max()))),
                           marks=(mark("vline", (1.0,), "⟨I⟩", "the stated mean intensity", anchor="nodes",
                                       role="quiet", style="dotted"),),
                           title="ensemble nodes", legend=False))
        if e0:
            mean_rel = float(np.sum(w * x) / np.sum(w))
            params.append(computed(f"Σ w I/⟨I⟩ of the nodes = {fmt(mean_rel, 3)}", mean_rel, nsrc))
    inputs = get(result, "inputs")
    if isinstance(inputs, dict):
        defaults = _run_defaults()
        for key in ("n_samples", "mode", "estimator", "damage_policy"):
            v = inputs.get(key)
            if v is not None:
                shown = v if not isinstance(v, dict) else str(v.get("method", v))
                prov = "default" if key in defaults and defaults[key] == v else "set"
                params.append(param(f"{key} = {shown}", shown, f"run_experiment.{key}", provenance=prov))
        # the medium's own keywords of the run
        for key, v in dict(inputs.get("medium_kwargs") or {}).items():
            if isinstance(v, (int, float, str, bool)):
                params.append(param(f"{key} = {v}", v, f"run_experiment.medium_kwargs.{key}", provenance="set"))
    mode = get(result, "mode")
    if mode is not None:
        params.append(computed(f"mode used = {mode}", str(mode), f"{src}['mode']"))
    if finite(cut):
        params.append(computed(f"end of fall-off (−25 dB): H{float(cut):.1f}"
                               + (" (the end of the range)" if bool(get(result, "cutoff_at_range_end")) else "")
                               + (f", coherent H{float(ccut):.1f}" if finite(ccut) else ""), float(cut),
                               f"{src}['cutoff'], ['classical_cutoff']"))
    ion = get(result, "ionization_fraction")
    if ion is not None:
        params.append(computed(f"ionization fraction = {fmt(float(np.mean(ion)), 3)}", float(np.mean(ion)),
                               f"{src}['ionization_fraction']"))
    notes = []
    if knee_past:
        notes.append(f"The {'run' if single else 'ensemble'}'s two-segment knee, H{float(get(result, 'cutoff_knee')):.1f}, "
                     f"lies past its −25 dB end, H{float(cut):.1f}: its spectrum has no plateau to end, and no knee "
                     "is marked for it.")
    if open_end:
        notes.append(f"The ensemble's fall-off does not reach −25 dB below its plateau by H{float(np.max(h)):.0f}, the "
                     "end of the computed range (run_experiment's cutoff_at_range_end): no knee or end is marked for "
                     "it, and the spectrum may be cut there.")
    elif bool(get(result, "cutoff_at_range_end")):
        notes.append("The cutoff lies at the end of the computed range: the spectrum may be cut there "
                     "(run_experiment's cutoff_at_range_end).")
    n_nodes = int(np.size(weights)) if weights is not None else 1
    if 1 < n_nodes < 32:
        what = ("Its spectrum near the end of the range rests" if open_end else
                "The ensemble's knee and end rest")
        notes.append(f"{what} on its strongest of {n_nodes} nodes and {'is' if open_end else 'are'} not converged "
                     "(run_experiment): raise n_samples, or use estimator='importance' with "
                     "ensembles.estimators.end_with_uncertainty for an end with its interval.")
    if single:
        bits = ([f"knee H{float(knee):.1f}"] if finite(knee) else []) \
            + ([f"end of the fall-off (−25 dB) H{float(cut):.1f}"] if finite(cut) else []) \
            + ([f"three-step value H{float(tsc):.1f}"] if finite(tsc) else [])
        desc = ("The harmonic spectrum of a single run"
                + (f" ({get(result, 'medium')})" if get(result, "medium") else "")
                + (": " + ", ".join(bits) if bits else "") + ".")
        return ResultParts(tuple(panels), desc, title="a run's harmonic spectrum", parameters=tuple(params),
                           notes=tuple(notes), ncols=3)
    # what it is drawn from, the run's dict or its typed spectrum; the peak ratio, which the figure does not print and
    # which the nodes' mean intensity biases, is left out
    desc = (f"Harmonic spectra of a run ({driver} driver{', ' + str(get(result, 'medium')) if get(result, 'medium') else ''}),"
            f" drawn from {'its typed results.Spectrum' if typed else 'the dict experiment.run_experiment returns'}:"
            f" the ensemble average and the coherent drive at the mean intensity, "
            f"{'jointly normalized' if normalize == 'joint' else 'each to its peak' if normalize == 'each' else 'as computed'}"
            + (f"; knees H{float(knee):.1f} and H{float(cknee):.1f}" if finite(knee) and finite(cknee) and not open_end
               else f"; coherent knee H{float(cknee):.1f}" if finite(cknee) else "")
            + (f", ends of the fall-off (−25 dB) H{float(cut):.1f} and H{float(ccut):.1f}." if finite(cut) and finite(ccut)
               and not open_end else "."))
    return ResultParts(tuple(panels), desc, title="a run's harmonic spectra", parameters=tuple(params),
                       notes=tuple(notes), ncols=3)


def _run_defaults() -> dict[str, Any]:
    """The keyword defaults of ``run_experiment`` (a value equal to its default prints as ``default``, not ``set``)."""
    import inspect

    from ...experiment import run_experiment
    return {k: p.default for k, p in inspect.signature(run_experiment).parameters.items()
            if p.default is not inspect.Parameter.empty}


# ---------------------------------------------------------------------------------------------------------------------
# the other typed schemas
# ---------------------------------------------------------------------------------------------------------------------

#: the most modes the view of a Gaussian result draws, each in its own panel
GAUSSIAN_MODES = 6
#: the Bohr radius in µm (CODATA 2018): a length in atomic units times this is in µm
BOHR_UM = 5.29177210903e-5


def gaussian_result(result: Any, *, modes: Any = None) -> ResultParts:
    """The covariance ellipse of each harmonic mode (the 1/e contour of its Wigner function, around its mean), the
    vacuum's dashed, with the squeezing the result records for it; the witness, when it holds one, is printed under
    the panels. ``modes`` picks the modes (indices; the first six by default)."""
    mean, cov = _arr(result.mean), _arr(result.cov)
    n = int(result.n_modes)
    orders = tuple(result.orders) or tuple(range(1, n + 1))
    pick = list(range(min(n, GAUSSIAN_MODES))) if modes is None else [int(k) for k in modes]
    rows = []
    for k in range(n):
        lam = np.linalg.eigvalsh(0.5 * (cov[2 * k:2 * k + 2, 2 * k:2 * k + 2] + cov[2 * k:2 * k + 2, 2 * k:2 * k + 2].T))
        lo_db, hi_db = (10.0 * np.log10(max(float(x), 1e-300) / 0.5) for x in (lam[0], lam[1]))
        q = orders[k] if k < len(orders) else k
        rows.append((f"H{q}", lo_db, lo_db, hi_db, f"GaussianResult.cov (mode {k})", "quantum"))
    vp = value_panel("variances", rows, title="variance against the vacuum: minimum • to maximum",
                     xlabel="10 log10(V/V_vac) (dB; below 0: squeezed)", span=3,
                     marks=[mark("vline", (0.0,), "vacuum", "closed form: the vacuum variance ½",
                                 anchor="variances", role="quiet")])
    reach = max((max(abs(r[1]), abs(r[3])) for r in rows), default=0.0)
    if reach < 0.01:
        # a minimum span of ±0.01 dB about the vacuum
        vp = replace(vp, x=replace(vp.x, limits=(-0.01, 0.01)))
    panels: list[Any] = [vp]
    params = [param(f"modes = {n}", n, "GaussianResult.n_modes", provenance="stated")]
    for k in pick:
        q = orders[k] if k < len(orders) else k
        V = cov[2 * k:2 * k + 2, 2 * k:2 * k + 2]
        mu = mean[2 * k:2 * k + 2]
        # the title in the rows' convention, 10 log10(V_min/V_vac): negative below the vacuum
        db = rows[k][1]
        title = f"H{q}: V_min {'0' if abs(db) < 5e-4 else format(float(db), '+.3g')} dB"
        panels.append(ellipse_panel(f"mode{k}", [(mu, V, f"GaussianResult.cov[{2 * k}:{2 * k + 2}]", f"H{q}",
                                                  "quantum", "solid")], title=title))
        sq = dict(result.squeezing.get(q, {}) or {}) if result.squeezing else {}
        if "genuine_squeezing" in sq:                     # a mixture over the driver's intensity nodes
            # a component counts as squeezed by more than 10⁻⁶ dB, the round-off the rows print as the vacuum
            cv = np.asarray(sq.get("component_min_variance", []), float).ravel()
            if cv.size:
                k_sq = int(np.sum(10.0 * np.log10(np.maximum(cv, 1e-300) / 0.5) < -1e-6))
                comp = ("each component squeezed" if k_sq == cv.size else "no component squeezed" if k_sq == 0
                        else f"{k_sq} of {cv.size} components squeezed")
            else:
                comp = ("each component squeezed" if sq.get("all_components_squeezed")
                        else "not every component squeezed")
            mix = "the mixture squeezed" if sq.get("genuine_squeezing") else "the mixture not"
            params.append(computed(f"H{q}: {comp}, {mix} (mixture V_min = {fmt(float(sq.get('mixture_min_variance', np.nan)), 4)}, "
                                   f"component mean {fmt(float(sq.get('component_min_variance_mean', np.nan)), 4)})",
                                   bool(sq.get("genuine_squeezing")), f"GaussianResult.squeezing[{q}]"))
    notes = []
    if result.witness:
        w = dict(result.witness)
        notes.append("witness: " + ", ".join(f"{k} = {fmt(v) if isinstance(v, (int, float)) else v}"
                                              for k, v in w.items() if not isinstance(v, (list, dict, np.ndarray))))
    if getattr(result, "scope", ""):
        notes.append(f"scope: {result.scope}")
    if all(abs(r[1]) < 1e-6 and abs(r[3]) < 1e-6 for r in rows):
        notes.append("Every mode is the vacuum to round-off (|10 log10(V/V_vac)| < 10⁻⁶ dB): the coupling gives the "
                     "harmonics no measurable excess or reduced noise.")
    desc = (f"The Gaussian state of {n} harmonic mode{'s' if n != 1 else ''}: each mode's minimum and maximum variance "
            f"against the vacuum in dB, and its covariance ellipse (the 1/e contour of its Wigner function), "
            f"{len(pick)} drawn, the vacuum dashed.")
    return ResultParts(tuple(panels), desc, title="a Gaussian harmonic state", parameters=tuple(params),
                       notes=tuple(notes), ncols=3)


def certification(result: Any) -> ResultParts:
    """A certification test: its p-value against the significance it certifies at (1 − confidence), on a log axis,
    with its statistic; the badge says certified or not, at its confidence."""
    from ..mechanisms.panels import diagnostic_panel
    alpha = 1.0 - float(result.confidence)
    p = float(result.p_value)
    est = dict(result.estimate)
    floor = float(est.get("p_value_floor", float("nan")))
    at_floor = np.isfinite(floor) and p <= floor * (1.0 + 1e-9)          # no null draw reached the statistic
    status = "inside" if bool(result.certified) else "outside"
    # a p-value below double precision (a z of 128 has a normal tail of 10⁻³⁵⁵⁵): printed as such, at zero
    under = not at_floor and p < 1e-300
    p_name = f"p-value (α = {fmt(alpha, 3)})" + (" ≤ the null's floor" if at_floor else
                                                  " < 1e-300 (0 in double precision)" if under else "")
    rows = [(p_name, 0.0 if under else p, alpha, status, "results.Certification.p_value")]
    # the statistic against the test's own critical value: a measured-reference test's z_critical, a bootstrap test's
    # quantile of its null sample
    zc = est.get("z_critical", est.get("critical_value"))
    if zc is not None and np.isfinite(float(result.statistic)):
        rows.append((f"statistic (critical value {fmt(float(zc), 3)})", float(result.statistic), float(zc), status,
                     "results.Certification.statistic"))
    panel = diagnostic_panel("test", rows, title=f"{result.test or 'certification'}: the evidence against its "
                                                  f"thresholds", xlabel="value", log=True)
    params = [computed(f"statistic = {fmt(float(result.statistic))}", float(result.statistic),
                       "results.Certification.statistic"),
              param(f"confidence = {fmt(float(result.confidence))}", float(result.confidence),
                    "Certification.confidence", provenance="stated")]
    if at_floor:
        normal = est.get("p_value_normal")
        params.append(computed(f"p ≤ {fmt(floor, 3)}: no draw of the null sample reached the statistic (its floor "
                               f"1/(n + 1))" + (f"; the normal p is {fmt(float(normal), 3)}" if normal is not None
                                                else ""),
                               floor, "results.Certification.estimate['p_value_floor']"))
    if result.n_per_delay:
        params.append(param(f"shots per delay = {result.n_per_delay}", int(result.n_per_delay),
                            "Certification.n_per_delay", provenance="stated"))
    zn = est.get("z_critical_normal")
    if zc is not None and zn is not None and abs(float(zn) - float(zc)) > 1e-9:
        # the test's own critical value is drawn; the normal quantile beside it is not the test's
        params.append(computed(f"the normal quantile {fmt(float(zn), 4)} is not the test's critical value "
                               f"({fmt(float(zc), 4)}, drawn)", float(zn),
                               "results.Certification.estimate['z_critical_normal']"))
    shown = [(k, v) for k, v in est.items()
             if k not in ("confidence", "p_value_floor", "z_critical", "z_critical_normal", "critical_value",
                          "n_per_delay")][:6]
    for k, v in shown:
        params.append(computed(f"{k} = {fmt(v)}", float(v), f"results.Certification.estimate['{k}']"))
    p_text = "< 1e-300" if under else f"{'≤' if at_floor else '='} {fmt(p, 3)}"
    desc = (f"A certification test ({result.test or 'unnamed'}): p {p_text} against "
            f"{fmt(alpha, 3)}, {'certified' if result.certified else 'not certified'} at "
            f"{100 * float(result.confidence):g} %.")
    # the test's own notes on its calibration
    extra = dict(getattr(result, "extra", {}) or {})
    notes = tuple(f"the test's own note: {extra[k]}" for k in ("calibration_note", "warning", "note")
                  if isinstance(extra.get(k), str) and extra[k])
    return ResultParts((panel,), desc, title="a certification", parameters=tuple(params), notes=notes, ncols=1)


def design_estimate(result: Any) -> ResultParts:
    """A design number with its band: the value and the band around it, on a log axis when the band spans more than a
    decade; its method and parameters printed."""
    lo, hi = float(result.band[0]), float(result.band[1])
    v = float(result.value)
    log = lo > 0 and hi > 0 and v > 0 and hi / lo > 10.0
    unit = result.unit or "value"
    panel = value_panel("estimate", [(unit, v, lo, hi, "results.DesignEstimate", "ink")],
                        title=result.quantity or "design estimate", xlabel=unit, log=log)
    params = [computed(f"{result.quantity or 'estimate'} = {fmt(v, 4)} {result.unit} (band {fmt(lo, 4)} to "
                       f"{fmt(hi, 4)})", v, "results.DesignEstimate.value"),
              param(f"method: {result.method}", result.method, "DesignEstimate.method", provenance="stated")]
    for k, x in dict(result.parameters).items():
        if isinstance(x, (int, float, str)):
            params.append(param(f"{k} = {fmt(x) if not isinstance(x, str) else x}", x, f"DesignEstimate.{k}",
                                provenance="stated"))
    desc = (f"A design estimate: {result.quantity} = {fmt(v)} {result.unit}, band {fmt(lo)} to {fmt(hi)} "
            f"({result.method}).")
    notes = (f"scope: {result.scope}",) if getattr(result, "scope", "") else ()
    return ResultParts((panel,), desc, title="a design estimate", parameters=tuple(params), notes=notes, ncols=1)


def helicity_spectrum(result: Any) -> ResultParts:
    """Helicity-resolved yields per order: the photon-counting yields (bars) against the mean-field ones (open points),
    the forbidden orders marked (they vanish up to the envelope's leakage) with their ratio to the allowed neighbours,
    the helicity contrast per order, and the mixture's g² per order, the quantum observable of the application
    (coherent light: 1)."""
    orders = np.array(result.orders, dtype=float)
    pc = np.array([result.yield_photon_counting.get(int(q), np.nan) for q in orders], float)
    mf = np.array([result.yield_mean_field.get(int(q), np.nan) for q in orders], float)
    floor = max(float(np.nanmin(pc[pc > 0])) * 1e-3 if np.any(pc > 0) else 1e-12, 1e-300)
    series = [Series("bars", {"x": orders, "y": np.maximum(np.nan_to_num(pc, nan=floor), floor)}, "harmonic",
                     "HelicitySpectrum.yield_photon_counting",
                     label=lab("photon counting", "HelicitySpectrum.yield_photon_counting", anchor="yields")),
              Series("scatter", {"x": orders, "y": np.maximum(np.nan_to_num(mf, nan=floor), floor)}, "quiet",
                     "HelicitySpectrum.yield_mean_field",
                     label=lab("mean field", "HelicitySpectrum.yield_mean_field", anchor="yields"), style="dashed")]
    marks = []
    for q in result.forbidden_orders:
        marks.append(mark("vline", (float(q),), f"H{q} forbidden", "HelicitySpectrum.forbidden_orders",
                          anchor="yields", role="ink", style="dotted", value=float(q)))   # critical: validity only
    top = float(np.nanmax(np.concatenate([pc, mf]))) if orders.size else 1.0
    yields = Plot("yields", tuple(series), Axis("harmonic order", ticks=tuple((float(q), str(int(q))) for q in orders)),
                  Axis("yield (a.u.)", scale="log", limits=(floor, 3e3 * top)), marks=tuple(marks),   # room: legend
                  title="helicity-resolved yields (forbidden: up to envelope leakage)")
    hc = np.array([result.helicity_contrast.get(int(q), np.nan) for q in orders], float)
    ok = np.isfinite(hc)
    contrast = Plot("contrast", (Series("bars", {"x": orders[ok], "y": hc[ok]}, "harmonic",
                                        "HelicitySpectrum.helicity_contrast"),),
                    Axis("harmonic order", ticks=tuple((float(q), str(int(q))) for q in orders)),
                    Axis("(S₊ − S₋)/(S₊ + S₋)", limits=(-1.1, 1.1)), title="helicity contrast", legend=False)
    panels: list[Any] = [yields, contrast]
    g2 = np.array([dict(result.g2_mixture or {}).get(int(q), np.nan) for q in orders], float)
    # one run has no statistics: its g² is 1 by construction and its photon-counting yields are its mean-field ones
    single = int(result.n_samples) <= 1
    gk = np.isfinite(g2) & (not single)
    if gk.any():
        panels.append(Plot("g2", (Series("bars", {"x": orders[gk], "y": g2[gk]}, "quantum",
                                         "HelicitySpectrum.g2_mixture"),),
                           Axis("harmonic order", ticks=tuple((float(q), str(int(q))) for q in orders)),
                           Axis("g² of the mixture", limits=(0.0, 1.25 * max(float(np.nanmax(g2[gk])), 1.0))),
                           marks=(mark("hline", (1.0,), "coherent: 1", "closed form: coherent light", anchor="g2",
                                       role="quiet", style="dashed", value=1.0),),
                           title="g² per order over the shots", legend=False, span=2))
    params = [param(f"samples = {result.n_samples}", int(result.n_samples), "HelicitySpectrum.n_samples",
                    provenance="stated")]
    # the ratios and g² of a few random shots to two digits
    for q in result.forbidden_orders:
        for k, v in dict(result.forbidden_ratio.get(int(q), {}) or {}).items():
            params.append(computed(f"H{q} against its allowed neighbours ({k.replace('_', ' ')}) = {fmt(float(v), 2)}",
                                   float(v), f"HelicitySpectrum.forbidden_ratio[{q}]['{k}']"))
    desc = (f"Helicity-resolved harmonic yields for orders {int(orders.min()) if orders.size else '-'} to "
            f"{int(orders.max()) if orders.size else '-'}, photon counting against mean field, forbidden orders "
            f"{', '.join(str(q) for q in result.forbidden_orders) or 'none'}, the helicity contrast"
            + (" and the mixture's g² per order." if gk.any() else "."))
    notes = (f"scope: {result.scope}",) if getattr(result, "scope", "") else ()
    if single:
        notes += ("One run: its photon-counting and mean-field yields are the same, and a g² needs shots of the "
                  "quantum mode.",)
    elif 0 < int(result.n_samples) < 64:
        notes += (f"The photon-counting yields, the forbidden orders' ratios and g² average {result.n_samples} random "
                  f"shots of the quantum mode: they carry a sampling error of about 1/√{result.n_samples} of their "
                  f"excess over the mean field.",)
    return ResultParts(tuple(panels), desc, title="helicity-resolved spectrum", parameters=tuple(params), notes=notes)


_DRIVE_NAMES = {"E0": ("E0", "a.u."), "omega": ("ω", "a.u."), "n_cycles": ("cycles", ""),
                "pts_per_cycle": ("points per cycle", "")}


def _drive_text(drive: Any) -> str:
    """A drive's stated values in words: E0 and ω in atomic units (with the wavelength), the pulse's cycles."""
    parts = []
    for k, x in dict(drive).items():
        name, unit = _DRIVE_NAMES.get(k, (k.replace("_", " "), ""))
        text = f"{name} = {fmt(float(x), 4)}" + (f" {unit}" if unit else "")
        if k == "omega" and float(x) > 0:
            text += f" (λ = {fmt(45.5634 / float(x), 4)} nm)"
        parts.append(text)
    return ", ".join(parts)


def chain_response(result: Any) -> ResultParts:
    """A chain's harmonic spectrum, and the squeezing of its emission: the reduction of the minimum quadrature variance
    below the vacuum's ½ per squared coupling, (½ − V_min)/g², which does not depend on the coupling (the emission is
    linearized: V_min − ½ is of second order in g), the band gap marked in both panels; the drive printed."""
    h, s_ = _arr(result.harmonics), _arr(result.spectrum)
    drive = dict(getattr(result, "drive", {}) or {})
    w0 = float(drive.get("omega", float("nan")))
    sp_marks = []
    if np.isfinite(float(result.gap)) and np.isfinite(w0) and w0 > 0:
        q_gap = float(result.gap) / w0
        if h.size and h.min() <= q_gap <= h.max():
            sp_marks.append(mark("vline", (q_gap,), f"gap H{q_gap:.1f}", "ChainResponse.gap", anchor="spectrum",
                                 role="ink", style="dotted", value=q_gap))
    sp = spectrum_panel("spectrum", [(h, np.maximum(s_ / joint_scale(s_), 1e-14), "ChainResponse.spectrum", None,
                                      "harmonic", "solid", "thin")], title="harmonic spectrum",
                        ylabel="intensity (to its peak)", marks=sp_marks)
    w, v = _arr(result.omega_grid), _arr(result.min_variance)
    g = float(result.coupling)
    red = (0.5 - v) / (g * g) if g > 0 else 0.5 - v
    marks = [mark("hline", (0.0,), "vacuum", "closed form: the vacuum variance ½", anchor="squeezing", role="quiet",
                  style="dashed")]
    if np.isfinite(float(result.gap)) and w.size and w.min() <= float(result.gap) <= w.max():
        marks.append(mark("vline", (float(result.gap),), f"gap {fmt(float(result.gap), 3)} a.u.", "ChainResponse.gap",
                          anchor="squeezing", role="ink", style="dotted", value=float(result.gap)))
    sq = buildup_panel("squeezing", w, [(red, "ChainResponse.min_variance and .coupling", "(½ − V_min)/g²", "quantum",
                                         "solid")],
                       title="squeezing of the emission per g² (above 0: below the vacuum)", xlabel="ω (a.u.)",
                       ylabel="(½ − V_min)/g²", marks=marks)
    params = [computed(f"winding number = {result.winding_number}", int(result.winding_number),
                       "media.SSHChain.winding_number"),
              computed(f"edge states = {result.n_edge}", int(result.n_edge), "media.SSHChain.edge_states"),
              param(f"cells = {result.n_cells}", int(result.n_cells), "ChainResponse.n_cells", provenance="stated"),
              param(f"coupling g = {fmt(g)}", g, "ChainResponse.coupling", provenance="stated"),
              computed(f"largest ½ − V_min = {fmt(float(np.max(0.5 - v)) if v.size else float('nan'), 3)}",
                       float(np.max(0.5 - v)) if v.size else float("nan"), "ChainResponse.min_variance")]
    if drive:
        params.append(param("drive: " + _drive_text(drive), str(drive), "ChainResponse.drive", provenance="stated"))
    desc = (f"A {result.n_cells}-cell chain (winding number {result.winding_number}, {result.n_edge} edge states): "
            f"its harmonic spectrum and the reduction of the minimum quadrature variance of its emission below the "
            f"vacuum's ½ per squared coupling (second order in g), at most "
            f"{fmt(float(np.max(0.5 - v)) if v.size else float('nan'), 3)} at g = {fmt(g)}.")
    return ResultParts((sp, sq), desc, title="a chain's response", parameters=tuple(params),
                       notes=(f"scope: {result.scope}",) if getattr(result, "scope", "") else ())


def _from_entrance(plot: Plot, z_max: float) -> Plot:
    """A panel along the medium with its length axis from the entrance (z = 0) to the exit."""
    return replace(plot, x=replace(plot.x, limits=(0.0, float(z_max))))


def propagation_record(result: Any) -> ResultParts:
    """A driver's node mixture along the medium: the loss of coherence 1 − C on a log axis, the Gaussian purity of the
    mixture's moments (photon units: when the record holds the driver's photon number) on its own axis, and the minimum
    variance in mean-field units with the vacuum's 1/(2 n̄) when the photon number is known; the length in µm from the
    entrance (z = 0) to the exit, each slice's value at its end."""
    z = _arr(result.z) * BOHR_UM
    z_max = float(z.max()) if z.size else 1.0
    coh = _arr(result.coherence)
    # the entrance state drawn at z = 0 where the record holds it
    ent = dict(getattr(result, "entrance", {}) or {})
    z_d = np.concatenate([[0.0], z]) if ent else z

    def at0(key: str, arr: np.ndarray) -> np.ndarray:
        return np.concatenate([[float(ent[key])], arr]) if ent and key in ent else arr
    coh_d = at0("coherence", coh)
    # a loss of exactly zero (the entrance) has no place on the log axis: left out, not drawn at a floor
    loss = np.where(1.0 - coh_d > 0.0, 1.0 - coh_d, np.nan)
    panels: list[Any] = [_from_entrance(buildup_panel(
        "coherence", z_d, [(loss, "PropagationRecord.coherence", "1 − C", "quantum", "solid")],
        title="loss of coherence 1 − C (log)", xlabel="z (µm)", ylabel="1 − C", log=True), z_max)]
    n_ph = getattr(result, "n_photons", None)
    pur = at0("purity", _arr(result.purity))
    if n_ph and pur.size and np.all(np.isfinite(pur)):
        panels.append(_from_entrance(buildup_panel(
            "purity", z_d, [(pur, "PropagationRecord.purity", "Gaussian purity", "quantum", "solid")],
            title=f"Gaussian purity of the {result.n_nodes}-node mixture's moments (photon units; not the light's)",
            xlabel="z (µm)", ylabel="purity", log=bool(pur.min() > 0 and pur.max() / pur.min() > 10)), z_max))
    var_marks = []
    if n_ph:
        var_marks.append(mark("hline", (0.5 / float(n_ph),), "vacuum 1/(2n̄)",
                              "closed form: the vacuum in mean-field units", anchor="variance", role="quiet",
                              style="dashed"))
    mv = at0("min_variance", _arr(result.min_variance))
    lo = min([float(mv.min())] + ([0.5 / float(n_ph)] if n_ph else [])) if mv.size else 1.0
    log_v = bool(mv.size and np.all(mv > 0) and lo > 0 and float(mv.max()) / lo > 30)
    panels.append(_from_entrance(buildup_panel(
        "variance", z_d, [(mv, "PropagationRecord.min_variance", "minimum variance", "quantum", "solid")],
        title="minimum variance of the node mixture" + (" (log)" if log_v else ""), xlabel="z (µm)",
        ylabel="variance (mean-field units)", log=log_v, marks=var_marks), z_max))
    params = [param(f"nodes = {result.n_nodes}", int(result.n_nodes), "PropagationRecord.n_nodes",
                    provenance="stated"),
              computed(f"mean transmission at the exit = {fmt(float(result.mean_transmission), 4)}",
                       float(result.mean_transmission), "PropagationRecord.mean_transmission"),
              computed(f"phase spread at the exit = {fmt(float(result.phase_spread), 3)} rad",
                       float(result.phase_spread), "PropagationRecord.phase_spread", unit="rad")]
    if coh.size:
        params.append(computed(f"coherence C at the exit = {fmt(float(coh[-1]), 6)}", float(coh[-1]),
                               "PropagationRecord.coherence"))
    if n_ph:
        params.append(param(f"driver photons n̄ = {fmt(float(n_ph), 3)}", float(n_ph), "PropagationRecord.n_photons",
                            provenance="stated"))
    desc = (f"A driver's node mixture along the medium ({z.size} slices to z = {fmt(z_max)} µm): its loss of "
            f"coherence" + (", its Gaussian purity" if n_ph else "") + " and the minimum variance of the node mixture.")
    notes = () if n_ph else ("The record holds no photon number: the nodes' own noise is dropped (a macroscopic driver) "
                             "and no purity is defined (propagation.propagate_driver_state(..., n_photons=...)).",)
    return ResultParts(tuple(panels), desc, title="propagation along a medium", parameters=tuple(params), notes=notes,
                       ncols=len(panels))


def mode_spectrum(result: Any) -> ResultParts:
    """The mode number along the crystal against its low-gain value (dashed), and the marginal width."""
    z = _arr(result.z)
    a = buildup_panel("modes", z, [(_arr(result.mode_number), "ModeSpectrum.mode_number", "mode number", "quantum",
                                    "solid")],
                      title="mode number", xlabel="z (crystal length)", ylabel="effective modes",
                      marks=[mark("hline", (float(result.mode_number_lowgain),),
                                  f"low gain {fmt(float(result.mode_number_lowgain), 3)}",
                                  "ModeSpectrum.mode_number_lowgain", anchor="modes", role="quiet")])
    mw = _arr(result.marginal_width)
    nar = float(result.broadening)
    # the low-gain width σ(0⁺) = σ(L)/broadening
    low = float(mw[-1]) / nar if mw.size and np.isfinite(nar) and nar > 0 else None
    b = buildup_panel("width", z, [(mw, "ModeSpectrum.marginal_width", "marginal width", "quantum", "solid")],
                      title="marginal width", xlabel="z (crystal length)", ylabel="width (grid units)",
                      marks=[mark("hline", (low,), f"low gain {fmt(low, 3)}",
                                  "ModeSpectrum.marginal_width[-1] / ModeSpectrum.broadening", anchor="width",
                                  role="quiet", style="dashed")] if low is not None else [])
    params = [param(f"gain = {fmt(float(result.gain))}", float(result.gain), "ModeSpectrum.gain", provenance="stated"),
              computed(f"photons = {fmt(float(result.photons), 3)}", float(result.photons), "ModeSpectrum.photons"),
              computed(f"σ(L)/σ(0⁺) = {fmt(nar, 3)}" + (" (gain narrowing)" if nar < 1 else " (broadening)"), nar,
                       "ModeSpectrum.broadening"),
              computed(f"Bogoliubov residual = {fmt(float(result.bogoliubov_residual), 2)}",
                       float(result.bogoliubov_residual), "ModeSpectrum.bogoliubov_residual")]
    desc = (f"The Schmidt-mode structure of a squeezed-vacuum source at gain {fmt(float(result.gain))}: the mode "
            f"number along the crystal against its low-gain value {fmt(float(result.mode_number_lowgain), 3)}, and "
            f"the marginal width.")
    return ResultParts((a, b), desc, title="a source's mode spectrum", parameters=tuple(params))
