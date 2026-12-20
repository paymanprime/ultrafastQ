# SPDX-License-Identifier: MIT
"""Routes to harmonic observables of a quantum driver, behind one registry.

A route is a function returning a ``qo_core.RouteResult``: a value in a stated operator ordering, an uncertainty
budget, corrections by order, a validity report and provenance.

Registered here:

| route | ordering | what it is |
|---|---|---|
| ``ensemble-intensity`` | native | ``run_experiment`` at the intensity level |
| ``ensemble-trajectory`` | native | ``run_experiment`` at the trajectory level |
| ``fluctuation-operator`` | native | ``fluctuation_hhg`` Gaussian expansion around the mean field |
| ``ensemble-fixed-amplitude`` | native | ``fluctuation_hhg`` ensemble route |
| ``fock-sfa`` | normal | the exact few-photon Fock route of ``qhhg.fock_sfa`` |
| ``wigner+moyal`` | normal | Wigner average and the Moyal series to normal order (``theory.expansion``) |
| ``husimi+moyal`` | normal | Husimi average and the Moyal series to normal order |
| ``positive-p`` | normal | positive-P average of an observable continued to complex fields (minimal gauge), with diagnostics |
| ``split-p`` | normal | the normally ordered average from real fields only: P quadrature along the anti-squeezed directions, the continued Gaussian moments along the squeezed ones |
| ``wigner`` | symmetric | the Wigner average itself (truncated Wigner), validity from the first Moyal term |
| ``qed-fock`` | normal | the exact few-mode QED engine ``qedhhg.HarmonicModeQED`` (two quantized harmonic modes) |
| ``lindblad-trajectories`` | normal | the open joint electron-field dynamics of ``open_systems.qed_adapter`` (sink and photon loss) |

The first five routes wrap a function of the library and keep its outputs in ``RouteResult.extra``;
``hierarchy_report`` runs through them.  Every route returns a budget: the wrapping routes from what the outputs hold (the Fock-space
truncation of ``fock-sfa``, the expansion's last term of ``fluctuation-operator``, the Husimi sampling of
``ensemble-fixed-amplitude``, the bootstrap over shots or the node quadrature of the ensemble levels), the others from
their own error estimates.
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np

from ..qo_core import RouteResult, ValidityReport, get_route, list_routes, register_route
from ..uq import Budget, Certificate, Contribution

__all__ = ["run_route", "route_report", "list_routes"]


# ------------------------------------------------------------ the routes that wrap a function of the library
def _ensemble_budget(route, driver, medium, mean_E0, omega, out, kw) -> tuple:
    """The budget of an ensemble level, on its -25 dB end (harmonic orders): the bootstrap over independent shots when
    the run used an estimator that has one, otherwise the node quadrature, from the same run with half the nodes."""
    from ..experiment import run_experiment
    from ..semiclassical.sfa import spectrum_cutoff
    est = out.get("estimate") if hasattr(out, "get") else None
    reps = None if est is None else est.get("replicas")
    if reps is not None and len(reps):
        h = np.asarray(out["harmonics"], float)
        ends = np.array([spectrum_cutoff(h, np.asarray(r, float)) for r in reps])
        sd = float(np.nanstd(ends, ddof=1)) if np.isfinite(ends).sum() > 1 else 0.0
        return Budget((Contribution.symmetric("bootstrap over shots (end)", "statistical", sd),)), "bootstrap"
    n = int(kw.get("n_samples", 16))
    if n < 4:
        return Budget(()), "none: fewer than four nodes"
    half = run_experiment(driver, medium, mean_E0, omega, mode=route, **{**kw, "n_samples": n // 2})
    change = abs(float(out["cutoff"]) - float(half["cutoff"]))
    return Budget((Contribution.symmetric("node quadrature (end)", "numerical", change,
                                          note=f"the change of the -25 dB end from {n // 2} to {n} nodes"),)), "nodes"


#: the verdict of a wrapping ensemble route by the run's own validity status (ensembles.ordering.average_validity)
_ENSEMBLE_VERDICTS = {"exact": "valid", "bright-limit": "marginal", "outside": "invalid"}


def _ensemble_validity(out) -> ValidityReport:
    """The validity of a run_experiment ensemble route: the run's own statement."""
    v = out.get("validity") if hasattr(out, "get") else None
    if not isinstance(v, Mapping) or "status" not in v:
        return ValidityReport({}, "unassessed", "the run states no validity")
    status = str(v["status"])
    verdict = _ENSEMBLE_VERDICTS.get(status, "unassessed")
    return ValidityReport({"phase-space average": (status, "exact", status == "exact")}, verdict,
                          "; ".join(str(n) for n in v.get("notes", ())))


def _ensemble_intensity(driver, medium, mean_E0, omega, **kw) -> RouteResult:
    from ..experiment import run_experiment
    budget_on = kw.pop("budget", True)
    out = run_experiment(driver, medium, mean_E0, omega, mode="intensity", **kw)
    budget, how = _ensemble_budget("intensity", driver, medium, mean_E0, omega, out, kw) if budget_on and hasattr(out, "get") else (None, "off")
    return RouteResult("ensemble-intensity", "native", out.get("spectrum") if hasattr(out, "get") else None, budget,
                       validity=_ensemble_validity(out),
                       extra={"native": out, "budget_observable": "-25 dB end (harmonic order)", "budget_method": how})


def _ensemble_trajectory(driver, medium, mean_E0, omega, **kw) -> RouteResult:
    from ..experiment import run_experiment
    budget_on = kw.pop("budget", True)
    out = run_experiment(driver, medium, mean_E0, omega, mode="trajectory", **kw)
    budget, how = _ensemble_budget("trajectory", driver, medium, mean_E0, omega, out, kw) if budget_on and hasattr(out, "get") else (None, "off")
    return RouteResult("ensemble-trajectory", "native", out.get("spectrum") if hasattr(out, "get") else None, budget,
                       validity=_ensemble_validity(out),
                       extra={"native": out, "budget_observable": "-25 dB end (harmonic order)", "budget_method": how})


def _fluctuation_operator(medium, driver_state, omega, orders, **kw) -> RouteResult:
    from .fluctuation_operator import fluctuation_hhg
    out = fluctuation_hhg(medium, driver_state, omega, orders, route="gaussian_expansion", **kw)
    # the spectrum is complete to first order in the covariance: the squared second-order amplitude estimates the
    # neglected order
    last = float(np.max(np.abs(np.asarray(out["fluctuation_quadratic"], float))))
    budget = Budget((Contribution.symmetric("expansion truncation (estimate of the neglected second order)", "model", last),))
    return RouteResult("fluctuation-operator", "native", np.asarray(out["spectrum"]), budget,
                       validity=ValidityReport({}, "unassessed", "the expansion is not checked by this route: its "
                                               "truncation bound is in the budget"), extra={"native": out})


def _ensemble_fixed_amplitude(medium, driver_state, omega, orders, **kw) -> RouteResult:
    from .fluctuation_operator import fluctuation_hhg
    out = fluctuation_hhg(medium, driver_state, omega, orders, route="ensemble", **kw)
    S = np.asarray(out["spectrum"], float)
    g2 = np.asarray(out["g2_intra"], float)
    se = float(np.max(np.sqrt(np.clip(g2 - 1.0, 0.0, None)) * S / np.sqrt(max(int(out["n_samples"]), 1))))
    budget = Budget((Contribution.symmetric("Husimi sampling", "statistical", se,
                                            note="sqrt((g2 - 1) / n) <I> from the samples' own second moment"),))
    return RouteResult("ensemble-fixed-amplitude", "native", S, budget,
                       validity=ValidityReport({}, "unassessed", "the ordering of the fixed-amplitude ensemble is not "
                                               "checked by this route"), extra={"native": out})


def _fock_sfa(deriv, driver_fock, coupling, n_orders) -> RouteResult:
    from .fock_sfa import fock_sfa_state
    states = [fock_sfa_state(deriv, driver_fock, i, coupling=coupling) for i in range(int(n_orders))]
    photons = np.array([st["photons"] for st in states])
    trunc = float(max(st["truncation_residual"] * max(st["photons"], 1e-300) for st in states))
    budget = Budget((Contribution.symmetric("harmonic Fock truncation", "numerical", trunc,
                                            note="the weight of the coherent columns beyond the harmonic cutoff times the photon number"),))
    return RouteResult("fock-sfa", "normal", photons, budget, validity=ValidityReport({}, "exact"), extra={"native": photons})


# ---------------------------------------------------------------------- expansion routes
def _expansion_route(name, representation):
    def route(model, state, observable: str = "harmonic_intensities", *, order: int = 1, method: str = "mc", n: int = 256,
              n_per_dim: int = 16, rng=None, spec=None, tol: float = 0.1, select: Optional[Sequence[int]] = None,
              n_truncation: Optional[int] = None) -> RouteResult:
        from ..qo_core.adapters import amplitude_functional
        from ..theory.expansion import DerivativeSpec, normal_order_average
        if state.field_map is None:
            raise ValueError("the state has no field map (use Driver.phase_space or attach a qo_core.FieldMap)")
        F = amplitude_functional(model, state.field_map, observable, select=select)
        res = normal_order_average(F, state, representation, order, method=method, n=n, n_per_dim=n_per_dim, rng=rng,
                                   spec=spec or DerivativeSpec(), tol=tol, n_truncation=n_truncation)
        worst = int(np.argmax(res.ratio))
        budget = Budget((Contribution.symmetric("sampling" if method == "mc" else "quadrature",
                                                "statistical" if method == "mc" else "numerical", float(np.max(res.stat_error))),
                         Contribution.symmetric("finite differences", "numerical", float(np.max(np.nan_to_num(res.deriv_error)))),
                         Contribution.symmetric(f"Moyal truncation (order {order})", "numerical", float(np.max(np.abs(res.next_term))))))
        verdict = "valid" if bool(np.all(res.valid)) else ("marginal" if float(np.max(res.ratio)) < 3 * tol else "invalid")
        validity = ValidityReport({"truncation_ratio": (float(np.max(res.ratio)), tol, bool(np.all(res.valid)))}, verdict,
                                  "" if verdict == "valid" else f"largest truncation ratio at output {worst}; consider the positive-P route")
        corr = {f"order_{m}": t for m, t in enumerate(res.terms)}
        corr["next"] = res.next_term
        return RouteResult(name, "normal", res.value, budget, corr, validity,
                           {"representation": representation, "order": order, "method": method, "n_points": res.n_points,
                            "model": getattr(model, "name", type(model).__name__), "state": getattr(state, "label", "")},
                           {"ordered_average": res})
    return route


def _unique_rows(*xis) -> tuple:
    """The distinct rows of the stacked node arrays ``xis`` (to 1e-12) and, per array, the index of each row among
    them: nested grids share their evaluations."""
    allx = np.concatenate([np.asarray(x, float) for x in xis], axis=0)
    _, first, inv = np.unique(np.round(allx, 12), axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    out, k = [], 0
    for x in xis:
        out.append(inv[k:k + len(x)])
        k += len(x)
    return first, out


def _edge_fraction(xi, weights, values, rule, span: float, scale) -> float:
    """The share of a quadrature average carried by the nodes within one unit of the ends +-span of its trapezoid
    directions (0 without such directions): a truncated integrand that is not negligible at the ends (an average that
    grows into its tails, or does not exist) shows here, which the change against the nested grid of the same span
    cannot see."""
    xi = np.asarray(xi, float).reshape(len(weights), -1)
    rules = [rule] * xi.shape[1] if isinstance(rule, str) else list(rule)
    dims = [k for k, r in enumerate(rules) if r == "trapezoid" and k < xi.shape[1]]
    if not dims:
        return 0.0
    edge = np.any(np.abs(xi[:, dims]) >= float(span) - 1.0, axis=1)
    contrib = np.abs(np.asarray(weights)[edge, None] * np.asarray(values).reshape(len(weights), -1)[edge]).sum(axis=0)
    return float(np.max(contrib / np.maximum(np.abs(np.asarray(scale)).reshape(-1), 1e-300)))


def _positive_p(functional, state, *, n: int = 4000, rng=None, gauge: str = "minimal", method: str = "mc",
                n_per_dim=16, n_check: int = 64, tol: float = 1e-3, rule="gauss-hermite", span: float = 8.0) -> RouteResult:
    """Normally ordered average <:F:> = E[F(alpha, beta)] over positive-P pairs of ``state``, where
    ``functional(alpha, beta)`` is the analytic continuation of the observable (it must declare the capability
    "complex_field", as ``qo_core.adapters.sfa_positive_p_functional`` does).  Exact in expectation when the average
    exists.

    ``gauge``: "minimal" (the default; the Takagi factor of the normally ordered covariance, the least spread of the
    pairs, so the continued fields stay as close to the real section as any Gaussian positive-P allows) or "canonical"
    (Drummond-Gardiner). ``method``: "mc" (``n`` samples, with the diagnostics of
    ``phasespace.diagnostics`` and, on ``n_check`` of them, the excess over the real section F(alpha, beta) - F(a_r,
    a_r^*), a_r = (alpha + beta^*)/2, the part that the imaginary noise adds) or "quadrature" (nodes of the gauge's
    noise, ``n_per_dim`` per dimension, by ``rule`` "gauss-hermite" or "trapezoid" on [-span, span], one rule or one per
    dimension (``phasespace.gaussian.rule_nodes``); the change against the coarser grid, 3/4 of the Gauss-Hermite nodes
    and every other trapezoid node, is the certificate, the nodes the grids share evaluated once, and an average that
    does not exist, because the continued response grows faster than the Gaussian weight, shows as a quadrature that
    does not converge)."""
    from ..phasespace import sample_verdict
    from ..theory.expansion import _coarser
    if "complex_field" not in getattr(functional, "capabilities", frozenset()):
        raise ValueError("the positive-P route needs a functional continued to complex fields (capability 'complex_field')")
    if method not in ("mc", "quadrature"):
        raise ValueError("method must be mc or quadrature")
    rng = np.random.default_rng(0) if rng is None else rng
    if method == "quadrature":
        coarse = _coarser(n_per_dim, rule)
        a, b, w, x1 = state.positive_p_quadrature(n_per_dim, gauge, rule, span)
        a2, b2, w2, x2 = state.positive_p_quadrature(coarse, gauge, rule, span)
        first, (i1, i2) = _unique_rows(x1, x2)
        aa, bb = np.concatenate([a, a2])[first], np.concatenate([b, b2])[first]
        with np.errstate(over="ignore", invalid="ignore"):
            vu = np.asarray(functional(aa, bb)).reshape(aa.shape[0], -1)
            vals, v2 = vu[i1], vu[i2]
            mean = np.tensordot(w, vals, axes=1)
            mean2 = np.tensordot(w2, v2, axes=1)
            change = np.abs(mean - mean2) / np.maximum(np.abs(mean), 1e-300)
        finite = bool(np.all(np.isfinite(mean)) and np.all(np.isfinite(mean2)))
        worst = float(np.max(change)) if finite else float("inf")
        edge = _edge_fraction(x1, w, vals, rule, span, mean) if finite else float("inf")
        converged = finite and worst <= tol and edge <= tol
        budget = Budget((Contribution.symmetric("positive-P quadrature", "numerical", float(np.max(np.abs(mean - mean2).real))),)
                        if finite else ())
        validity = ValidityReport({"quadrature_change": (worst, tol, finite and worst <= tol), "finite": (finite, True, finite),
                                   "edge_fraction": (edge, tol, edge <= tol)},
                                  "valid" if converged else "invalid",
                                  "" if converged else ("the positive-P quadrature does not converge: the continued response grows "
                                                        "faster than the Gaussian weight of the noise, so this average does not exist "
                                                        "in this gauge (a sign problem of the normal-ordered functional)"))
        kw = int(np.argmax(np.nan_to_num(change, nan=np.inf)))          # the observable with the largest change
        cert = Certificate("n_per_dim", (coarse, n_per_dim), (float(np.real(mean2[kw])), float(np.real(mean[kw]))),
                           float(tol * abs(mean[kw])) if finite else float("nan"), converged,
                           note=f"positive-P quadrature ({rule}), gauge {gauge}; observable {kw}, the largest relative change")
        return RouteResult("positive-p", "normal", mean.real, budget, {"imaginary_part": mean.imag, "coarse_value": mean2.real},
                           validity, {"method": "quadrature", "gauge": gauge, "rule": rule, "span": span, "n_nodes": int(a.shape[0]),
                                      "n_evaluations": int(aa.shape[0]), "state": getattr(state, "label", "")},
                           {"values": vals, "weights": w, "xi": x1, "certificate": cert})
    # the canonical gauge draws with the generator calls of sample("P+"), with its noise
    a, b, xi = state.sample_positive_p(int(n), rng, gauge)
    with np.errstate(over="ignore", invalid="ignore"):
        vals = np.asarray(functional(a, b))
        vals = vals.reshape(vals.shape[0], -1)
        mean = vals.mean(axis=0)
        se_re = np.sqrt(np.var(vals.real, axis=0, ddof=1) / vals.shape[0])
        se_im = np.sqrt(np.var(vals.imag, axis=0, ddof=1) / vals.shape[0])
    finite_rows = np.all(np.isfinite(vals), axis=1)
    n_bad = int(np.sum(~finite_rows))
    se_ok = bool(np.all(np.isfinite(se_re)) and np.all(np.isfinite(se_im)))
    if finite_rows.sum() >= 8:
        with np.errstate(over="ignore", invalid="ignore"):
            diag = sample_verdict(vals[finite_rows])
    else:
        diag = {"tail_index": float("nan"), "half_sample_drift": float("nan"), "verdict": "invalid"}
    excess = {}
    k = min(int(n_check), int(vals.shape[0]))
    if k > 0 and n_bad == 0:
        ar = 0.5 * (a[:k] + np.conj(b[:k]))
        with np.errstate(over="ignore", invalid="ignore"):
            vr = np.asarray(functional(ar, np.conj(ar))).reshape(k, -1)
            scale = np.maximum(np.mean(np.abs(vr), axis=0), 1e-300)
            ex = np.abs(vals[:k] - vr) / scale
        excess = {"max_excess_ratio": float(np.max(ex)) if np.all(np.isfinite(ex)) else float("inf"),
                  "mean_excess_ratio": float(np.max(np.abs(np.mean(vals[:k] - vr, axis=0)) / scale)), "n_check": k}
    # a diverged average (overflowing samples or a non-finite standard error) is reported, not raised (the normal-order
    # correction runs of 2026-10-04): the verdict is invalid and the budget has no statistical contribution, which would
    # be meaningless
    budget = Budget((Contribution.symmetric("positive-P sampling", "statistical", float(np.max(se_re))),) if se_ok else ())
    diverged = n_bad > 0 or not se_ok
    diagnostics = {"tail_index": (diag["tail_index"], 2.0, not (diag["tail_index"] < 2.0)),
                   "half_sample_drift": (diag["half_sample_drift"], 3.0, not (diag["half_sample_drift"] > 3.0)),
                   "finite_samples": (int(vals.shape[0] - n_bad), int(vals.shape[0]), n_bad == 0),
                   "standard_error_finite": (se_ok, True, se_ok)}
    if excess:
        diagnostics["max_excess_over_real_section"] = (excess["max_excess_ratio"], 10.0, excess["max_excess_ratio"] <= 10.0)
    validity = ValidityReport(diagnostics, "invalid" if diverged else diag["verdict"],
                              "the positive-P average diverged (non-finite samples or standard error): no estimate" if diverged else "")
    growth = None
    if finite_rows.sum() > xi.shape[1] * (xi.shape[1] + 3) // 2 + 1:
        from ..phasespace.diagnostics import growth_exponent
        with np.errstate(divide="ignore", invalid="ignore"):
            growth = growth_exponent(np.log(np.abs(vals[finite_rows])), xi[finite_rows])
    return RouteResult("positive-p", "normal", mean.real, budget,
                       {"imaginary_part": mean.imag, "standard_error_real": se_re, "standard_error_imag": se_im},
                       validity, {"n_samples": int(n), "gauge": gauge, "method": "mc", "state": getattr(state, "label", "")},
                       {"samples": vals, "xi": xi, "diagnostics": diag, "excess": excess, "growth": growth})


def _wigner(model, state, observable: str = "harmonic_intensities", *, method: str = "mc", n: int = 256, n_per_dim: int = 16,
            rng=None, spec=None, tol: float = 0.1, select: Optional[Sequence[int]] = None, n_truncation: Optional[int] = None) -> RouteResult:
    """The symmetric-order (Wigner) average of an observable, the truncated-Wigner value: exact for symmetrically
    ordered observables, and equal to the normally ordered one up to the first Moyal term, whose size (computed on a
    subset) is the validity diagnostic."""
    from ..qo_core.adapters import amplitude_functional
    from ..theory.expansion import DerivativeSpec, normal_order_average
    if state.field_map is None:
        raise ValueError("the state has no field map (use Driver.phase_space or attach a qo_core.FieldMap)")
    F = amplitude_functional(model, state.field_map, observable, select=select)
    res = normal_order_average(F, state, "W", 0, method=method, n=n, n_per_dim=n_per_dim, rng=rng, spec=spec or DerivativeSpec(),
                               tol=tol, n_truncation=n_truncation)
    value = np.asarray(res.terms[0])
    ratio = float(np.max(np.abs(res.next_term) / np.maximum(np.abs(value), 1e-300)))
    budget = Budget((Contribution.symmetric("sampling" if method == "mc" else "quadrature",
                                            "statistical" if method == "mc" else "numerical", float(np.max(res.stat_error))),))
    verdict = "valid" if ratio <= tol else ("marginal" if ratio < 3 * tol else "invalid")
    validity = ValidityReport({"normal_order_correction_ratio": (ratio, tol, ratio <= tol)}, verdict,
                              "the symmetric-order value; as a normally ordered value it is off by the first Moyal term "
                              "(corrections['normal_order_correction']); use wigner+moyal or positive-p beyond the tolerance")
    return RouteResult("wigner", "symmetric", value, budget, {"order_0": value, "normal_order_correction": res.next_term}, validity,
                       {"representation": "W", "method": method, "n_points": res.n_points,
                        "model": getattr(model, "name", type(model).__name__), "state": getattr(state, "label", "")},
                       {"ordered_average": res})


def _negative_variance_rule(s: float, n_series: int, radius: float) -> tuple:
    """The linear rule of the split-P route along a direction of negative variance -s: Chebyshev nodes y_j (first
    kind) on [-r, r], r = radius sqrt(s), and weights q with sum_j q_j g(y_j) = sum_m a_m E[T_m(y / r)], where a are the
    Chebyshev coefficients of the interpolant of g and E the continued Gaussian moments E[y^{2k}] = (-s)^k (2k - 1)!!.
    Also the weights of the two highest orders (the truncation estimate) and of the interpolant at y = 0."""
    from numpy.polynomial import chebyshev as Ch
    n = int(n_series)
    r = float(radius) * np.sqrt(s)
    u = np.cos(np.pi * (np.arange(n) + 0.5) / n)
    Vc = Ch.chebvander(u, n - 1)                                       # g(y_j) = sum_m a_m T_m(u_j)
    mom = np.zeros(n)                                                 # E[u^l] for u = y / r, var(u) = -s / r^2
    for l in range(0, n, 2):
        dfact = float(np.prod(np.arange(l - 1, 0, -2))) if l > 1 else 1.0
        mom[l] = (-s / r**2) ** (l // 2) * dfact
    e = np.array([Ch.cheb2poly(np.eye(n)[m]) @ mom[:m + 1] for m in range(n)])     # E[T_m(u)]
    Vinv = np.linalg.inv(Vc)                                          # a = Vinv g
    q = Vinv.T @ e
    tail = [Vinv[m] * e[m] for m in (n - 2, n - 1)]                    # a_m E[T_m] for the two highest orders
    zero = Vinv.T @ Ch.chebvander(np.zeros(1), n - 1)[0]               # the interpolant at y = 0
    return r * u, q, tail, zero


def _split_p(model, state, observable: str = "harmonic_intensities", *, n_per_dim=16, rule="gauss-hermite", span: float = 8.0,
             n_series: int = 15, radius: float = 2.5, select: Optional[Sequence[int]] = None, tol: float = 1e-3) -> RouteResult:
    """The normally ordered average from real fields only, the independent check of the positive-P route: no
    continuation of the response, no positive-P pairs.

    The P function of a Gaussian state is formally the Gaussian of covariance cov_real("P") = W - 1/4, whose variance is
    negative along a squeezed quadrature.  Along the eigen-directions of positive variance (anti-squeezed) the average is
    a quadrature (``n_per_dim``, ``rule``, ``span`` as for the positive-P route; the coarser grid is the certificate).
    Along a direction of negative variance -s the normally ordered moments are the continued Gaussian moments
    E[y^{2k}] = (-s)^k (2k - 1)!!: applied to the Chebyshev interpolant of the real-field response on ``n_series``
    nodes over [-radius sqrt(s), radius sqrt(s)] they give a linear rule (exact for responses polynomial of degree
    < n_series there; for an entire response the moments sum to the analytic continuation, as e^{i k y} -> e^{k^2 s / 2}).
    The two highest Chebyshev orders and the rounding of the node values amplified by sum |q| are the truncation
    estimate.
    ``model`` is a response model (``qo_core`` interface) of the state's field map, or a functional F(alpha) of real
    fields.  At most two directions of negative variance (multimode squeezing beyond that: positive-p)."""
    from ..phasespace.gaussian import _per_direction, rule_nodes
    from ..qo_core.adapters import amplitude_functional
    from ..theory.expansion import _coarser
    if hasattr(model, "response"):
        if state.field_map is None:
            raise ValueError("the state has no field map (use Driver.phase_space or attach a qo_core.FieldMap)")
        F = amplitude_functional(model, state.field_map, observable, select=select)
    else:
        F = model
    C = state.cov_real("P")
    lam, V = np.linalg.eigh(C)
    big = max(1.0, float(np.abs(lam).max()))
    pos = np.where(lam > 1e-12 * big)[0][::-1]                         # by decreasing variance
    neg = np.where(lam < -1e-12 * big)[0]
    if neg.size > 2:
        raise ValueError(f"{neg.size} directions of negative P variance; the split-P route takes at most two (use positive-p)")
    counts = [int(c) for c in _per_direction(n_per_dim, pos.size, "n_per_dim")] if pos.size else []
    rules = _per_direction(rule, pos.size, "rule") if pos.size else []
    coarse = _coarser(tuple(counts), tuple(rules)) if pos.size else ()

    def pos_grid(cnts):
        axes, wts = [], []
        for c, rl, k in zip(cnts, rules, pos):
            x, w = rule_nodes(int(c), rl, span)
            axes.append(np.sqrt(lam[k]) * x)
            wts.append(w)
        if not axes:
            return np.zeros((1, 0)), np.ones(1)
        g = np.meshgrid(*axes, indexing="ij")
        pts = np.stack([a.reshape(-1) for a in g], axis=1)
        w = np.ones(pts.shape[0])
        for wd in np.meshgrid(*wts, indexing="ij"):
            w = w * wd.reshape(-1)
        return pts, w

    p1, w1 = pos_grid(counts)
    p2, w2 = pos_grid(coarse)
    rules_neg = [_negative_variance_rule(-lam[k], n_series, radius) for k in neg]
    if rules_neg:
        yg = np.meshgrid(*[r[0] for r in rules_neg], indexing="ij")
        ypts = np.stack([a.reshape(-1) for a in yg], axis=1)
        q = np.ones(ypts.shape[0])
        for qd in np.meshgrid(*[r[1] for r in rules_neg], indexing="ij"):
            q = q * qd.reshape(-1)
        z0 = np.ones(ypts.shape[0])
        for zd in np.meshgrid(*[r[3] for r in rules_neg], indexing="ij"):
            z0 = z0 * zd.reshape(-1)
        tails = []
        for d, rn in enumerate(rules_neg):                            # the highest orders of one direction, the rule in the others
            for tvec in rn[2]:
                parts = [tvec if dd == d else rules_neg[dd][1] for dd in range(len(rules_neg))]
                tw = np.ones(ypts.shape[0])
                for pd in np.meshgrid(*parts, indexing="ij"):
                    tw = tw * pd.reshape(-1)
                tails.append(tw)
    else:
        ypts, q, z0, tails = np.zeros((1, 0)), np.ones(1), np.ones(1), []
    ny = ypts.shape[0]

    def full(pp):                                                     # tensor nodes (positive, negative) in eigen-coordinates
        P = np.repeat(pp, ny, axis=0)
        Y = np.tile(ypts, (pp.shape[0], 1))
        return np.concatenate([P, Y], axis=1)

    f1, f2 = full(p1), full(p2)
    first, (i1, i2) = _unique_rows(f1, f2)
    allc = np.concatenate([f1, f2])[first]
    basis = np.concatenate([V[:, pos], V[:, neg]], axis=1)
    xy = state.mean_real() + allc @ basis.T
    alpha = state._to_complex(xy)
    with np.errstate(over="ignore", invalid="ignore"):
        vu = np.asarray(F(alpha), complex).reshape(alpha.shape[0], -1)
    v1 = vu[i1].reshape(p1.shape[0], ny, -1)
    v2 = vu[i2].reshape(p2.shape[0], ny, -1)
    g1 = np.tensordot(v1, q, axes=([1], [0]))                         # the negative-direction rule at every positive node
    g2 = np.tensordot(v2, q, axes=([1], [0]))
    value = np.tensordot(w1, g1, axes=1)
    value2 = np.tensordot(w2, g2, axes=1)
    marg = np.tensordot(w1, np.tensordot(v1, z0, axes=([1], [0])), axes=1)
    trunc = (np.sum([np.abs(np.tensordot(w1, np.tensordot(v1, t, axes=([1], [0])), axes=1)) for t in tails], axis=0)
             if tails else np.zeros_like(np.abs(value)))
    scale = np.maximum(np.abs(value), 1e-300)
    qchange = np.abs(value - value2) / scale
    amplification = float(np.sum(np.abs(q)))
    roundoff = amplification * np.finfo(float).eps * np.tensordot(w1, np.max(np.abs(v1), axis=1), axes=1)
    trunc = trunc + roundoff                                          # the rule amplifies the rounding of the node values
    trel = trunc / scale
    finite = bool(np.all(np.isfinite(value)) and np.all(np.isfinite(value2)))
    worst_q = float(np.max(qchange)) if finite else float("inf")
    worst_t = float(np.max(trel)) if finite else float("inf")
    xi1 = p1 / np.sqrt(lam[pos])[None, :] if pos.size else p1
    edge = _edge_fraction(xi1, w1, g1, rules, span, value) if (finite and pos.size) else (0.0 if finite else float("inf"))
    ok = finite and worst_q <= tol and worst_t <= tol and edge <= tol
    budget = Budget((Contribution.symmetric("split-P quadrature", "numerical", float(np.max(np.abs(value - value2)))),
                     Contribution.symmetric("split-P series truncation", "numerical", float(np.max(trunc))))
                    if finite else ())
    validity = ValidityReport({"quadrature_change": (worst_q, tol, finite and worst_q <= tol),
                               "series_truncation": (worst_t, tol, finite and worst_t <= tol),
                               "amplification": (amplification, 1e8, amplification <= 1e8),
                               "edge_fraction": (edge, tol, edge <= tol)},
                              "valid" if ok else "invalid",
                              "" if ok else "the split-P average is not converged (quadrature or the series along the squeezed directions)")
    return RouteResult("split-p", "normal", value.real, budget,
                       {"coarse_value": value2.real, "series_truncation": trunc, "positive_directions_only": marg.real,
                        "imaginary_part": value.imag},
                       validity, {"n_positive": int(pos.size), "n_negative": int(neg.size), "rule": rule, "span": span,
                                  "n_series": int(n_series), "radius": float(radius), "n_evaluations": int(alpha.shape[0]),
                                  "state": getattr(state, "label", ""), "model": getattr(model, "name", type(model).__name__)},
                       {"node_values": v1, "weights": w1, "series_weights": q})


def _photon_numbers(rdm) -> np.ndarray:
    m = rdm.shape[0]
    d = np.real(np.einsum("ijij->ij", rdm))
    return np.array([d.sum(axis=1) @ np.arange(m), d.sum(axis=0) @ np.arange(m)])


def _half_step(qed):
    """The problem at half the time step with the same absorption rate: the engine applies its boundary mask once per
    step, so the half step takes its square root (otherwise the absorber, not the step, would change)."""
    from dataclasses import fields, replace
    base = qed.atom

    class _HalfMask(type(base)):                  # type: ignore[misc,valid-type]
        def mask(self):
            return super().mask() ** 0.5
    atom = _HalfMask(**{f.name: getattr(base, f.name) for f in fields(base)})
    return replace(qed, dt=float(qed.dt) / 2, atom=atom)


def _qed_fock(qed, *, certify: bool = False) -> RouteResult:
    """The exact few-mode QED engine (``qedhhg.HarmonicModeQED``: one electron, two quantized harmonic modes, a classical
    driver): the photon numbers of the two modes (normal order), with the electron traced and the absorbed part removed
    (the state's own norm).  Budget: the population of the highest Fock level as the truncation scale; with ``certify``
    the changes with one more Fock level and with half the time step at the same absorption rate (numerical
    contributions)."""
    out = qed.propagate()
    rdm = out["photon_rdm"] / out["norm"]
    n = _photon_numbers(rdm)
    m = rdm.shape[0]
    d = np.real(np.einsum("ijij->ij", rdm))
    top = float(max(d[m - 1, :].sum(), d[:, m - 1].sum()))
    contribs = [Contribution.symmetric("Fock truncation (population of the highest level)", "numerical", top * m)]
    if certify:
        from dataclasses import replace
        o2 = replace(qed, fock_cutoff=int(qed.fock_cutoff) + 1).propagate()
        n_up = _photon_numbers(o2["photon_rdm"] / o2["norm"])
        o3 = _half_step(qed).propagate()
        n_half = _photon_numbers(o3["photon_rdm"] / o3["norm"])
        contribs = [Contribution.symmetric("Fock cutoff (one more level)", "numerical", float(np.max(np.abs(n_up - n)))),
                    Contribution.symmetric("time step (half, same absorption rate)", "numerical", float(np.max(np.abs(n_half - n))))]
    return RouteResult("qed-fock", "normal", n, Budget(tuple(contribs)), validity=ValidityReport({}, "exact"),
                       provenance={"fock_cutoff": int(qed.fock_cutoff), "dt": float(qed.dt), "orders": tuple(qed.orders)},
                       extra={"native": out, "photon_rdm": rdm, "absorbed_norm": 1.0 - float(out["norm"])})


def _lindblad_trajectories(qed, *, kappa=(0.0, 0.0), n_traj: int = 100, n_batches: int = 4, rng=None) -> RouteResult:
    """The open joint electron-field dynamics (``open_systems.qed_adapter.OpenHarmonicQED``: the ionization sink and
    photon loss ``kappa``, quantum-jump trajectories): the photon numbers of the emitted light averaged over the
    trajectories (the part that left with the ionized electron included), with the standard error from ``n_batches``
    independent batches; extras: the photon numbers given no ionization and the sink fraction."""
    from ..open_systems.qed_adapter import OpenHarmonicQED
    rng = np.random.default_rng(0) if rng is None else rng
    per = max(int(n_traj) // max(int(n_batches), 1), 1)
    res = [OpenHarmonicQED(qed, kappa=tuple(kappa)).trajectories(per, rng=np.random.default_rng(int(rng.integers(2**63))))
           for _ in range(max(int(n_batches), 1))]
    n_all = np.array([_photon_numbers(r.photon_rdm) for r in res])
    sink = np.array([r.sink_fraction for r in res])
    value = n_all.mean(axis=0)
    se = n_all.std(axis=0, ddof=1) / np.sqrt(len(res)) if len(res) > 1 else np.full(2, np.nan)
    no_sink = [r.conditioned["no_sink_rdm"] for r in res if r.conditioned.get("no_sink_rdm") is not None]
    contribs = (Contribution.symmetric("trajectory sampling", "statistical", float(np.nanmax(se)) if np.isfinite(se).any() else 0.0),)
    validity = ValidityReport({"batches": (len(res), 2, len(res) >= 2)}, "valid" if len(res) >= 2 else "marginal",
                              "" if len(res) >= 2 else "one batch: no standard error")
    return RouteResult("lindblad-trajectories", "normal", value, Budget(contribs), {}, validity,
                       {"kappa": tuple(float(k) for k in kappa), "n_traj": per * len(res), "n_batches": len(res)},
                       {"sink_fraction": float(sink.mean()), "photon_numbers_no_sink": (np.mean([_photon_numbers(x) for x in no_sink], axis=0)
                                                                                       if no_sink else None),
                        "batches": res})


def _register_defaults():
    defaults = [
        ("ensemble-intensity", _ensemble_intensity, "native", (), "fock-sfa", "run_experiment, intensity level", True),
        ("ensemble-trajectory", _ensemble_trajectory, "native", (), "fock-sfa", "run_experiment, trajectory level", True),
        ("fluctuation-operator", _fluctuation_operator, "native", (), "fock-sfa", "Gaussian expansion around the mean field", True),
        ("ensemble-fixed-amplitude", _ensemble_fixed_amplitude, "native", (), "fock-sfa", "fluctuation_hhg ensemble route", True),
        ("fock-sfa", _fock_sfa, "normal", (), "", "exact few-photon Fock route (qhhg.fock_sfa)", True),
        ("wigner+moyal", _expansion_route("wigner+moyal", "W"), "normal", (), "positive-p", "Wigner average + Moyal series", False),
        ("husimi+moyal", _expansion_route("husimi+moyal", "Q"), "normal", (), "positive-p", "Husimi average + Moyal series", False),
        ("positive-p", _positive_p, "normal", ("complex_field",), "split-p", "positive-P average of a continued observable, minimal gauge (exact in expectation)", False),
        ("split-p", _split_p, "normal", (), "positive-p", "normally ordered average from real fields: P quadrature and the continued moments of the squeezed directions", False),
        ("wigner", _wigner, "symmetric", (), "wigner+moyal", "Wigner (symmetric-order) average, truncated Wigner", False),
        ("qed-fock", _qed_fock, "normal", (), "", "exact few-mode QED engine (qedhhg.HarmonicModeQED)", False),
        ("lindblad-trajectories", _lindblad_trajectories, "normal", (), "qed-fock", "open joint electron-field dynamics, quantum jumps", False),
    ]
    for name, fn, ordering, needs, ref, desc, wrapper in defaults:
        if name not in list_routes():
            register_route(name, fn, ordering=ordering, needs=needs, reference=ref, description=desc, wrapper=wrapper)


_register_defaults()


def run_route(name: str, *args, **kwargs) -> RouteResult:
    """Run a registered route by name."""
    return get_route(name).fn(*args, **kwargs)


def route_report(model, state, observable: str = "harmonic_intensities", *, select: Optional[Sequence[int]] = None,
                 n: int = 128, method: str = "mc", n_per_dim: int = 12, rng=None, spec=None, tol: float = 0.1,
                 depletion_fraction: Optional[float] = None) -> dict:
    """Run the cheap expansion routes (Wigner + Moyal and Husimi + Moyal at first order) and recommend from the computed
    errors: the route with the smallest truncation ratio that is valid, or none (with the advice to use the positive-P
    route) when both fail.  Returns the RouteResults, the classical (order-0) Wigner value and the size of the first
    normal-order correction relative to it. With ``depletion_fraction`` (``qhhg.backaction_mixture``) the report also
    judges the fixed driver that every route assumes, and recommends no route when the driver is depleted beyond it."""
    rows = {}
    for name in ("wigner+moyal", "husimi+moyal"):
        rows[name] = run_route(name, model, state, observable, order=1, method=method, n=n, n_per_dim=n_per_dim,
                               rng=np.random.default_rng(0) if rng is None else rng, spec=spec, tol=tol, select=select)
    w = rows["wigner+moyal"]
    classical = np.asarray(w.corrections["order_0"])
    first = np.asarray(w.corrections["order_1"])
    rel_first = np.abs(first) / np.maximum(np.abs(classical), 1e-300)
    valid = [k for k, r in rows.items() if r.validity.verdict == "valid"]
    best = min(valid, key=lambda k: float(np.max(np.abs(rows[k].corrections["next"]) / np.maximum(np.abs(rows[k].value), 1e-300)))) if valid else None
    out = {"routes": rows, "classical_wigner": classical, "first_correction_relative": rel_first,
           "recommended": best or "positive-p (both expansions fail their truncation test)",
           "note": "the classical average is the order-0 Wigner term; the first correction converts it to normal order"}
    if depletion_fraction is not None:                     # every route keeps the driver fixed
        from .backaction_mixture import fixed_driver_validity
        out["fixed_driver"] = fixed_driver_validity(depletion_fraction)
        if out["fixed_driver"]["verdict"] == "invalid":
            out["recommended"] = "none: the driver is depleted beyond the fixed-driver approximation (qhhg.backaction_mixture)"
    return out
