# SPDX-License-Identifier: MIT
"""Calibrated hypothesis tests for streaking certification.

The delta-method z test of :func:`.statistics.certify_squeezing_with_confidence`
is anticonservative at small electron numbers: under the coherent null the
Rayleigh-debiased 2ω amplitude has a heavy upper tail and the retrieved
``var_min`` is not Gaussian, so a nominal 5 % test fires ≈ 9 % of the time
at 300 electrons per delay.  This module replaces it with tests whose size
is controlled:

* an exact-likelihood **likelihood-ratio test**.  With ``n_i`` electrons at
  delay ``i`` the sample variance satisfies ``(n_i − 1) s_i² / V_i ~ χ²_{n_i−1}``,
  so the log-likelihood of the variance model ``V_i(β)`` is
  ``ℓ(β) = Σ_i −(n_i − 1)/2 [ln V_i + s_i²/V_i]``.  H0 (no squeezing) is the
  one-sided boundary ``V_min = V_vac`` with a non-negative classical
  modulation; H1 is the unconstrained model.  ``Λ = 2(ℓ_1 − ℓ_0)``;
* three references for Λ: the asymptotic boundary mixture
  ``½χ²₀ + ½χ²₁`` (``method="lr_asymptotic"``) — which FAILS here (size
  ≈ 0.19 at nominal 0.05) because the modulation phase is a nuisance
  parameter that exists only under the alternative (a Davies-type
  problem), kept only to document that failure; a **Bartlett-type**
  correction ``Λ/c`` with ``c = E_H0[Λ]/½`` estimated by bootstrap
  (``"lr_bartlett"``); and the **parametric bootstrap** of Λ itself under
  the fitted null (``"lr_bootstrap"``);
* a bootstrap-calibrated version of the z statistic (``"z_bootstrap"``,
  the default): the same delta-method statistic, referred to its own
  parametric-bootstrap null distribution under the fitted H0.  It is
  size-controlled like ``lr_bootstrap`` and ~30× faster because the
  statistic is a closed-form weighted fit.

:func:`size_calibration_curve` and :func:`power_curve` produce the
empirical size (vs nominal) and power of every method by Monte Carlo, the
calibration curve shown in the SM.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2

from .statistics import _standard_errors, _weighted_fit, certify_squeezing_with_confidence, sample_streaking_counts

METHODS = ("z", "z_bootstrap", "lr_asymptotic", "lr_bartlett", "lr_bootstrap")


# ---------------------------------------------------------------------------
# exact likelihood of the variance trace
# ---------------------------------------------------------------------------

def _design(trace: dict) -> np.ndarray:
    tau, f, w = trace["delays"], trace["envelope"], trace["omega"]
    return np.column_stack([f**2, f**2 * np.cos(2 * w * tau), f**2 * np.sin(2 * w * tau)])


def _loglik(beta: np.ndarray, A: np.ndarray, s2: np.ndarray, n: np.ndarray,
            sigma0_sq: float) -> float:
    V = A @ beta + sigma0_sq
    if np.any(V <= 0):
        return -np.inf
    return float(np.sum(-0.5 * (n - 1.0) * (np.log(V) + s2 / V)))


def _wls_start(trace: dict) -> np.ndarray:
    A = _design(trace)
    y = trace["var_p"] - trace["sigma0_sq"]
    _, se_v = _standard_errors(trace)
    beta, _ = _weighted_fit(A, y, np.full_like(y, max(float(np.mean(se_v)), 1e-300)))
    return beta


def _mle_free(trace: dict) -> tuple[np.ndarray, float]:
    A, s2 = _design(trace), np.asarray(trace["var_p"], dtype=float)
    n = np.asarray(trace["n_per_delay"], dtype=float)
    sig = trace["sigma0_sq"]
    b0 = _wls_start(trace)
    res = minimize(lambda b: -_loglik(b, A, s2, n, sig), b0, method="Nelder-Mead",
                   options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 4000})
    return res.x, -res.fun


def _mle_null(trace: dict, level: float) -> tuple[np.ndarray, float]:
    """H0: V_min = level (momentum units) with a non-negative classical
    modulation: β = (level + B, B cos θ, B sin θ), B ≥ 0."""
    A, s2 = _design(trace), np.asarray(trace["var_p"], dtype=float)
    n = np.asarray(trace["n_per_delay"], dtype=float)
    sig = trace["sigma0_sq"]
    b_free = _wls_start(trace)
    d = b_free - np.array([level, 0.0, 0.0])
    th0 = float(np.arctan2(d[2], d[1]))

    def nll(p):
        B, th = p
        return -_loglik(np.array([level + abs(B), abs(B) * np.cos(th), abs(B) * np.sin(th)]), A, s2, n, sig)

    best = None
    for B0 in (0.0, max(np.hypot(d[1], d[2]), 1e-6), max(d[0], 1e-6)):
        res = minimize(nll, [B0, th0], method="Nelder-Mead",
                       options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 4000})
        if best is None or res.fun < best.fun:
            best = res
    B, th = abs(best.x[0]), best.x[1]
    return np.array([level + B, B * np.cos(th), B * np.sin(th)]), -best.fun


def lr_statistic(trace: dict, level: float) -> dict:
    """Λ = 2(ℓ_free − ℓ_H0) for H0: V_min ≥ level (boundary at level).
    Λ = 0 when the unconstrained MLE already has V_min ≥ level."""
    b1, l1 = _mle_free(trace)
    vmin_free = b1[0] - np.hypot(b1[1], b1[2])
    if vmin_free >= level:
        return {"lambda": 0.0, "beta_free": b1, "beta_null": b1, "loglik_free": l1,
                "loglik_null": l1, "v_min_momentum": float(vmin_free)}
    b0, l0 = _mle_null(trace, level)
    lam = max(2.0 * (l1 - l0), 0.0)
    return {"lambda": float(lam), "beta_free": b1, "beta_null": b0, "loglik_free": l1,
            "loglik_null": l0, "v_min_momentum": float(vmin_free)}


def _bootstrap_null_traces(trace: dict, beta_null: np.ndarray, n_boot: int,
                           rng: np.random.Generator):
    A = _design(trace)
    n = np.asarray(trace["n_per_delay"], dtype=float)
    v_null = A @ beta_null + trace["sigma0_sq"]
    for _ in range(int(n_boot)):
        bt = dict(trace)
        bt["var_p"] = v_null * rng.chisquare(n - 1.0) / (n - 1.0)
        yield bt


def _certify_squeezing_calibrated_impl(
    trace: dict,
    vacuum_reference: float = 0.5,
    confidence: float = 0.95,
    method: str = "z_bootstrap",
    n_boot: int = 200,
    rng: Optional[np.random.Generator] = None,
    null: str = "least_favorable",
) -> dict:
    """Size-controlled certification of sub-vacuum squeezing from a trace.

    Parameters
    ----------
    trace : dict
        Empirical trace (``n_per_delay``, ``mean_p``, ``var_p``, metadata).
    vacuum_reference : float
        Vacuum level in field units (½ in the library convention); the
        momentum-units level is ``coupling² × vacuum_reference``.
    method : {"lr_bootstrap", "lr_bartlett", "lr_asymptotic", "z_bootstrap", "z"}
        See the module docstring.  ``"z"`` is the delta-method test.
    n_boot : int
        Bootstrap replicates for the bootstrap and Bartlett methods.
    null : {"least_favorable", "fitted"}
        Null model used to generate the bootstrap reference.  The null
        family (V_min ≥ vacuum with any non-negative classical modulation)
        has its largest false-positive rate at the pure coherent member
        (no modulation: the Rayleigh bias of the 2ω amplitude is maximal
        there), so ``"least_favorable"`` bootstraps under
        ``β = (level, 0, 0)`` and controls the size over the whole family.
        ``"fitted"`` uses the constrained MLE (classical modulation B̂ ≥ 0)
        and is anticonservative when the data are actually coherent.

    Returns
    -------
    dict
        ``"certified"``, ``"p_value"``, ``"statistic"``, ``"method"``,
        ``"v_min"`` (field units, from the free MLE), ``"lambda"``
        (LR methods), ``"bartlett_factor"`` (Bartlett), ``"null_statistics"``
        (bootstrap methods), ``"p_value_floor"`` (the bootstrap methods' least
        p-value, 1/(n_boot + 1), which a statistic beyond every null draw
        gets), plus the fitted null model.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    rng = np.random.default_rng(0) if rng is None else rng
    alpha = 1.0 - confidence
    k2 = trace["coupling"] ** 2
    level = k2 * vacuum_reference
    if method == "z":
        out = certify_squeezing_with_confidence(trace, vacuum_reference, confidence)
        out["method"] = "z"
        out["statistic"] = out["z"]
        out["note"] = ("delta-method z test: anticonservative at small n "
                       "(size ~0.09 at 300 electrons/delay for nominal 0.05); "
                       "use lr_bootstrap for a size-controlled test")
        return out
    lr = lr_statistic(trace, level)
    v_min_field = lr["v_min_momentum"] / k2
    if null == "least_favorable":
        beta_boot = np.array([level, 0.0, 0.0])
    elif null == "fitted":
        beta_boot = lr["beta_null"]
    else:
        raise ValueError("null must be 'least_favorable' or 'fitted'")
    base = {"method": method, "confidence": float(confidence), "null": null,
            "v_min": float(v_min_field), "lambda": lr["lambda"],
            "beta_free": lr["beta_free"], "beta_null": lr["beta_null"],
            "db_below_shot_noise": float(10.0 * np.log10(vacuum_reference / v_min_field))
            if v_min_field > 0 else float("inf")}
    if method == "lr_asymptotic":
        p = 0.5 * chi2.sf(lr["lambda"], 1) if lr["lambda"] > 0 else 1.0
        base.update({"p_value": float(p), "statistic": lr["lambda"], "certified": bool(p < alpha)})
        return base
    if method == "z_bootstrap":
        z_obs = certify_squeezing_with_confidence(trace, vacuum_reference, confidence)["z"]
        null_z = np.array([certify_squeezing_with_confidence(bt, vacuum_reference, confidence)["z"]
                           for bt in _bootstrap_null_traces(trace, beta_boot, n_boot, rng)])
        p = float((np.sum(null_z >= z_obs) + 1.0) / (len(null_z) + 1.0))
        base.update({"p_value": p, "statistic": float(z_obs), "certified": bool(p < alpha),
                     "null_statistics": null_z, "critical_value": float(np.quantile(null_z, confidence)),
                     "p_value_floor": 1.0 / (len(null_z) + 1.0)})          # the least p the null sample resolves
        return base
    # LR bootstrap / Bartlett: null distribution of Λ under the fitted H0
    null_lam = np.array([lr_statistic(bt, level)["lambda"]
                         for bt in _bootstrap_null_traces(trace, beta_boot, n_boot, rng)])
    if method == "lr_bootstrap":
        p = float((np.sum(null_lam >= lr["lambda"]) + 1.0) / (len(null_lam) + 1.0))
        base.update({"p_value": p, "statistic": lr["lambda"], "certified": bool(p < alpha),
                     "null_statistics": null_lam, "critical_value": float(np.quantile(null_lam, confidence)),
                     "p_value_floor": 1.0 / (len(null_lam) + 1.0)})
        return base
    # Bartlett-type: rescale Λ so that its null mean matches the ½χ²₀+½χ²₁ mean (½)
    c = max(float(np.mean(null_lam)) / 0.5, 1e-6)
    lam_b = lr["lambda"] / c
    p = 0.5 * chi2.sf(lam_b, 1) if lam_b > 0 else 1.0
    base.update({"p_value": float(p), "statistic": float(lam_b), "certified": bool(p < alpha),
                 "bartlett_factor": c, "null_statistics": null_lam})
    return base


# ---------------------------------------------------------------------------
# Monte-Carlo calibration curves
# ---------------------------------------------------------------------------


def certify_squeezing_calibrated(trace: dict, vacuum_reference: float = 0.5, confidence: float = 0.95, method: str = "z_bootstrap",
                                 n_boot: int = 200, rng: Optional[np.random.Generator] = None, typed: bool = False, **kw):
    """Calibrated squeezing certification (see :func:`_certify_squeezing_calibrated_impl`);
    the result records ``n_per_delay`` of the analysed trace, and ``typed=True`` returns a
    :class:`ultrafastq.results.Certification`."""
    out = _certify_squeezing_calibrated_impl(trace, vacuum_reference, confidence, method, n_boot, rng, **kw)
    out["n_per_delay"] = int(round(float(np.mean(trace["n_per_delay"])))) if "n_per_delay" in trace else 0
    out["test"] = "certify_squeezing_calibrated"
    if typed:
        from ..results import Certification
        return Certification.from_test(out, test=out["test"], confidence=confidence, trace=trace)
    return out

def size_calibration_curve(
    null_trace: dict,
    electrons_per_delay: int,
    methods=("z", "lr_asymptotic", "lr_bootstrap"),
    n_datasets: int = 200,
    n_boot: int = 100,
    nominal_levels=(0.01, 0.025, 0.05, 0.1, 0.2),
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """Empirical size of each method versus the nominal level under a null
    trace (coherent or classical mixture): p-values of ``n_datasets``
    simulated data sets are compared with each nominal level.

    Returns ``{"nominal": levels, "size": {method: array}, "se": {method: array},
    "p_values": {method: array}}``; a calibrated test lies on the diagonal.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    levels = np.asarray(nominal_levels, dtype=float)
    pvals = {m: [] for m in methods}
    for _ in range(int(n_datasets)):
        tr = sample_streaking_counts(null_trace, electrons_per_delay, rng)
        for m in methods:
            pvals[m].append(certify_squeezing_calibrated(tr, method=m, n_boot=n_boot, rng=rng)["p_value"])
    out = {"nominal": levels, "size": {}, "se": {}, "p_values": {}}
    for m in methods:
        p = np.array(pvals[m])
        size = np.array([np.mean(p < a) for a in levels])
        out["size"][m] = size
        out["se"][m] = np.sqrt(np.maximum(size * (1 - size), 1e-9) / len(p))
        out["p_values"][m] = p
    return out


def power_curve(
    alt_trace: dict,
    electrons_per_delay: int,
    methods=("z", "lr_asymptotic", "lr_bootstrap"),
    n_datasets: int = 100,
    n_boot: int = 100,
    confidence: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """Empirical power (certification rate) of each method under a squeezed
    alternative trace at the stated confidence."""
    rng = np.random.default_rng(0) if rng is None else rng
    hits = {m: 0 for m in methods}
    for _ in range(int(n_datasets)):
        tr = sample_streaking_counts(alt_trace, electrons_per_delay, rng)
        for m in methods:
            hits[m] += int(certify_squeezing_calibrated(tr, confidence=confidence, method=m,
                                                        n_boot=n_boot, rng=rng)["certified"])
    return {m: hits[m] / float(n_datasets) for m in methods}
