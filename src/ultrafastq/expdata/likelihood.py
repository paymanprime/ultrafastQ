# SPDX-License-Identifier: MIT
"""Likelihood inference and Bayesian/sequential/blind analysis (E.2).

All tools use the exact likelihood of the per-delay sample variances of
a streaking trace, ``(n_i − 1)s_i²/V_i ~ χ²_{n_i−1}`` with
``V_i(β) = σ₀² + f_i²(c₀ + c₂cos2ωτ_i + s₂sin2ωτ_i)`` (see
:mod:`.inference`).

E.1  :func:`mle_fit` returns the maximum-likelihood coefficients, the
observed Fisher information (numerical Hessian of −ℓ), Fisher (Wald)
confidence intervals for the coefficients and for the derived minimum
quadrature variance ``V_min = (c₀ − |c_2ω|)/κ²``, and
:func:`profile_likelihood_interval` the profile-likelihood interval for
``V_min`` (the set where ``2[ℓ_max − ℓ_prof(v)] ≤ χ²₁(1−α)``), whose
coverage is checked by Monte Carlo in the test suite.

E.2  :func:`posterior_sample` draws from the posterior of ``(c₀, c₂, s₂)``
with flat priors on the physical region by an adaptive Metropolis
sampler (no external dependency); :func:`bayes_factor_squeezed` gives the
Bayes factor of ``V_min < ½`` against ``V_min ≥ ½`` for a nested
encompassing prior (ratio of posterior to prior odds of the two regions);
:func:`sequential_test` is Wald's sequential probability-ratio test between
a squeezed alternative and the coherent null on batches of electrons,
with error levels α, β and the expected stopping electron number;
:func:`blind_trace` / :func:`unblind` implement blind analysis (a hidden
multiplicative offset on the variance trace keyed by a seed and checked by
a hash).
"""

from __future__ import annotations

import hashlib
from typing import Callable, Optional

import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2, norm

from .inference import _design, _loglik, _mle_free, _wls_start

# ---------------------------------------------------------------------------
# E.1
# ---------------------------------------------------------------------------

def _hessian(f: Callable, x: np.ndarray, h: float) -> np.ndarray:
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            ei = np.zeros(n)
            ej = np.zeros(n)
            ei[i] = h
            ej[j] = h
            H[i, j] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h * h)
    return H


def mle_fit(trace: dict, confidence: float = 0.95) -> dict:
    """Exact-likelihood MLE of (c₀, c₂, s₂) with observed-Fisher (Wald)
    confidence intervals for the coefficients and for V_min (delta method
    on the Fisher covariance)."""
    A, s2 = _design(trace), np.asarray(trace["var_p"], dtype=float)
    n = np.asarray(trace["n_per_delay"], dtype=float)
    sig = trace["sigma0_sq"]
    beta, l1 = _mle_free(trace)
    def nll(b):
        return -_loglik(b, A, s2, n, sig)
    H = _hessian(nll, beta, 1e-5 * max(abs(beta[0]), 1e-9))
    cov = np.linalg.pinv(H)
    k2 = trace["coupling"] ** 2
    a2 = float(np.hypot(beta[1], beta[2]))
    g = np.array([1.0, -beta[1] / max(a2, 1e-300), -beta[2] / max(a2, 1e-300)]) / k2
    vmin = (beta[0] - a2) / k2
    se_vmin = float(np.sqrt(max(g @ cov @ g, 0.0)))
    z = norm.ppf(0.5 + confidence / 2)
    return {"beta": beta, "loglik": l1, "fisher_information": H, "cov": cov,
            "se": np.sqrt(np.clip(np.diag(cov), 0, None)),
            "v_min": float(vmin), "se_v_min": se_vmin,
            "v_min_ci_fisher": (float(vmin - z * se_vmin), float(vmin + z * se_vmin)),
            "confidence": float(confidence)}


def profile_loglik(trace: dict, v: float) -> float:
    """Profile log-likelihood at fixed V_min = v: maximize over the
    modulation amplitude B ≥ 0 and phase θ with c₀ = κ²v + B,
    (c₂, s₂) = B(cos θ, sin θ)."""
    A, s2 = _design(trace), np.asarray(trace["var_p"], dtype=float)
    n = np.asarray(trace["n_per_delay"], dtype=float)
    sig = trace["sigma0_sq"]
    level = trace["coupling"] ** 2 * v
    b0 = _wls_start(trace)
    th0 = float(np.arctan2(b0[2], b0[1]))
    B0 = max(np.hypot(b0[1], b0[2]), 1e-9)

    def nll(p):
        B, th = abs(p[0]), p[1]
        return -_loglik(np.array([level + B, B * np.cos(th), B * np.sin(th)]), A, s2, n, sig)
    best = None
    for start in ([B0, th0], [0.5 * B0, th0], [2 * B0, th0 + 0.3]):
        r = minimize(nll, start, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 3000})
        if best is None or r.fun < best.fun:
            best = r
    return float(-best.fun)


def profile_likelihood_interval(trace: dict, confidence: float = 0.95, n_grid: int = 61,
                                span: float = 4.0) -> dict:
    """Profile-likelihood confidence interval for V_min: the set of v with
    2[ℓ_max − ℓ_prof(v)] ≤ χ²₁(1−α), found on a grid around the MLE
    spanning ``span`` Fisher standard errors and refined by interpolation."""
    fit = mle_fit(trace, confidence)
    l_max = fit["loglik"]
    v0, se = fit["v_min"], max(fit["se_v_min"], 1e-6)
    grid = np.linspace(v0 - span * se, v0 + span * se, int(n_grid))
    grid = grid[grid > 0]
    lp = np.array([profile_loglik(trace, v) for v in grid])
    dev = 2.0 * (l_max - lp)
    crit = chi2.ppf(confidence, 1)
    inside = dev <= crit
    if not np.any(inside):
        return {"interval": (float("nan"), float("nan")), "v_min_mle": v0, "grid": grid, "deviance": dev,
                "critical": float(crit), "confidence": float(confidence), "excludes_vacuum": False}
    lo = grid[inside][0]
    hi = grid[inside][-1]
    # linear interpolation of the crossings
    i0 = int(np.where(inside)[0][0])
    i1 = int(np.where(inside)[0][-1])
    if i0 > 0:
        lo = np.interp(crit, [dev[i0], dev[i0 - 1]], [grid[i0], grid[i0 - 1]])
    if i1 < len(grid) - 1:
        hi = np.interp(crit, [dev[i1], dev[i1 + 1]], [grid[i1], grid[i1 + 1]])
    return {"interval": (float(lo), float(hi)), "v_min_mle": v0, "grid": grid, "deviance": dev,
            "critical": float(crit), "confidence": float(confidence), "excludes_vacuum": bool(hi < 0.5)}


def coverage_check(exact_trace: dict, electrons_per_delay: int, true_v_min: float, n_datasets: int = 100,
                   confidence: float = 0.95, rng: Optional[np.random.Generator] = None) -> dict:
    """Empirical coverage of the Fisher and profile-likelihood intervals."""
    from .statistics import sample_streaking_counts
    rng = np.random.default_rng(0) if rng is None else rng
    hit_f, hit_p = 0, 0
    for _ in range(int(n_datasets)):
        tr = sample_streaking_counts(exact_trace, electrons_per_delay, rng)
        f = mle_fit(tr, confidence)
        hit_f += int(f["v_min_ci_fisher"][0] <= true_v_min <= f["v_min_ci_fisher"][1])
        p = profile_likelihood_interval(tr, confidence, n_grid=31)
        hit_p += int(p["interval"][0] <= true_v_min <= p["interval"][1])
    return {"coverage_fisher": hit_f / n_datasets, "coverage_profile": hit_p / n_datasets,
            "nominal": confidence, "se": float(np.sqrt(confidence * (1 - confidence) / n_datasets))}


# ---------------------------------------------------------------------------
# E.2
# ---------------------------------------------------------------------------

def posterior_sample(trace: dict, n_samples: int = 4000, burn: int = 1000,
                     rng: Optional[np.random.Generator] = None, v_min_prior_max: float = 4.0) -> dict:
    """Adaptive-Metropolis posterior samples of (c₀, c₂, s₂) with a flat
    prior on the physical region 0 < V_min ≤ v_max, V_max ≤ v_max
    (in field units).  Returns samples of the coefficients and of
    (V_min, V_max, θ), acceptance rate and the effective sample size of V_min."""
    rng = np.random.default_rng(0) if rng is None else rng
    A, s2 = _design(trace), np.asarray(trace["var_p"], dtype=float)
    n = np.asarray(trace["n_per_delay"], dtype=float)
    sig = trace["sigma0_sq"]
    k2 = trace["coupling"] ** 2
    fit = mle_fit(trace)
    x = fit["beta"].copy()
    prop_cov = fit["cov"] * (2.38**2 / 3.0)

    def logpost(b):
        a2 = np.hypot(b[1], b[2])
        vmin = (b[0] - a2) / k2
        vmax = (b[0] + a2) / k2
        if vmin <= 0 or vmax > v_min_prior_max:
            return -np.inf
        return _loglik(b, A, s2, n, sig)
    lp = logpost(x)
    samples, acc = [], 0
    L = np.linalg.cholesky(prop_cov + 1e-12 * np.eye(3))
    for it in range(int(n_samples + burn)):
        prop = x + L @ rng.normal(size=3)
        lpp = logpost(prop)
        if np.log(rng.random()) < lpp - lp:
            x, lp = prop, lpp
            acc += 1
        samples.append(x.copy())
        if it == burn // 2 and it > 100:
            S = np.cov(np.array(samples).T) * (2.38**2 / 3.0) + 1e-12 * np.eye(3)
            L = np.linalg.cholesky(S)
    S = np.array(samples[burn:])
    a2 = np.hypot(S[:, 1], S[:, 2])
    vmin = (S[:, 0] - a2) / k2
    vmax = (S[:, 0] + a2) / k2
    th = np.arctan2(S[:, 2], S[:, 1])
    # effective sample size from the autocorrelation of v_min
    xc = vmin - vmin.mean()
    ac = np.correlate(xc, xc, mode="full")[len(xc) - 1:] / (np.sum(xc**2) + 1e-300)
    tau = 1 + 2 * np.sum(ac[1:np.argmax(ac[1:] < 0.05) + 1]) if np.any(ac[1:] < 0.05) else len(xc)
    return {"beta_samples": S, "v_min": vmin, "v_max": vmax, "theta": th,
            "acceptance": acc / float(n_samples + burn), "ess_v_min": float(len(vmin) / max(tau, 1.0)),
            "v_min_median": float(np.median(vmin)), "v_min_ci_95": (float(np.percentile(vmin, 2.5)), float(np.percentile(vmin, 97.5))),
            "prior": f"flat on 0 < V_min, V_max <= {v_min_prior_max}"}


def prior_probability_squeezed(trace: dict, vacuum: float = 0.5, v_min_prior_max: float = 4.0,
                               n_prior: int = 200000, rng: Optional[np.random.Generator] = None) -> float:
    """P(V_min < vacuum) under the flat prior on (c₀, c₂, s₂) restricted to
    0 < V_min, V_max ≤ v_max — the prior of :func:`posterior_sample` — by
    Monte Carlo.  Flat in (c₂, s₂), the modulation amplitude |c_2ω| has a
    density proportional to itself, and the prior favours the classical
    side: P(V_min < ½) = 0.330 for v_max = 4 (the area ratio
    0.8802/(8/3)), prior odds 0.49.  Posterior region odds must be divided
    by these induced prior odds, not by those of a flat prior on V_min.

"""
    rng = np.random.default_rng(0) if rng is None else rng
    k2 = trace["coupling"] ** 2
    c0 = rng.uniform(0, v_min_prior_max * k2, n_prior)                  # the region: |c_2w| < c0 <= v_max - |c_2w|
    c2 = rng.uniform(-0.5 * v_min_prior_max * k2, 0.5 * v_min_prior_max * k2, n_prior)
    s2 = rng.uniform(-0.5 * v_min_prior_max * k2, 0.5 * v_min_prior_max * k2, n_prior)
    amp = np.hypot(c2, s2)
    vmin, vmax = (c0 - amp) / k2, (c0 + amp) / k2
    ok = (vmin > 0) & (vmax <= v_min_prior_max)
    return float(np.mean(vmin[ok] < vacuum))


def bayes_factor_squeezed(trace: dict, vacuum: float = 0.5, post: Optional[dict] = None) -> dict:
    """Bayes factor of the squeezed model (unconstrained V_min, 3
    parameters) against the classical model (V_min = vacuum with a
    non-negative classical modulation, 2 parameters) by the Schwarz/BIC
    approximation to the marginal-likelihood ratio,
    ``ln BF₁₀ ≈ Λ/2 − ½ ln N_obs``, with Λ the exact-likelihood ratio
    statistic of :func:`.inference.lr_statistic` and N_obs the number of
    delay bins (each sample variance is one observation).  The
    region-odds ratio P(V_min<vacuum|data)/P(V_min≥vacuum|data) over the
    encompassing prior is *not* used: the posterior of the modulation
    amplitude never reaches zero, so that ratio favours squeezing even for
    coherent data (reported for reference when ``post`` is given)."""
    from .inference import lr_statistic
    lr = lr_statistic(trace, trace["coupling"] ** 2 * vacuum)
    n_obs = len(trace["delays"])
    log_bf = 0.5 * lr["lambda"] - 0.5 * np.log(n_obs)
    bf = float(np.exp(log_bf))
    out = {"bayes_factor_10": bf, "log10_bf": float(log_bf / np.log(10)), "lambda": lr["lambda"],
           "n_obs": int(n_obs), "method": "BIC (Schwarz) approximation, nested models",
           "jeffreys": ("decisive" if bf > 100 else "very strong" if bf > 30 else "strong" if bf > 10
                        else "substantial" if bf > 3 else "not worth more than a bare mention" if bf > 1
                        else "favours classical")}
    if post is not None:
        v = post["v_min"]
        out["region_posterior_prob_squeezed"] = float(np.mean(v < vacuum))
        out["region_odds_note"] = "anticonservative: amplitude posterior is bounded away from zero"
    return out


def sequential_test(batch_fn: Callable[[int], dict], exact_alternative: dict, exact_null: dict,
                    alpha: float = 0.05, beta: float = 0.1, electrons_per_batch: int = 50,
                    max_batches: int = 200) -> dict:
    """Wald SPRT on accumulating batches: ``batch_fn(k)`` returns the k-th
    empirical trace batch (``electrons_per_batch`` electrons per delay); the
    log-likelihood ratio of the batch's sample variances under the exact
    alternative and null variance traces is accumulated until it crosses
    ln[(1−β)/α] (accept squeezed) or ln[β/(1−α)] (accept classical)."""
    upper, lower = np.log((1 - beta) / alpha), np.log(beta / (1 - alpha))
    llr = 0.0
    path = []
    m = electrons_per_batch - 1.0
    Va, V0 = np.asarray(exact_alternative["var_p"]), np.asarray(exact_null["var_p"])
    for k in range(int(max_batches)):
        tr = batch_fn(k)
        s2 = np.asarray(tr["var_p"])
        llr += float(np.sum(-0.5 * m * (np.log(Va) + s2 / Va) + 0.5 * m * (np.log(V0) + s2 / V0)))
        path.append(llr)
        if llr >= upper:
            return {"decision": "squeezed", "batches": k + 1, "electrons_per_delay": (k + 1) * electrons_per_batch,
                    "llr_path": np.array(path), "thresholds": (lower, upper)}
        if llr <= lower:
            return {"decision": "classical", "batches": k + 1, "electrons_per_delay": (k + 1) * electrons_per_batch,
                    "llr_path": np.array(path), "thresholds": (lower, upper)}
    return {"decision": "undecided", "batches": max_batches, "electrons_per_delay": max_batches * electrons_per_batch,
            "llr_path": np.array(path), "thresholds": (lower, upper)}


def blind_trace(trace: dict, seed: int, spread: float = 0.2) -> dict:
    """Blind analysis: multiply the variance trace by a hidden factor
    ``1 + spread·u``, u ~ U(−1, 1) drawn from ``seed``; the factor is not
    returned, only a hash of it, so the analyst cannot tell whether an
    apparent squeezing is real until :func:`unblind` is called."""
    rng = np.random.default_rng(seed)
    factor = 1.0 + spread * rng.uniform(-1, 1)
    tr = dict(trace)
    tr["var_p"] = np.asarray(trace["var_p"], float) * factor
    tr["blinded"] = True
    tr["blind_hash"] = hashlib.sha256(f"{seed}:{factor:.12f}".encode()).hexdigest()[:16]
    return tr


def unblind(trace: dict, seed: int, spread: float = 0.2) -> dict:
    rng = np.random.default_rng(seed)
    factor = 1.0 + spread * rng.uniform(-1, 1)
    h = hashlib.sha256(f"{seed}:{factor:.12f}".encode()).hexdigest()[:16]
    if trace.get("blind_hash") != h:
        raise ValueError("seed does not match the blinding hash")
    tr = dict(trace)
    tr["var_p"] = np.asarray(trace["var_p"], float) / factor
    tr["blinded"] = False
    tr["blind_factor"] = factor
    return tr


# ---------------------------------------------------------------------------
# Bayes factors with explicit priors (marginal likelihood by quadrature,
# Laplace approximation, optional nested sampling), alongside BIC
# ---------------------------------------------------------------------------

def _prior_regions(trace: dict, vacuum: float, v_max: float) -> dict:
    """Explicit uniform priors in the coefficient space (field units × κ²):
    squeezed model H1 — (c₀, c₂, s₂) uniform on {0 < V_min, V_max ≤ v_max};
    classical model H0 — (c₂, s₂) uniform on the disk |c| ≤ κ²(v_max − vacuum)
    with c₀ = κ²·vacuum + |c| (non-negative classical modulation)."""
    k2 = trace["coupling"] ** 2
    A = 0.5 * k2 * v_max
    vol1 = 2 * np.pi * A**3 / 3.0                         # ∫dθ ∫amp d(amp) ∫dc₀ over the wedge
    B_max = k2 * (v_max - vacuum)
    vol0 = np.pi * B_max**2
    return {"k2": k2, "A": A, "vol1": vol1, "B_max": B_max, "vol0": vol0, "vacuum": vacuum, "v_max": v_max}


def log_marginal_likelihoods(trace: dict, vacuum: float = 0.5, v_max: float = 4.0, n_grid: int = 41,
                             half_width_sigma: float = 8.0) -> dict:
    """Marginal likelihoods ln Z₀, ln Z₁ under the explicit uniform priors of
    :func:`_prior_regions` by quadrature on a local grid around each model's
    maximum (±``half_width_sigma`` observed-information standard deviations
    per coordinate, clipped to the prior region), which resolves the sharply
    peaked likelihood that a global grid misses: ln Z = logsumexp(ℓ) +
    ln(cell) − ln V_prior.  Exact up to the grid resolution; no Laplace
    (Gaussian) assumption about the likelihood shape."""
    A, s2, n = _design(trace), np.asarray(trace["var_p"], float), np.asarray(trace["n_per_delay"], float)
    sig = trace["sigma0_sq"]
    R = _prior_regions(trace, vacuum, v_max)
    k2 = R["k2"]
    def ll(b):
        return _loglik(b, A, s2, n, sig)
    # ---- H1: Cartesian grid in (c0, c2, s2) around the MLE
    fit = mle_fit(trace)
    sd = np.sqrt(np.clip(np.diag(fit["cov"]), 1e-16, None))
    axes = [np.linspace(fit["beta"][i] - half_width_sigma * sd[i], fit["beta"][i] + half_width_sigma * sd[i], n_grid) for i in range(3)]
    cell = np.prod([a[1] - a[0] for a in axes])
    logs = []
    for c0 in axes[0]:
        for c2 in axes[1]:
            for s2_ in axes[2]:
                amp = np.hypot(c2, s2_)
                if c0 - amp <= 0 or (c0 + amp) / k2 > v_max:
                    continue
                logs.append(ll(np.array([c0, c2, s2_])))
    lnZ1 = float(np.logaddexp.reduce(np.asarray(logs)) + np.log(cell) - np.log(R["vol1"]))
    # ---- H0: grid in (c2, s2) around the constrained maximum
    def nll0(c):
        r = np.hypot(c[0], c[1])
        return -ll(np.array([k2 * vacuum + r, c[0], c[1]]))
    b0 = _wls_start(trace)
    best = None
    for start in ([b0[1], b0[2]], [0.3 * b0[1] + 1e-4 * k2, 0.3 * b0[2]], [1e-3 * k2, 0.0]):
        r_ = minimize(nll0, start, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000})
        if best is None or r_.fun < best.fun:
            best = r_
    H0 = _hessian(nll0, best.x if np.hypot(*best.x) > 1e-3 * k2 else np.array([1e-2 * k2, 0.0]), 1e-4 * k2)
    sd0 = np.sqrt(np.clip(np.diag(np.linalg.pinv(H0)), 1e-16, None))
    half = np.maximum(half_width_sigma * sd0, 0.05 * k2)            # at least a few percent of κ² around the origin
    ax0 = [np.linspace(best.x[i] - half[i], best.x[i] + half[i], n_grid) for i in range(2)]
    cell0 = (ax0[0][1] - ax0[0][0]) * (ax0[1][1] - ax0[1][0])
    logs0 = []
    for c2 in ax0[0]:
        for s2_ in ax0[1]:
            if np.hypot(c2, s2_) > R["B_max"]:
                continue
            logs0.append(-nll0(np.array([c2, s2_])))
    lnZ0 = float(np.logaddexp.reduce(np.asarray(logs0)) + np.log(cell0) - np.log(R["vol0"]))
    return {"lnZ1": lnZ1, "lnZ0": lnZ0, "log10_bf": float((lnZ1 - lnZ0) / np.log(10)),
            "bayes_factor_10": float(np.exp(lnZ1 - lnZ0)), "prior": R, "method": "local grid quadrature"}


def bayes_factor_laplace(trace: dict, vacuum: float = 0.5, v_max: float = 4.0) -> dict:
    """Laplace approximation of the marginal likelihoods under the same
    explicit priors: ln Z ≈ ℓ_max + (k/2)ln 2π − ½ ln det H − ln V_prior,
    with H the observed information (numerical Hessian of −ℓ at the
    maximum).  For H0 the maximum is on the classical family
    (B ≥ 0, θ); when the fitted B is at the boundary (coherent-like data)
    the Hessian in (c₂, s₂) is evaluated at a small positive B and the
    result is flagged ``boundary=True``."""
    A, s2, n = _design(trace), np.asarray(trace["var_p"], float), np.asarray(trace["n_per_delay"], float)
    sig = trace["sigma0_sq"]
    R = _prior_regions(trace, vacuum, v_max)
    k2 = R["k2"]
    fit = mle_fit(trace)
    H1 = fit["fisher_information"]
    lnZ1 = float(fit["loglik"] + 1.5 * np.log(2 * np.pi) - 0.5 * np.log(max(np.linalg.det(H1), 1e-300)) - np.log(R["vol1"]))
    # H0: profile at v = vacuum gives ℓ_max under H0; parameters (c2, s2)
    def nll0(c):
        r = np.hypot(c[0], c[1])
        return -_loglik(np.array([k2 * vacuum + r, c[0], c[1]]), A, s2, n, sig)
    b0 = _wls_start(trace)
    best = None
    for start in ([b0[1], b0[2]], [0.3 * b0[1] + 1e-4 * k2, 0.3 * b0[2]], [1e-3 * k2, 0.0]):
        r_ = minimize(nll0, start, method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 4000})
        if best is None or r_.fun < best.fun:
            best = r_
    c_hat = best.x
    boundary = bool(np.hypot(*c_hat) < 1e-3 * k2)
    c_eval = c_hat if not boundary else np.array([1e-2 * k2, 0.0])
    H0 = _hessian(nll0, c_eval, 1e-4 * k2)
    det0 = max(np.linalg.det(H0), 1e-300)
    lnZ0 = float(-best.fun + 1.0 * np.log(2 * np.pi) - 0.5 * np.log(det0) - np.log(R["vol0"]))
    return {"lnZ1": lnZ1, "lnZ0": lnZ0, "log10_bf": float((lnZ1 - lnZ0) / np.log(10)),
            "bayes_factor_10": float(np.exp(lnZ1 - lnZ0)), "boundary": boundary, "prior": R, "method": "Laplace"}


def bayes_factor_nested(trace: dict, vacuum: float = 0.5, v_max: float = 4.0, nlive: int = 200) -> dict:
    """Nested-sampling evidences with ``dynesty`` (optional dependency) under
    the same priors; raises ImportError when dynesty is absent."""
    try:
        import dynesty
    except ImportError as e:
        raise ImportError("dynesty is not installed (pip install dynesty)") from e
    A, s2, n = _design(trace), np.asarray(trace["var_p"], float), np.asarray(trace["n_per_delay"], float)
    sig = trace["sigma0_sq"]
    R = _prior_regions(trace, vacuum, v_max)
    k2 = R["k2"]

    def ptform1(u):      # (amp, theta, c0) wedge
        amp = u[0] * R["A"]
        th = 2 * np.pi * u[1]
        c0 = amp + u[2] * (k2 * v_max - 2 * amp)
        return np.array([c0, amp * np.cos(th), amp * np.sin(th)])
    def ptform0(u):
        r = np.sqrt(u[0]) * R["B_max"]
        th = 2 * np.pi * u[1]
        return np.array([k2 * vacuum + r, r * np.cos(th), r * np.sin(th)])
    def ll(b):
        return _loglik(b, A, s2, n, sig)
    res1 = dynesty.NestedSampler(ll, ptform1, 3, nlive=nlive)
    res1.run_nested(print_progress=False)
    res0 = dynesty.NestedSampler(ll, ptform0, 2, nlive=nlive)
    res0.run_nested(print_progress=False)
    # the nested evidences integrate over the unit cube with the Jacobians of ptform (wedge measure ∝ amp dθ dc0 ...)
    lnZ1 = float(res1.results.logz[-1])
    lnZ0 = float(res0.results.logz[-1])
    return {"lnZ1": lnZ1, "lnZ0": lnZ0, "log10_bf": float((lnZ1 - lnZ0) / np.log(10)), "method": "nested sampling (dynesty)"}


def bayes_factor_report(trace: dict, vacuum: float = 0.5, v_max: float = 4.0, n_grid: int = 40) -> dict:
    """BIC, Laplace and quadrature Bayes factors side by side, with the
    explicit prior stated."""
    bic = bayes_factor_squeezed(trace, vacuum)
    lap = bayes_factor_laplace(trace, vacuum, v_max)
    quad = log_marginal_likelihoods(trace, vacuum, v_max, n_grid)
    return {"log10_bf_bic": bic["log10_bf"], "log10_bf_laplace": lap["log10_bf"], "log10_bf_quadrature": quad["log10_bf"],
            "laplace_boundary": lap["boundary"], "prior": f"uniform in coefficient space, 0 < V_min, V_max <= {v_max} (H1); classical disk |c| <= kappa^2({v_max}-{vacuum}) (H0)"}
