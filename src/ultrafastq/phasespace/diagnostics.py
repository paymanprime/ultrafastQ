# SPDX-License-Identifier: MIT
"""Diagnostics of sampled phase-space averages.

Positive-P averages are exact in expectation but can have heavy-tailed samples (boundary-term risk).  For per-sample
values f_i (complex allowed) with weights w_i:

* :func:`hill_tail_index` — Hill's estimator of the tail index a of |f| from the top k order statistics; a < 2 means
  infinite variance (the standard error is not meaningful), a < 1 infinite mean;
* :func:`effective_sample_size` — (sum w)^2 / sum w^2;
* :func:`half_sample_drift` — the difference of the estimates from the two halves in units of its standard error;
* :func:`sample_verdict` — "exact" (a >= 2 or no detectable tail, drift < 3 sigma), "exact (heavy-tailed; ...)" (1 <= a < 2),
  or "unreliable" (a < 1, or a drift above 3 sigma).

A tail index is only read as such when the tail is a power law: the Hill estimate must be stable over the tail fraction.
For a power law the estimate from the top 0.5 % equals that from the top 5 % within its noise; for a tail lighter than
any power law (a stretched exponential, such as a product of Gaussian variables) it keeps rising as the fraction
shrinks, and the 5 % estimate can fall below 2 although every moment is finite.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

__all__ = ["hill_tail_index", "effective_sample_size", "half_sample_drift", "sample_verdict"]


def hill_tail_index(values: np.ndarray, k: Optional[int] = None) -> float:
    """Hill estimate of the tail index of |values| from the top k order statistics (default 5 % of the sample, at
    least 10)."""
    x = np.sort(np.abs(np.asarray(values)).ravel())[::-1]
    x = x[x > 0]
    if x.size < 20:
        return float("nan")
    k = int(k or max(10, x.size // 20))
    k = min(k, x.size - 1)
    xi = float(np.mean(np.log(x[:k] / x[k])))
    return float(1.0 / xi) if xi > 0 else float("inf")


def effective_sample_size(weights: Optional[np.ndarray], n: int) -> float:
    if weights is None:
        return float(n)
    w = np.asarray(weights, float)
    return float(w.sum() ** 2 / np.sum(w**2))


def half_sample_drift(values: np.ndarray) -> float:
    """|mean(first half) - mean(second half)| / sqrt(se1^2 + se2^2), on the real and imaginary parts (the larger)."""
    v = np.asarray(values)
    m = v.shape[0] // 2
    if m < 2:
        return float("nan")
    out = 0.0
    for part in (np.real(v), np.imag(v)):
        a, b = part[:m], part[m:2 * m]
        se = np.sqrt(a.var(ddof=1) / m + b.var(ddof=1) / m)
        if se > 0:
            out = max(out, float(np.max(np.abs(np.atleast_1d(a.mean(axis=0) - b.mean(axis=0))) / np.atleast_1d(se))))
    return out


def sample_verdict(values: np.ndarray, weights: Optional[np.ndarray] = None) -> dict:
    """Verdict on a sampled average (module docstring). Returns the tail index ``tail_index``: the Hill estimate from
    the top 5 % (``tail_index_hill``) when the tail is a power law, ``inf`` when it is lighter than any power law (the
    estimate from the top 0.5 %, ``tail_index_deep``, at least 10 points, exceeds the 5 % one by more than three of its
    standard errors a/√k; ``power_law_tail`` False); the half-sample drift; the effective sample size; and the verdict."""
    v = np.asarray(values)
    x = v if v.ndim == 1 else np.max(np.abs(v), axis=1)
    a_hill = hill_tail_index(x)
    n = int(np.sum(np.abs(np.asarray(x)).ravel() > 0))
    k_deep = max(10, n // 200)
    a_deep = hill_tail_index(x, k_deep)
    power_law = not (np.isfinite(a_hill) and np.isfinite(a_deep) and a_deep > a_hill * (1.0 + 3.0 / np.sqrt(k_deep)))
    a = a_hill if power_law else float("inf")
    drift = half_sample_drift(v)
    n_eff = effective_sample_size(weights, v.shape[0])
    if (np.isfinite(a) and a < 1.0) or (np.isfinite(drift) and drift > 3.0):
        verdict = "unreliable"
    elif np.isfinite(a) and a < 2.0:
        verdict = f"exact (heavy-tailed; tail index {a:.2f}, n_eff = {n_eff:.0f})"
    else:
        verdict = "exact"
    return {"tail_index": a, "tail_index_hill": a_hill, "tail_index_deep": a_deep, "power_law_tail": bool(power_law),
            "half_sample_drift": drift, "n_eff": n_eff, "verdict": verdict}


def growth_exponent(log_abs: np.ndarray, xi: np.ndarray, weights: Optional[np.ndarray] = None) -> dict:
    """How fast a sampled functional grows along its real Gaussian noise: the least-squares fit log|F| ~ a + b.xi + xi^T
    G xi / 2 over the samples (or quadrature nodes, with ``weights``), per observable (columns of ``log_abs``). For F =
    exp(a + b.xi + xi^T G xi / 2) and xi ~ N(0, 1) the average E[F] exists only if every eigenvalue of G is below 1, and
    the variance (E|F|^2) only if every eigenvalue is below 1/2: the bilinear growth exp(c xi_1 xi_2) of a continued
    strong-field action has eigenvalues +-c, and E[exp(c xi_1 xi_2)] = (1 - c^2)^(-1/2). Returns the largest eigenvalue
    over the observables (``g_max``) and the verdict "finite variance" (g < 1/2), "finite mean, infinite variance" (1/2
    <= g < 1) or "no average" (g >= 1)."""
    la = np.asarray(log_abs, float)
    la = la.reshape(la.shape[0], -1)
    z = np.asarray(xi, float).reshape(la.shape[0], -1)
    K = z.shape[1]
    iu = np.triu_indices(K)
    quad = z[:, iu[0]] * z[:, iu[1]]
    X = np.concatenate([np.ones((z.shape[0], 1)), z, quad], axis=1)
    sw = np.sqrt(np.ones(z.shape[0]) if weights is None else np.asarray(weights, float) / np.mean(weights))
    good = np.all(np.isfinite(la), axis=1)
    g_all = []
    for col in range(la.shape[1]):
        coef, *_ = np.linalg.lstsq(X[good] * sw[good, None], la[good, col] * sw[good], rcond=None)
        G = np.zeros((K, K))
        G[iu] = coef[1 + K:]
        G = G + G.T                       # xi_i xi_j (i < j) coefficient c_ij = G_ij; diagonal xi_i^2 coefficient = G_ii / 2
        g_all.append(float(np.linalg.eigvalsh(G).max()) if K else 0.0)
    g = float(max(g_all)) if g_all else 0.0
    verdict = "finite variance" if g < 0.5 else ("finite mean, infinite variance" if g < 1.0 else "no average")
    return {"g_max": g, "g_by_observable": g_all, "verdict": verdict, "n_fit": int(good.sum())}
