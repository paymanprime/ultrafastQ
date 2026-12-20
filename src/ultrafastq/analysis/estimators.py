# SPDX-License-Identifier: MIT
"""Photon-statistics estimators with bootstrap error bars.

Point estimates AND uncertainties from per-shot count records — the
quantities every quantum-HHG experiment reports:

* :func:`g2_estimate` — ``g² = ⟨n(n−1)⟩/⟨n⟩²`` with percentile-bootstrap
  confidence intervals (68% and 95%).
* :func:`mandel_q_estimate` — ``Q = (Var n − ⟨n⟩)/⟨n⟩`` likewise;
  Q < 0 with the CI excluding 0 is the operational non-classicality
  claim.
* :func:`cross_g2_estimate` — ``g²ₓ = ⟨n_a n_b⟩/(⟨n_a⟩⟨n_b⟩)`` for
  two-channel records, with the Cauchy–Schwarz comparison bootstrapped
  jointly (resampling shots, preserving correlations).

Bootstrap CIs shrink as 1/√N (asserted in the test suite).  The
intervals are percentile intervals by default; ``method="bca"`` gives
bias-corrected and accelerated ones (Efron 1987: the bias correction from
the share of bootstrap values below the estimate, the acceleration from
the jackknife skewness).

Coverage (measured; before, this docstring called the intervals calibrated). For thermal counts (n̄ = 2, true g² = 2)
the 95 % percentile interval covers the truth in 0.925 ± 0.006 of 2000 experiments of 3000 shots (200 resamples), 0.936
± 0.008 with 2000 resamples, and 0.940 ± 0.014 at 20000 shots (within three binomial standard errors of 0.954). The
shortfall at a few thousand shots of heavy-tailed (bunched) counts is a finite-sample property of the method family, not
of the percentile choice: BCa gives 0.923, the studentized bootstrap 0.928 and the delta method 0.933 on the same
experiments; at 1000 shots the 95 % intervals cover 0.908 (percentile) and 0.915 (BCa), and the Cauchy-Schwarz ratio of
a twin beam (3000 shots) 0.937 and 0.935. Quote such intervals with their measured coverage, or use more shots.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

METHODS = ("percentile", "bca")


def _bootstrap(stat_fn, data_columns, n_bootstrap, rng):
    n = len(data_columns[0])
    vals = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        vals[b] = stat_fn(*[c[idx] for c in data_columns])
    return vals


def _jackknife(stat_fn, data_columns):
    """Leave-one-out values of the statistic, one per distinct shot (rows of the data columns), with the multiplicity
    of each: count records hold few distinct values, so this costs (distinct shots) evaluations, not N."""
    cols = [np.asarray(c) for c in data_columns]
    rows = np.column_stack(cols)
    uniq, first, counts = np.unique(rows, axis=0, return_index=True, return_counts=True)
    vals = np.empty(len(uniq))
    for j, i in enumerate(first):
        keep = np.ones(len(rows), bool)
        keep[i] = False
        vals[j] = stat_fn(*[c[keep] for c in cols])
    return vals, counts.astype(float)


def _intervals(vals, theta=None, stat_fn=None, data_columns=None, method="percentile"):
    """68 % and 95 % intervals from the bootstrap values: percentile, or bias-corrected and accelerated (BCa; Efron
    1987), whose bias correction comes from the share of bootstrap values below the estimate and whose acceleration
    from the jackknife skewness."""
    from scipy.stats import norm
    levels = {"ci68": (0.16, 0.84), "ci95": (0.025, 0.975)}
    q = {k: v for k, v in levels.items()}
    if method == "bca":
        below = (np.sum(vals < theta) + 0.5 * np.sum(vals == theta)) / len(vals)
        if 0.0 < below < 1.0:
            z0 = norm.ppf(below)
            jk, w = _jackknife(stat_fn, data_columns)
            d = np.sum(w * jk) / np.sum(w) - jk
            den = 6.0 * np.sum(w * d**2) ** 1.5
            acc = float(np.sum(w * d**3) / den) if den > 0 else 0.0
            for k, (lo, hi) in levels.items():
                adj = []
                for a in (lo, hi):
                    za = z0 + norm.ppf(a)
                    adj.append(float(norm.cdf(z0 + za / (1.0 - acc * za))))
                q[k] = tuple(adj)
    return {
        "ci68": (float(np.percentile(vals, 100 * q["ci68"][0])),
                 float(np.percentile(vals, 100 * q["ci68"][1]))),
        "ci95": (float(np.percentile(vals, 100 * q["ci95"][0])),
                 float(np.percentile(vals, 100 * q["ci95"][1]))),
        "std": float(np.std(vals)),
        "interval_method": method,
    }


def _check_method(method):
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")


def g2_estimate(counts: np.ndarray, n_bootstrap: int = 500,
                rng: Optional[np.random.Generator] = None, *, method: str = "percentile") -> dict:
    """g²(0) from per-shot counts with bootstrap confidence intervals (``method``: see the module docstring)."""
    _check_method(method)
    rng = rng or np.random.default_rng(0)
    counts = np.asarray(counts, dtype=float)

    def stat(c):
        m = c.mean()
        return float((c * (c - 1)).mean() / max(m**2, 1e-300))

    vals = _bootstrap(stat, [counts], n_bootstrap, rng)
    theta = stat(counts)
    return {"g2": theta, **_intervals(vals, theta, stat, [counts], method),
            "mean_counts": float(counts.mean()), "n_shots": len(counts)}


def mandel_q_estimate(counts: np.ndarray, n_bootstrap: int = 500,
                      rng: Optional[np.random.Generator] = None, *, method: str = "percentile") -> dict:
    """Mandel Q with bootstrap CIs (``method``: see the module docstring); ``nonclassical`` if ci95 < 0."""
    _check_method(method)
    rng = rng or np.random.default_rng(0)
    counts = np.asarray(counts, dtype=float)

    def stat(c):
        m = c.mean()
        return float((c.var() - m) / max(m, 1e-300))

    vals = _bootstrap(stat, [counts], n_bootstrap, rng)
    theta = stat(counts)
    iv = _intervals(vals, theta, stat, [counts], method)
    return {"mandel_q": theta, **iv,
            "nonclassical": bool(iv["ci95"][1] < 0.0)}


def cross_g2_estimate(counts_a: np.ndarray, counts_b: np.ndarray,
                      n_bootstrap: int = 500,
                      rng: Optional[np.random.Generator] = None, *, method: str = "percentile") -> dict:
    """Cross-correlation g²ₓ and the bootstrapped Cauchy–Schwarz ratio.

    Shots are resampled jointly (pairs kept together), so channel
    correlations propagate into the CS-ratio interval; ``cs_violated``
    requires the 95% lower bound to exceed 1.
    """
    _check_method(method)
    rng = rng or np.random.default_rng(0)
    a = np.asarray(counts_a, dtype=float)
    b = np.asarray(counts_b, dtype=float)

    def g2x(aa, bb):
        return float((aa * bb).mean()
                     / max(aa.mean() * bb.mean(), 1e-300))

    def g2auto(c):
        m = c.mean()
        return float((c * (c - 1)).mean() / max(m**2, 1e-300))

    def ratio(aa, bb):
        bound = np.sqrt(max(g2auto(aa) * g2auto(bb), 1e-300))
        return g2x(aa, bb) / bound

    vals = _bootstrap(ratio, [a, b], n_bootstrap, rng)
    iv = _intervals(vals, ratio(a, b), ratio, [a, b], method)
    return {
        "g2_cross": g2x(a, b),
        "g2_auto_a": g2auto(a),
        "g2_auto_b": g2auto(b),
        "cs_ratio": ratio(a, b),
        **iv,
        "cs_violated": bool(iv["ci95"][0] > 1.0),
    }
