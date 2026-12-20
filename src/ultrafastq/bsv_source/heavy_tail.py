# SPDX-License-Identifier: MIT
"""Heavy-tailed photon statistics of amplified quantum noise.

When bright squeezed vacuum pumps a further nonlinearity the output
photon-number distribution is no longer a gamma law but a power law,
``P(N) ∝ N^(−β)``.  Manceau, Spasibko, Leuchs, Filip and Chekhova
(Phys. Rev. Lett. 123, 123606 (2019)) measured ``β = 1.31`` for
supercontinuum generation pumped by bright squeezed vacuum at a
parametric gain of 15.3 ± 0.5, and stated the consequence: exponents
below two make not only the higher moments but the *mean itself*
indefinite.  Harmonic generation from the same pump gives heavy tails
whose moments do remain definite.

Conventions.  Two parameterizations of the same law are in use and are
both returned here to keep them apart:

* the **spectral exponent** ``β`` of ``P(N) ∝ N^(−β)`` — the quantity the
  experiments report (1.31);
* the **tail index** ``α = β − 1`` — the shape parameter of the standard
  Pareto form ``P(N) = α N_min^α N^(−α−1)``, which is what the Hill
  estimator returns.

A moment of order ``m`` of the untruncated law exists if and only if
``β > m + 1`` (equivalently ``α > m``), so at the measured ``β = 1.31``
(``α = 0.31``) even the mean is undefined.  Any physical distribution is
truncated at the pump energy, so the truncated moments below are finite
numbers; they are reported together with the existence flags, because a
truncated mean that grows with the sample size is an artefact of the
cutoff rather than a property of the source.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def moment_existence(exponent: float, order: int = 1) -> dict:
    """Whether the moment of order ``order`` of the untruncated power law
    exists: ``β > order + 1``."""
    beta = float(exponent)
    exists = bool(beta > order + 1)
    return {"order": int(order), "exponent": beta, "tail_index": beta - 1.0, "exists": exists,
            "reason": (f"beta = {beta:.3f} > {order + 1} (tail index {beta - 1:.3f} > {order})" if exists
                       else f"beta = {beta:.3f} <= {order + 1}: the moment of order {order} diverges "
                            f"(tail index {beta - 1:.3f} <= {order}); any finite value comes from the truncation")}


def pareto_photon_distribution(exponent: float = 1.31, n_min: float = 1.0, n_max: float = 1e14,
                               n_points: int = 400) -> dict:
    """Truncated power law ``P(N) ∝ N^(−β)`` on ``[n_min, n_max]``.

    Returns the grid and normalized density, the truncated moments in
    closed form, the moment-existence flags of the untruncated law, and
    ``moments_finite`` — the flag the ensemble machinery consults."""
    beta = float(exponent)
    a, b = float(n_min), float(n_max)
    if not (b > a > 0):
        raise ValueError("need 0 < n_min < n_max")
    if abs(beta - 1.0) < 1e-12:
        raise ValueError("beta = 1 is the logarithmic case; use beta != 1")
    N = np.geomspace(a, b, int(n_points))
    C = (beta - 1.0) / (a ** (1.0 - beta) - b ** (1.0 - beta))
    pdf = C * N ** (-beta)

    def truncated_moment(m: int) -> float:
        e = m - beta + 1.0
        if abs(e) < 1e-12:
            return float(C * np.log(b / a))
        return float(C * (b**e - a**e) / e)
    m1, m2 = truncated_moment(1), truncated_moment(2)
    ex1, ex2 = moment_existence(beta, 1), moment_existence(beta, 2)
    return {"N": N, "pdf": pdf, "exponent": beta, "tail_index": beta - 1.0, "n_min": a, "n_max": b,
            "truncated_mean": m1, "truncated_second_moment": m2,
            "truncated_variance": float(m2 - m1**2), "truncated_g2": float(m2 / m1**2) if m1 > 0 else float("nan"),
            "mean_exists": ex1["exists"], "variance_exists": ex2["exists"], "moments_finite": bool(ex1["exists"] and ex2["exists"]),
            "existence": {1: ex1, 2: ex2},
            "scope": ("truncated power law; the truncated moments are finite by construction, the existence flags refer to the "
                      "untruncated law and decide whether an ensemble quadrature over this driver is meaningful")}


def sample_pareto_photons(exponent: float = 1.31, n_min: float = 1.0, n_max: float = 1e14, size: int = 10000,
                          rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Inverse-transform samples of the truncated power law."""
    rng = np.random.default_rng() if rng is None else rng
    beta = float(exponent)
    a, b = float(n_min), float(n_max)
    u = rng.random(int(size))
    p = 1.0 - beta
    return (a**p + u * (b**p - a**p)) ** (1.0 / p)


def empirical_mean_instability(exponent: float = 1.31, sample_sizes: Sequence[int] = (10**3, 10**4, 10**5),
                               n_repeats: int = 20, n_min: float = 1.0, n_max: float = 1e14,
                               rng: Optional[np.random.Generator] = None) -> dict:
    """Sample means versus sample size.

    For a law with an indefinite mean the sample mean does not converge:
    it grows with the sample size and its spread across repetitions stays
    of the order of the mean itself.  ``growth`` is the ratio of the
    largest to the smallest median sample mean."""
    rng = np.random.default_rng(0) if rng is None else rng
    rows = []
    for n in sample_sizes:
        means = np.array([sample_pareto_photons(exponent, n_min, n_max, int(n), rng).mean() for _ in range(int(n_repeats))])
        rows.append({"n_samples": int(n), "median_mean": float(np.median(means)), "spread": float(np.std(means) / np.median(means))})
    med = np.array([r["median_mean"] for r in rows])
    return {"rows": rows, "growth": float(med[-1] / med[0]), "median_means": med,
            "moments_finite": bool(moment_existence(exponent, 1)["exists"]),
            "scope": "sample means of the truncated law; growth with sample size signals an indefinite mean of the untruncated law"}


def fit_tail_exponent(counts: np.ndarray, k: Optional[int] = None) -> dict:
    """Hill estimator of the tail index from measured photon numbers.

    With the order statistics ``X₍₁₎ ≥ … ≥ X₍ₙ₎`` and ``k`` upper values,
    ``α̂ = k / Σᵢ ln(X₍ᵢ₎/X₍ₖ₊₁₎)`` with standard error ``α̂/√k``; the
    spectral exponent is ``β = α + 1``."""
    x = np.sort(np.asarray(counts, float))[::-1]
    x = x[x > 0]
    n = len(x)
    if n < 20:
        raise ValueError("need at least 20 positive counts")
    k = int(max(10, min(n - 1, 0.1 * n))) if k is None else int(k)
    alpha = float(k / np.sum(np.log(x[:k] / x[k])))
    se = alpha / np.sqrt(k)
    return {"tail_index": alpha, "tail_index_stderr": float(se), "exponent": alpha + 1.0,
            "exponent_ci95": (alpha + 1.0 - 1.96 * se, alpha + 1.0 + 1.96 * se), "k": k, "n": n,
            "mean_exists": bool(alpha > 1.0), "variance_exists": bool(alpha > 2.0)}
