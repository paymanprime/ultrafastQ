# SPDX-License-Identifier: MIT
"""Size-calibrated references for correlation witnesses: permutation tests that do not assume i.i.d. shots, the
non-i.i.d. methodology of loophole-free Bell tests (Klein & Roodman 2005; Christensen et al. 2013)."""

from __future__ import annotations

from typing import Callable

import numpy as np

from .pvalues import PValue


def permutation_reference(statistic: Callable[[np.ndarray, np.ndarray], float], a: np.ndarray, b: np.ndarray, *,
                          n_permutations: int = 2000, rng: np.random.Generator | None = None, alternative: str = "greater") -> dict:
    """Reference distribution of a two-arm correlation statistic under the null of no correlation, by permuting the
    shots of one arm; the p-value is the fraction of permutations at least as extreme, with the +1 correction that
    keeps it valid at any permutation count."""
    rng = np.random.default_rng(0) if rng is None else rng
    a = np.asarray(a)
    b = np.asarray(b)
    observed = float(statistic(a, b))
    ref = np.empty(int(n_permutations))
    for k in range(int(n_permutations)):
        ref[k] = statistic(a, b[rng.permutation(b.shape[0])])
    if alternative == "greater":
        count = np.sum(ref >= observed)
    elif alternative == "less":
        count = np.sum(ref <= observed)
    else:
        count = np.sum(np.abs(ref - ref.mean()) >= abs(observed - ref.mean()))
    p = (count + 1.0) / (n_permutations + 1.0)
    return {"observed": observed, "reference": ref, "p_value": PValue(float(min(1.0, p)), "size_calibrated", "permutation of one arm's shots", int(a.shape[0]))}


def correlation_statistic(a: np.ndarray, b: np.ndarray) -> float:
    """Sample covariance of the two arms (the frame-based coincidence excess)."""
    return float(np.mean((a - a.mean()) * (b - b.mean())))


__all__ = ["permutation_reference", "correlation_statistic"]
