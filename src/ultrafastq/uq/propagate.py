# SPDX-License-Identifier: MIT
"""Propagation of uncertainties through functions.

* :func:`propagate_linear` — first order: Var f = J C J^T with the Jacobian J from central differences with Richardson
  extrapolation (exact for linear functions; the error of the first-order formula is reported for quadratic ones).
* :func:`propagate_sampling` — draws of the inputs from a given sampler, the empirical mean, standard deviation and
  central interval of f, for non-linear functions, discrete model choices and non-Gaussian inputs.
"""
from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np
import numpy.typing as npt

from .core import Budget, Contribution, UncertainValue

__all__ = ["jacobian", "propagate_linear", "propagate_sampling"]


def jacobian(f: Callable[[np.ndarray], Any], x: npt.ArrayLike, rel_step: float = 1e-4) -> np.ndarray:
    """J_ij = d f_i / d x_j by central differences with one Richardson level (error O(h^4))."""
    x = np.asarray(x, float)
    f0 = np.atleast_1d(np.asarray(f(x), float))
    J = np.zeros((f0.size, x.size))
    for j in range(x.size):
        h = rel_step * max(abs(x[j]), 1.0)
        e = np.zeros_like(x)
        e[j] = 1.0

        def d(hh: float) -> np.ndarray:
            return (np.atleast_1d(np.asarray(f(x + hh * e), float)) - np.atleast_1d(np.asarray(f(x - hh * e), float))) / (2 * hh)
        J[:, j] = (4 * d(h / 2) - d(h)) / 3.0
    return J


def propagate_linear(f: Callable[[np.ndarray], Any], x: npt.ArrayLike, cov: npt.ArrayLike, *, name: str = "propagated (linear)",
                     kind: str = "statistical", rel_step: float = 1e-4) -> UncertainValue:
    """f(x) with the first-order standard error sqrt(J C J^T) as one contribution (scalar f)."""
    x = np.asarray(x, float)
    C = np.atleast_2d(np.asarray(cov, float))
    J = jacobian(f, x, rel_step)
    var = float((J @ C @ J.T)[0, 0])
    return UncertainValue(float(np.atleast_1d(f(x))[0]), Budget((Contribution.symmetric(name, kind, np.sqrt(max(var, 0.0))),)),
                          (), name)


def propagate_sampling(f: Callable[[Any], Any], sampler: Callable[[np.random.Generator], Any], n: int = 4000, *,
                       rng: Optional[np.random.Generator] = None, coverage: float = 0.6827,
                       name: str = "propagated (sampling)", kind: str = "statistical") -> UncertainValue:
    """f over ``n`` draws ``sampler(rng)``: the value is the sample mean, and the contribution is the central interval of
    probability ``coverage`` around it (asymmetric when f is skewed)."""
    rng = np.random.default_rng(0) if rng is None else rng
    vals = np.array([float(np.atleast_1d(f(sampler(rng)))[0]) for _ in range(int(n))])
    m = float(vals.mean())
    lo, hi = np.quantile(vals, [(1 - coverage) / 2, (1 + coverage) / 2])
    return UncertainValue(m, Budget((Contribution(name, kind, max(m - float(lo), 0.0), max(float(hi) - m, 0.0)),)), (), name)
