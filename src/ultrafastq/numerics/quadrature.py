# SPDX-License-Identifier: MIT
"""Quadrature weights: one rule for every integral of a state.

A connected correlation does not vanish at the ends of a pulse, so every
double integral over a correlation uses the same trapezoid weights as the
displacement integral (the rectangular sum leaves an O(dt) boundary bias that
does not scale with the coupling).
"""

from __future__ import annotations

import numpy as np


def weights(grid: np.ndarray, rule: str = "trapezoid") -> np.ndarray:
    """Quadrature weights for a uniform or non-uniform grid."""
    t = np.asarray(grid, dtype=float)
    if t.ndim != 1 or t.size < 2:
        raise ValueError("grid must be a one-dimensional array with at least two points")
    if rule == "trapezoid":
        d = np.diff(t)
        w = np.empty_like(t)
        w[0] = 0.5 * d[0]
        w[-1] = 0.5 * d[-1]
        w[1:-1] = 0.5 * (d[:-1] + d[1:])
        return w
    if rule == "rectangular":
        dt = float(t[1] - t[0])
        return np.full(t.shape, dt)
    raise ValueError("rule must be 'trapezoid' or 'rectangular'")


def integrate(f: np.ndarray, grid: np.ndarray, rule: str = "trapezoid") -> complex:
    """∫ f dt with the shared weights."""
    return complex(np.asarray(f) @ weights(grid, rule))


def double(kernel: np.ndarray, grid: np.ndarray, left: np.ndarray, right: np.ndarray,
           rule: str = "trapezoid") -> complex:
    """∬ left(t) K(t, t') right(t') dt dt' with the shared weights on both axes."""
    w = weights(grid, rule)
    return complex((np.asarray(left) * w) @ np.asarray(kernel) @ (np.asarray(right) * w))


__all__ = ["weights", "integrate", "double"]
