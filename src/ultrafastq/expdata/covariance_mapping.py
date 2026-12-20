# SPDX-License-Identifier: MIT
"""Covariance mapping (Frasinski 1989) as an estimator with its size-calibrated reference."""

from __future__ import annotations

import numpy as np


def covariance_map(shots: np.ndarray) -> np.ndarray:
    """Cov(x_i, x_j) over shots of a spectrum sampled on channels i, j: correlated channels light up together."""
    X = np.asarray(shots, float)
    return np.cov(X, rowvar=False)


def partial_covariance_map(shots: np.ndarray, nuisance: np.ndarray) -> np.ndarray:
    """Partial covariance: the covariance with a nuisance variable (e.g. the shot-to-shot pulse energy) projected out."""
    X = np.asarray(shots, float)
    z = np.asarray(nuisance, float)
    Xc = X - X.mean(axis=0)
    zc = z - z.mean()
    beta = (Xc.T @ zc) / max(zc @ zc, 1e-300)
    resid = Xc - np.outer(zc, beta)
    return np.cov(resid, rowvar=False)


__all__ = ["covariance_map", "partial_covariance_map"]
