# SPDX-License-Identifier: MIT
"""Shot-to-shot intensity statistics of a BSV source, for the ensemble layer.

The intensity law of the ensemble layer is ``Gamma(K/2, 2<I>/K)`` for ``K`` equal modes (``g2 = 1 + 2/K``).  A
down-conversion source departs from it in two ways that act on the upper tail, which sets the cutoff extension:

* **unequal Schmidt weights** ``lambda_k`` (typically geometric): the intensity is ``<I> sum_k lambda_k chi2_1,k``, a
  generalized chi-square law, with ``g2 = 1 + 2 sum lambda_k^2 = 1 + 2/K_eff`` but a heavier tail than
  ``Gamma(K_eff/2)`` at the same ``K_eff``;
* **pump depletion** at high gain compresses the energy of the strongest shots and lowers ``g2`` below its low-gain
  value.  :func:`saturate` models it as a mean-field saturation of the output, ``I -> I_s tanh(I/I_s)``, renormalized
  to the measured mean, with ``I_s`` chosen for a target ``g2`` (:func:`saturation_scale_for_g2`).  An exponential
  tilt of the gamma law is not a depletion model: it keeps ``g2`` and only lowers the mean.

:func:`intensity_samples` draws a law at a fixed mean; :func:`grid_weights` maps shot intensities onto a single-atom
intensity grid (log-linear interpolation, shots above the grid top take the top), so an ensemble spectrum is
``sum_j w_j S(I_j)`` for spectra computed once on the grid.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

__all__ = ["geometric_weights", "effective_mode_number", "intensity_samples", "g2_of", "saturate",
           "saturation_scale_for_g2", "grid_weights"]


def geometric_weights(k_eff: float, tol: float = 1e-7) -> np.ndarray:
    """Schmidt weights ``lambda_k proportional to q^k`` (k = 0, 1, ...) with effective mode number ``k_eff``:
    ``K_eff = 1 / sum lambda_k^2 = (1 + q)/(1 - q)``, so ``q = (K_eff - 1)/(K_eff + 1)``; truncated where the weight
    falls below ``tol`` and renormalized."""
    k_eff = float(k_eff)
    if k_eff < 1.0:
        raise ValueError("k_eff must be >= 1")
    q = (k_eff - 1.0) / (k_eff + 1.0)
    if q == 0.0:
        return np.array([1.0])
    n = int(np.ceil(np.log(tol) / np.log(q))) + 1
    lam = q ** np.arange(n)
    return lam / lam.sum()


def effective_mode_number(weights: Sequence[float]) -> float:
    """``K_eff = 1 / sum lambda_k^2`` for normalized weights."""
    lam = np.asarray(weights, float)
    lam = lam / lam.sum()
    return float(1.0 / np.sum(lam**2))


def g2_of(samples: np.ndarray) -> float:
    """``<I^2>/<I>^2`` of a sample of shot intensities."""
    x = np.asarray(samples, float)
    return float(np.mean(x * x) / np.mean(x) ** 2)


def saturate(samples: np.ndarray, i_s: float) -> np.ndarray:
    """Mean-field pump-depletion saturation ``I_s tanh(I/I_s)``, renormalized to the input mean.  ``i_s`` is in units
    of the mean intensity; ``inf`` returns the input."""
    x = np.asarray(samples, float)
    if not np.isfinite(i_s):
        return x.copy()
    m = x.mean()
    y = i_s * m * np.tanh(x / (i_s * m))
    return y * (m / y.mean())


def saturation_scale_for_g2(g2_target: float, base: np.ndarray) -> float:
    """The saturation scale ``I_s`` (in units of the mean) that brings the ``g2`` of ``base`` down to ``g2_target``."""
    from scipy.optimize import brentq
    g0 = g2_of(base)
    if g2_target >= g0 - 1e-9:
        return float("inf")
    if g2_target <= 1.0:
        raise ValueError("g2_target must exceed 1")
    return float(brentq(lambda s: g2_of(saturate(base, s)) - g2_target, 1e-3, 1e4, xtol=1e-6))


def intensity_samples(mean: float, *, k_eff: float = 1.0, weights: str | Sequence[float] = "equal",
                      g2: Optional[float] = None, n: int = 60000, seed: int = 0) -> np.ndarray:
    """Shot intensities with mean ``mean``.

    ``weights="equal"``: ``Gamma(K/2, 2<I>/K)`` at the CDF points ``(i + 1/2)/n`` (deterministic, any real ``K``).
    ``weights="geometric"`` or an explicit weight vector: ``<I> sum_k lambda_k chi2_1,k`` by Monte Carlo (``seed``).
    ``g2``: if given and below the law's own ``g2``, the pump-depletion saturation of :func:`saturate` is applied
    at fixed mean to reach it."""
    if isinstance(weights, str) and weights == "equal":
        from scipy.special import gammaincinv
        k = float(k_eff) / 2.0
        u = (np.arange(int(n)) + 0.5) / int(n)
        x = gammaincinv(k, u) / k
    else:
        lam = geometric_weights(k_eff) if isinstance(weights, str) and weights == "geometric" else np.asarray(weights, float)
        lam = lam / lam.sum()
        rng = np.random.default_rng(int(seed))
        x = np.zeros(int(n))
        for lk in lam:
            x += lk * rng.chisquare(1, size=int(n))
        x = np.sort(x)
    x = x / x.mean()
    if g2 is not None:
        x = saturate(x, saturation_scale_for_g2(float(g2), x))
    return float(mean) * x


def grid_weights(grid: Sequence[float], samples: np.ndarray) -> np.ndarray:
    """Weights of the grid intensities that reproduce the shot sample under log-linear interpolation of the
    single-atom spectra (shots below the grid bottom or above its top take the end points).  The ensemble spectrum is
    ``(weights[:, None] * spectra).sum(0)`` for spectra on the grid; for log-interpolated spectra use the weights on
    ``log S``-interpolated rows instead (see the SM, source statistics)."""
    g = np.asarray(grid, float)
    lg = np.log(g)
    idx = np.interp(np.log(np.clip(np.asarray(samples, float), g[0], g[-1])), lg, np.arange(g.size))
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, g.size - 1)
    f = idx - lo
    w = np.bincount(lo, 1.0 - f, g.size) + np.bincount(hi, f, g.size)
    return w / w.sum()
