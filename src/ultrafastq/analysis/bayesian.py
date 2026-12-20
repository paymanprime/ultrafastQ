# SPDX-License-Identifier: MIT
"""Bayesian parameter inference against the library's forward models.

Grid-posterior inference: given data and ANY forward model
``forward_fn(params) -> model array`` (an SFA spectrum vs harmonic, a
Constant-yield curve vs length, a homodyne variance vs LO phase, a
RABBITT trace vs delay, ...), compute the posterior over a parameter
grid with Gaussian or Poisson likelihood, returning MAP/mean estimates
and marginal credible intervals.

* :func:`bayesian_inference` — 1-D or 2-D parameter grids (dict of
  name → array); a prior flat in each parameter by default, on uniform
  and non-uniform grids alike (each grid point carries the mass of its
  cell), optional per-parameter prior densities.
* :func:`credible_interval` — highest-density-adjacent percentile
  interval of a marginal posterior.

Anchors: synthetic data from the library's own forward models recover
the truth (MAP within grid resolution; truth inside the 95% interval),
and the posterior narrows with more data / lower noise.
"""

from __future__ import annotations

from itertools import product
from typing import Callable, Optional

import numpy as np


def credible_interval(grid: np.ndarray, marginal: np.ndarray,
                      mass: float = 0.95) -> tuple[float, float]:
    """Central credible interval of a marginal posterior on ``grid``.

    Histogram (cell) semantics: each grid point carries its mass over
    the cell around it, and the CDF is interpolated on the CELL EDGES —
    a posterior concentrated in a single cell returns that full cell,
    never a sub-resolution interval that can exclude the truth by a
    fraction of a grid step.
    """
    g = np.asarray(grid, dtype=float)
    p = np.asarray(marginal, dtype=float)
    p = p / p.sum()
    mid = 0.5 * (g[1:] + g[:-1])
    edges = np.concatenate([[g[0] - (g[1] - g[0]) / 2], mid,
                            [g[-1] + (g[-1] - g[-2]) / 2]])
    cdf = np.concatenate([[0.0], np.cumsum(p)])
    lo = float(np.interp((1 - mass) / 2, cdf, edges))
    hi = float(np.interp(1 - (1 - mass) / 2, cdf, edges))
    return lo, hi


def _cell_widths(grid: np.ndarray) -> np.ndarray:
    """The width of the cell around each grid point (the cell edges of :func:`credible_interval`: the midpoints, and
    half a step beyond the two ends)."""
    g = np.asarray(grid, dtype=float)
    if g.size < 2:
        return np.ones(g.size)
    mid = 0.5 * (g[1:] + g[:-1])
    edges = np.concatenate([[g[0] - (g[1] - g[0]) / 2], mid, [g[-1] + (g[-1] - g[-2]) / 2]])
    return np.abs(np.diff(edges))


def bayesian_inference(
    data: np.ndarray,
    forward_fn: Callable[..., np.ndarray],
    param_grids: dict,
    noise_sigma: Optional[float] = None,
    likelihood: str = "gaussian",
    priors: Optional[dict] = None,
) -> dict:
    """Grid Bayesian inference of forward-model parameters from data.

    Parameters
    ----------
    data : numpy.ndarray
        Measured array (same shape as the forward-model output).
    forward_fn : callable
        ``forward_fn(**params) -> model`` evaluated on the data grid.
    param_grids : dict
        ``{name: 1-D array}`` — one or two parameters.
    noise_sigma : float
        Gaussian noise scale (required for ``likelihood='gaussian'``).
    likelihood : {"gaussian", "poisson"}
        Poisson treats ``data`` as counts with the model as rate.
    priors : dict, optional
        ``{name: array}`` prior densities on the grids (default: flat in
        the parameter).

    Returns
    -------
    dict
        ``"posterior"`` (grid-shaped, normalized: the probability of each
        grid point's cell), ``"map"``, ``"mean"``, ``"ci95"`` and
        ``"marginals"`` per parameter, ``"param_grids"``.

    The posterior of a grid point is its density times the width of its
    cell, so a geometric or otherwise non-uniform grid gives the same
    posterior as a uniform one (a plain sum over the points would weight
    the prior by the density of grid points, 1/θ on a geometric grid).  On
    a uniform grid the widths are equal and drop out.
    """
    names = list(param_grids)
    if len(names) not in (1, 2):
        raise ValueError("supports 1 or 2 parameters")
    grids = [np.asarray(param_grids[k], dtype=float) for k in names]
    shape = tuple(len(g) for g in grids)
    logL = np.full(shape, -np.inf)
    data = np.asarray(data, dtype=float)

    for idx in product(*[range(s) for s in shape]):
        params = {k: grids[d][idx[d]] for d, k in enumerate(names)}
        model = np.asarray(forward_fn(**params), dtype=float)
        if likelihood == "gaussian":
            if noise_sigma is None:
                raise ValueError("gaussian likelihood needs noise_sigma")
            logL[idx] = -0.5 * np.sum((data - model) ** 2) \
                / noise_sigma**2
        elif likelihood == "poisson":
            lam = np.maximum(model, 1e-300)
            logL[idx] = float(np.sum(data * np.log(lam) - lam))
        else:
            raise ValueError("likelihood must be 'gaussian' or 'poisson'")

    logp = logL - logL.max()
    post = np.exp(logp)
    if priors:
        for d, k in enumerate(names):
            if k in priors:
                w = np.asarray(priors[k], dtype=float)
                post = post * (w.reshape([-1 if dd == d else 1
                                          for dd in range(len(names))]))
    density = post.copy()                       # the MAP is the point of largest density, whatever its cell
    for d, g in enumerate(grids):
        w = _cell_widths(g)
        if not np.allclose(w, w.mean(), rtol=1e-9, atol=0.0):       # equal widths drop out of the normalization
            post = post * (w / w.mean()).reshape([-1 if dd == d else 1 for dd in range(len(names))])
    post = post / post.sum()

    idx_map = np.unravel_index(int(np.argmax(density)), shape)
    out = {"posterior": post, "param_grids": param_grids,
           "map": {}, "mean": {}, "ci95": {}, "marginals": {}}
    for d, k in enumerate(names):
        axes = tuple(dd for dd in range(len(names)) if dd != d)
        marg = post.sum(axis=axes) if axes else post
        out["marginals"][k] = marg
        out["map"][k] = float(grids[d][idx_map[d]])
        out["mean"][k] = float(np.sum(grids[d] * marg))
        out["ci95"][k] = credible_interval(grids[d], marg, 0.95)
    return out
