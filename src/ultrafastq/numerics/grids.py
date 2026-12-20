# SPDX-License-Identifier: MIT
"""Grid sizing, Nyquist guards and resolution reports."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def size_for(omega_max: float, t_total: float, margin: float = 0.8, *, minimum: int = 2) -> int:
    """Number of samples so that ``omega_max`` lies below ``margin`` × the Nyquist frequency."""
    dt_max = margin * np.pi / float(omega_max)
    return max(int(minimum), int(np.ceil(float(t_total) / dt_max)) + 1)


@dataclass(frozen=True)
class NyquistReport:
    dt: float
    nyquist: float
    omega_max: float
    margin: float
    ok: bool


def nyquist_report(grid: np.ndarray, omega_max: float, margin: float = 0.8) -> NyquistReport:
    t = np.asarray(grid, dtype=float)
    dt = float(t[1] - t[0])
    nyq = np.pi / dt
    return NyquistReport(dt, float(nyq), float(omega_max), float(margin), bool(omega_max <= margin * nyq))


@dataclass(frozen=True)
class ResolutionReport:
    name: str
    scale: float
    dt: float
    samples_per_scale: float
    min_samples: float
    resolved: bool


def resolution_report(scale: float, grid: np.ndarray, *, name: str, min_samples: float = 4.0) -> ResolutionReport:
    """Whether an intrinsic time scale (a cavity memory, a correlation time) is resolved by the grid."""
    t = np.asarray(grid, dtype=float)
    dt = float(t[1] - t[0])
    per = float("inf") if not np.isfinite(scale) else float(scale) / dt
    return ResolutionReport(name, float(scale), dt, per, float(min_samples), bool(per >= min_samples))


__all__ = ["cdf_midpoint_nodes", "gaussian_phase_nodes", "size_for", "NyquistReport", "nyquist_report", "ResolutionReport",
           "resolution_report"]


def cdf_midpoint_nodes(grid: np.ndarray, density: np.ndarray, n: int) -> tuple:
    """Stratified (CDF-midpoint) nodes and equal weights of a density sampled on a grid: the node scheme the
    ensembles and the stochastic channels share (level 0); a Gaussian random phase uses
    :func:`gaussian_phase_nodes` instead, since midpoint nodes understate a variance by about 1.2/n."""
    x = np.asarray(grid, float)
    p = np.asarray(density, float)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(x))])
    cdf /= cdf[-1]
    probs = (np.arange(int(n)) + 0.5) / int(n)
    return np.interp(probs, cdf, x), np.full(int(n), 1.0 / int(n)), (x, cdf)


def gaussian_phase_nodes(variance: float, n: int, *, tol: float = 1e-12) -> tuple:
    """Nodes and weights of a Gaussian random phase φ ~ N(0, variance) for a mixture of rotations (level 0).

    A rotated Gaussian state depends on φ through its phase factors: its first moments through
    ⟨e^{iφ}⟩ = e^{−variance/2} and its second moments through ⟨e^{2iφ}⟩ = e^{−2·variance}. The nodes are the
    n-point Gauss–Hermite rule of the Gaussian, φ_i = √(2·variance)·x_i with weights w_i/√π. This rule is exact for
    every moment ⟨φ^k⟩ up to k = 2n − 1, so the variance is exact. The two phase factors are exact to rounding as
    long as the nodes resolve them: a variance up to about 1.15 rad² at 16 nodes and 6 rad² at 32.

    For a broader phase only φ modulo 2π matters. The nodes are then those of the n-point Gauss rule of the wrapped
    normal distribution in s = sin(φ/2). The rule is built from the closed-form moments
    ⟨T_2m(s)⟩ = (−1)^m e^{−m²·variance/2} by the modified Chebyshev algorithm (Gautschi 2004, §2.1.7), and it
    reproduces ⟨e^{ikφ}⟩ = e^{−k²·variance/2} exactly for |k| < n.

    Either rule is checked against the two closed forms to ``tol``, and a node count that meets neither raises
    ``ValueError``: fewer than three nodes cannot carry both phase factors unless the variance is negligible. It
    returns ``(phis, weights, info)``: the weights are
    nonnegative and sum to one, ``info["scheme"]`` is ``"gauss_hermite"`` or ``"wrapped_gauss"``, and
    ``info["error"]`` is the larger miss of the two phase factors.
    """
    v, n = float(variance), int(n)
    if v <= 0.0:
        return np.zeros(1), np.ones(1), {"scheme": "none", "error": 0.0}
    if n < 1:
        raise ValueError(f"the number of phase nodes must be positive, got {n}")
    target = np.exp(-np.array([0.5, 2.0]) * v)

    def miss(phi: np.ndarray, w: np.ndarray) -> float:
        return float(max(abs(w @ np.cos(phi) - target[0]), abs(w @ np.cos(2.0 * phi) - target[1])))

    x, w = np.polynomial.hermite.hermgauss(n)
    phi, w = np.sqrt(2.0 * v) * x, w / w.sum()
    err = miss(phi, w)
    if err <= tol:
        return phi, w, {"scheme": "gauss_hermite", "error": err}
    phi_c, w_c = _wrapped_normal_gauss(v, n)
    err_c = miss(phi_c, w_c) if phi_c is not None else float("inf")
    if err_c <= tol:
        return phi_c, w_c, {"scheme": "wrapped_gauss", "error": err_c}
    raise ValueError(f"{n} phase nodes miss the Gaussian phase averages <cos phi> = exp(-v/2) and <cos 2phi> = exp(-2v) "
                     f"of the variance v = {v:g} by {min(err, err_c):.1e} > {tol:g}: use more nodes (at least 3)")


def _wrapped_normal_gauss(variance: float, n: int) -> tuple:
    """The n-point Gauss rule of the wrapped normal distribution in s = sin(φ/2), from the modified moments on
    the monic Chebyshev polynomials p_k = T_k / 2^{k−1} (recurrence p_{k+1} = t p_k − b_k p_{k−1}, b_1 = 1/2,
    b_k = 1/4); ``(None, None)`` when the recurrence breaks down."""
    size = 2 * n
    k = np.arange(size)
    nu = np.zeros(size)
    m = k[0::2] // 2
    nu[0::2] = (-1.0) ** m * np.exp(-m.astype(float) ** 2 * variance / 2.0) / np.where(k[0::2] > 0, 2.0 ** (k[0::2] - 1.0), 1.0)
    b = np.full(size, 0.25)
    b[:2] = (0.0, 0.5)
    alpha, beta = np.zeros(n), np.zeros(n)
    alpha[0], beta[0] = nu[1] / nu[0], nu[0]
    prev2, prev = np.zeros(size), nu
    for j in range(1, n):
        cur = np.zeros(size)
        idx = np.arange(j, size - j)
        cur[idx] = prev[idx + 1] - alpha[j - 1] * prev[idx] - beta[j - 1] * prev2[idx] + b[idx] * prev[idx - 1]
        alpha[j] = cur[j + 1] / cur[j] - prev[j] / prev[j - 1]
        beta[j] = cur[j] / prev[j - 1]
        if not (np.isfinite(beta[j]) and beta[j] > 0.0):
            return None, None
        prev2, prev = prev, cur
    off = np.sqrt(beta[1:])
    s, vec = np.linalg.eigh(np.diag(alpha) + np.diag(off, 1) + np.diag(off, -1))
    w = vec[0] ** 2
    s, w = 0.5 * (s - s[::-1]), 0.5 * (w + w[::-1])          # the measure is even in s
    return 2.0 * np.arcsin(np.clip(s, -1.0, 1.0)), w / w.sum()
