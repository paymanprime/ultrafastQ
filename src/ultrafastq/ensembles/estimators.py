# SPDX-License-Identifier: MIT
"""Ensemble estimators with variance reduction.

The -25 dB end is a non-smooth functional of the ensemble spectrum S(Omega) = E[S(Omega; shot)], dominated by rare strong
shots.  Every estimator here therefore estimates the spectrum (which is linear in the shots), reads the end from the
estimate, and gets the end's uncertainty by a bootstrap over shots (resampling shots with their weights), instead of
quoting "the end of a node sum".

Intensity level.  For M equal modes of BSV the single-shot peak intensity is Gamma-distributed,
P(I) = I^(a-1) e^(-I/theta) / (Gamma(a) theta^a), a = M/2, theta = 2<I>/M (:class:`GammaIntensityLaw`).  Samplers:

* ``plain`` — I ~ P, weights 1/n;
* ``importance`` — I ~ Q, the same shape with scale theta' = kappa theta (kappa > 1, a heavier tail), weights
  w = P/Q = kappa^a exp[-I (1/theta - 1/theta')] / n (unbiased), or normalized to sum one (``self_normalized``);
* ``stratified`` — one I in each of n equal-probability strata of P (inverse CDF of a uniform point in each stratum);
* ``qmc`` — I = P^{-1}(u) on a scrambled Sobol sequence (independent scramblings give error estimates).

Across levels.  :func:`control_variate`: with paired shots of an expensive level f and a cheap level g, and the mean of g
from many cheap shots, E[f] = E[f - beta g] + beta E[g] with beta = Cov(f, g)/Var(g) per order; the variance falls by
1 - rho^2.  :func:`multilevel`: E[f_L] = E[f_0] + sum_l E[f_l - f_(l-1)] from independent level-difference samples.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np
from scipy import stats

__all__ = ["GammaIntensityLaw", "sample_intensities", "sample_waveform_coefficients", "ShotSet", "EnsembleEstimate",
           "estimate_spectrum", "IID_DESIGNS",
           "estimate_ensemble", "control_variate", "multilevel", "end_with_uncertainty", "optimal_kappa"]


@dataclass(frozen=True)
class GammaIntensityLaw:
    """Peak-intensity law of M-mode BSV (a = M/2, theta = 2<I>/M); M = 1 is single-mode BSV."""
    mean_intensity: float
    n_modes: float = 1.0

    @property
    def shape(self) -> float:
        return 0.5 * float(self.n_modes)

    @property
    def scale(self) -> float:
        return 2.0 * float(self.mean_intensity) / float(self.n_modes)

    def logpdf(self, I):
        return stats.gamma.logpdf(np.asarray(I, float), self.shape, scale=self.scale)

    def ppf(self, u):
        return stats.gamma.ppf(np.asarray(u, float), self.shape, scale=self.scale)

    def cdf(self, I):
        return stats.gamma.cdf(np.asarray(I, float), self.shape, scale=self.scale)

    def sf(self, I):
        return stats.gamma.sf(np.asarray(I, float), self.shape, scale=self.scale)

    def moment(self, p):
        """E[I^p] = theta^p Gamma(a + p) / Gamma(a)."""
        from scipy.special import gammaln
        p = np.asarray(p, float)
        return np.exp(p * np.log(self.scale) + gammaln(self.shape + p) - gammaln(self.shape))


@dataclass
class ShotSet:
    intensities: np.ndarray
    weights: np.ndarray            # sum to one for self-normalized and plain estimators; mean-one scaling otherwise
    method: str
    meta: dict = field(default_factory=dict)

    @property
    def ess(self) -> float:
        w = np.asarray(self.weights, float)
        return float(w.sum() ** 2 / np.sum(w**2))


def sample_intensities(law: GammaIntensityLaw, n: int, method: str = "plain", *, rng=None, kappa: float = 2.0,
                       self_normalized: bool = False) -> ShotSet:
    """n shot intensities and their weights (see the module docstring); the weights estimate E_P[f] as sum w_i f(I_i)."""
    rng = np.random.default_rng() if rng is None else rng
    n = int(n)
    if method == "plain":
        I = rng.gamma(law.shape, law.scale, size=n)
        return ShotSet(I, np.full(n, 1.0 / n), method)
    if method == "importance":
        k = float(kappa)
        if k <= 1.0:
            raise ValueError("kappa must exceed 1 (a heavier tail than the target)")
        I = rng.gamma(law.shape, k * law.scale, size=n)
        w = k**law.shape * np.exp(-I * (1.0 / law.scale - 1.0 / (k * law.scale))) / n
        if self_normalized:
            w = w / w.sum()
        return ShotSet(I, w, method, {"kappa": k, "self_normalized": bool(self_normalized)})
    if method == "stratified":
        u = (np.arange(n) + rng.uniform(size=n)) / n
        return ShotSet(law.ppf(u), np.full(n, 1.0 / n), method)
    if method == "qmc":
        m = int(np.ceil(np.log2(max(n, 2))))
        u = stats.qmc.Sobol(d=1, scramble=True, seed=rng).random_base2(m)[:n, 0]
        return ShotSet(law.ppf(np.clip(u, 1e-15, 1 - 1e-15)), np.full(n, 1.0 / n), method)
    raise ValueError("method must be plain, importance, stratified or qmc")


def optimal_kappa(law: GammaIntensityLaw, p: float) -> float:
    """The scale ratio kappa that minimizes the variance of the importance estimate of E[I^p] (the tail exponent of the
    orders near the end): for f = I^p the second moment E_Q[(fw)^2] is minimal at kappa = 1 + p/a."""
    return float(1.0 + float(p) / law.shape)


@dataclass
class EnsembleEstimate:
    harmonics: np.ndarray
    spectrum: np.ndarray
    replicas: Optional[np.ndarray]
    end: float
    end_interval: tuple
    end_status: str
    ess: float
    n_shots: int
    estimator: str
    meta: dict = field(default_factory=dict)


IID_DESIGNS = ("iid", "plain", "importance")


def estimate_spectrum(shot_spectra: np.ndarray, weights: np.ndarray, *, n_boot: int = 200, rng=None,
                      self_normalized: Optional[bool] = None, design: str = "iid") -> tuple:
    """The weighted ensemble spectrum sum_i w_i S_i and bootstrap replicas over shots (each replica resamples the shots
    with replacement and recomputes the same estimator).  Returns (spectrum, replicas).

    ``design`` is how the shots were drawn.  The bootstrap treats them as independent draws, which holds for ``plain``
    and ``importance`` shots (``"iid"``).  It does not hold for one shot per stratum (``stratified``) or a scrambled
    sequence (``qmc``), and those designs raise: the coverage tests (benchmarks.statistical_protocols.coverage_bootstrap_spectrum) found its 68 % interval covering the exact value in 100 % of trials for a smooth moment and in 7 % for a tail-dominated one.  Use importance sampling, or independent replicas
    of the design, for an interval."""
    if design not in IID_DESIGNS:
        raise ValueError(f"the bootstrap over shots needs independent shots, and a {design!r} design has none: its 68 % interval "
                         "covered the exact ensemble value in 100 % of trials for a smooth moment and in 7 % for a tail-dominated "
                         "one (benchmarks.statistical_protocols.coverage_bootstrap_spectrum). Use plain or importance shots, or "
                         "independent replicas of the design, for an interval")
    S = np.asarray(shot_spectra, float)
    w = np.asarray(weights, float)
    n = S.shape[0]
    sn = bool(abs(w.sum() - 1.0) < 1e-9) if self_normalized is None else bool(self_normalized)
    est = w @ S
    rng = np.random.default_rng(0) if rng is None else rng
    reps = np.empty((int(n_boot), S.shape[1]))
    for b in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        wb = w[idx]
        reps[b] = (wb @ S[idx]) / (wb.sum() if sn else 1.0)
    return est, reps


def end_with_uncertainty(harmonics, spectrum, replicas, *, plateau_band, measure: str = "median", coverage: float = 0.68,
                         nyquist_order=None) -> tuple:
    """The end of the estimated spectrum (with its status) and the central bootstrap interval of the end."""
    from ..semiclassical.sfa import measured_end
    m = measured_end(harmonics, spectrum, plateau_band=plateau_band, nyquist_order=nyquist_order, measure=measure)
    if replicas is None or m.status == "undefined":
        return m.value, (float("nan"), float("nan")), m.status
    ends = np.array([measured_end(harmonics, r, plateau_band=plateau_band, nyquist_order=nyquist_order, measure=measure).value
                     for r in replicas])
    lo, hi = np.nanquantile(ends, [(1 - coverage) / 2, (1 + coverage) / 2])
    return m.value, (float(lo), float(hi)), m.status


def estimate_ensemble(response: Callable, law: GammaIntensityLaw, n: int, *, method: str = "stratified", rng=None,
                      kappa: float = 2.0, self_normalized: bool = False, plateau_band=None, measure: str = "median",
                      n_boot: int = 200, coverage: float = 0.68) -> EnsembleEstimate:
    """The ensemble spectrum of ``response(I) -> (harmonics, spectrum)`` under ``law`` with ``n`` shots of ``method``,
    its end and the bootstrap interval of the end. A stratified or qmc design gives the spectrum and the end without an
    interval (NaN): the bootstrap over shots does not apply to it (:func:`estimate_spectrum`)."""
    rng = np.random.default_rng() if rng is None else rng
    shots = sample_intensities(law, n, method, rng=rng, kappa=kappa, self_normalized=self_normalized)
    h = None
    rows = []
    for I in shots.intensities:
        hh, s = response(float(I))
        h = np.asarray(hh, float) if h is None else h
        rows.append(np.asarray(s, float))
    if method in IID_DESIGNS:
        S, reps = estimate_spectrum(np.array(rows), shots.weights, n_boot=n_boot, rng=rng, self_normalized=self_normalized,
                                    design=method)
    else:                                            # no bootstrap for stratified or qmc shots
        S, reps = np.asarray(shots.weights, float) @ np.array(rows), None
    end, interval, status = (float("nan"), (float("nan"), float("nan")), "no band") if plateau_band is None else \
        end_with_uncertainty(h, S, reps, plateau_band=plateau_band, measure=measure, coverage=coverage)
    return EnsembleEstimate(h, S, reps, end, interval, status, shots.ess, int(n), method, dict(shots.meta))


def control_variate(f: np.ndarray, g: np.ndarray, g_mean: np.ndarray, weights: Optional[np.ndarray] = None) -> dict:
    """E[f] = E[f - beta g] + beta E[g] with paired samples f, g (n, n_q), the mean of g from an independent large
    sample, and beta = Cov(f, g)/Var(g) per column.  Returns the estimate, beta, the per-column correlation rho and the
    variance-reduction factor 1 - rho^2 (for weights, the weighted moments)."""
    f = np.asarray(f, float)
    g = np.asarray(g, float)
    n = f.shape[0]
    w = np.full(n, 1.0 / n) if weights is None else np.asarray(weights, float) / np.sum(weights)
    fm, gm = w @ f, w @ g
    cov = w @ ((f - fm) * (g - gm))
    var_g = w @ (g - gm) ** 2
    var_f = w @ (f - fm) ** 2
    beta = np.where(var_g > 0, cov / np.where(var_g > 0, var_g, 1.0), 0.0)
    rho = np.where((var_f > 0) & (var_g > 0), cov / np.sqrt(np.where(var_f * var_g > 0, var_f * var_g, 1.0)), 0.0)
    return {"estimate": fm - beta * (gm - np.asarray(g_mean, float)), "beta": beta, "rho": rho,
            "variance_reduction": 1.0 - rho**2}


def multilevel(level_samples: Sequence[np.ndarray]) -> dict:
    """Multilevel Monte Carlo: ``level_samples[0]`` holds samples of f_0, ``level_samples[l]`` (l >= 1) samples of the
    difference f_l - f_(l-1) computed on the same shots; the estimate is the sum of the level means and its variance the
    sum of the level variances over their sample counts."""
    means, var = 0.0, 0.0
    parts = []
    for y in level_samples:
        y = np.asarray(y, float)
        mu = y.mean(axis=0)
        v = y.var(axis=0, ddof=1) / y.shape[0] if y.shape[0] > 1 else np.full(np.shape(mu), np.inf)
        means = means + mu
        var = var + v
        parts.append({"n": int(y.shape[0]), "mean": mu, "variance_of_mean": v})
    return {"estimate": means, "standard_error": np.sqrt(var), "levels": parts}


def sample_waveform_coefficients(n: int, n_modes: int, method: str = "plain", *, rng=None, kappa: float = 2.0,
                                 mode_weights=None, statistics: str = "degenerate") -> tuple:
    """Mode coefficients c (n, M) of M-mode BSV waveforms, with <sum_k |c_k|^2> = 1, and their weights (trajectory level,
    the trajectory-level estimators). ``statistics`` "degenerate" (one beam: real c_k ~ N(0, w_k)) or "twin_beam" (one arm of a twin beam:
    complex c_k ~ CN(0, w_k), every mode thermal); ``mode_weights`` the Schmidt weights w_k (equal by default).

    The estimators act on the whitened coordinates z (c_k = sqrt(w_k) z_k, or sqrt(w_k / 2)(z_k + i z_k') for the twin
    beam): d = M (degenerate) or 2M (twin beam) independent standard normals, so the whitened energy Y = |z|^2 is
    chi-square with d degrees of freedom for any weights, independent of the direction z/|z|.  With equal degenerate
    weights Y = M X, X the relative pulse energy (Gamma(M/2, 2/M)).  Methods:

    * ``plain`` -- z standard normal;
    * ``energy-stratified`` -- Y from n equal-probability strata of chi-square(d) (a random point in each), random
      directions;
    * ``importance`` -- z ~ N(0, kappa): Y ~ kappa chi-square(d), weights kappa^(d/2) exp[-Y (1 - 1/kappa) / 2] / n (the
      exact likelihood ratio; with equal degenerate weights the tilted relative pulse energy X);
    * ``stratified-importance`` -- the importance law, its Y from n equal-probability strata of
      kappa chi-square(d), random directions, the same exact weights: unbiased, and the energy noise of the tilted
      draws removed;
    * ``qmc`` -- z = Phi^{-1}(u) on a scrambled Sobol sequence of dimension d;
    * ``qmc-importance`` -- the same points scaled by sqrt(kappa), the importance weights.

    Returns (c, weights)."""
    from scipy.special import ndtri
    rng = np.random.default_rng() if rng is None else rng
    if not (abs(float(n_modes) - round(float(n_modes))) < 1e-9 and float(n_modes) >= 1):
        raise ValueError(f"n_modes = {n_modes!r} must be a positive integer number of temporal modes; describe a "
                         "fractional mode number by Schmidt weights (mode_weights) on an integer number of modes "
                         "")
    n, M = int(n), int(round(float(n_modes)))
    if statistics not in ("degenerate", "twin_beam"):
        raise ValueError("statistics must be 'degenerate' or 'twin_beam'")
    w = np.full(M, 1.0 / M) if mode_weights is None else np.asarray(mode_weights, float) / np.sum(mode_weights)
    if w.size != M:
        raise ValueError("mode_weights must have n_modes entries")
    equal = bool(np.allclose(w, 1.0 / M))
    twin = statistics == "twin_beam"
    d = 2 * M if twin else M
    k = float(kappa)
    if method in ("importance", "stratified-importance", "qmc-importance") and k <= 1.0:
        raise ValueError("kappa must exceed 1")

    def coeffs(z: np.ndarray) -> np.ndarray:
        if twin:
            return np.sqrt(0.5 * w)[None, :] * (z[:, :M] + 1j * z[:, M:])
        return z * np.sqrt(w)[None, :]

    def tilt_weights(Y: np.ndarray) -> np.ndarray:
        return k ** (0.5 * d) * np.exp(-0.5 * Y * (1.0 - 1.0 / k)) / n
    if method == "plain":
        if not twin:
            return rng.normal(size=(n, M)) * np.sqrt(w)[None, :], np.full(n, 1.0 / n)
        return coeffs(rng.normal(size=(n, d))), np.full(n, 1.0 / n)
    if method in ("qmc", "qmc-importance"):
        m = int(np.ceil(np.log2(max(n, 2))))
        u = stats.qmc.Sobol(d=d, scramble=True, seed=rng).random_base2(m)[:n]
        z = ndtri(np.clip(u, 1e-15, 1 - 1e-15))
        if method == "qmc":
            return coeffs(z), np.full(n, 1.0 / n)
        z = np.sqrt(k) * z
        return coeffs(z), tilt_weights(np.sum(z ** 2, axis=1))
    if not twin and equal and method in ("energy-stratified", "importance"):   # equal weights: X from its Gamma law
        a, theta = 0.5 * M, 2.0 / M
        g = rng.normal(size=(n, M))
        direction = g / np.linalg.norm(g, axis=1, keepdims=True)
        if method == "energy-stratified":
            X = stats.gamma.ppf((np.arange(n) + rng.uniform(size=n)) / n, a, scale=theta)
            return np.sqrt(X)[:, None] * direction, np.full(n, 1.0 / n)
        X = rng.gamma(a, k * theta, size=n)
        wts = k**a * np.exp(-X * (1.0 / theta) * (1.0 - 1.0 / k)) / n
        return np.sqrt(X)[:, None] * direction, wts
    g = rng.normal(size=(n, d))
    direction = g / np.linalg.norm(g, axis=1, keepdims=True)
    if method == "energy-stratified":
        Y = stats.chi2.ppf((np.arange(n) + rng.uniform(size=n)) / n, d)
        return coeffs(np.sqrt(Y)[:, None] * direction), np.full(n, 1.0 / n)
    if method == "importance":
        Y = k * rng.chisquare(d, size=n)
        return coeffs(np.sqrt(Y)[:, None] * direction), tilt_weights(Y)
    if method == "stratified-importance":
        Y = k * stats.chi2.ppf((np.arange(n) + rng.uniform(size=n)) / n, d)
        return coeffs(np.sqrt(Y)[:, None] * direction), tilt_weights(Y)
    raise ValueError("method must be plain, energy-stratified, importance, stratified-importance, qmc or qmc-importance")


def threshold_split_nodes(law, threshold: float, n_below: int = 12, n_above: int = 12, tail: float = 1e-14, order: int = 3):
    """Nodes, weights and the beyond-threshold mask of an intensity law (``ppf`` and ``cdf``), split at ``threshold``.

    Cells follow one coordinate: uniform in the probability p below the median, logarithmic in the tail probability
    q = 1 - p above it (down to ``tail``; a last cell holds the rest), with the threshold as a cell edge, so the region
    near the threshold is resolved in the right variable whether it lies in the bulk or deep in the tail. Each segment
    (below and above the threshold) gets its cells in proportion to its length in that coordinate; inside a cell an
    ``order``-point Gauss-Legendre rule acts in p or in ln q, scaled to the cell's exact probability (the weights sum
    to one). No cell straddles the threshold, so a quantity that switches there (the share of shots beyond breakdown)
    is integrated without the error of nodes crossing it, which makes a single grid converge slowly and not
    monotonically. ``n_below``, ``n_above``: cells per segment (nodes = cells x order). Returns (u, w, beyond)."""
    gx, gw = np.polynomial.legendre.leggauss(int(order))
    tail = float(tail)
    L = 0.05                                                   # coordinate length of one e-fold of q

    def s_of(p):
        return p if p <= 0.5 else 0.5 + L * np.log(0.5 / max(1.0 - p, 1e-300))

    def p_of(sv):
        return sv if sv <= 0.5 else 1.0 - 0.5 * np.exp(-(sv - 0.5) / L)

    def segment(p_a, p_b, n):
        sa, sb = s_of(p_a), s_of(p_b)
        edges = [p_of(v) for v in np.linspace(sa, sb, max(int(n), 1) + 1)]
        if p_a < 0.5 < p_b and 0.5 not in edges:                 # keep the median as an edge (the variable changes there)
            edges = sorted(set(edges + [0.5]))
        ps, ws = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            if b <= 0.5:                                         # Gauss-Legendre in p
                ps.append(a + (b - a) * (gx + 1) / 2)
                ws.append((b - a) * gw / 2)
            else:                                                # Gauss-Legendre in ln q, scaled to the cell's mass
                la, lb = np.log(1.0 - a), np.log(1.0 - b)
                lq = la + (lb - la) * (gx + 1) / 2
                wq = np.exp(lq) * gw
                ps.append(1.0 - np.exp(lq))
                ws.append(wq * (b - a) / wq.sum())
        return np.concatenate(ps), np.concatenate(ws)

    p_t = float(law.cdf(threshold))
    p_end = 1.0 - tail
    pb, wb = segment(0.0, min(p_t, p_end), n_below) if p_t > 0 else (np.zeros(0), np.zeros(0))
    pa, wa = segment(p_t, p_end, n_above) if p_t < p_end else (np.zeros(0), np.zeros(0))
    q_end = 1.0 - max(p_t, p_end)                              # the last cell, [0, q_end] in q
    pl, wl = 1.0 - q_end * (gx + 1) / 2, q_end * gw / 2
    p = np.concatenate([pb, pa, pl])
    w = np.concatenate([wb, wa, wl])
    beyond = np.concatenate([np.zeros(pb.size, bool), np.ones(pa.size + pl.size, bool)])
    return law.ppf(np.clip(p, 0.0, 1.0 - 1e-16)), w, beyond

