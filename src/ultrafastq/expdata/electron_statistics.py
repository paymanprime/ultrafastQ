# SPDX-License-Identifier: MIT
"""Electron-number statistics of multiphoton emission driven by fluctuating light.

With an emission probability that grows as the k-th power of the pulse intensity and an M-mode BSV driver whose
intensity u (in units of its mean) is gamma distributed with shape M/2, the number of electrons per pulse is a
gamma-mixed Poisson variable: N | u ~ Poisson(mu u^k / <u^k>).  Its Fano factor is 1 + mu V with
V = Gamma(a + 2k) Gamma(a) / Gamma(a + k)^2 - 1, a = M/2 (coherent light: V = 0)."""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln


def fluctuation_excess(n_modes: float, order: float) -> float:
    """V(M, k): the Fano factor of the electron number is 1 + mu V for an M-mode BSV driver and nonlinearity k."""
    a = 0.5 * float(n_modes)
    k = float(order)
    return float(np.exp(gammaln(a + 2 * k) + gammaln(a) - 2 * gammaln(a + k)) - 1.0)


def gamma_mixed_poisson(mean_electrons: float, n_modes: float, order: float, n_max: int = 400, n_quad: int = 400) -> np.ndarray:
    """P(N), N = 0 .. n_max, of the gamma-mixed Poisson electron number (M-mode BSV, nonlinearity k, mean mu)."""
    from scipy.stats import gamma as gamma_dist
    from scipy.stats import poisson
    a = 0.5 * float(n_modes)
    k = float(order)
    # quadrature over the intensity u with density Gamma(a, scale 1/a) on a geometric grid (heavy right tail)
    u = np.geomspace(1e-8, gamma_dist.isf(1e-14, a, scale=1.0 / a), int(n_quad))
    du = np.gradient(u)
    w = gamma_dist.pdf(u, a, scale=1.0 / a) * du
    w /= w.sum()
    mk = float(np.sum(w * u**k))
    lam = float(mean_electrons) * u**k / mk
    n = np.arange(int(n_max) + 1)
    p = np.sum(w[:, None] * poisson.pmf(n[None, :], lam[:, None]), axis=0)
    return p


def fit_nonlinearity(energies, means, mean_errors) -> tuple[float, float]:
    """Weighted slope of ln(mean electrons) against ln(pulse energy): the effective nonlinearity and its standard error."""
    x = np.log(np.asarray(energies, float))
    y = np.log(np.asarray(means, float))
    s = np.asarray(mean_errors, float) / np.asarray(means, float)
    W = 1.0 / s**2
    A = np.vstack([x, np.ones_like(x)]).T
    cov = np.linalg.inv(A.T @ (A * W[:, None]))
    beta = cov @ (A.T @ (W * y))
    return float(beta[0]), float(np.sqrt(cov[0, 0]))


def fit_mode_number(means, fano, fano_errors, order: float, bounds=(0.2, 200.0)) -> dict:
    """Mode number M of the BSV driver from the Fano factors of the electron number, F = 1 + mu V(M, k)."""
    from scipy.optimize import minimize_scalar
    mu = np.asarray(means, float)
    f = np.asarray(fano, float)
    e = np.asarray(fano_errors, float)

    def chi2(logm):
        return float(np.sum(((1 + mu * fluctuation_excess(np.exp(logm), order) - f) / e) ** 2))
    r = minimize_scalar(chi2, bounds=(np.log(bounds[0]), np.log(bounds[1])), method="bounded")
    m = float(np.exp(r.x))
    pred = 1 + mu * fluctuation_excess(m, order)
    return {"n_modes": m, "chi2": float(r.fun), "dof": int(len(mu) - 1), "predicted_fano": pred, "pulls": (f - pred) / e}


def _intensity_quadrature(n_modes: float, n_quad: int = 400):
    from scipy.stats import gamma as gamma_dist
    a = 0.5 * float(n_modes)
    u = np.geomspace(1e-9, gamma_dist.isf(1e-15, a, scale=1.0 / a), int(n_quad))
    w = gamma_dist.pdf(u, a, scale=1.0 / a) * np.gradient(u)
    return u, w / w.sum()


def _mixed_poisson_pmf(lam: np.ndarray, w: np.ndarray, n_min: int = 400) -> np.ndarray:
    """sum_j w_j Poisson(n; lam_j) for n = 0..n_top, accumulated over each component's window lam_j +- (12 sqrt(lam_j)
    + 12), outside which a Poisson distribution carries less than 1e-30; n_top covers every window (at least n_min).
    Exact to that level, and fast for long-tailed mixtures."""
    from scipy.stats import poisson
    lam = np.asarray(lam, float)
    w = np.asarray(w, float)
    lo = np.maximum(0, np.floor(lam - 12 * np.sqrt(lam) - 12)).astype(int)
    hi = np.ceil(lam + 12 * np.sqrt(lam) + 12).astype(int)
    n_top = int(max(n_min, hi.max()))
    P = np.zeros(n_top + 1)
    for j in np.nonzero(w > 0)[0]:
        k = np.arange(lo[j], min(hi[j], n_top) + 1)
        P[k] += w[j] * poisson.pmf(k, lam[j])
    return P


def fano_factor_model(mean_electrons: float, n_modes: float, order: float, *, background: float = 0.0,
                      energy_noise: float = 0.0, yield_saturation: float | None = None, multi_hit: float | None = None,
                      n_quad: int = 300, detector=None) -> float:
    """Fano factor of the detected electron number for an M-mode BSV driver and nonlinearity k, at the measured mean,
    with optional one-parameter extensions:

    ``background``: mean of an intensity-independent Poissonian background (electrons per pulse);
    ``energy_noise``: relative Gaussian width of the pulse energy (the rate scales as (1 + eps)^k);
    ``yield_saturation``: lambda = c u^k / (1 + c u^k / lambda_s), the yield compressing above lambda_s electrons;
    ``multi_hit``: each of N arriving electrons is counted with probability 1/(1 + (N - 1)/N_d) (detector pile-up);
    ``detector``: a counting POVM (``povm.from_electron_counter``) applied to the arriving-number distribution, in place
    of the inline ``multi_hit`` model (the same numbers for the same N_d).
    The scale c of the rate is set so that the detected mean equals ``mean_electrons``."""
    from scipy.optimize import brentq
    u, w = _intensity_quadrature(n_modes, n_quad)
    k = float(order)
    uk = u**k
    m = float(mean_electrons)
    if float(energy_noise) > 0:
        x = np.linspace(-4, 4, 33)
        wx = np.exp(-x**2 / 2)
        wx /= wx.sum()
        e = np.clip(1 + float(energy_noise) * x, 1e-3, None)
        uk = (uk[None, :] * e[:, None] ** k).ravel()
        w = (wx[:, None] * w[None, :]).ravel()
    ms = m - float(background)
    if ms <= 0:
        raise ValueError("the background exceeds the mean")
    if detector is not None:
        n = np.arange(0, int(detector.outcomes.size))

        def detected(mt):
            lam = mt * uk / np.sum(w * uk)
            # the arriving-number tail beyond the detector's n_max is lumped into its top bin (pile-up detection is
            # saturated there, so its counts are bounded); refuse when that tail is not negligible
            Pf = _mixed_poisson_pmf(lam, w, n[-1])
            missing = float(Pf[n[-1] + 1:].sum())
            if missing > 1e-6:
                raise ValueError(f"{missing:.1e} of the arriving-number distribution lies beyond the detector's n_max = "
                                 f"{n[-1]}; build the detector with a larger n_max")
            P = Pf[: n[-1] + 1].copy()
            P[-1] += missing
            q = np.asarray(detector.probability(P), float)
            m1 = float(np.sum(q * n))
            return m1, float(np.sum(q * n**2)) - m1**2
        hi = 2 * ms
        while detected(hi)[0] < ms and hi < 1e3:
            hi *= 2
        mt = brentq(lambda z: detected(z)[0] - ms, ms * 0.999, hi, xtol=1e-7)
        m1, v = detected(mt)
    elif multi_hit is not None:
        def detected(mt):
            lam = mt * uk / np.sum(w * uk)
            P = _mixed_poisson_pmf(lam, w, 400)          # the full arriving-number distribution (no truncation)
            n = np.arange(P.size)
            eta = 1.0 / (1.0 + np.maximum(n - 1, 0) / float(multi_hit))
            m1 = float(np.sum(P * n * eta))
            m2 = float(np.sum(P * (n * eta * (1 - eta) + (n * eta) ** 2)))
            return m1, m2 - m1**2
        hi = 2 * ms
        while detected(hi)[0] < ms and hi < 1e3:
            hi *= 2
        mt = brentq(lambda z: detected(z)[0] - ms, ms * 0.999, hi, xtol=1e-7)
        m1, v = detected(mt)
    elif yield_saturation is not None:
        ls = float(yield_saturation)
        if ls <= ms:
            raise ValueError("the saturation yield must exceed the mean")

        def mean_for(lc):
            return float(np.sum(w * np.exp(lc) * uk / (1 + np.exp(lc) * uk / ls)))
        lc = brentq(lambda z: mean_for(z) - ms, -80.0, 60.0)
        lam = np.exp(lc) * uk / (1 + np.exp(lc) * uk / ls)
        m1 = float(np.sum(w * lam))
        v = m1 + float(np.sum(w * lam**2)) - m1**2
    else:
        lam = ms * uk / np.sum(w * uk)
        m1 = ms
        v = ms + float(np.sum(w * lam**2)) - ms**2
    return float((v + float(background)) / (m1 + float(background)))


def fit_fano_extension(means, fano, fano_errors, order: float, extension: str = "none", energy_noise: float = 0.0) -> dict:
    """Fit the mode number M (and the parameter of one extension) to measured Fano factors: ``extension`` is
    "none", "background", "energy_noise" (width free), "yield_saturation" or "multi_hit".  ``energy_noise`` fixes the
    energy noise for the other models.  Returns M, the extension parameter, chi2, dof, the p value, the predictions
    and the pulls."""
    from scipy.optimize import minimize
    from scipy.stats import chi2 as chi2_dist
    mu = np.asarray(means, float)
    f = np.asarray(fano, float)
    e = np.asarray(fano_errors, float)

    def model(p):
        M = float(np.exp(p[0]))
        kw = {"energy_noise": energy_noise}
        if extension == "background":
            kw["background"] = float(min(abs(p[1]), 0.95 * mu.min()))
        elif extension == "energy_noise":
            kw["energy_noise"] = float(abs(p[1]))
        elif extension == "yield_saturation":
            kw["yield_saturation"] = float(np.exp(p[1]))
        elif extension == "multi_hit":
            kw["multi_hit"] = float(np.exp(p[1]))
        try:
            return np.array([fano_factor_model(m, M, order, **kw) for m in mu])
        except (ValueError, RuntimeError):
            return None

    def chi2(p):
        pr = model(p)
        return 1e9 if pr is None else float(np.sum(((pr - f) / e) ** 2))
    starts = {"none": [[np.log(10.0)]], "background": [[np.log(10.0), 0.01]], "energy_noise": [[np.log(10.0), 0.02]],
              "yield_saturation": [[np.log(8.0), np.log(150.0)], [np.log(5.0), np.log(30.0)]],
              "multi_hit": [[np.log(8.0), np.log(150.0)]]}[extension]
    best = None
    for st in starts:
        if len(st) == 1:
            from scipy.optimize import minimize_scalar
            r = minimize_scalar(lambda z: chi2([z]), bounds=(np.log(0.3), np.log(300.0)), method="bounded")
            x = np.array([r.x])
            val = float(r.fun)
        else:
            r = minimize(chi2, st, method="Nelder-Mead", options={"xatol": 1e-4, "fatol": 1e-5, "maxiter": 800})
            x, val = r.x, float(r.fun)
        if best is None or val < best[1]:
            best = (x, val)
    x, val = best
    pred = model(x)
    dof = int(len(mu) - len(x))
    par = {"background": abs(x[1]) if len(x) > 1 else None, "energy_noise": abs(x[1]) if len(x) > 1 else None,
           "yield_saturation": float(np.exp(x[1])) if len(x) > 1 else None, "multi_hit": float(np.exp(x[1])) if len(x) > 1 else None,
           "none": None}[extension]
    return {"extension": extension, "n_modes": float(np.exp(x[0])), "parameter": par, "chi2": val, "dof": dof,
            "p_value": float(chi2_dist.sf(val, dof)), "predicted_fano": pred, "pulls": (f - pred) / e}


def tail_probability_model(mean_electrons: float, n_modes: float, order: float, threshold: int, *,
                           yield_saturation: float | None = None, n_quad: int = 400) -> float:
    """P(N >= threshold) of the gamma-mixed Poisson electron number, optionally with the yield saturation of
    :func:`fano_factor_model` (the rate scaled to the measured mean)."""
    from scipy.optimize import brentq
    from scipy.stats import poisson
    u, w = _intensity_quadrature(n_modes, n_quad)
    uk = u ** float(order)
    m = float(mean_electrons)
    if yield_saturation is None:
        lam = m * uk / np.sum(w * uk)
    else:
        ls = float(yield_saturation)
        lc = brentq(lambda z: float(np.sum(w * np.exp(z) * uk / (1 + np.exp(z) * uk / ls))) - m, -80.0, 60.0)
        lam = np.exp(lc) * uk / (1 + np.exp(lc) * uk / ls)
    return float(np.sum(w * poisson.sf(int(threshold) - 1, lam)))


__all__ = ["fano_factor_model", "fit_fano_extension", "fit_mode_number", "fit_nonlinearity", "fluctuation_excess",
           "gamma_mixed_poisson", "tail_probability_model"]
