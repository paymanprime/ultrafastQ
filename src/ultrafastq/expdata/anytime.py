# SPDX-License-Identifier: MIT
"""Anytime-valid inference: test martingales (e-processes) whose validity survives optional stopping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.stats import norm

from .pvalues import PValue


@dataclass(frozen=True)
class AnytimeResult:
    e_values: np.ndarray             # the running e-process
    reject: bool
    stopping_index: Optional[int]
    p_value: PValue
    alpha: float


def _log_one_sided_mixture(S, n, tau2: float):
    """Logarithm of ``∫₀^∞ exp(δS − nδ²/2) π(δ) dδ`` for the half-normal prior ``π(δ) = 2 N(δ; 0, τ²)`` on δ > 0:
    ``log 2 − ½ log(1 + nτ²) + u²/2 + log Φ(u)`` with ``u = τS/√(1 + nτ²)``."""
    u = np.sqrt(tau2) * np.asarray(S, float) / np.sqrt(1.0 + n * tau2)
    return np.log(2.0) - 0.5 * np.log1p(n * tau2) + 0.5 * u**2 + norm.logcdf(u)


def e_process(observations: np.ndarray, mu0: float, sigma: float, *, betting: str = "mixture",
              mixture_scale: float = 1.0) -> np.ndarray:
    """Running e-process for H0: mean ≤ mu0 of Gaussian observations with known sigma.

    With ``z_i = (x_i − mu0)/sigma`` and ``S_n = Σ z_i``, the likelihood ratio of a shift δ (in units of sigma)
    against the boundary of the null is ``exp(δ S_n − nδ²/2)``.  For δ > 0 its expectation is at most 1 at every mean
    of the null, so each such bet, and any mixture of them, is a non-negative supermartingale under H0 with
    E ≤ 1, and P(sup E ≥ 1/α) ≤ α (Ville).

    ``betting="mixture"`` integrates the likelihood ratio over a half-normal prior of scale ``mixture_scale`` on
    positive shifts, in closed form ``2 (1 + nτ²)^(−1/2) exp(u²/2) Φ(u)`` with ``u = τ S_n/√(1 + nτ²)``;
    ``"fixed"`` bets on a shift of one sigma, ``exp(S_n − n/2)``.  Both are one-sided: a mean below mu0 drives them
    to zero.
    """
    x = np.asarray(observations, float)
    z = (x - mu0) / sigma
    n = np.arange(1, x.size + 1)
    S = np.cumsum(z)
    if betting == "fixed":
        return np.exp(S - 0.5 * n)
    if betting == "mixture":
        with np.errstate(over="ignore"):
            return np.exp(_log_one_sided_mixture(S, n, float(mixture_scale) ** 2))
    raise ValueError("betting must be 'mixture' or 'fixed'")


def anytime_test(observations: np.ndarray, mu0: float, sigma: float, alpha: float = 0.05, **kw) -> AnytimeResult:
    """Reject H0: mean ≤ mu0 the first time the e-process exceeds 1/α; the p-value 1/sup(E) is valid at any stopping
    time."""
    E = e_process(observations, mu0, sigma, **kw)
    crossed = np.nonzero(E >= 1.0 / alpha)[0]
    idx = int(crossed[0]) if crossed.size else None
    p = PValue(float(min(1.0, 1.0 / np.max(E))), "anytime_valid", "Ville's inequality on a test supermartingale", int(E.size))
    return AnytimeResult(E, idx is not None, idx, p, float(alpha))


def fixed_sample_test(observations: np.ndarray, mu0: float, sigma: float, alpha: float = 0.05) -> dict:
    """The one-sided z-test at the *planned* sample size: valid only if the size was fixed in advance."""
    x = np.asarray(observations, float)
    z = (x.mean() - mu0) / (sigma / np.sqrt(x.size))
    p = float(norm.sf(z))
    return {"z": float(z), "p_value": PValue(p, "iid_asymptotic", "one-sided z-test, fixed n", int(x.size)), "reject": p < alpha}


def optional_stopping_report(mu0: float, sigma: float, n_max: int, alpha: float, n_runs: int, rng: np.random.Generator,
                             *, look_every: int = 1) -> dict:
    """Empirical size of the fixed-n z-test used with 'stop when significant' against the anytime-valid test."""
    naive_rej = any_rej = 0
    for _ in range(int(n_runs)):
        x = rng.normal(mu0, sigma, size=int(n_max))
        naive = False
        for n in range(look_every, n_max + 1, look_every):
            if fixed_sample_test(x[:n], mu0, sigma, alpha)["reject"]:
                naive = True
                break
        naive_rej += naive
        any_rej += anytime_test(x, mu0, sigma, alpha).reject
    return {"alpha": alpha, "naive_size_under_optional_stopping": naive_rej / n_runs,
            "anytime_size_under_optional_stopping": any_rej / n_runs, "n_runs": int(n_runs), "n_max": int(n_max)}


def sequential_budget(effect_size: float, alpha: float, power: float = 0.9, *, mixture_scale: float = 1.0) -> dict:
    """Expected sample size for the mixture e-process to reject at a true standardized shift ``effect_size``:
    the first n at which its logarithm (see :func:`e_process`) reaches log(1/α) with S ≈ n·effect, found numerically."""
    target = np.log(1.0 / alpha)
    tau2 = mixture_scale**2
    for n in range(1, 10**6):
        if _log_one_sided_mixture(n * effect_size, n, tau2) >= target:
            fixed = int(np.ceil(((norm.isf(alpha) + norm.isf(1 - power)) / effect_size) ** 2))
            return {"expected_samples_anytime": n, "fixed_n_for_power": fixed, "price_of_anytime_validity": n / max(fixed, 1)}
    return {"expected_samples_anytime": None, "fixed_n_for_power": None, "price_of_anytime_validity": float("nan")}


__all__ = ["AnytimeResult", "e_process", "anytime_test", "fixed_sample_test", "optional_stopping_report", "sequential_budget"]
