# SPDX-License-Identifier: MIT
"""Counting detectors as POVMs on number distributions.

``from_electron_counter`` maps a distribution P(N) of arriving electrons (or photons), N = 0..n_max, to the distribution
of reported counts, in the order the physics sets:

1. binomial efficiency eta (a pre-channel, ``EfficiencyChannel``);
2. pile-up: each of the N remaining particles is counted with probability eta_N = 1 / (1 + (N - 1)/N_d), so the count
   is Binomial(N, eta_N).  This is the multi-hit model of ``expdata.electron_statistics`` (the detected mean saturates
   near N_d for large N); it has the form of a non-paralyzable dead time with N_d = T / tau_dead for particles spread
   over a window T;
3. dark counts: an independent Poisson count of mean ``dark_mean`` added (a convolution).

The kernel is exact (a transition matrix and a convolution); the moments of the result follow from ``count_moments``.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .base import POVM, OutcomeSpec
from .distributions import EfficiencyChannel

__all__ = ["multi_hit_matrix", "count_moments", "from_electron_counter", "excess_kurtosis_of"]


def multi_hit_matrix(n_max: int, multi_hit: Optional[float]) -> np.ndarray:
    """T[D, N] = P(D counted | N arriving) = Binomial(N, eta_N) with eta_N = 1/(1 + (N - 1)/N_d); the identity when
    ``multi_hit`` is None."""
    from scipy.stats import binom
    n = np.arange(int(n_max) + 1)
    if multi_hit is None:
        return np.eye(n.size)
    eta = 1.0 / (1.0 + np.maximum(n - 1, 0) / float(multi_hit))
    return binom.pmf(n[:, None], n[None, :], eta[None, :])


def count_moments(p: Sequence[float], values: Optional[Sequence[float]] = None) -> dict:
    """Mean, variance, Fano factor, excess kurtosis and total probability of a count distribution (``values`` default
    to 0, 1, 2, ...)."""
    p = np.asarray(p, float)
    x = np.arange(p.size, dtype=float) if values is None else np.asarray(values, float)
    tot = float(p.sum())
    m = float(np.sum(p * x) / tot)
    c2 = float(np.sum(p * (x - m) ** 2) / tot)
    c4 = float(np.sum(p * (x - m) ** 4) / tot)
    return {"mean": m, "variance": c2, "fano": c2 / m if m > 0 else float("nan"),
            "excess_kurtosis": c4 / c2**2 - 3.0 if c2 > 0 else float("nan"), "total_probability": tot}


def from_electron_counter(n_max: int = 400, *, efficiency: float = 1.0, multi_hit: Optional[float] = None,
                          dark_mean: float = 0.0, modes: Optional[tuple] = None) -> POVM:
    """Electron (or photon) counter: efficiency, pile-up with constant N_d (``multi_hit``) and Poisson dark counts; see
    the module docstring.  The kernel takes P(N) for N = 0..n_max (shorter inputs are padded) and returns P(D) for
    D = 0..n_max; the probability that dark counts carry beyond n_max is dropped and reported by ``count_moments`` as a
    total below one."""
    from scipy.stats import poisson
    n_max = int(n_max)
    T = multi_hit_matrix(n_max, multi_hit)
    dark = poisson.pmf(np.arange(n_max + 1), float(dark_mean)) if dark_mean > 0 else None

    def kernel(pn):
        p = np.asarray(pn, float)
        p = p[: n_max + 1] if p.size > n_max + 1 else np.pad(p, (0, n_max + 1 - p.size))
        q = T @ p
        if dark is not None:
            q = np.convolve(q, dark)[: n_max + 1]
        return q

    pre = (EfficiencyChannel(float(efficiency)),) if efficiency < 1.0 else ()
    return POVM("electron counter", OutcomeSpec("discrete", size=n_max + 1), kernel, pre=pre, modes=modes,
                meta={"efficiency": float(efficiency), "multi_hit": None if multi_hit is None else float(multi_hit),
                      "dark_mean": float(dark_mean), "n_max": n_max})


def excess_kurtosis_of(povm: POVM, state_or_distribution) -> float:
    """Excess kurtosis of a POVM's outcome distribution for the given input (discrete outcomes 0, 1, ...; continuous
    outcomes on their grid)."""
    p = np.asarray(povm.probability(state_or_distribution), float)
    grid = getattr(povm.outcomes, "grid", None)
    return float(count_moments(p, grid if grid is not None else None)["excess_kurtosis"])
