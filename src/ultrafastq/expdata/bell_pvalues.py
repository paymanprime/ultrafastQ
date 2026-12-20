# SPDX-License-Identifier: MIT
"""p-values for Bell tests without the i.i.d. assumption (Elkouss & Wehner, '(Nearly) optimal P values for all Bell
inequalities', npj Quantum Inf. 2, 16026 (2016)).

A Bell inequality can be written as a game that a local model wins with probability at most p_L per round (3/4 for
CHSH) and quantum mechanics with probability up to p_Q (cos²π/8 ≈ 0.854 for CHSH).  Standard analyses turn the
observed score into a number of standard deviations, which presumes independent, identically distributed rounds.  A
local model with memory can adapt each round to the previous ones; the reference shows that even then the number of
wins in n rounds is dominated by a binomial of parameter p_L, so

    p = P(W ≥ w) ≤ Σ_{k≥w} C(n, k) p_Lᵏ (1 − p_L)^{n−k},

and that this bound is essentially the best possible for every Bell inequality.  This module gives that p-value, the
Gaussian one it replaces, the number of rounds a target p-value needs at a given violation, and a simulated
memory-exploiting local model against which the bound can be tested."""

from __future__ import annotations

import numpy as np

CHSH_LOCAL = 0.75
CHSH_QUANTUM = float(np.cos(np.pi / 8) ** 2)


def binomial_pvalue(wins: int, rounds: int, local_win: float = CHSH_LOCAL) -> float:
    """The memory-robust p-value: the upper tail of Binomial(n, p_L) at the observed number of wins."""
    from scipy.stats import binom
    return float(binom.sf(int(wins) - 1, int(rounds), float(local_win)))


def gaussian_pvalue(wins: int, rounds: int, local_win: float = CHSH_LOCAL) -> float:
    """The i.i.d. Gaussian p-value from the observed win fraction and its standard error."""
    from scipy.stats import norm
    n = int(rounds)
    f = int(wins) / n
    sigma = np.sqrt(max(f * (1 - f), 1e-300) / n)
    return float(norm.sf((f - float(local_win)) / sigma))


def rounds_for_pvalue(target: float, win_probability: float = CHSH_QUANTUM, local_win: float = CHSH_LOCAL) -> int:
    """Rounds needed so that the expected number of wins gives a binomial p-value below the target."""
    lo, hi = 1, 2
    while binomial_pvalue(int(np.ceil(hi * win_probability)), hi, local_win) > target:
        hi *= 2
        if hi > 10**9:
            return -1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if binomial_pvalue(int(np.ceil(mid * win_probability)), mid, local_win) > target:
            lo = mid
        else:
            hi = mid
    return int(hi)


def memory_local_model(rounds: int, *, local_win: float = CHSH_LOCAL, n_trials: int = 20000, seed: int = 0,
                       strategy: str = "adaptive") -> np.ndarray:
    """Win counts of a local model with memory.  In each round it can win with probability at most p_L; the adaptive
    strategy plays the best local deterministic strategy when behind and randomizes when ahead, correlating rounds
    as a memory attack would.  Returns the distribution of total wins over many experiments."""
    rng = np.random.default_rng(int(seed))
    n = int(rounds)
    wins = np.zeros(int(n_trials), int)
    for k in range(n):
        if strategy == "adaptive":
            behind = wins < local_win * k
            p = np.where(behind, local_win, local_win * 0.9)
        else:
            p = np.full(int(n_trials), local_win)
        wins += (rng.random(int(n_trials)) < p).astype(int)
    return wins


def empirical_tail(wins: np.ndarray, threshold: int) -> float:
    """Fraction of simulated experiments with at least the threshold number of wins."""
    return float(np.mean(np.asarray(wins) >= int(threshold)))


__all__ = ["CHSH_LOCAL", "CHSH_QUANTUM", "binomial_pvalue", "empirical_tail", "gaussian_pvalue",
           "memory_local_model", "rounds_for_pvalue"]
