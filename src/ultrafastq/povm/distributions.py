# SPDX-License-Identifier: MIT
"""Channels that act on photon-number distributions (the objects click detectors consume)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


def thin(pn: np.ndarray, eta: float) -> np.ndarray:
    """Binomial thinning of a photon-number distribution."""
    pn = np.asarray(pn, dtype=float)
    n_max = pn.size - 1
    out = np.zeros_like(pn)
    for n in range(n_max + 1):
        if pn[n] == 0.0:
            continue
        k = np.arange(n + 1)
        from scipy.special import comb
        out[: n + 1] += pn[n] * comb(n, k) * eta ** k * (1 - eta) ** (n - k)
    return out


def convolve_truncated(a: np.ndarray, b: np.ndarray, n_max: int) -> np.ndarray:
    return np.convolve(a, b)[: n_max + 1]


@dataclass(frozen=True)
class EfficiencyChannel:
    """Loss on a photon-number distribution (per bin when given a sequence)."""

    eta: float
    name: str = "efficiency"
    modes: Optional[tuple] = None

    def on(self, pn):
        if isinstance(pn, (list, tuple)):
            return [thin(p, self.eta) for p in pn]
        return thin(pn, self.eta)


@dataclass(frozen=True)
class JitterChannel:
    """Timing jitter as photon redistribution between bins, before any thresholding.

    Each photon of bin i lands in bin j with probability ``mixing[i, j]``; for
    independent bins the jittered distribution of bin j is the convolution over
    i of the binomially thinned distributions of the bins.  Exact for
    independent-bin arrivals, and the correct order: jitter moves photons, not
    click decisions.
    """

    mixing: np.ndarray
    name: str = "jitter"
    modes: Optional[tuple] = None

    def on(self, pn_bins: Sequence[np.ndarray]):
        M = np.asarray(self.mixing, dtype=float)
        n_bins = len(pn_bins)
        n_max = max(len(p) for p in pn_bins) - 1
        out = []
        for j in range(n_bins):
            acc = np.zeros(n_max + 1)
            acc[0] = 1.0
            for i in range(n_bins):
                if M[i, j] <= 0.0:
                    continue
                acc = convolve_truncated(acc, thin(pn_bins[i], float(M[i, j])), n_max)
            out.append(acc / acc.sum())
        return out


__all__ = ["thin", "convolve_truncated", "EfficiencyChannel", "JitterChannel"]
