# SPDX-License-Identifier: MIT
"""Coincidence extraction: frame-based (integrating sensors) and event-based (time stamps), accidentals and CAR."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CorrelationResult:
    g2: float
    g2_error: float
    coincidences: float
    accidentals: float
    car: float
    method: str


def accidentals(rate_a: float, rate_b: float, window: float) -> float:
    """Accidental coincidence rate of two independent Poisson streams in a window."""
    return float(rate_a) * float(rate_b) * float(window)


def car(coincidences: float, accidental: float) -> dict:
    c, a = float(coincidences), float(accidental)
    val = c / a if a > 0 else float("inf")
    err = val * np.sqrt(1.0 / max(c, 1.0) + 1.0 / max(a, 1.0)) if a > 0 else float("nan")
    return {"car": val, "error": float(err)}


@dataclass(frozen=True)
class FrameBased:
    """g⁽²⁾ from frame counts: g₂ = ⟨n_a n_b⟩/(⟨n_a⟩⟨n_b⟩) over frames; accidentals are the product of the means."""

    frame_time: float

    def correlations(self, counts_a: np.ndarray, counts_b: np.ndarray) -> CorrelationResult:
        a, b = np.asarray(counts_a, float), np.asarray(counts_b, float)
        n = a.size
        ma, mb = a.mean(), b.mean()
        g2 = float(np.mean(a * b) / (ma * mb)) if ma * mb > 0 else float("nan")
        prod = a * b
        err = float(np.std(prod, ddof=1) / np.sqrt(n) / (ma * mb)) if n > 1 and ma * mb > 0 else float("nan")
        coinc = float(prod.sum())
        acc = float(ma * mb * n)
        return CorrelationResult(g2, err, coinc, acc, car(coinc, acc)["car"], "frame")


@dataclass(frozen=True)
class EventBased:
    """g⁽²⁾ from time stamps: coincidences within ±window over the accidentals R_a R_b · 2·window · T."""

    time_resolution: float
    window: float

    def correlations(self, times_a: np.ndarray, times_b: np.ndarray, duration: float) -> CorrelationResult:
        ta, tb = np.sort(np.asarray(times_a, float)), np.sort(np.asarray(times_b, float))
        lo = np.searchsorted(tb, ta - self.window, side="left")
        hi = np.searchsorted(tb, ta + self.window, side="right")
        coinc = float(np.sum(hi - lo))
        ra, rb = ta.size / duration, tb.size / duration
        acc = accidentals(ra, rb, 2.0 * self.window) * duration
        g2 = coinc / acc if acc > 0 else float("nan")
        err = g2 * np.sqrt(1.0 / max(coinc, 1.0) + 1.0 / max(acc, 1.0)) if acc > 0 else float("nan")
        return CorrelationResult(float(g2), float(err), coinc, float(acc), car(coinc, acc)["car"], "event")


def simulate_pair_source(rate_pairs: float, rate_background: float, duration: float, efficiency: float,
                         rng: np.random.Generator, *, jitter: float = 0.0) -> tuple:
    """Time stamps of a correlated pair source (each pair detected with ``efficiency`` per arm) plus background."""
    n_pairs = rng.poisson(rate_pairs * duration)
    t = np.sort(rng.uniform(0.0, duration, n_pairs))
    keep_a = rng.random(n_pairs) < efficiency
    keep_b = rng.random(n_pairs) < efficiency
    ta = np.concatenate([t[keep_a] + jitter * rng.normal(size=keep_a.sum()), rng.uniform(0, duration, rng.poisson(rate_background * duration))])
    tb = np.concatenate([t[keep_b] + jitter * rng.normal(size=keep_b.sum()), rng.uniform(0, duration, rng.poisson(rate_background * duration))])
    return np.sort(ta), np.sort(tb)


def frames_from_events(times: np.ndarray, duration: float, frame_time: float) -> np.ndarray:
    n_frames = int(np.floor(duration / frame_time))
    return np.bincount(np.minimum((np.asarray(times) / frame_time).astype(int), n_frames - 1), minlength=n_frames).astype(float)


def multiplexed_click_moments(pn: np.ndarray, n_detectors: int, efficiency: float = 1.0, max_order: int = 4) -> dict:
    """g^(n)(0) from a time-multiplexed click detector (Avenhaus 2010): the click-number distribution of N equal bins
    is computed from the photon statistics, and the factorial moments of the *incident* number are recovered from the
    click factorial moments through the multiplexing correction ⟨c^(k)⟩ = N^(k) [1 − (1 − η/N)^n]-type sums, evaluated
    exactly on the photon-number grid; the result is g^(k) for k ≤ max_order together with the raw click moments."""
    from scipy.special import comb
    p = np.asarray(pn, float)
    p = p / p.sum()
    n = np.arange(p.size)
    N = int(n_detectors)
    eta = float(efficiency)
    # click distribution: each of the N bins clicks unless it receives no photon; photons go to bins uniformly
    p_click_bin = 1.0 - (1.0 - eta / N) ** n                     # for n photons, probability a given bin clicks
    click_dist = np.zeros(N + 1)
    for c in range(N + 1):
        # exact inclusion-exclusion: P(a specific set of c bins clicks and the other N - c do not | n photons)
        #   = Σ_j (-1)^j C(c, j) P(no click in N - c + j specific bins) = Σ_j (-1)^j C(c, j) (1 - (N - c + j) η / N)^n
        pc = np.zeros(p.size)
        for j in range(c + 1):
            pc += (-1) ** j * comb(c, j) * (1.0 - (N - c + j) * eta / N) ** n
        click_dist[c] = comb(N, c) * float(p @ pc)
    c = np.arange(N + 1)
    out = {"click_distribution": click_dist, "mean_clicks": float(click_dist @ c), "bin_click_probability": p_click_bin}
    mean_n = float(p @ n)
    for k in range(2, int(max_order) + 1):
        fact_n = float(p @ np.prod([n - i for i in range(k)], axis=0))
        out[f"g{k}"] = fact_n / mean_n**k if mean_n > 0 else float("nan")
        fact_c = float(click_dist @ np.prod([c - i for i in range(k)], axis=0))
        # click factorial moments underestimate photon ones by the multiplexing factor N^(k)/N^k at low flux
        out[f"g{k}_from_clicks_low_flux"] = fact_c / max(out["mean_clicks"] ** k, 1e-300) / (np.prod([N - i for i in range(k)]) / N**k)
    return out


__all__ = ["CorrelationResult", "accidentals", "car", "FrameBased", "EventBased", "simulate_pair_source", "frames_from_events",
           "multiplexed_click_moments"]
