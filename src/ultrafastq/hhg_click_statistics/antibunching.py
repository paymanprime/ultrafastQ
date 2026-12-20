# SPDX-License-Identifier: MIT
"""Photon anti-bunching and the unheralded sub-Poissonian regime.

Bunching of harmonic light is reproduced by a classical ensemble of field
amplitudes: it says that the driver fluctuated, not that the light is
non-classical.  Anti-bunching is different.  A photon-number distribution
with ``g⁽²⁾(0) < 1`` or a negative Mandel factor has no positive
Glauber–Sudarshan representation, so no ensemble of classical fields can
produce it, and it is the signature that separates a genuinely quantum
harmonic mode from a driver-statistics artefact.  A single emitter can
radiate anti-bunched harmonics; many emitters cannot, because the
coherence law dilutes every intensity correlation as

    g⁽²⁾(N) − 1 = [g⁽²⁾(1) − 1] / N ,

so the anti-bunching depth ``1 − g⁽²⁾(N)`` falls as 1/N while the noise on
a measured ``g⁽²⁾`` falls only as 1/√M in the number of shots.  The number
of shots needed to certify the effect therefore grows as ``N²``, which is
the practical statement this module exists to make (Stammer, Rivera-Dean,
Lewenstein, arXiv:2606.17620; single-emitter anti-bunching and intermodal
correlations: Gombkötő, Földi, Varró, Phys. Rev. A 104, 033703 (2021)).

Anti-bunching does not by itself require a non-Gaussian state: an
amplitude-squeezed beam is already sub-Poissonian.  What ``g⁽²⁾ < 1``
rules out is any ensemble of classical fields, which is the claim that
separates a quantum harmonic mode from driver statistics.

Two facts about detection are built in because they are easy to get
wrong: ``g⁽²⁾`` is invariant under loss, while the Mandel factor is not
(``Q → ηQ``).  A witness quoted in ``Q`` therefore weakens with detection
efficiency and one quoted in ``g⁽²⁾`` does not.
"""

from __future__ import annotations

import dataclasses
from typing import Optional, Sequence

import numpy as np

from .clicks import binomial_thinning, photon_statistics


def _moments_from_pn(pn: np.ndarray) -> dict:
    p = np.asarray(pn, float)
    p = p / p.sum()
    n = np.arange(len(p))
    m = {k: float(np.sum(p * n**k)) for k in (1, 2, 3, 4)}
    return m


def _thinned_moments(m: dict, eta: float) -> dict:
    """Raw moments ``<n^k>``, k = 1..4, behind a loss of transmission ``eta``.  Loss multiplies the factorial moments
    ``F_k = <n(n−1)...(n−k+1)>`` by ``eta^k``, so the raw moments go to factorial moments (``F₂ = m₂ − m₁``,
    ``F₃ = m₃ − 3m₂ + 2m₁``, ``F₄ = m₄ − 6m₃ + 11m₂ − 6m₁``), are scaled, and come back (``m₂ = F₂ + F₁``,
    ``m₃ = F₃ + 3F₂ + F₁``, ``m₄ = F₄ + 6F₃ + 7F₂ + F₁``)."""
    if not 0.0 < eta <= 1.0:
        raise ValueError("the efficiency must lie in (0, 1]")
    F = {1: m[1], 2: m[2] - m[1], 3: m[3] - 3.0 * m[2] + 2.0 * m[1], 4: m[4] - 6.0 * m[3] + 11.0 * m[2] - 6.0 * m[1]}
    F = {k: F[k] * eta**k for k in F}
    return {1: F[1], 2: F[2] + F[1], 3: F[3] + 3.0 * F[2] + F[1], 4: F[4] + 6.0 * F[3] + 7.0 * F[2] + F[1]}


def _g2_single_shot_variance(m: dict) -> float:
    """Single-shot variance of the estimator ``<n(n−1)>/<n>²`` by the delta method, from the raw moments
    ``m[1] ... m[4]`` of the detected photon number (``M`` shots give the variance divided by ``M``)."""
    A = m[2] - m[1]
    varA = (m[4] - 2 * m[3] + m[2]) - A**2
    varN = m[2] - m[1] ** 2
    covAN = (m[3] - m[2]) - A * m[1]
    return float(max((varA / m[1] ** 4) + (4 * A**2 * varN / m[1] ** 6) - (4 * A * covAN / m[1] ** 5), 0.0))


def _lowest_order_moments(g2: float, mu: float) -> dict:
    """Raw moments of the lowest-order photon-number model with mean ``mu`` and ``g⁽²⁾ = g2``: no three-photon events
    (factorial moments ``F₁ = mu``, ``F₂ = g2 mu²``, ``F₃ = F₄ = 0``), so ``P(2) = g2 mu²/2``,
    ``P(1) = mu − g2 mu²`` and ``P(0) = 1 − mu + g2 mu²/2``; refuses where a probability would be negative."""
    F2 = float(g2) * mu**2
    if mu - F2 < -1e-12 or 1.0 - mu + 0.5 * F2 < -1e-12:
        raise ValueError(f"the lowest-order photon-number model (no three-photon events) needs g2 mu <= 1 and "
                         f"mu - g2 mu^2/2 <= 1 (here g2 = {g2:g}, mu = {mu:g}); give the distribution (pn) or its "
                         "moments")
    return {1: mu, 2: F2 + mu, 3: 3.0 * F2 + mu, 4: 7.0 * F2 + mu}


def antibunching_witness(pn: Optional[np.ndarray] = None, moments: Optional[dict] = None,
                         shots: int = 10000, eta: float = 1.0, confidence: float = 0.95) -> dict:
    """Anti-bunching witness from a photon-number distribution or its first
    four moments.

    ``pn`` is the photon-number distribution and ``moments`` the raw moments ``{k: <n^k>}``, k = 1..4, both before
    the detector; a detection efficiency ``eta`` below one thins the distribution binomially, or scales the factorial
    moments by ``eta^k`` (the two routes are the same channel).

    Returns ``g2``, the Mandel factor, the depth ``1 − g⁽²⁾``, the standard
    error of ``g⁽²⁾`` for ``shots`` repetitions by the delta method, and
    ``classical_bound_violated`` — the claim that no positive
    Glauber–Sudarshan representation exists, at the stated confidence
    (its two-sided quantile, 1.96 at 95 %: the library's conservative
    convention for these one-sided claims, which it certifies at 97.5 %)."""
    if pn is not None:
        p = binomial_thinning(np.asarray(pn, float), float(eta)) if eta < 1.0 else np.asarray(pn, float)
        st = photon_statistics(p)
        m = _moments_from_pn(p)
        g2, Q, nbar = float(st["g2"]), float(st["mandel_q"]), float(st["mean_n"])
    elif moments is not None:
        m = {int(k): float(v) for k, v in moments.items()}
        if float(eta) != 1.0:
            m = _thinned_moments(m, float(eta))
        nbar = m[1]
        g2 = float((m[2] - m[1]) / m[1] ** 2)
        Q = float((m[2] - m[1] ** 2) / m[1] - 1.0)
    else:
        raise ValueError("give either pn or moments")
    # delta method for g2 = <n(n-1)>/<n>^2 over `shots` independent repetitions
    se = float(np.sqrt(_g2_single_shot_variance(m) / max(int(shots), 1)))
    z = {0.68: 1.0, 0.90: 1.645, 0.95: 1.96, 0.99: 2.576}.get(round(float(confidence), 2), 1.96)
    return {"g2": g2, "mandel_q": Q, "mean": nbar, "depth": float(1.0 - g2), "g2_stderr": se,
            "significance": float((1.0 - g2) / se) if se > 0 else float("inf"),
            "antibunched": bool(g2 < 1.0), "sub_poissonian": bool(Q < 0.0),
            "classical_bound_violated": bool(g2 < 1.0 and (1.0 - g2) > z * se),
            "shots": int(shots), "eta": float(eta), "confidence": float(confidence),
            "scope": ("g2 is invariant under detection loss while the Mandel factor scales with the efficiency; "
                      "the standard error is the delta method for independent shots, without excess technical noise")}


def emitter_number_crossover(g2_single: float, shots: int = 10000, mean_photons: float = 1.0,
                             eta: float = 1.0, confidence: float = 0.95) -> dict:
    """Largest emitter number at which single-emitter anti-bunching is still
    resolvable.

    The coherence law dilutes the depth as ``(1 − g⁽²⁾(1))/N`` while the
    standard error falls as ``1/√M``, so the certifiable emitter number is
    ``N* = (1 − g⁽²⁾(1)) √M / (z σ₁)`` with ``σ₁`` the single-shot standard
    deviation of ``g⁽²⁾``; equivalently the shots needed grow as ``N²``.

    Many emitters radiate nearly Poisson light, for which the delta method gives ``σ₁ = √2/μ`` exactly at a detected
    mean ``μ = mean_photons·eta`` (the two-photon events, which carry the information on ``g⁽²⁾``, scale as ``μ²``)."""
    d1 = 1.0 - float(g2_single)
    if d1 <= 0:
        raise ValueError("g2_single must be below one for the source to be anti-bunched")
    z = {0.68: 1.0, 0.90: 1.645, 0.95: 1.96, 0.99: 2.576}.get(round(float(confidence), 2), 1.96)
    sigma1 = float(np.sqrt(2.0) / max(mean_photons * float(eta), 1e-12))    # Poisson single-shot scale of the g2 estimator
    n_star = float(d1 * np.sqrt(max(int(shots), 1)) / (z * sigma1))
    return {"g2_single": float(g2_single), "depth_single": d1, "n_star": n_star,
            "certifiable": bool(n_star >= 1.0), "shots": int(shots), "sigma_single_shot": sigma1,
            "shots_scaling_exponent": 2.0, "eta": float(eta),
            "scope": "coherence-law dilution against the shot-noise-limited resolution of g2; the law applies to intensity correlations, not to squeezing"}


def diluted_g2(g2_single: float, n_emitters: Sequence[float]) -> dict:
    """Coherence-law dilution of an intensity correlation with the emitter
    number, ``g⁽²⁾(N) − 1 = [g⁽²⁾(1) − 1]/N``."""
    from ..theory.correlated_emitters import pairwise_intensity_statistics  # the one cumulant path (c = 0)
    N = np.asarray(n_emitters, float)
    g2 = pairwise_intensity_statistics(g2_single, N, 0.0)["g2"]
    return {"n_emitters": N, "g2": g2, "depth": 1.0 - g2,
            "shots_relative": (N / N[0]) ** 2,
            "scope": "the coherence law applies to photon statistics; squeezing of the same mode need not follow it"}


def shots_to_certify_antibunching(g2: Optional[float], mean_photons: float = 1.0, eta: float = 1.0,
                                  confidence: float = 0.95, typed: bool = True, *, pn: Optional[np.ndarray] = None,
                                  moments: Optional[dict] = None):
    """Shots needed to place ``g⁽²⁾`` below one at the stated confidence: the shots ``M`` for which the expected
    estimate lies ``z`` standard errors below one, ``M = (z σ₁ / (1 − g⁽²⁾))²``, with ``σ₁`` the single-shot standard
    deviation of the estimator ``<n(n−1)>/<n>²`` by the delta method (as :func:`antibunching_witness` computes it).

    ``σ₁`` needs the first four moments of the detected photon number: from ``pn`` (thinned by ``eta``) or ``moments``
    (detected), or by default from the lowest-order model with the stated ``g2`` and detected mean
    ``μ = mean_photons·eta`` and no three-photon events, ``σ₁² = 2g/μ² − 4g²/μ + 4g³ − g²`` (``g = g2``): exact for
    a source that emits at most two photons per shot, and the low-flux limit ``σ₁ → √(2 g2)/μ`` of any source.  The
    model needs ``g2 μ ≤ 1`` and ``μ − g2 μ²/2 ≤ 1``; outside, give ``pn`` or ``moments`` (``ValueError``).

    The budget is asymptotic: it needs many two-photon events, the events that carry the information.  The result
    gives their expected number at the budget, ``two_photon_events``, and ``normal_approximation`` is False below 10,
    where a run may hold none (and then gives ``g⁽²⁾ = 0`` with zero error); use an exact count test there.

"""
    if pn is not None or moments is not None:
        if pn is not None:
            p = binomial_thinning(np.asarray(pn, float), float(eta)) if eta < 1.0 else np.asarray(pn, float)
            m = _moments_from_pn(p)
        else:
            m = {int(k): float(v) for k, v in moments.items()}
        g2_d = float((m[2] - m[1]) / m[1] ** 2)
        if g2 is not None and abs(float(g2) - g2_d) > 1e-6:
            raise ValueError(f"g2 = {g2} does not match the distribution's g2 = {g2_d:.6f}; pass g2=None")
        g2, model = g2_d, "distribution" if pn is not None else "moments"
    else:
        if g2 is None:
            raise ValueError("give g2, or the distribution (pn) or its moments")
        m = _lowest_order_moments(float(g2), float(mean_photons) * float(eta))
        model = "lowest order (no three-photon events)"
    d = 1.0 - float(g2)
    if d <= 0:
        raise ValueError("g2 must be below one")
    z = {0.68: 1.0, 0.90: 1.645, 0.95: 1.96, 0.99: 2.576}.get(round(float(confidence), 2), 1.96)
    sigma1 = float(np.sqrt(_g2_single_shot_variance(m)))
    shots = float((z * sigma1 / d) ** 2)
    events = float(shots * 0.5 * (m[2] - m[1]))                 # P(2) M for the lowest order: F2/2 per shot
    diag = {"sigma_single_shot": sigma1, "two_photon_events": events, "normal_approximation": bool(events >= 10.0),
            "model": model, "detected_mean": float(m[1])}
    if not typed:
        return {"shots": shots, "g2": float(g2), "depth": d, "eta": float(eta), **diag}
    from ..results import DesignEstimate
    est = DesignEstimate.from_band("shots to certify photon anti-bunching", shots, (shots, 4.0 * shots), "repetitions",
                                   "delta method for <n(n-1)>/<n>^2 (antibunching_witness), z standard errors below one",
                                   {"g2": float(g2), "mean_photons": float(mean_photons), "eta": float(eta),
                                    "confidence": float(confidence), "model": model},
                                   scope="no technical noise; the upper edge of the band doubles the required depth "
                                         "resolution; asymptotic, valid with ten or more expected two-photon events")
    return dataclasses.replace(est, extra=diag)


def fock_reference(n: int, eta: float = 1.0) -> dict:
    """Closed forms for a Fock state behind a loss channel: ``g⁽²⁾ = 1 − 1/n``
    (independent of the efficiency) and ``Q = −η``."""
    k = int(n)
    if k < 1:
        raise ValueError("n must be at least one")
    return {"g2": float(1.0 - 1.0 / k), "mandel_q": float(-float(eta)), "mean": float(k * eta),
            "scope": "loss maps a Fock state to a binomial distribution: g2 is unchanged, the Mandel factor scales with eta"}
