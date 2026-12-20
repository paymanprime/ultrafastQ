# SPDX-License-Identifier: MIT
"""Click statistics of harmonic orders: detection, witnesses, heralding.

The experiment-facing layer for photon-counting quantum HHG (after
Theidel et al., "Sub-Poissonian Statistics and Quantum Non-Gaussianity
from High-Harmonic Generation", arXiv:2602.10882, 2026, PREPRINT):
multiplexed click detection, the sub-binomial non-classicality witness,
photon statistics from distributions or Gaussian states, and interorder
heralded conditional statistics on the shared (twin-beam) supermode.

* :func:`binomial_thinning` — detection efficiency as Bernoulli loss on
  any P(n).
* :func:`click_histogram` — N-detector multiplexed click distribution
  ``P(k|n) = C(N,k) Σ_j (−1)^j C(k,j) ((k−j)/N)^n``, evaluated by the
  occupancy recurrence in n (no cancellation, any N); coherent light
  gives EXACTLY binomial clicks.
* :func:`sub_binomial_witness` — the Sperling–Vogel–Agarwal click
  parameter ``Q_B = N Var(c)/(⟨c⟩(N−⟨c⟩)) − 1``: classical light obeys
  Q_B ≥ 0; Q_B < 0 certifies non-classicality from clicks alone
  (PRL 109, 093601 (2012), peer-reviewed).
* :func:`photon_statistics` — n̄, Var n, Mandel Q, g²(0) from P(n);
  :func:`gaussian_photon_statistics` — the same from a single-mode
  Gaussian state (exact: squeezed vacuum g² = 3 + 1/sinh²r → 3 bright).
* :func:`heralded_interorder_stats` — Theidel-style interorder
  heralding: two harmonic orders sharing the squeezed supermode form a
  lossy twin beam; conditioning on n_B = h photons projects order A
  onto a (loss-smeared) Fock state with EXACT anchors Q = −η_A
  (sub-Poissonian for any η_A > 0) while the unheralded marginal stays
  thermal (Q = n̄ > 0).
"""

from __future__ import annotations

import numpy as np
from scipy.special import gammaln

from ..states.core import GaussianState


def _log_binom(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


def binomial_thinning(pn: np.ndarray, eta: float) -> np.ndarray:
    """Detection efficiency η as Bernoulli thinning of P(n)."""
    pn = np.asarray(pn, dtype=float)
    n_max = len(pn) - 1
    out = np.zeros_like(pn)
    for m in range(n_max + 1):
        n = np.arange(m, n_max + 1)
        if eta == 0:
            out[0] = 1.0
            break
        logw = (_log_binom(n, m) + m * np.log(max(eta, 1e-300))
                + (n - m) * np.log(max(1 - eta, 1e-300)))
        if eta == 1.0:
            out[m] = pn[m]
        else:
            out[m] = float(np.sum(pn[m:] * np.exp(logw)))
    return out / out.sum()


def click_histogram(pn: np.ndarray, n_detectors: int,
                    efficiency: float = 1.0) -> dict:
    """Multiplexed click distribution from a photon-number distribution.

    Photons are split uniformly onto N on/off detectors;
    ``P(k|n) = C(N,k) Σ_{j=0}^{k} (−1)^j C(k,j) ((k−j)/N)^n``.
    Coherent input → exactly binomial clicks (Q_B = 0).

    The alternating sum loses every digit from about 40 detectors, so ``P(k|n)`` is built by the occupancy
    recurrence instead: one more photon lands on one of the k detectors that have fired or on one of the others,
    ``P(k|n+1) = (k/N) P(k|n) + ((N−k+1)/N) P(k−1|n)``, a sum of non-negative terms for any N.  ``pn`` must be a
    distribution (no negative entry; ``ValueError`` otherwise); the result is normalized to the weight ``pn``
    carries.

    Returns
    -------
    dict
        ``"pk"`` — click distribution (length N+1); ``"mean_clicks"``,
        ``"var_clicks"``, ``"q_binomial"`` (SVA witness).
    """
    pn = np.asarray(pn, dtype=float)
    if pn.ndim != 1 or pn.size == 0:
        raise ValueError("pn is a one-dimensional photon-number distribution")
    if np.min(pn) < -1e-12 * max(float(np.max(np.abs(pn))), 1e-300) or not np.sum(pn) > 0:
        raise ValueError("pn has negative entries or no weight: not a photon-number distribution")
    pn = np.clip(pn, 0.0, None)
    if efficiency < 1.0:
        pn = binomial_thinning(pn, efficiency)
    N = int(n_detectors)
    if N < 1:
        raise ValueError("at least one detector")
    k = np.arange(N + 1)
    stay = k / N                                   # the photon lands on a detector that has fired
    reach = (N - k[1:] + 1) / N                    # ... or on one of the N - (k - 1) others
    cond = np.zeros(N + 1)
    cond[0] = 1.0                                  # P(k | 0 photons)
    pk = pn[0] * cond
    for n in range(1, len(pn)):
        nxt = cond * stay
        nxt[1:] += cond[:-1] * reach
        cond = nxt
        pk = pk + pn[n] * cond
    pk = pk / pk.sum()
    mean_c = float(np.sum(k * pk))
    var_c = float(np.sum((k - mean_c) ** 2 * pk))
    return {
        "pk": pk,
        "mean_clicks": mean_c,
        "var_clicks": var_c,
        "q_binomial": sub_binomial_witness(pk, N),
    }


def sub_binomial_witness(pk: np.ndarray, n_detectors: int) -> float:
    """SVA sub-binomial parameter ``Q_B = N Var(c)/(⟨c⟩(N−⟨c⟩)) − 1``.

    Classical light: Q_B ≥ 0 (binomial for coherent, super-binomial for
    thermal); Q_B < 0 certifies non-classicality directly from clicks.
    """
    pk = np.asarray(pk, dtype=float)
    N = float(n_detectors)
    k = np.arange(len(pk))
    m = float(np.sum(k * pk))
    v = float(np.sum((k - m) ** 2 * pk))
    denom = m * (N - m)
    if denom <= 0:
        return 0.0
    return float(N * v / denom - 1.0)


def photon_statistics(pn: np.ndarray) -> dict:
    """n̄, Var n, Mandel Q = Var/n̄ − 1, and g²(0) from P(n)."""
    pn = np.asarray(pn, dtype=float)
    pn = pn / pn.sum()
    n = np.arange(len(pn))
    nbar = float(np.sum(n * pn))
    var = float(np.sum((n - nbar) ** 2 * pn))
    n2f = float(np.sum(n * (n - 1) * pn))
    return {
        "mean_n": nbar,
        "var_n": var,
        "mandel_q": float(var / nbar - 1.0) if nbar > 0 else 0.0,
        "g2": float(n2f / nbar**2) if nbar > 0 else 0.0,
    }


def gaussian_photon_statistics(state: GaussianState) -> dict:
    """Exact photon statistics of a single-mode Gaussian state.

    From (mean, cov) via the Gaussian moment formulas; anchors:
    coherent Q = 0, g² = 1; thermal Q = n̄, g² = 2; squeezed vacuum
    ``g² = 3 + 1/sinh²r`` (→ 3 in the bright limit), Q = 1 + 2 sinh²r.
    """
    m = state.mean
    V = state.cov
    alpha = (m[0] + 1j * m[1]) / np.sqrt(2.0)
    mm = 0.5 * (V[0, 0] + V[1, 1] - 1.0)          # <da^dag da>
    ss = 0.5 * (V[0, 0] - V[1, 1] + 1j * (V[0, 1] + V[1, 0]))
    nbar = abs(alpha) ** 2 + mm
    var = (abs(mm) ** 2 + abs(ss) ** 2
           + 2 * np.real(np.conj(alpha) * mm * alpha
                         + np.conj(alpha) * ss * np.conj(alpha)) + nbar)
    n2f = var + nbar**2 - nbar
    return {
        "mean_n": float(nbar),
        "var_n": float(var),
        "mandel_q": float(var / nbar - 1.0) if nbar > 0 else 0.0,
        "g2": float(n2f / nbar**2) if nbar > 0 else 0.0,
    }


def heralded_interorder_stats(
    r: float,
    herald_n: int,
    eta_a: float = 1.0,
    eta_b: float = 1.0,
    n_max: int = 60,
) -> dict:
    """Interorder heralding on the shared harmonic supermode (twin beam).

    Two harmonic orders fed by one squeezed supermode form a twin beam:
    joint ``P(n_A, n_B) = Σ_k P_TMSV(k) B(n_A|k, η_A) B(n_B|k, η_B)``
    with ``P_TMSV(k) = (1−λ)λ^k``, λ = tanh²r. Heralding on n_B = h
    projects A onto a loss-smeared Fock state.

    Exact anchors: η_A = η_B = 1 → conditional = |h⟩ (Q = −1);
    lossy signal → ``Q = −η_A`` for any herald (maximally
    sub-Poissonian allowed by loss); unheralded marginal is thermal
    with Q = n̄_A > 0.

    Returns
    -------
    dict
        ``"p_conditional"``, ``"herald_probability"``, conditional
        ``"mandel_q"``, ``"g2"``, ``"mean_n"``, and the unheralded
        ``"marginal"`` statistics.
    """
    lam = np.tanh(r) ** 2
    k = np.arange(n_max + 1)
    pk = (1.0 - lam) * lam**k
    pk = pk / pk.sum()

    def binom_mat(eta):
        B = np.zeros((n_max + 1, n_max + 1))
        for kk in range(n_max + 1):
            m = np.arange(kk + 1)
            logw = (_log_binom(kk, m)
                    + m * np.log(max(eta, 1e-300))
                    + (kk - m) * np.log(max(1.0 - eta, 1e-300)))
            if eta == 1.0:
                B[kk, kk] = 1.0
            elif eta == 0.0:
                B[kk, 0] = 1.0
            else:
                B[kk, :kk + 1] = np.exp(logw)
        return B

    BA = binom_mat(eta_a)
    BB = binom_mat(eta_b)
    # joint over (n_A, n_B): sum_k pk BA[k, nA] BB[k, nB]
    joint = np.einsum("k,ka,kb->ab", pk, BA, BB)
    p_h = float(joint[:, herald_n].sum())
    if p_h < 1e-300:
        raise ValueError("herald outcome has ~zero probability")
    p_cond = joint[:, herald_n] / p_h
    stats = photon_statistics(p_cond)
    marg = photon_statistics(joint.sum(axis=1))
    return {
        "p_conditional": p_cond,
        "herald_probability": p_h,
        "mean_n": stats["mean_n"],
        "mandel_q": stats["mandel_q"],
        "g2": stats["g2"],
        "marginal": marg,
        "provenance": "preprint:arXiv-2602.10882 (protocol); "
                      "twin-beam math exact",
    }
