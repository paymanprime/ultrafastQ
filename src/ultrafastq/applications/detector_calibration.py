# SPDX-License-Identifier: MIT
"""Detector calibration standards: Klyshko absolute efficiency and
NRF-based quantum efficiency, with bootstrap confidence intervals.

Two lab-facing metrological deliverables:

* **Klyshko calibration** from heralded twin-beam pairs with CLICK
  (non-photon-number-resolving) detectors. The naive coincidence
  ratio C/N_idler is biased O(n̄) by multi-pair events. This module
  uses EXACT closed-form estimators valid at ANY gain: writing
  Q = P(no click) and the statistics transform
  ``A = −ln Q`` (Poisson pairs) or ``A = 1/Q − 1`` (single-mode
  thermal), the identities give

      η_signal = (A_s + A_i − A_si) / A_i        (exactly),

  where A_si comes from the no-click-on-either probability. In the
  Poisson case the numerator is INVARIANT under detector dark counts
  (darks shift A_s, A_i, A_si additively and cancel); the denominator
  is corrected by the supplied idler dark rate. The estimator is
  independent of the idler efficiency — the celebrated Klyshko
  property — and ships with a multinomial bootstrap CI over the four
  shot-outcome counts.
* **NRF quantum efficiency** from twin-beam photocurrents: for
  BALANCED arms the noise-reduction factor
  ``NRF = Var(n_s − n_i)/(⟨n_s⟩ + ⟨n_i⟩) = 1 − η`` EXACTLY, for any
  pair-number statistics and any brightness (binomial thinning of a
  common n). Unbalanced arms add (η_s − η_i)²·Var(n) excess noise and
  bias the naive estimate — the module measures the imbalance and
  warns.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.stats import norm

# ---------------------------------------------------------------------------
# forward models
# ---------------------------------------------------------------------------

def simulate_pair_clicks(
    n_mean: float,
    eta_s: float,
    eta_i: float,
    dark_s: float = 0.0,
    dark_i: float = 0.0,
    n_shots: int = 100000,
    statistics: str = "poisson",
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """Shot-level click records from a twin-beam pair source with
    binary (click / no-click) detectors and Poissonian dark counts."""
    rng = rng or np.random.default_rng()
    if statistics == "poisson":
        n = rng.poisson(n_mean, n_shots)
    elif statistics == "thermal":
        n = rng.negative_binomial(1, 1.0 / (1.0 + n_mean), n_shots)
    else:
        raise ValueError("statistics must be 'poisson' or 'thermal'")
    cs = rng.binomial(n, eta_s) + rng.poisson(dark_s, n_shots)
    ci = rng.binomial(n, eta_i) + rng.poisson(dark_i, n_shots)
    ks, ki = cs > 0, ci > 0
    return {
        "n_shots": int(n_shots),
        "n11": int((ks & ki).sum()),
        "n10": int((ks & ~ki).sum()),
        "n01": int((~ks & ki).sum()),
        "n00": int((~ks & ~ki).sum()),
        "statistics": statistics,
    }


def simulate_twin_beam_currents(
    n_mean: float,
    m_modes: int = 2,
    eta_s: float = 0.8,
    eta_i: float = 0.8,
    n_shots: int = 50000,
    rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-shot detected photon numbers of a perfectly
    number-correlated twin beam (M-mode thermal pairs) through
    independent binomial detection."""
    rng = rng or np.random.default_rng()
    p = 1.0 / (1.0 + n_mean / m_modes)
    n = rng.negative_binomial(m_modes, p, n_shots)
    return rng.binomial(n, eta_s), rng.binomial(n, eta_i)


# ---------------------------------------------------------------------------
# Klyshko calibration
# ---------------------------------------------------------------------------

def _transform(q: float, statistics: str) -> float:
    q = min(max(float(q), 1e-12), 1.0 - 1e-12)
    if statistics == "poisson":
        return -np.log(q)
    return 1.0 / q - 1.0


def _eta_from_counts(n11, n10, n01, n00, statistics, dark_i):
    N = n11 + n10 + n01 + n00
    A_s = _transform((n01 + n00) / N, statistics)   # no signal click
    A_i = _transform((n10 + n00) / N, statistics)   # no idler click
    A_si = _transform(n00 / N, statistics)          # neither
    denom = A_i - float(dark_i)
    if denom <= 0:
        return 0.0
    return float(np.clip((A_s + A_i - A_si) / denom, 0.0, 1.0))


def klyshko_efficiency(
    records: dict,
    dark_i: float = 0.0,
    n_boot: int = 300,
    confidence: float = 0.95,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """Absolute signal-detector efficiency from click tallies via the
    exact statistics transform, with a multinomial bootstrap CI.

    ``records``: dict with n11/n10/n01/n00 and ``statistics`` (as
    produced by :func:`simulate_pair_clicks`, or from lab tallies).
    ``dark_i``: idler dark rate per shot (Poisson), used to correct
    the denominator; the Poisson-case numerator is dark-invariant.
    """
    rng = rng or np.random.default_rng(0)
    stat = records["statistics"]
    counts = np.array([records["n11"], records["n10"],
                       records["n01"], records["n00"]], dtype=float)
    N = counts.sum()
    eta = _eta_from_counts(*counts, stat, dark_i)
    raw = records["n11"] / max(records["n11"] + records["n01"], 1)
    draws = rng.multinomial(int(N), counts / N, size=int(n_boot))
    boots = np.array([_eta_from_counts(*d, stat, dark_i)
                      for d in draws])
    z = norm.ppf(0.5 + confidence / 2)
    se = float(boots.std(ddof=1))
    return {
        "eta_signal": eta,
        "se": se,
        "ci": (float(np.percentile(boots, 100 * (1 - confidence) / 2)),
               float(np.percentile(boots,
                                   100 * (1 + confidence) / 2))),
        "raw_coincidence_ratio": float(raw),
        "confidence": float(confidence),
        "n_shots": int(N),
        "z_interval": (eta - z * se, eta + z * se),
    }


# ---------------------------------------------------------------------------
# NRF quantum efficiency
# ---------------------------------------------------------------------------

def nrf_quantum_efficiency(
    n_signal: np.ndarray,
    n_idler: np.ndarray,
    n_boot: int = 300,
    confidence: float = 0.95,
    balance_tolerance: float = 0.05,
    rng: Optional[np.random.Generator] = None,
) -> dict:
    """Quantum efficiency from the twin-beam noise-reduction factor:
    ``η = 1 − NRF`` (exact for balanced arms, any statistics /
    brightness). Bootstrap CI over shots; warns when the arm balance
    assumption fails (excess (η_s−η_i)²Var(n) noise biases the naive
    estimate)."""
    rng = rng or np.random.default_rng(1)
    ns = np.asarray(n_signal, dtype=float)
    ni = np.asarray(n_idler, dtype=float)

    def _nrf(a, b):
        return float(np.var(a - b, ddof=1) / (a.mean() + b.mean()))

    nrf = _nrf(ns, ni)
    idx = np.arange(len(ns))
    boots = []
    for _ in range(int(n_boot)):
        sel = rng.choice(idx, size=len(idx), replace=True)
        boots.append(1.0 - _nrf(ns[sel], ni[sel]))
    boots = np.array(boots)
    ratio = float(ns.mean() / ni.mean())
    balanced = abs(ratio - 1.0) <= balance_tolerance
    return {
        "nrf": nrf,
        "eta": float(1.0 - nrf),
        "se": float(boots.std(ddof=1)),
        "ci": (float(np.percentile(boots, 100 * (1 - confidence) / 2)),
               float(np.percentile(boots,
                                   100 * (1 + confidence) / 2))),
        "balance_ratio": ratio,
        "balanced": bool(balanced),
        "warning": None if balanced else (
            "arm imbalance detected: NRF = 1 - eta requires balanced "
            "detection; excess (eta_s - eta_i)^2 Var(n) noise biases "
            "the estimate"),
        "confidence": float(confidence),
    }
