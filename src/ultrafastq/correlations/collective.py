# SPDX-License-Identifier: MIT
"""Collective emission of N emitters that share one quantum driver.

Each emitter j sees the same driver sample alpha; its harmonic dipole is d_j = m(alpha) + delta d_j, with m(alpha) the
mean dipole of one emitter driven by the field of alpha and delta d_j its intrinsic fluctuation (zero mean, variance
v(alpha) = <delta d^dag delta d>), independent between emitters.  With phases theta_j of the emitters in the observed
mode, |sum_j e^{i theta_j}|^2 = N + N(N-1) F (F the phase-matching factor), the mean intensity is exactly

    <I> = N E[v] + [N + N(N - 1) F] E[|m|^2],      E[|m|^2] = |E[m]|^2 + Var(m),

the sum of three parts: coherent [N + N(N-1)F] |E m|^2, shared-driver [N + N(N-1)F] Var(m) (correlated between
emitters because they see the same field sample) and intrinsic N E[v].  The fluctuation share is
(shared + intrinsic) / <I>.  Here F is the pair phase correlation; with the normalized coherent gain
F_gain = abs(sum_j exp(i theta_j))^2 / N^2 used by the paper and by ``qhhg.bsv_continuum``, N F_gain = 1 + (N - 1) F.
For a driver that does not fluctuate (Var m = 0) and a one-emitter share s_1 the share is
s_1 / [s_1 + (1 + (N - 1) F)(1 - s_1)] = s_1 / [s_1 + N F_gain (1 - s_1)], the paper's law (exact in its own F).

``shells_intensity`` sums regions of a focal volume (each with its emitter number, phase-matching factor and dipole
statistics) in intensity, sharing the driver sample; ``monte_carlo_emitters`` is the explicit N-emitter reference.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

__all__ = ["shared_driver_intensity", "collective_share_pair", "gain_from_pair", "shells_intensity",
           "monte_carlo_emitters", "intrinsic_from_share"]


def _w(weights, n):
    w = np.full(n, 1.0 / n) if weights is None else np.asarray(weights, float)
    return w / w.sum()


def shared_driver_intensity(m: np.ndarray, v: np.ndarray, weights: Optional[np.ndarray] = None, *, n_emitters: float = 1.0,
                            F: float = 1.0) -> dict:
    """The three parts of <I> for driver samples with mean dipoles ``m`` (n, n_out) complex and intrinsic variances
    ``v`` (n, n_out) real, weights over the driver samples."""
    m = np.asarray(m, complex).reshape(len(m), -1)
    v = np.asarray(v, float).reshape(m.shape)
    w = _w(weights, m.shape[0])
    N = float(n_emitters)
    g = N + N * (N - 1.0) * float(F)
    Em = np.tensordot(w, m, axes=1)
    Em2 = np.tensordot(w, np.abs(m) ** 2, axes=1)
    coherent = g * np.abs(Em) ** 2
    shared = g * (Em2 - np.abs(Em) ** 2)
    intrinsic = N * np.tensordot(w, v, axes=1)
    total = coherent + shared + intrinsic
    return {"coherent": coherent, "shared": shared, "intrinsic": intrinsic, "total": total,
            "share": (shared + intrinsic) / np.maximum(total, 1e-300), "phase_matching_gain": g}


def collective_share_pair(s1: float, n_emitters: float, F: float) -> float:
    """Fluctuation share of N emitters with a non-fluctuating driver and pair phase correlation F:
    s_1 / [s_1 + (1 + (N - 1) F)(1 - s_1)] (the paper's law in the pair-correlation parametrization)."""
    return float(s1 / (s1 + (1.0 + (float(n_emitters) - 1.0) * float(F)) * (1.0 - s1)))




def gain_from_pair(n_emitters: float, F_pair: float) -> float:
    """The normalized coherent gain F_gain = abs(sum_j exp(i theta_j))^2 / N^2 = [1 + (N - 1) F_pair] / N."""
    N = float(n_emitters)
    return float((1.0 + (N - 1.0) * float(F_pair)) / N)


def intrinsic_from_share(m: np.ndarray, s1: float) -> np.ndarray:
    """Intrinsic variances giving each emitter the fluctuation share s_1 at every driver sample: v = |m|^2 s_1/(1 - s_1)."""
    return np.abs(np.asarray(m)) ** 2 * float(s1) / (1.0 - float(s1))


def shells_intensity(shells: Sequence[dict], weights: Optional[np.ndarray] = None) -> dict:
    """Regions of a medium added in intensity, all driven by the same driver samples: each shell is a dict with
    ``m``, ``v``, ``n_emitters`` and ``F``.  Returns the summed parts, the share and the per-shell results."""
    per = [shared_driver_intensity(s["m"], s["v"], weights, n_emitters=s["n_emitters"], F=s["F"]) for s in shells]
    out = {k: sum(p[k] for p in per) for k in ("coherent", "shared", "intrinsic", "total")}
    out["share"] = (out["shared"] + out["intrinsic"]) / np.maximum(out["total"], 1e-300)
    out["shells"] = per
    return out


def monte_carlo_emitters(m: np.ndarray, v: np.ndarray, phases: Sequence[float], *, weights: Optional[np.ndarray] = None,
                         n_trials: int = 2000, rng=None) -> dict:
    """Explicit reference: for driver samples (with weights) and emitters at phases theta_j, draw independent complex
    Gaussian fluctuations of variance v for every emitter, form |sum_j d_j e^{i theta_j}|^2 and average.  Returns the mean
    intensity and its standard error, per output."""
    rng = np.random.default_rng(0) if rng is None else rng
    m = np.asarray(m, complex).reshape(len(m), -1)
    v = np.asarray(v, float).reshape(m.shape)
    w = _w(weights, m.shape[0])
    ph = np.exp(1j * np.asarray(phases, float))
    N = ph.size
    idx = rng.choice(m.shape[0], size=int(n_trials), p=w)
    dd = (rng.normal(size=(n_trials, N, m.shape[1])) + 1j * rng.normal(size=(n_trials, N, m.shape[1]))) * np.sqrt(v[idx][:, None, :] / 2)
    field = np.einsum("j,tjo->to", ph, m[idx][:, None, :] + dd)
    I = np.abs(field) ** 2
    return {"mean": I.mean(axis=0), "se": I.std(axis=0, ddof=1) / np.sqrt(n_trials),
            "F": float((np.abs(ph.sum()) ** 2 - N) / (N * (N - 1))) if N > 1 else 0.0}
