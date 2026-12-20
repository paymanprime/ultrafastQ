# SPDX-License-Identifier: MIT
"""Collective emission: N emitters under a common quantum driver, and Dicke superradiance.

**A common driver.** Every emitter sees the same driver field, so the macroscopic harmonic amplitude of N emitters is N
times a single emitter's response to it. The driver's quantum fluctuations are common to all (c = 1 in
``theory.correlated_emitters``) and are not diluted. With independent quantum noise Q per emitter (normally ordered
excess, optional), the collective harmonic state follows from the single emitter's
(:func:`collective_harmonic_state`) by:
* means x N;
* covariance excess over vacuum x N^2 for the driver-induced part, plus N Q (vacuum variance 1/2).

Its normally ordered quadrature variance is therefore N^2 D + N Q, where D is the single emitter's driver-induced
term. Consequences:
* g2 is independent of N without atomic noise: normally ordered moments of order 2k scale as N^(2k). The normally
  ordered variance scales as N^2 D, so its sign (squeezed or not) is the single emitter's. The squeezing in dB is not
  invariant, because the vacuum 1/2 does not scale;
* the model is perturbative: a negative N^2 D cannot exceed the vacuum, 0.5 + N^2 D > 0. Beyond that, depletion and
  back-action must enter, and ``collective_harmonic_state`` refuses such a state;
* collective emission cannot create squeezing that the single emitter's response lacks (D > 0, Q >= 0: none at any
  N). The strong-field single-atom harmonics (SFA with depletion, under BSV) have D > 0, so their macroscopic
  emission is not squeezed either;
* a response with D < 0 keeps its squeezing. With atomic noise, N^2 |D| outgrows N Q, so the squeezing is protected,
  and enhanced, as N grows, within the perturbative limit above. A perturbative response c a^3 to BSV is one such case: the W
  decomposition with the local correction gives the third harmonic -1.4 dB (quadrature variances 0.364 and 30.8
  against the vacuum 0.5 for c = 1e-3, r = asinh 10). This is the higher-order squeezing of squeezed light (Hong and
  Mandel 1985), an ordering effect that a classical response does not have.

**Dicke superradiance** (:func:`dicke_cascade`). N two-level emitters starting fully excited, in the symmetric
subspace (J = N/2), decay down the ladder M -> M-1 with rates Gamma_M = Gamma (J + M)(J - M + 1). The populations obey
an exact linear cascade; the emitted intensity is sum_M Gamma_M P_M. Exact properties:
* the initial rate N Gamma (independent emission at t = 0);
* exactly N photons in total;
* exponential decay for N = 1.

The peak grows as N^2 and arrives after a delay of order ln N/(N Gamma) (Gross and Haroche, Phys. Rep. 93, 301
(1982)).
"""
from __future__ import annotations

import numpy as np

__all__ = ["collective_harmonic_state", "normally_ordered_quadrature_variance", "dicke_cascade"]


def collective_harmonic_state(single, n_emitters: float, atomic_noise: float = 0.0):
    """The harmonic state of N emitters under a common driver from the single emitter's mixture state."""
    from ..theory.harmonic_state import HarmonicMixture
    from .harmonic_state import HarmonicState
    if single.representation != "mixture":
        raise ValueError("the collective state is built from a mixture representation")
    m = single.mixture
    n = float(n_emitters)
    d = m.covs.shape[-1]
    vac = 0.5 * np.eye(d)
    covs = vac[None] + n**2 * (m.covs - vac[None]) + n * float(atomic_noise) * np.eye(d)[None]
    # the physical condition is on the total state's covariance (the components of a W decomposition with the local
    # correction are a representation and may lie below the vacuum individually)
    w = np.asarray(m.weights, float)
    mu = w @ m.means
    T = np.einsum("k,kij->ij", w, m.covs + np.einsum("ki,kj->kij", m.means, m.means)) - np.outer(mu, mu)
    T_N = vac + n**2 * (T - vac) + n * float(atomic_noise) * np.eye(d)
    if np.min(np.linalg.eigvalsh(0.5 * (T_N + T_N.T))) <= 0:
        raise ValueError("the collective state's covariance has a non-positive eigenvalue: N^2 |D| exceeds the vacuum and the "
                         "perturbative collective model breaks down; depletion and back-action are needed")
    mix = HarmonicMixture(orders=tuple(m.orders), weights=m.weights, means=n * m.means, covs=covs,
                          meta={**dict(m.meta), "n_emitters": n, "atomic_noise": float(atomic_noise)})
    return HarmonicState.from_mixture(mix)


def normally_ordered_quadrature_variance(state, i: int = 0) -> float:
    """The smallest normally ordered quadrature variance of mode i: the smallest eigenvalue of the quadrature
    covariance minus the vacuum 1/2. Negative means squeezed."""
    V = np.asarray(state.quadrature_covariance(i), float)
    return float(np.linalg.eigvalsh(0.5 * (V + V.T)).min() - 0.5)


def dicke_cascade(n_emitters: int, gamma: float, t: np.ndarray) -> dict:
    """The exact cascade of the symmetric Dicke ladder from full excitation at ``t[0]``: populations, intensity sum_M
    Gamma_M P_M, the total number of photons (trapezoid over t) and the peak; ``M`` (J, J - 1, ..., -J) and ``rates``
    (the decay rates Gamma_M = gamma (J + M)(J - M + 1) of each step down the ladder) label the populations' columns.
    ``t`` is ascending and need not be uniform: every step is propagated over its own interval."""
    from scipy.linalg import expm
    N = int(n_emitters)
    J = N / 2.0
    M = J - np.arange(N + 1)                                       # M = J, J-1, ..., -J
    rates = gamma * (J + M) * (J - M + 1)
    A = np.diag(-rates) + np.diag(rates[:-1], -1)                  # dP_k/dt = -r_k P_k + r_{k-1} P_{k-1}
    P0 = np.zeros(N + 1)
    P0[0] = 1.0
    t = np.asarray(t, float)
    if t.ndim != 1 or t.size < 2 or np.any(np.diff(t) <= 0):
        raise ValueError("t must hold at least two ascending times")
    steps = np.diff(t)
    same = 4.0 * np.finfo(float).eps * np.abs(t).max()             # steps that agree within the rounding of the times
    dt = steps[0]
    step = expm(A * dt)
    P = np.empty((t.size, N + 1))
    P[0] = P0
    for i in range(1, t.size):
        if abs(steps[i - 1] - dt) > same:                          # a step of another length: its own propagator
            dt = steps[i - 1]
            step = expm(A * dt)
        P[i] = step @ P[i - 1]
    intensity = P @ rates
    k = int(np.argmax(intensity))
    return {"t": t, "populations": P, "intensity": intensity, "photons": float(np.trapezoid(intensity, t)),
            "peak_intensity": float(intensity[k]), "peak_time": float(t[k]), "initial_rate": float(intensity[0]),
            "M": M, "rates": rates}
