# SPDX-License-Identifier: MIT
"""Quantum-non-Gaussianity witnesses and entanglement criteria.

* :func:`gaussian_boundary` / :func:`is_quantum_non_gaussian` — the
  Filip–Mišta-style QNG criterion in the (P₀, P₁) Fock-probability
  plane: the attainable region for MIXTURES of Gaussian states is the
  convex hull of the pure displaced-squeezed curve; a state with P₁
  above the hull boundary B(P₀) cannot be any Gaussian mixture —
  quantum non-Gaussian (Filip & Mišta, PRL 106, 200401 (2011),
  peer-reviewed; used click-side by Theidel et al. arXiv:2602.10882).
  The boundary follows from the closed-form P0 and P1 of displaced
  squeezed states (:func:`gaussian_deficit`); a convex hull of a sampled grid of such
  states lies too low near the vacuum.
* :func:`qng_depth` — the attenuation (dB) a state withstands before
  losing its QNG character (Bernoulli thinning + bisection) — the
  loss-robust non-Gaussianity quantifier, more robust than direct
  Wigner negativity. Known anchor: a pure single photon under pure
  loss stays QNG at ANY attenuation (its (P₀,P₁) = (1−T, T) line stays
  above the boundary); impure heralded states lose QNG at a finite
  depth that shrinks to the critical bound 0 as impurity grows.
* :func:`duan_simon_criterion` — CV separability:
  ``min over pairings of [Var(x_A±x_B) + Var(p_A∓p_B)] ≥ 2`` for all
  separable states (vacuum-Var-1/2 convention); violation certifies
  entanglement. Anchors: vacuum = 2 exactly; TMSV = 2e^{−2r}; product
  states ≥ 2 with equality only at r = 0.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .clicks import binomial_thinning


def gaussian_deficit(x: float) -> float:
    """Smallest multi-photon probability ``P(n >= 2) = 1 − P0 − P1`` of a
    Gaussian state, or of any mixture of Gaussian states, whose non-vacuum
    probability is ``x = 1 − P0``: the Filip–Mišta boundary in the form
    that stays accurate near the vacuum.

    A displaced squeezed state ``D(α)S(r)|0⟩`` with real ``α`` and ``r``
    has ``P0 = e^{−u}/cosh r`` and ``P1 = P0 u (1 + tanh r)`` with ``u =
    α² e^r / cosh r``.  At fixed ``P0`` the largest ``P1`` is
    ``B(P0) = max_r [−P0 (1 + tanh r) ln(P0 cosh r)]``, and the deficit is
    ``x − B(1 − x)``.  Complex phases of ``α`` and of the squeezing do not
    raise ``P1`` above ``B`` (the tests check random states), and ``B`` is
    concave, so mixtures do not exceed it either.  The deficit is minimized
    over ``r`` in a form free of the cancellation in ``x − B``.  Near the
    vacuum it is ``(2/3) x³ (1 − 3x/4 + …)``, with the optimal squeezing
    ``r ≈ x``; below ``x = 1e-5``, where round-off in the minimization
    reaches the deficit itself, this series is returned.
    """
    from scipy.optimize import minimize_scalar

    x = float(x)
    if not x > 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x < 1e-5:
        return float(2.0 / 3.0 * x**3 * (1.0 - 0.75 * x))
    L = -np.log1p(-x)                                  # −ln P0
    A = x + (1.0 - x) * np.log1p(-x)                   # x − P0 (−ln P0): the deficit of the coherent state at r = 0
    r_max = float(np.arccosh(1.0 / (1.0 - x)))         # P0 cosh r <= 1 (u >= 0)

    def deficit(s):                                    # r = s x: the optimum sits at s near 1 for small x
        r = s * x
        lc = np.log1p(2.0 * np.sinh(0.5 * r) ** 2)     # ln cosh r without cancellation
        return A + (1.0 - x) * lc - (1.0 - x) * np.tanh(r) * (L - lc)

    res = minimize_scalar(deficit, bounds=(0.0, r_max / x), method="bounded", options={"xatol": 1e-10})
    return float(min(max(res.fun, 0.0), A))


@lru_cache(maxsize=4)
def gaussian_boundary(n_points: int = 200) -> tuple:
    """boundary of Gaussian-state MIXTURES on a grid of P0.

    Returns ``(p0_grid, b_of_p0)`` with ``b = (1 − P0) − D(1 − P0)``, the largest ``P1`` that a mixture of Gaussian
    states reaches at that ``P0``, from the closed form of :func:`gaussian_deficit` (``n_points`` values of P0).
    A convex hull of sampled states lies up to 1.5e-3 below the true boundary, and near the vacuum its deficit is
    linear in ``1 − P0`` instead of ``(2/3)(1 − P0)³``, so that weak displaced squeezed states, which are Gaussian,
    would test quantum non-Gaussian.
    """
    p0g = np.linspace(0.0, 1.0, n_points)
    b = np.array([(1.0 - p) - gaussian_deficit(1.0 - p) for p in p0g])
    return p0g, np.maximum(b, 0.0)


def is_quantum_non_gaussian(p0: float, p1: float,
                            margin: float = 1e-6, relative: bool = False) -> bool:
    """P1 above the Gaussian-mixture boundary at this P0?

    Equivalently, the multi-photon probability ``1 − P0 − P1`` lies below
    the smallest one a mixture of Gaussian states has at that ``P0``
    (:func:`gaussian_deficit`).  ``P1`` must clear the boundary by
    ``margin`` (absolute).  With ``relative=True`` the multi-photon
    probability must instead lie below ``(1 − margin)`` times the Gaussian
    deficit.  That test keeps its meaning near the vacuum, where the
    deficit falls as ``(2/3)(1 − P0)³``: :func:`qng_depth` uses it.
    """
    x = 1.0 - float(p0)
    return _qng_from_deficit(x, x - float(p1), margin, relative)


def _qng_from_deficit(x: float, p2plus: float, margin: float, relative: bool) -> bool:
    D = gaussian_deficit(x)
    if relative:
        return bool(x > 0.0 and p2plus < D * (1.0 - float(margin)))
    return bool(p2plus < D - float(margin))


def qng_depth(pn: np.ndarray, max_db: float = 40.0,
              tol_db: float = 0.05, margin: float = 1e-6) -> dict:
    """Attenuation depth (dB) over which the state remains QNG.

    Bernoulli-thins P(n) by transmission T and bisects for the loss at which falls onto the Gaussian-mixture boundary.
    Returns the depth in dB (``inf``-like: ``max_db`` reached ⇒ reported as ``>= max_db`` with ``open_ended=True`` — the
    pure-single-photon case), or 0.0 if the input is not QNG at all.

    At every loss the thinned state's non-vacuum probability ``x`` and
    multi-photon probability ``P(n >= 2)`` are summed from its
    distribution, which avoids the cancellation in ``1 − P0``.  The state
    counts as QNG while ``P(n >= 2)`` stays below ``(1 − margin)`` times
    the Gaussian deficit :func:`gaussian_deficit` ``(x)``.  A pure single
    photon has no multi-photon component at any loss, so it stays QNG, and
    open-ended, for any ``max_db``.  A state with multi-photon
    contamination ``P(n >= 2) ∝ T²`` meets the deficit ``(2/3)x³ ∝ T³`` at
    a finite depth.

    The fixed margin ended the single photon's QNG at 31.7 dB with the default ``max_db=40``, and the hull's error near
    the vacuum made weak Gaussian states QNG.
    """
    pn = np.asarray(pn, dtype=float)
    pn = pn / pn.sum()

    def qng_at(db):
        T = 10.0 ** (-db / 10.0)
        pt = binomial_thinning(pn, T) if T < 1.0 else pn
        return _qng_from_deficit(float(np.sum(pt[1:])), float(np.sum(pt[2:])), margin, True)

    if not qng_at(0.0):
        return {"depth_db": 0.0, "qng_input": False, "open_ended": False}
    if qng_at(max_db):
        return {"depth_db": float(max_db), "qng_input": True,
                "open_ended": True}
    lo, hi = 0.0, max_db
    while hi - lo > tol_db:
        mid = 0.5 * (lo + hi)
        if qng_at(mid):
            lo = mid
        else:
            hi = mid
    return {"depth_db": float(0.5 * (lo + hi)), "qng_input": True,
            "open_ended": False}


def duan_simon_criterion(cov: np.ndarray) -> dict:
    """Duan–Simon separability test on a two-mode covariance (xpxp).

    ``S± = Var(x_A ± x_B) + Var(p_A ∓ p_B)``; separable states obey
    min(S+, S−) ≥ 2 (vacuum Var = 1/2). Violation ⇒ entangled.
    """
    V = np.asarray(cov, dtype=float)
    if V.shape != (4, 4):
        raise ValueError("need a 4x4 two-mode covariance")

    def var_comb(i, j, sign):
        return V[i, i] + V[j, j] + 2.0 * sign * V[i, j]

    s_plus = var_comb(0, 2, +1) + var_comb(1, 3, -1)
    s_minus = var_comb(0, 2, -1) + var_comb(1, 3, +1)
    val = min(s_plus, s_minus)
    return {
        "value": float(val),
        "bound": 2.0,
        "violated": bool(val < 2.0 - 1e-12),
        "pairing": "plus" if s_plus <= s_minus else "minus",
    }
