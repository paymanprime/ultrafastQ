# SPDX-License-Identifier: MIT
"""Shared saddle-point machinery.

The quantum-orbit engines of the library find complex saddle points of strong-field actions and add their
stationary-phase contributions.  Three things go wrong in plain use, and this module collects the remedies so that
every engine calls one implementation:

* **Following a saddle.**  Saddles are found by Newton's method from classical guesses and then followed in a
  parameter (the harmonic order, the field, the time).  Near a coalescence the Jacobian is nearly singular and a
  Newton step can jump to the partner saddle.  :func:`continue_roots` follows a root with a secant predictor, rejects a
  step whose result lies far from the prediction (a jump to another root) and halves the step instead.
* **Branches.**  The contribution of a saddle carries square roots (of Hessians) and fractional powers (of the uniform
  variable) whose principal branches jump when their argument crosses the negative real axis.  :func:`continuous_power`
  and :func:`hessian_root` choose, among the branches, the one closest to the previous value along a path.
* **Coalescence and Stokes switching.**  Where two saddles coalesce (the harmonic cutoff, an ATI cutoff, a caustic)
  the stationary-phase sum diverges.  :func:`uniform_pair` replaces the pair by the Chester-Friedman-Ursell uniform
  approximation built from the two stationary-phase contributions alone, with the phase mapped onto the Airy normal form

      phi(u) = A + u^3/3 - zeta u,   A = (phi_+ + phi_-)/2,   (4/3) zeta^{3/2} = phi_- - phi_+,

  ``I = sqrt(pi) e^{iA} [zeta^{1/4} (P_+ + P_-) Ai(-zeta) - i zeta^{-1/4} (P_+ - P_-) Ai'(-zeta)]``, where a saddle's
  contribution is ``C = g e^{i phi}`` and ``P_+ = g_+ e^{-i pi/4}``, ``P_- = g_- e^{+i pi/4}``.  For |zeta| >> 1 it
  returns the stationary-phase sum ``C_+ + C_-`` (the asymptotics of Ai and Ai' give exactly that), it stays finite at
  the coalescence, and beyond it, where zeta turns towards the negative axis, it keeps only the decaying combination,
  so the Stokes switch of the pair is built in.  The labels and branches are fixed once, where |zeta| is largest, by
  requiring that ``I`` reproduce the stationary-phase sum, and then followed continuously.
  :func:`stokes_multiplier` is Berry's universal smoothing of a Stokes discontinuity (Proc. R. Soc. A 422, 7 (1989)),
  ``S = erfc(-sigma)/2`` with ``sigma = Im F / sqrt(2 Re F)`` for the singulant ``F`` (the dominant exponent minus the
  subdominant one), for engines that switch isolated saddles on and off.
* **Focal points.**  :func:`focal_crossings` counts the sign changes of a stability determinant along a trajectory (the
  Maslov index of semiclassical trajectory engines).
"""
from __future__ import annotations

from fractions import Fraction
from typing import Callable, Optional, Sequence

import numpy as np
from scipy.optimize import root
from scipy.special import airye, erfc

__all__ = ["continue_roots", "continuous_power", "continuous_sign", "hessian_root", "uniform_pair", "stokes_multiplier",
           "focal_crossings"]


def _converged(sol, res_tol: float, accept: Optional[Callable]) -> bool:
    if not sol.success or not np.all(np.isfinite(sol.x)) or np.max(np.abs(sol.fun)) > res_tol:
        return False
    return True if accept is None else bool(accept(sol.x))


def continue_roots(residual: Callable, x0: Sequence[float], path: Sequence[float], *, args: tuple = (),
                   tol: float = 1e-12, res_tol: float = 1e-8, max_halvings: int = 12, predictor: bool = True,
                   jump: float = 0.5, accept: Optional[Callable] = None) -> tuple[np.ndarray, np.ndarray]:
    """Follow a root of ``residual(x, s, *args) = 0`` (``x`` a real vector) along the parameter values ``path``.

    The root is first converged at ``path[0]`` from ``x0``.  Each further value is reached in sub-steps: a secant
    predictor from the last two roots gives the starting point of Newton's method (scipy's hybrid method); a step is
    rejected, and halved, when Newton fails, when ``accept(x)`` is false, or when the new root lies farther than
    ``jump`` times the predicted change from the prediction (a jump to a neighbouring root).  The continuation stops at
    the first value it cannot reach.

    Returns
    -------
    (roots, ok)
        ``roots`` of shape ``(len(path), len(x0))`` (NaN where not reached) and the boolean array ``ok``.
    """
    path = np.asarray(path, dtype=float)
    out = np.full((path.size, len(x0)), np.nan)
    ok = np.zeros(path.size, bool)
    sol = root(residual, np.asarray(x0, float), args=(float(path[0]),) + tuple(args), method="hybr", tol=tol)
    if not _converged(sol, res_tol, accept):
        return out, ok
    x, s = sol.x.copy(), float(path[0])
    out[0], ok[0] = x, True
    slope = None
    for n in range(1, path.size):
        target = float(path[n])
        h = target - s
        halvings = 0
        while abs(target - s) > 1e-12 * max(1.0, abs(target)):
            step = np.sign(target - s) * min(abs(h), abs(target - s))
            guess = x + (slope * step if (predictor and slope is not None) else 0.0)
            sol = root(residual, guess, args=(s + step,) + tuple(args), method="hybr", tol=tol)
            good = _converged(sol, res_tol, accept)
            if good and slope is not None and predictor:
                predicted = np.linalg.norm(guess - x)
                good = np.linalg.norm(sol.x - guess) <= jump * max(predicted, 1e-9 * max(1.0, np.linalg.norm(x)))
            if good:
                slope = (sol.x - x) / step
                x, s = sol.x.copy(), s + step
                h = step * 1.5 if halvings == 0 else step
            else:
                halvings += 1
                if halvings > max_halvings:
                    return out, ok
                h = step / 2.0
        out[n], ok[n] = x, True
    return out, ok


def _branches(z: complex, p: Fraction) -> np.ndarray:
    """All values of z**p (p rational): the principal value times the roots of unity of p's denominator."""
    p = Fraction(p).limit_denominator(64)
    base = np.exp(float(p) * np.log(complex(z))) if z != 0 else 0j
    k = np.arange(p.denominator)
    return base * np.exp(2j * np.pi * float(p) * k)


def continuous_power(z: complex, p, prev: Optional[complex] = None) -> complex:
    """The branch of ``z**p`` (``p`` rational, e.g. 2/3 or 1/4) closest to ``prev``; the principal branch without
    ``prev``.  Following a quantity along a path with ``prev`` set to the last value keeps it analytic."""
    cand = _branches(z, Fraction(p).limit_denominator(64))
    if prev is None or not np.isfinite(prev):
        return complex(cand[0])
    return complex(cand[int(np.argmin(np.abs(cand - prev)))])


def continuous_sign(value: complex, prev: Optional[complex]) -> complex:
    """``value`` or ``-value``, whichever points closer to ``prev`` (by direction); ``value`` without ``prev``."""
    if prev is None or not np.isfinite(prev) or prev == 0 or value == 0:
        return complex(value)
    a, b = value / abs(value), prev / abs(prev)
    return complex(value) if abs(a - b) <= abs(a + b) else -complex(value)


def hessian_root(H: np.ndarray, prev: Optional[complex] = None) -> complex:
    """``sqrt(det(-i H))`` for the Hessian ``H`` of the phase ``phi`` of an integrand ``e^{i phi}``, whose Gaussian
    integral around a saddle is ``(2 pi)^{n/2}/sqrt(det(-i H))``: the product of the principal roots of the eigenvalues
    of ``-i H`` (the branch each Gaussian integral of a stationary-phase evaluation fixes), or, with ``prev``, the sign
    closest to ``prev``.  A phase ``Omega t - S`` has ``H = -S''`` (the harmonic dipole of
    :mod:`~ultrafastq.semiclassical.uniform`)."""
    r = complex(np.prod(np.sqrt(-1j * np.linalg.eigvals(np.asarray(H, complex)))))
    return continuous_sign(r, prev)


def _pair_formula(g_plus: complex, g_minus: complex, phi_plus: complex, phi_minus: complex, zeta: complex,
                  quarter: complex) -> complex:
    """The uniform pair with the Airy functions scaled by exp(-(2/3) (-zeta)^{3/2}) (scipy's airye) and the scale
    restored in the exponent, so that neither the tunnelling factor nor the Airy growth overflows. On the negative real
    axis (a real zeta > 0: two real saddles) the imaginary part is taken as +0, the side of the cut on which scipy's
    airye and numpy's principal power agree."""
    w = -complex(zeta)
    if w.imag == 0.0:
        w = complex(w.real, 0.0)
    ai, aip, _, _ = airye(w)
    xi = (2.0 / 3.0) * np.exp(1.5 * np.log(w)) if w != 0 else 0j            # the principal (-zeta)^{3/2} of airye
    A = 0.5 * (phi_plus + phi_minus)
    P_plus, P_minus = g_plus * np.exp(-0.25j * np.pi), g_minus * np.exp(0.25j * np.pi)
    bracket = quarter * (P_plus + P_minus) * ai - 1j * (P_plus - P_minus) * aip / quarter
    return complex(np.sqrt(np.pi) * bracket * np.exp(1j * A - xi))


def uniform_pair(g_a: complex, g_b: complex, phi_a: complex, phi_b: complex, state: Optional[dict] = None) -> tuple:
    """Uniform (Airy) sum of two coalescing saddle contributions ``C = g e^{i phi}`` (module docstring).

    Parameters
    ----------
    g_a, g_b : complex
        The prefactors of the two saddles (their stationary-phase contributions without ``e^{i phi}``).
    phi_a, phi_b : complex
        Their phases.
    state : dict, optional
        The state returned by the previous call along a path (labels and branches); without it the labels and
        branches are chosen so that the result reproduces the stationary-phase sum (call first where the saddles are
        far apart).

    Returns
    -------
    (I, state)
        The uniform sum and the state to pass to the next call; ``state["zeta"]`` is the uniform variable and
        ``state["match"]`` the relative difference from the stationary-phase sum at the point that fixed the branches.
    """
    g_a, g_b, phi_a, phi_b = complex(g_a), complex(g_b), complex(phi_a), complex(phi_b)
    if state is None:
        spa = g_a * np.exp(1j * phi_a) + g_b * np.exp(1j * phi_b)
        scale = abs(g_a * np.exp(1j * phi_a)) + abs(g_b * np.exp(1j * phi_b))
        best = None
        for swap in (False, True):
            gp, gm, pp, pm = (g_b, g_a, phi_b, phi_a) if swap else (g_a, g_b, phi_a, phi_b)
            for zeta in _branches(0.75 * (pm - pp), Fraction(2, 3)):
                for quarter in _branches(zeta, Fraction(1, 4)):
                    val = _pair_formula(gp, gm, pp, pm, zeta, quarter)
                    err = abs(val - spa) / max(scale, 1e-300)
                    if best is None or err < best[0]:
                        best = (err, swap, complex(zeta), complex(quarter), val)
        err, swap, zeta, quarter, val = best
        return val, {"swap": swap, "zeta": zeta, "quarter": quarter, "match": float(err)}
    swap = state["swap"]
    gp, gm, pp, pm = (g_b, g_a, phi_b, phi_a) if swap else (g_a, g_b, phi_a, phi_b)
    zeta = continuous_power(0.75 * (pm - pp), Fraction(2, 3), state["zeta"])
    quarter = continuous_power(zeta, Fraction(1, 4), state["quarter"])
    val = _pair_formula(gp, gm, pp, pm, zeta, quarter)
    return val, {"swap": swap, "zeta": zeta, "quarter": quarter, "match": state["match"]}


def stokes_multiplier(F, direction: int = 1) -> np.ndarray:
    """Berry's smoothed Stokes multiplier of a subdominant exponential, ``erfc(-sigma)/2`` with
    ``sigma = direction * Im F / sqrt(2 Re F)``; ``F`` is the singulant, the dominant exponent minus the subdominant one
    (``Re F > 0``).  It is 1/2 on the Stokes line (``Im F = 0``) and switches over a width ``sqrt(Re F)``; where
    ``Re F <= 0`` (an anti-Stokes line or beyond) the two exponentials are of equal order and the multiplier is the
    completed value (0 or 1 by the sign of ``direction * Im F``)."""
    F = np.asarray(F, complex)
    reF = np.real(F)
    sigma = direction * np.imag(F) / np.sqrt(2.0 * np.where(reF > 0, reF, 1.0))
    return np.where(reF > 0, 0.5 * erfc(-sigma), np.where(direction * np.imag(F) > 0, 1.0, 0.0))


def focal_crossings(det: Sequence[float]) -> int:
    """The number of sign changes of a real stability determinant sampled along a trajectory (its focal points): the
    Maslov index that a semiclassical trajectory sum multiplies by ``e^{-i pi/2}`` per crossing."""
    d = np.asarray(det, float)
    d = d[np.isfinite(d) & (d != 0)]
    return int(np.sum(np.sign(d[1:]) != np.sign(d[:-1])))
