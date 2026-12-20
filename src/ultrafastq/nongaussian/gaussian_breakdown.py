# SPDX-License-Identifier: MIT
"""The Gaussian-breakdown diagnostic: flags, with quantitative
margins, when the Gaussian description of a scenario fails.

This is the scope diagnostic of the non-Gaussian extension: the
library is Gaussian-first by design, and this module makes that a
SCOPED choice rather than a blind spot — every Gaussian-level result
can be accompanied by a diagnostic stating whether the Gaussian
description is adequate and why/why not.

Three independent probes, combined in
:func:`gaussian_breakdown_report`:

1. **Cumulant probe** (:func:`cumulant_diagnostic`): third and fourth
   standardized cumulants (skewness, excess kurtosis) of the
   quadrature marginals. Any Gaussian state has exactly zero; the
   margin is the largest |cumulant|. Exact anchor: the x-marginal of
   |1⟩ has excess kurtosis −4/3.
2. **Negativity/simulability probe**: Wigner negativity onset
   (Mari-Eisert boundary) and stellar rank from the witnesses/stellar
   modules — Wigner-positive states remain efficiently classically
   simulable even when non-classical, which is exactly why the
   library's bright-squeezed ensemble machinery is valid where it is
   used.
3. **Response-linearity probe** (:func:`response_linearity`): the
   BSV-driven-HHG criterion of arXiv:2606.22714 (2026, PREPRINT —
   flagged per house rules): when the (even-)harmonic response is
   LINEAR in the driver quadrature, the output is a non-classical but
   GAUSSIAN multimode state (a distributed collective squeezed mode);
   the nonlinear residual fraction of the response measures the
   departure into the non-Gaussian regime. arXiv:2605.21925's
   Wigner-positive stochastic mapping marks the same validity edge
   for the ensemble machinery.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from .states import SumOfGaussians
from .stellar import stellar_rank_upper
from .witnesses import mari_eisert_flag, negativity_volume

PREPRINT_ANCHORS = ("arXiv:2606.22714 (preprint)",
                    "arXiv:2605.21925 (preprint)")


def cumulant_diagnostic(state: SumOfGaussians,
                        n_grid: int = 801) -> dict:
    """Skewness and excess kurtosis of the x and p marginals: exactly
    zero for any Gaussian state; the margin is max |cumulant|."""
    x, p = state._grid(n_grid)
    W = state.wigner(x, p)
    out = {}
    for name, (axis, v) in {"x": (1, x), "p": (0, p)}.items():
        marg = np.trapezoid(W, p if axis == 1 else x, axis=axis)
        marg = np.clip(marg, 0.0, None)
        marg /= np.trapezoid(marg, v)
        m1 = np.trapezoid(v * marg, v)
        c = v - m1
        m2 = np.trapezoid(c**2 * marg, v)
        m3 = np.trapezoid(c**3 * marg, v)
        m4 = np.trapezoid(c**4 * marg, v)
        out[f"skewness_{name}"] = float(m3 / m2**1.5)
        out[f"excess_kurtosis_{name}"] = float(m4 / m2**2 - 3.0)
    margin = max(abs(out[k]) for k in out)
    out["cumulant_margin"] = float(margin)
    return out


def response_linearity(response_fn: Callable[[np.ndarray], np.ndarray],
                       q_scale: float = 1.0,
                       n_points: int = 41) -> dict:
    """Nonlinear residual fraction of a harmonic-response function
    over the driver-quadrature range ±q_scale: 0 ⇒ the output state
    is Gaussian (arXiv:2606.22714 criterion); the fraction is the
    breakdown margin."""
    q = np.linspace(-q_scale, q_scale, n_points)
    h = np.asarray(response_fn(q), dtype=float)
    A = np.vstack([np.ones_like(q), q]).T
    coef, *_ = np.linalg.lstsq(A, h, rcond=None)
    resid = h - A @ coef
    denom = np.sqrt(np.mean((h - h.mean())**2))
    frac = float(np.sqrt(np.mean(resid**2)) / denom) if denom > 0 \
        else 0.0
    return {
        "nonlinear_fraction": frac,
        "linear_coefficients": (float(coef[0]), float(coef[1])),
        "anchored_to": PREPRINT_ANCHORS[0],
        **__import__("ultrafastq.provenance", fromlist=["stamp"]).stamp("2606.22714"),
    }


def gaussian_breakdown_report(
    state: Optional[SumOfGaussians] = None,
    response_fn: Optional[Callable] = None,
    q_scale: float = 1.0,
    cumulant_threshold: float = 0.05,
    nonlinearity_threshold: float = 0.05,
    n_grid: int = 601,
) -> dict:
    """Combined diagnostic: is the Gaussian description adequate for
    this scenario? Reasons are reported individually; the overall
    flag fires if ANY probe crosses its threshold."""
    reasons = []
    from ..provenance import stamp
    rep: dict = {"anchored_to": PREPRINT_ANCHORS, **stamp("2606.22714", "2605.21925"),
                 "gaussian_adequate": True}
    if state is not None:
        cum = cumulant_diagnostic(state, max(n_grid, 601))
        me = mari_eisert_flag(state, n_grid=n_grid)
        nv = negativity_volume(state, max(n_grid, 601))
        rank = stellar_rank_upper(state)
        rep.update(cum)
        rep["wigner_positive"] = me["wigner_positive"]
        rep["negativity_volume"] = nv["negativity_volume"]
        rep["stellar_rank_upper"] = rank
        if cum["cumulant_margin"] > cumulant_threshold:
            reasons.append("non-Gaussian quadrature cumulants")
        if not me["wigner_positive"]:
            reasons.append("Wigner negativity (beyond Mari-Eisert "
                           "simulable sector)")
        if rank > 0:
            reasons.append("nonzero stellar rank")
    if response_fn is not None:
        lin = response_linearity(response_fn, q_scale)
        rep["nonlinear_fraction"] = lin["nonlinear_fraction"]
        if lin["nonlinear_fraction"] > nonlinearity_threshold:
            reasons.append("nonlinear harmonic response in driver "
                           "quadrature")
    rep["gaussian_adequate"] = len(reasons) == 0
    rep["reasons"] = reasons
    return rep
