# SPDX-License-Identifier: MIT
"""Quantum metrology bounds for strong-field light sources.

* :func:`phase_qfi` — quantum Fisher information for phase estimation
  with pure displaced-squeezed probes: ``F_Q = 4 Var(n)`` with
  ``Var n = |alpha|^2 e^{2r} + 2 sinh^2 r cosh^2 r`` (displacement aligned
  with the anti-squeezed axis — the optimal configuration).  Anchors:
  coherent probe F = 4|alpha|^2 (standard quantum limit); squeezed vacuum
  F = 2 sinh^2(2r).
* :func:`cramer_rao_bound` — the estimation floor ``dphi >= 1/sqrt(M F)``.
* :func:`scaling_comparison` — SQL 1/sqrt(n) vs Heisenberg 1/n vs
  squeezed-probe sensitivity across mean photon number, the design chart
  for quantum-enhanced attosecond metrology.
"""

from __future__ import annotations

import numpy as np


def phase_qfi(alpha: float, r: float = 0.0, aligned: bool = True) -> float:
    """Quantum Fisher information for phase estimation, pure Gaussian probe.

    ``F_Q = 4 Var(a†a)``; with displacement along the anti-squeezed
    (``aligned=True``, optimal) or squeezed axis.
    """
    a2 = abs(alpha) ** 2
    sh, ch = np.sinh(r), np.cosh(r)
    disp_var = a2 * (np.exp(2 * r) if aligned else np.exp(-2 * r))
    return float(4.0 * (disp_var + 2.0 * sh**2 * ch**2))


def cramer_rao_bound(qfi: float, n_shots: int = 1) -> float:
    """Quantum Cramér–Rao bound: ``dphi_min = 1/sqrt(M * F_Q)``."""
    if qfi <= 0:
        return float("inf")
    return float(1.0 / np.sqrt(n_shots * qfi))


def scaling_comparison(n_mean: np.ndarray, squeezed_fraction: float = 0.1) -> dict:
    """Sensitivity scaling chart: SQL vs Heisenberg vs squeezed probe.

    At each mean photon number n, a fraction ``squeezed_fraction`` of the
    energy goes to squeezing (sinh^2 r = f n) and the rest to displacement
    — the standard near-optimal split whose sensitivity approaches
    Heisenberg scaling for f ~ O(1) fractions.

    Returns
    -------
    dict
        ``"sql"``, ``"heisenberg"``, ``"squeezed"`` arrays of dphi.
    """
    n = np.asarray(n_mean, dtype=float)
    sql = 1.0 / np.sqrt(n)
    heis = 1.0 / n
    sh2 = squeezed_fraction * n
    r = np.arcsinh(np.sqrt(sh2))
    a2 = (1.0 - squeezed_fraction) * n
    qfi = 4.0 * (a2 * np.exp(2 * r) + 2.0 * sh2 * (1.0 + sh2))
    return {"sql": sql, "heisenberg": heis,
            "squeezed": 1.0 / np.sqrt(qfi)}
