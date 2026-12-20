# SPDX-License-Identifier: MIT
"""Uncertainty-principle repair with the amount reported: the minimal isotropic noise that makes σ + iΩ/2 ⪰ 0."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..capability import BudgetExceeded
from ..conventions import omega as _omega


@dataclass(frozen=True)
class RestorationReport:
    added_noise: float
    min_eigenvalue_before: float
    min_eigenvalue_after: float
    restored: bool


def physicality_margin(cov: np.ndarray) -> float:
    """Smallest eigenvalue of σ + iΩ/2 (non-negative for a physical Gaussian state)."""
    C = np.asarray(cov, float)
    n = C.shape[0] // 2
    return float(np.linalg.eigvalsh(C + 0.5j * _omega(n)).min())


def minimal_noise(cov: np.ndarray, *, budget: float = 0.05, tol: float = 1e-12) -> tuple:
    """Add the smallest isotropic noise ε·I that restores σ + iΩ/2 ⪰ 0; refuse when it exceeds ``budget``.

    The amount is the report's ``added_noise``; a moment set that needs more than the budget is not a rounding
    error but an inconsistent set, and is refused rather than repaired.
    """
    C = np.asarray(cov, float)
    before = physicality_margin(C)
    if before >= -tol:
        return C, RestorationReport(0.0, before, before, False)
    eps = -before
    if eps > budget:
        raise BudgetExceeded(f"restoring physicality needs added noise {eps:.3e} > budget {budget}: the moments are inconsistent")
    out = C + eps * np.eye(C.shape[0])
    return out, RestorationReport(float(eps), before, physicality_margin(out), True)


__all__ = ["RestorationReport", "physicality_margin", "minimal_noise"]
