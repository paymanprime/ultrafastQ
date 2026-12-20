# SPDX-License-Identifier: MIT
"""Truncation guards: the evidence a truncated representation must carry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from ..capability import Budget, BudgetExceeded


@dataclass(frozen=True)
class TruncationReport:
    kind: str                     # "fock" | "components" | "rank"
    size: int
    residual: float               # top-level population, discarded weight, ...
    tolerance: float
    ok: bool
    note: str = ""


def fock_guard(populations: np.ndarray, tolerance: float = 1e-6) -> TruncationReport:
    """Truncation evidence from the population of the top Fock level (not the norm: unitary evolution keeps it)."""
    p = np.asarray(populations, dtype=float)
    top = float(p[-1])
    return TruncationReport("fock", int(p.size), top, float(tolerance), bool(top <= tolerance),
                            "population of the highest retained level")


def component_guard(n_components: int, budget: Optional[Budget] = None) -> TruncationReport:
    cap = budget.components if budget is not None and budget.components is not None else None
    ok = cap is None or n_components <= cap
    if not ok:
        raise BudgetExceeded(f"{n_components} components exceed the budget of {cap}")
    return TruncationReport("components", int(n_components), 0.0, float(cap or np.inf), True)


def rank_guard(weights: np.ndarray, rank: int, tolerance: float = 1e-8) -> TruncationReport:
    """Discarded Schmidt weight beyond ``rank``."""
    w = np.sort(np.asarray(weights, dtype=float))[::-1]
    discarded = float(w[rank:].sum()) if rank < w.size else 0.0
    return TruncationReport("rank", int(rank), discarded, float(tolerance), bool(discarded <= tolerance),
                            "discarded Schmidt weight")


__all__ = ["TruncationReport", "fock_guard", "component_guard", "rank_guard"]
