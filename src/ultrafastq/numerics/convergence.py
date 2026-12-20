# SPDX-License-Identifier: MIT
"""Refinement drivers that return their history and never hide a failure."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

from ..capability import ConvergenceFailure


@dataclass(frozen=True)
class ConvergenceReport:
    knob: str
    history: tuple = field(default_factory=tuple)      # (value_of_knob, observable)
    converged: bool = False
    tolerance: float = 0.0
    final: float = float("nan")
    change: float = float("nan")


def refine(fn: Callable[[float], float], knob: str, values: Sequence[float], tol: float,
           *, relative: bool = True, raise_on_failure: bool = False) -> ConvergenceReport:
    """Evaluate ``fn`` along ``values`` until successive results differ by less than ``tol``."""
    hist = []
    prev = None
    for v in values:
        obs = float(fn(v))
        hist.append((float(v), obs))
        if prev is not None:
            change = abs(obs - prev) / (abs(obs) if relative and obs != 0.0 else 1.0)
            if change < tol:
                return ConvergenceReport(knob, tuple(hist), True, float(tol), obs, float(change))
        prev = obs
    change = float("nan") if len(hist) < 2 else abs(hist[-1][1] - hist[-2][1]) / (abs(hist[-1][1]) or 1.0)
    rep = ConvergenceReport(knob, tuple(hist), False, float(tol), hist[-1][1] if hist else float("nan"), change)
    if raise_on_failure:
        raise ConvergenceFailure(f"{knob} did not converge to {tol} over {list(values)}", history=list(hist))
    return rep


def richardson(coarse: float, fine: float, ratio: float, order: int) -> float:
    """Richardson extrapolation for a scheme of known order."""
    r = float(ratio) ** int(order)
    return float((r * fine - coarse) / (r - 1.0))


__all__ = ["ConvergenceReport", "refine", "richardson"]
