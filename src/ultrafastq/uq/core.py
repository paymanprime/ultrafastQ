# SPDX-License-Identifier: MIT
"""Uncertainty objects and convergence certificates.

* :class:`Contribution` — one named source of uncertainty with an (asymmetric) interval and a kind:
  ``"statistical"`` (Monte Carlo, quadrature sampling), ``"numerical"`` (grid, step, truncation of a series),
  ``"detector"`` (the calibration of the apparatus: an efficiency, a gain, a resolution measured with an error),
  ``"model"`` (a choice between models, never combined with the others) or ``"definition"`` (a measure or threshold);
  any other kind is refused.
* :class:`Budget` — a tuple of contributions.  :meth:`Budget.total` combines the statistical, numerical and detector
  ones in quadrature (independent) or linearly (worst case); ``"model"`` and ``"definition"`` contributions are
  reported as ranges and are not combined, because they are choices rather than errors.  Arithmetic is not overloaded: propagation is
  explicit (``uq.propagate``), so that correlations are never dropped silently.

:func:`converge` runs a function over a schedule of a numerical parameter and stops at the first pair of consecutive
values within the tolerance, returning the value at the finest setting reached and the certificate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

__all__ = ["KINDS", "Contribution", "Budget", "Certificate", "UncertainValue", "converge", "certify"]

KINDS = ("statistical", "numerical", "model", "definition", "detector")   # detector: a calibration of the apparatus
#: The kinds that are errors, combined by :meth:`Budget.total`; the others (choices) are reported as ranges.
COMBINED_KINDS = ("statistical", "numerical", "detector")
#: The kinds reported as ranges by :meth:`Budget.ranges`.
RANGE_KINDS = ("model", "definition")


@dataclass(frozen=True)
class Contribution:
    """One source of uncertainty: the value lies within ``[-low, +high]`` of the central value (``low``, ``high`` >= 0;
    a symmetric one-sigma error has ``low == high``)."""
    name: str
    kind: str
    low: float
    high: float
    correlated_with: Tuple[str, ...] = ()
    note: str = ""

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, not {self.kind!r}")
        if not (self.low >= 0 and self.high >= 0) or not (math.isfinite(self.low) and math.isfinite(self.high)):
            raise ValueError("low and high must be finite and non-negative")

    @classmethod
    def symmetric(cls, name: str, kind: str, sigma: float, **kw: Any) -> "Contribution":
        return cls(name, kind, abs(float(sigma)), abs(float(sigma)), **kw)

    def to_dict(self) -> Dict[str, Any]:
        return {"name": self.name, "kind": self.kind, "low": self.low, "high": self.high,
                "correlated_with": list(self.correlated_with), "note": self.note}


@dataclass(frozen=True)
class Budget:
    contributions: Tuple[Contribution, ...] = ()

    def __post_init__(self) -> None:
        names = [c.name for c in self.contributions]
        if len(names) != len(set(names)):
            raise ValueError("contribution names must be unique within a budget")

    def by_kind(self, kind: str) -> Tuple[Contribution, ...]:
        return tuple(c for c in self.contributions if c.kind == kind)

    def total(self, combine: str = "quadrature") -> Tuple[float, float]:
        """(low, high) of the statistical, numerical and detector contributions combined in quadrature or linearly.
        Model and definition contributions are not included (see :meth:`ranges`)."""
        parts = [c for c in self.contributions if c.kind in COMBINED_KINDS]
        if combine == "quadrature":
            return (math.sqrt(sum(c.low**2 for c in parts)), math.sqrt(sum(c.high**2 for c in parts)))
        if combine == "linear":
            return (sum(c.low for c in parts), sum(c.high for c in parts))
        raise ValueError("combine must be 'quadrature' or 'linear'")

    def ranges(self) -> Dict[str, Tuple[float, float]]:
        """Model and definition contributions, each as its own (low, high) range."""
        return {c.name: (c.low, c.high) for c in self.contributions if c.kind in RANGE_KINDS}

    def dominant(self) -> Optional[Contribution]:
        parts = [c for c in self.contributions if c.kind in COMBINED_KINDS]
        return max(parts, key=lambda c: max(c.low, c.high)) if parts else None

    def plus(self, *more: Contribution) -> "Budget":
        return Budget(tuple(self.contributions) + tuple(more))

    def to_dict(self) -> Dict[str, Any]:
        return {"contributions": [c.to_dict() for c in self.contributions]}


@dataclass(frozen=True)
class Certificate:
    parameter: str
    schedule: Tuple[Any, ...]
    observable: Tuple[float, ...]
    tolerance: float
    converged: bool
    note: str = ""

    @property
    def last_change(self) -> float:
        return abs(self.observable[-1] - self.observable[-2]) if len(self.observable) >= 2 else math.inf

    def to_dict(self) -> Dict[str, Any]:
        return {"parameter": self.parameter, "schedule": list(self.schedule), "observable": list(self.observable),
                "tolerance": self.tolerance, "converged": self.converged, "last_change": self.last_change, "note": self.note}


@dataclass(frozen=True)
class UncertainValue:
    value: float
    budget: Budget = field(default_factory=Budget)
    certificates: Tuple[Certificate, ...] = ()
    label: str = ""

    @property
    def error(self) -> float:
        """Symmetric combined error: the larger of the quadrature-combined low and high sides."""
        lo, hi = self.budget.total("quadrature")
        return max(lo, hi)

    @property
    def certified(self) -> bool:
        """True when every certificate is converged (and there is at least one)."""
        return bool(self.certificates) and all(c.converged for c in self.certificates)

    def interval(self, combine: str = "quadrature") -> Tuple[float, float]:
        lo, hi = self.budget.total(combine)
        return (self.value - lo, self.value + hi)

    def to_dict(self) -> Dict[str, Any]:
        return {"value": self.value, "label": self.label, "budget": self.budget.to_dict(),
                "certificates": [c.to_dict() for c in self.certificates], "certified": self.certified}

    def __repr__(self) -> str:
        lo, hi = self.budget.total()
        return f"UncertainValue({self.value:.6g} -{lo:.2g}/+{hi:.2g}{', certified' if self.certified else ''})"


def converge(f: Callable[[Any], float], parameter: str, schedule: Sequence[Any], tolerance: float, *,
             relative: bool = False, note: str = "") -> Tuple[float, Certificate]:
    """Evaluate ``f`` along ``schedule`` (coarse to fine) until two consecutive values differ by at most ``tolerance``
    (absolute, or relative to the latest value when ``relative``).  Returns ``(value_at_last, certificate)``; the
    certificate is not converged if the schedule is exhausted first."""
    if len(schedule) < 2:
        raise ValueError("a convergence test needs at least two settings")
    tried: List[Any] = []
    values: List[float] = []
    converged = False
    for s in schedule:
        tried.append(s)
        values.append(float(f(s)))
        if len(values) >= 2:
            d = abs(values[-1] - values[-2])
            tol = tolerance * abs(values[-1]) if relative else tolerance
            if d <= tol:
                converged = True
                break
    cert = Certificate(parameter, tuple(tried), tuple(values), float(tolerance), converged,
                       note + (" (relative tolerance)" if relative else ""))
    return values[-1], cert


def certify(run: Callable[[Any], Any], observable: Callable[[Any], float], parameter: str, schedule: Sequence[Any], tolerance: float,
            *, relative: bool = False, note: str = "") -> Tuple[Any, Certificate]:
    """Run ``run(setting)`` along ``schedule`` (coarse to fine) until the scalar ``observable(result)`` changes by at most
    ``tolerance`` between consecutive settings; returns (last result, certificate).  The hook for certifying any
    computation (node number, samples per cycle, grid, time step) without changing its signature."""
    results: Dict[Any, Any] = {}

    def f(s: Any) -> float:
        results[s] = run(s)
        return float(observable(results[s]))
    _, cert = converge(f, parameter, schedule, tolerance, relative=relative, note=note)
    return results[cert.schedule[-1]], cert
