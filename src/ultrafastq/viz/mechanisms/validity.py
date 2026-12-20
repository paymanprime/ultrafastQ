# SPDX-License-Identifier: MIT
"""The validity a view states: checks built from three sources, all below layer 4.

* the capability registry (:data:`ultrafastq.capability.CAPABILITIES`): a computing function's regime, read by
  :func:`capability_check`;
* lower-layer functions that give a regime parameter or a verdict (the Keldysh parameter, the validity of an
  average over a driver's phase-space law), turned into checks by :func:`check` and :func:`verdict_check`;
* the model statements a function's documentation makes, which name the model of :class:`~ultrafastq.viz.Validity`.

A check's status follows from its value and regime (:func:`~ultrafastq.viz.scene.check_status`): inside, ``edge``
within 10 % of a finite non-zero bound, outside beyond one, ``unknown`` without a regime. The badge shows the worst.
``questions.route_validity`` (layer 4) reaches a figure only through a caller of layer 4 that passes its report in.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional

from ..scene import Check, Validity, check_status, worst_status

__all__ = ["check", "capability_check", "verdict_check", "validity", "capability_regime", "deviation_check"]


def check(name: str, value: Any, regime: Optional[tuple[float, float]], source: str,
          unit: Optional[str] = None) -> Check:
    """A check of ``value`` against ``regime`` (``None``: no regime is known), its status by the rule."""
    v = float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else value
    return Check(name=name, value=v, regime=regime, status=check_status(v, regime), source=source,  # type: ignore[arg-type]
                 unit=unit)


def capability_regime(engine: str, parameter: str) -> tuple[float, float]:
    """The regime of ``parameter`` that the capability registry states for ``engine``."""
    from ... import capability
    cap = capability.CAPABILITIES.get(engine)
    if cap is None:
        raise KeyError(f"no capability {engine!r} is registered (ultrafastq.capability.CAPABILITIES)")
    if parameter not in cap.regime:
        raise KeyError(f"the capability {engine!r} states no regime of {parameter!r}; it states "
                       f"{', '.join(cap.regime) or 'none'}")
    lo, hi = cap.regime[parameter]
    return (float(lo), float(hi))


def capability_check(engine: str, parameter: str, value: Any, *, name: Optional[str] = None,
                     unit: Optional[str] = None) -> Check:
    """A check of ``value`` against the regime of ``parameter`` that the capability registry states for
    ``engine``; its source is ``capability:<engine>``."""
    return check(name or parameter, value, capability_regime(engine, parameter), f"capability:{engine}", unit)


_VERDICTS = {"exact": "inside", "inside": "inside", "valid": "inside", "bright_limit": "edge",
             "bright limit": "edge", "bright-limit": "edge", "approximate": "edge", "edge": "edge",
             "outside": "outside", "outside_scope": "outside", "outside scope": "outside", "invalid": "outside"}


def verdict_check(name: str, verdict: str, source: str, statuses: Optional[Mapping[str, str]] = None) -> Check:
    """A check given as a verdict word (``average_validity``'s "exact", "bright limit", "outside scope"): its
    status from ``statuses`` or the usual words (exact → inside, bright limit → edge, outside → outside; any other
    word → unknown)."""
    table = dict(_VERDICTS)
    if statuses:
        table.update({str(k).lower(): v for k, v in statuses.items()})
    status = table.get(str(verdict).lower(), "unknown")
    return Check(name=name, value=str(verdict), regime=None, status=status, source=source)  # type: ignore[arg-type]


def validity(model: str, checks: Iterable[Check] = (), status: Optional[str] = None) -> Validity:
    """The validity of a view: its model statement and checks; the status is the worst of the checks. A view without
    checks is ``unknown`` (? validity unknown: nothing it draws is checked), or ``edge`` or ``outside`` when its builder
    states that limit; ✓ needs a check, as for a result's badge. An exact result says so with its check: the computing
    function's verdict (:func:`verdict_check`, "exact") or a numerical one of what is drawn (a normalization, a
    residual)."""
    cs = tuple(checks)
    if cs:
        st = worst_status(c.status for c in cs)
    else:
        st = status if status in ("edge", "outside") else "unknown"
    return Validity(model=model, checks=cs, status=st)  # type: ignore[arg-type]


def deviation_check(name: str, value: float, reference: float, tolerance: float, source: str,
                    unit: Optional[str] = None) -> Check:
    """A check that ``value`` equals ``reference`` within ``tolerance``: the deviation |value − reference| against the
    regime (0, tolerance), inside below 90 % of it (a normalization, a sum rule, a residual). The check prints ``name =
    deviation``, so ``name`` names the deviation ("|Σ P(n) − 1|"), not the quantity."""
    dev = abs(float(value) - float(reference))
    return check(name, dev, (0.0, float(tolerance)), source, unit)
