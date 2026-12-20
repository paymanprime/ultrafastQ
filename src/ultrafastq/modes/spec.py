# SPDX-License-Identifier: MIT
"""Mode specifications: the spine of the multimode library.

A :class:`Mode` names what a mode *is* (its carrier: a frequency, a temporal
Schmidt function, an OAM value, a polarization, an atomic mode, ...), and a
:data:`ModeSpec` is the ordered tuple of modes a state, channel, POVM or
source refers to.  Two objects can only be compared, composed or measured
against each other when their specs are :func:`compatible`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Hashable, Mapping, Optional, Sequence

import numpy as np

CARRIERS = ("time", "frequency", "space", "oam", "polarization", "atom", "electron_energy", "nuclear", "vibration")
_CARRIER_RULES: dict = {c: {"overlap": "label_identity", "bases": ()} for c in CARRIERS}


def register_carrier(name: str, *, overlap: str = "label_identity", bases: tuple = (), replace: bool = False) -> None:
    """Add a mode carrier with its overlap rule and known bases (extension archetype A9): the Schmidt machinery,
    basis changes, mode filters and mode-selective measurements then apply to it unchanged."""
    global CARRIERS
    if name in _CARRIER_RULES and not replace:
        raise ValueError(f"carrier {name!r} already registered")
    _CARRIER_RULES[name] = {"overlap": overlap, "bases": tuple(bases)}
    if name not in CARRIERS:
        CARRIERS = CARRIERS + (name,)


def carrier_rule(name: str) -> dict:
    return dict(_CARRIER_RULES[validate_carrier(name)])


def validate_carrier(carrier: str) -> str:
    if carrier not in _CARRIER_RULES:
        raise ValueError(f"unknown carrier {carrier!r}; one of {tuple(_CARRIER_RULES)}")
    return carrier


@dataclass(frozen=True)
class Mode:
    """One mode: carrier, label, centre (a.u.), width and an optional basis name."""

    carrier: str
    label: Hashable
    center: float = 0.0
    width: float = 0.0
    basis: Optional[str] = None
    meta: Mapping[str, Any] = field(default_factory=dict, compare=False, hash=False)

    def __post_init__(self) -> None:
        validate_carrier(self.carrier)

    def with_basis(self, basis: str) -> "Mode":
        return Mode(self.carrier, self.label, self.center, self.width, basis, dict(self.meta))


ModeSpec = tuple


@dataclass(frozen=True)
class CompatibilityReport:
    """Whether two mode specs refer to the same modes. ``checked`` is False when one side carries no spec: the report is
    then compatible by allowance, not by comparison."""
    compatible: bool
    reasons: tuple = ()
    checked: bool = True

    def __bool__(self) -> bool:
        return self.compatible


def harmonic_spec(omega: float, orders: Sequence[int], *, width: float = 0.0, basis: str = "frequency") -> ModeSpec:
    """Harmonic modes q·ω of a driver at ω."""
    return tuple(Mode("frequency", int(q), center=float(q) * float(omega), width=float(width), basis=basis) for q in orders)


def schmidt_spec(weights: Sequence[float], *, carrier: str = "frequency", basis: str = "schmidt",
                 center: float = 0.0) -> ModeSpec:
    """Schmidt modes ordered by weight, labelled by their index."""
    return tuple(Mode(carrier, int(n), center=float(center), basis=basis, meta={"weight": float(w)})
                 for n, w in enumerate(weights))


def oam_spec(ells: Sequence[int], omega: float, *, basis: str = "lg") -> ModeSpec:
    """Orbital-angular-momentum modes ℓ at one frequency."""
    return tuple(Mode("oam", int(ell), center=float(omega), basis=basis) for ell in ells)


def polarization_spec(jones: Sequence[Sequence[complex]], omega: float, *, basis: str = "jones") -> ModeSpec:
    """Polarization modes given by Jones vectors at one frequency."""
    out = []
    for k, j in enumerate(jones):
        v = np.asarray(j, dtype=complex)
        v = v / np.linalg.norm(v)
        out.append(Mode("polarization", k, center=float(omega), basis=basis, meta={"jones": tuple(v.tolist())}))
    return tuple(out)


def merge(*specs: ModeSpec) -> ModeSpec:
    """Concatenate specs (tensor product across carriers); labels are kept as given."""
    out: list = []
    for s in specs:
        out.extend(tuple(s))
    return tuple(out)


def compatible(a: Optional[ModeSpec], b: Optional[ModeSpec], *, strict: bool = True) -> CompatibilityReport:
    """Whether two specs refer to the same modes.

    ``strict`` requires carrier, label and basis to agree mode by mode; the
    non-strict check requires the carriers and mode count only.  A missing
    spec (``None``) is compatible with anything: objects are allowed to be
    unlabelled, and the check only applies where both sides carry a spec.
    """
    if a is None or b is None:
        return CompatibilityReport(True, ("one side carries no spec",), checked=False)
    a, b = tuple(a), tuple(b)
    if len(a) != len(b):
        return CompatibilityReport(False, (f"mode count {len(a)} != {len(b)}",))
    reasons = []
    for k, (ma, mb) in enumerate(zip(a, b)):
        if ma.carrier != mb.carrier:
            reasons.append(f"mode {k}: carrier {ma.carrier!r} != {mb.carrier!r}")
        elif strict:
            if ma.label != mb.label:
                reasons.append(f"mode {k}: label {ma.label!r} != {mb.label!r}")
            if (ma.basis or mb.basis) and ma.basis != mb.basis:
                reasons.append(f"mode {k}: basis {ma.basis!r} != {mb.basis!r}")
    return CompatibilityReport(not reasons, tuple(reasons))


def require_compatible(a: Optional[ModeSpec], b: Optional[ModeSpec], *, what: str = "mode specs") -> None:
    rep = compatible(a, b)
    if not rep:
        from ..capability import ConventionMismatch
        raise ConventionMismatch(f"{what} are incompatible: " + "; ".join(rep.reasons))


__all__ = ["CARRIERS", "Mode", "ModeSpec", "CompatibilityReport", "validate_carrier", "harmonic_spec", "schmidt_spec",
           "oam_spec", "polarization_spec", "merge", "compatible", "require_compatible"]
