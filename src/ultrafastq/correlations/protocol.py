# SPDX-License-Identifier: MIT
"""The source protocol: how matter talks to light (the L3 → L2 boundary)."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from ..capability import Capability
from .cumulants import Cumulants


@runtime_checkable
class EmissionSource(Protocol):
    """A source is not a state: it is a set of connected correlation functions with a coupling and a mode spec."""

    modes: tuple
    order: int
    coupling: float

    def cumulants(self, order: int = 2) -> Cumulants: ...

    def capability(self) -> Capability: ...


def is_emission_source(obj: Any) -> bool:
    return isinstance(obj, EmissionSource)


def reachable_representation(order: int) -> str:
    """Which field representation a source of the given order reaches: 1 → coherent (G), 2 → Gaussian (G),
    3–4 → the Edgeworth/LCoG rung (L), exact → hybrid (H)."""
    if order <= 2:
        return "G"
    if order <= 4:
        return "L"
    return "H"


__all__ = ["EmissionSource", "is_emission_source", "reachable_representation"]
