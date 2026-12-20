# SPDX-License-Identifier: MIT
"""Protocols theory core: an electron model as a response model, and a driver state as a phase-space state. Routes see
models and states only through these."""
from __future__ import annotations

from typing import Any, Protocol, Sequence, runtime_checkable

__all__ = ["ResponseModel", "PhaseSpaceState"]


@runtime_checkable
class ResponseModel(Protocol):
    """An electron model as a map from a classical driver field to observables.

    ``capabilities`` may contain ``"complex_field"`` (the response continues analytically to complex fields, needed by
    the positive-P route), ``"depletion"``, ``"batched"``, ``"jax"`` (exact JVP/HVP), ``"exact"`` (a reference route,
    such as the few-mode Fock engine)."""
    name: str
    capabilities: frozenset[str]

    def response(self, fields: Sequence[Any], observables: Sequence[str]) -> Any: ...


@runtime_checkable
class PhaseSpaceState(Protocol):
    """A driver state with quasi-probability representations over its mode amplitudes, and the map from amplitudes to
    the classical field (``field_map``)."""
    n_modes: int

    def sample(self, representation: str, n: int, rng: Any = None) -> Any: ...

    def is_positive(self, representation: str) -> bool: ...

    def gaussian(self) -> Any: ...
