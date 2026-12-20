# SPDX-License-Identifier: MIT
"""The state protocol of the representations, the moment record they exchange, and the members they share."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class Moments:
    """First and second moments in the library's one convention.

    ``alpha[i] = <a_i>``, ``normal[i, j] = <δa_i† δa_j>``, ``pair[i, j] = <δa_i δa_j>``
    with the time-ordered pair moment of the emission routes.
    """

    alpha: np.ndarray
    normal: np.ndarray
    pair: np.ndarray
    order: int = 2
    modes: Optional[tuple] = None

    @property
    def n_modes(self) -> int:
        return int(np.asarray(self.alpha).size)

    def squeezing_coefficient(self, i: int = 0) -> float:
        """|M_ii| − N_ii = ½ − V_min of mode i to second order."""
        return float(abs(self.pair[i, i]) - np.real(self.normal[i, i]))


@runtime_checkable
class StateProtocol(Protocol):
    """The interface of a state representation: its moment record, a reduction, channels, measurement and conversion.

    ``GaussianState``, ``MultimodeGaussianState`` (G) and ``HybridState`` (H) implement it: ``moments`` gives the
    :class:`Moments` record, ``reduced`` a subsystem, ``apply(channel)`` is ``channel.on(state)``,
    ``probability(povm)`` is ``povm.probability(state)`` and ``to(rep, **budget)`` follows the conversion lattice
    (:func:`ultrafastq.states.convert.convert`), which refuses what it cannot convert. A channel or a POVM that does
    not act on a representation refuses in turn. The
    other representations (sums of Gaussians, cumulants, Edgeworth states) offer their own ``moments``; the plugin
    protocol of a representation (``plugins.RepresentationProtocol``) asks for ``moments`` alone.
    """

    def moments(self, order: int = 2) -> Moments: ...
    def reduced(self, keep: Any) -> Any: ...
    def apply(self, channel: Any) -> Any: ...
    def probability(self, povm: Any) -> np.ndarray: ...
    def to(self, rep: str, **budget: Any) -> Any: ...


class StateMethods:
    """The members of :class:`StateProtocol` that every representation shares; a representation adds ``moments`` and
    ``reduced``."""

    def apply(self, channel: Any) -> Any:
        """The state after ``channel`` (``channel.on(self)``)."""
        return channel.on(self)

    def probability(self, povm: Any) -> np.ndarray:
        """The outcome probabilities of ``povm`` on the state (``povm.probability(self)``)."""
        return povm.probability(self)

    def to(self, rep: str, **budget: Any) -> Any:
        """The state in representation ``rep`` through :func:`ultrafastq.states.convert.convert` (``budget=`` and the
        edge's keywords pass through); refused where the lattice has no edge or the edge its tolerance."""
        from .convert import convert
        return convert(self, rep, **budget)


__all__ = ["Moments", "StateMethods", "StateProtocol"]
