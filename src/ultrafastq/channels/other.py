# SPDX-License-Identifier: MIT
"""Non-Gaussian, stochastic and probabilistic channel wrappers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np


@dataclass(frozen=True)
class KrausChannel:
    """Discrete-variable channel by Kraus operators; acts on a density matrix or a QuTiP object."""

    kraus: tuple
    modes: Optional[tuple] = None
    name: str = "kraus"

    def on(self, rho: Any) -> Any:
        full = getattr(rho, "full", None)
        mat = full() if callable(full) else np.asarray(rho, dtype=complex)
        out = sum(K @ mat @ K.conj().T for K in self.kraus)
        return out

    def is_trace_preserving(self, tol: float = 1e-10) -> bool:
        d = self.kraus[0].shape[1]
        s = sum(K.conj().T @ K for K in self.kraus)
        return bool(np.allclose(s, np.eye(d), atol=tol))


@dataclass(frozen=True)
class ComponentChannel:
    """A channel acting component-wise on a linear combination of Gaussians."""

    per_component: Callable[[Any], Any]
    modes: Optional[tuple] = None
    name: str = "component"

    def on(self, state: Any) -> Any:
        return self.per_component(state)


@dataclass(frozen=True)
class StochasticChannel:
    """A distribution over channels (fluctuating transmission, alignment jitter)."""

    members: tuple
    weights: tuple
    modes: Optional[tuple] = None
    name: str = "stochastic"

    def __post_init__(self) -> None:
        w = np.asarray(self.weights, dtype=float)
        if len(self.members) != w.size or abs(w.sum() - 1.0) > 1e-12 or np.any(w < 0):
            raise ValueError("weights must be a probability vector matching the members")

    def sample(self, rng: np.random.Generator) -> Any:
        return self.members[int(rng.choice(len(self.members), p=np.asarray(self.weights, float)))]

    def on(self, state: Any) -> tuple:
        """The ensemble of output states with their weights (a mixture, not a Gaussian state)."""
        return tuple(m.on(state) for m in self.members), tuple(self.weights)

    def mean_channel(self) -> Any:
        """The Gaussian channel with the weighted averages of the members' X, Y and d.

        Averaging the channel is not averaging its outputs: the mean channel keeps neither the second nor the fourth
        moments of the output mixture (the spread of the members' X adds noise that the averaged X and Y do not carry),
        and it can be unphysical: for a mixture of rotations (the GAWBS phase noise of ``channels.fibre``) it shrinks the
        mean without the noise that goes with it and puts a coherent state below the vacuum, which ``classify()`` flags
        (``physical=False``). The exact first and second moments of the mixture are those of
        :func:`ultrafastq.channels.propagate`, which carries a stochastic channel as ``MixtureMoments``.
        """
        from .gaussian import GaussianChannel
        X = sum(w * m.X for w, m in zip(self.weights, self.members))
        Y = sum(w * m.Y for w, m in zip(self.weights, self.members))
        d = sum(w * m.d for w, m in zip(self.weights, self.members))
        return GaussianChannel(X, Y, d, modes=self.modes, name="mean_of_" + self.name)


@dataclass(frozen=True)
class ProbabilisticMap:
    """A heralded (trace-decreasing) map with its success probability."""

    apply: Callable[[Any], Any]
    success_probability: float
    modes: Optional[tuple] = None
    name: str = "probabilistic"

    def on(self, state: Any) -> tuple:
        return self.apply(state), float(self.success_probability)


def compose(*channels: Any) -> Any:
    """Compose Gaussian channels in application order (first listed is applied first)."""
    out = channels[0]
    for ch in channels[1:]:
        out = ch.compose(out)
    return out


__all__ = ["KrausChannel", "ComponentChannel", "StochasticChannel", "ProbabilisticMap", "compose"]
