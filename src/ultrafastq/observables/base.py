# SPDX-License-Identifier: MIT
"""Observables that declare what they need and evaluate on any representation that supplies it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from ..capability import UnsupportedCapability


@dataclass(frozen=True)
class Requirements:
    moments_order: int = 2
    representations: tuple = ("G", "L", "F", "E", "H", "K")
    carriers: Optional[tuple] = None
    min_modes: int = 1


@dataclass(frozen=True)
class ObservableResult:
    name: str
    value: Any
    representation: str
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Observable:
    name: str
    requires: Requirements
    evaluate: Callable[[Any], Any]
    description: str = ""

    def __call__(self, state: Any, **kw: Any) -> ObservableResult:
        from ..states.convert import representation_of
        rep = representation_of(state)
        if rep not in self.requires.representations:
            raise UnsupportedCapability(f"{self.name} is not defined on representation {rep}; "
                                        f"supported: {self.requires.representations}")
        n_modes = getattr(state, "n_modes", 1)
        if n_modes < self.requires.min_modes:
            raise UnsupportedCapability(f"{self.name} needs at least {self.requires.min_modes} modes, got {n_modes}")
        return ObservableResult(self.name, self.evaluate(state, **kw), rep)


def _moments(state: Any):
    if hasattr(state, "moments"):
        return state.moments()
    from ..gaussian_multimode import MultimodeGaussianState
    from ..gaussian_multimode.harmonics import _complex_moments
    st = state if isinstance(state, MultimodeGaussianState) else MultimodeGaussianState(state.mean, state.cov)
    alpha, N, M = _complex_moments(st)
    from ..states.protocol import Moments
    return Moments(alpha, N, M, 2, getattr(state, "modes", None))


def _min_variance(state: Any, mode: int = 0) -> float:
    cov = np.asarray(state.cov, float)
    sub = cov[2 * mode:2 * mode + 2, 2 * mode:2 * mode + 2]
    return float(np.linalg.eigvalsh(sub).min())


def _mean_photons(state: Any) -> np.ndarray:
    m = _moments(state)
    return np.real(np.diag(m.normal)) + np.abs(m.alpha) ** 2


def _g2(state: Any, mode: int = 0) -> float:
    m = _moments(state)
    a = m.alpha[mode]
    n = float(np.real(m.normal[mode, mode]))
    s = m.pair[mode, mode]
    nbar = n + abs(a) ** 2
    var = abs(s) ** 2 + n ** 2 + nbar + 2 * abs(a) ** 2 * n + 2 * np.real(np.conj(a) ** 2 * s)
    return float(1.0 + (var - nbar) / nbar ** 2) if nbar > 0 else float("nan")


__all__ = ["Requirements", "ObservableResult", "Observable", "_moments", "_min_variance", "_mean_photons", "_g2"]
