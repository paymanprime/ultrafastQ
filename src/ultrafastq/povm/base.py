# SPDX-License-Identifier: MIT
"""POVMs: first-class measurements with ordered pre-channels and per-representation kernels."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np


@dataclass(frozen=True)
class OutcomeSpec:
    kind: str                       # "discrete" | "continuous" | "array"
    size: Optional[int] = None      # number of outcomes (discrete) or grid points (continuous)
    grid: Optional[np.ndarray] = None
    shape: Optional[tuple] = None   # for array outcomes (cameras)
    labels: Optional[tuple] = None


@dataclass(frozen=True)
class DetectorModel:
    """A POVM as an object to be reconstructed: outcome count, Fock cutoff and probe amplitudes (the adjoint problem)."""

    name: str
    n_probes: int
    n_max: int
    alphas: tuple
    outcomes: Any



@dataclass(frozen=True)
class POVM:
    """A measurement: ``pre`` channels applied in order, then an outcome kernel.

    ``kernel(state_or_distribution) -> probabilities`` over ``outcomes``.  The
    order of ``pre`` is physics (efficiency, then jitter, then thresholding is
    a different detector from efficiency, thresholding, jitter), so it is a
    data field and not a convention.
    """

    name: str
    outcomes: OutcomeSpec
    kernel: Callable[[Any], np.ndarray]
    pre: tuple = ()
    modes: Optional[tuple] = None
    meta: dict = field(default_factory=dict, compare=False)

    def probability(self, state: Any) -> np.ndarray:
        x = state
        for ch in self.pre:
            x = ch.on(x)
        p = np.asarray(self.kernel(x), dtype=float)
        if self.outcomes.kind == "discrete" and p.ndim == 1:
            s = p.sum()
            if s > 0 and abs(s - 1.0) > 1e-6:
                raise ValueError(f"kernel probabilities of {self.name!r} sum to {s:.6f}")
        return p

    def sample(self, state: Any, shots: int, rng: np.random.Generator) -> np.ndarray:
        p = self.probability(state)
        if self.outcomes.kind == "discrete":
            return rng.choice(p.size, size=int(shots), p=p / p.sum())
        if self.outcomes.kind == "continuous":
            w = p / p.sum()
            return rng.choice(self.outcomes.grid, size=int(shots), p=w)
        raise NotImplementedError("sampling array outcomes arrives with the camera models")

    def fisher(self, state_fn: Callable[[float], Any], parameter: float, *, step: float = 1e-5) -> float:
        """Classical Fisher information of this measurement about ``parameter`` (central difference).

        * Discrete outcomes: ``sum_k (dP_k)^2 / P_k``.
        * Continuous outcomes (a density on ``outcomes.grid``): the same sum times the grid step.
        * Array outcomes with a grid (a density on a grid in every axis, such as the heterodyne Q function on
          ``grid x grid``): the sum times the cell area, the product of the steps of the axes.
        * Array outcomes without a grid (per-element click probabilities, such as
          :func:`~ultrafastq.povm.time_binned_click_povm`): the elements are independent binary outcomes, as the
          kernel models them, and each contributes ``(dp)^2 / [p (1 - p)]``.

"""
        p0 = self.probability(state_fn(parameter))
        pp = self.probability(state_fn(parameter + step))
        pm = self.probability(state_fn(parameter - step))
        dp = (pp - pm) / (2.0 * step)
        mask = p0 > 1e-15
        if self.outcomes.kind == "continuous":
            dx = float(np.gradient(self.outcomes.grid).mean())
            return float(np.sum(dp[mask] ** 2 / p0[mask]) * dx)
        if self.outcomes.kind == "array":
            grid = self.outcomes.grid
            if grid is None:                                    # independent binary elements (click / no click)
                q0 = 1.0 - p0
                mask = mask & (q0 > 1e-15)
                return float(np.sum(dp[mask] ** 2 / (p0[mask] * q0[mask])))
            axes = list(grid) if isinstance(grid, (list, tuple)) else [np.asarray(grid, float)] * p0.ndim
            area = float(np.prod([np.gradient(np.asarray(ax, float)).mean() for ax in axes]))
            return float(np.sum(dp[mask] ** 2 / p0[mask]) * area)
        return float(np.sum(dp[mask] ** 2 / p0[mask]))

    def adjoint(self, alphas, n_max: int) -> "DetectorModel":
        """The inverse problem of this measurement: a detector model to be reconstructed from coherent probes
        (``expdata.reconstruct_povm``), carrying this POVM's outcome spec and the probe design.

        A complex probe amplitude is taken by its modulus for a phase-insensitive POVM, whose outcome probabilities
        depend on |α| only (photon counting: discrete outcomes on the photon number), and refused for any other POVM,
        whose probes need their phase. Real amplitudes are kept as given."""
        probes = []
        insensitive = self.outcomes.kind == "discrete" and self.meta.get("carrier") is None
        for a in alphas:
            c = complex(a)
            if c.imag == 0.0:
                probes.append(float(c.real))
            elif insensitive:
                probes.append(abs(c))
            else:
                raise ValueError(f"the POVM {self.name!r} is phase-sensitive (outcomes {self.outcomes.kind!r}): its "
                                 f"probe {a!r} needs its phase, which the detector model's real probe amplitudes "
                                 "do not carry; give real amplitudes along the measured quadrature")
        return DetectorModel(self.name, len(alphas), int(n_max), tuple(probes), self.outcomes)

    def elements(self, n_max: int) -> np.ndarray:
        """The Fock-diagonal elements Π_k(n) = ⟨n|Π_k|n⟩ for n = 0..``n_max``, one row per outcome:
        column n is the outcome distribution of the Fock state |n⟩, through the pre-channels and the kernel.  A
        POVM whose kernel takes a photon-number distribution (clicks, photon-number resolution, electron counting:
        :func:`~ultrafastq.povm.from_click_detector`, :func:`~ultrafastq.povm.from_pnr`,
        :func:`~ultrafastq.povm.from_electron_counter`) is phase-insensitive and diagonal in the Fock basis, so these
        elements are all of it; each column sums to one.  A POVM with continuous or array outcomes (homodyne,
        heterodyne, time bins) or on another carrier (an electron's energy ladder, a mode sorter's modes) is
        refused."""
        if self.outcomes.kind != "discrete" or self.meta.get("carrier") is not None:
            raise ValueError(f"the POVM {self.name!r} is not a phase-insensitive photon-number measurement (outcomes "
                             f"{self.outcomes.kind!r}{', carrier ' + repr(self.meta.get('carrier')) if self.meta.get('carrier') else ''}): "
                             f"its elements are not Fock-diagonal; use its probability() on states")
        n_max = int(n_max)
        if n_max < 0:
            raise ValueError("n_max is a photon number >= 0")
        cols = []
        for n in range(n_max + 1):
            pn = np.zeros(n_max + 1)
            pn[n] = 1.0
            cols.append(self.probability(pn))
        return np.column_stack(cols)

    def with_pre(self, *channels: Any, prepend: bool = False) -> "POVM":
        pre = tuple(channels) + self.pre if prepend else self.pre + tuple(channels)
        return POVM(self.name, self.outcomes, self.kernel, pre, self.modes, dict(self.meta))


__all__ = ["OutcomeSpec", "POVM"]
