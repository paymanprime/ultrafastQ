# SPDX-License-Identifier: MIT
"""Many-body sources as EmissionSource adapters.

:class:`CollectiveSource` turns a single-emitter source into the source of N emitters with a pairwise correlation c of
their fluctuations (``theory.correlated_emitters``). The contractions scale as follows:
* order 1, the displacement: N x the single emitter's (the coherent sum);
* order 2, the connected second moments (normal and anomalous): N [1 + (N - 1) c] x the single emitter's;
* order 3: N x the single emitter's. Cumulants of independent emitters add; the adapter models correlations at the
  pair level only.

**Checks:**
* independent emitters (c = 0) give cumulants linear in N at every order;
* the normalized fluctuation N_fluct / |alpha|^2 scales as [1 + (N-1)c]/N, the dilution law of Pizzi et al.
  (Nat. Phys. 19, 551 (2023)) that ``correlated_emitter_g2`` implements.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..capability import Capability
from ..correlations.cumulants import Cumulants

__all__ = ["CollectiveSource", "pairwise_intensity_statistics"]


@dataclass
class CollectiveSource:
    single: object
    n_emitters: int
    correlation: float = 0.0

    def __post_init__(self):
        if self.n_emitters < 1:
            raise ValueError("at least one emitter")
        if not -1.0 / max(self.n_emitters - 1, 1) <= self.correlation <= 1.0:
            raise ValueError("the pairwise correlation must keep the collective variance non-negative: -1/(N-1) <= c <= 1")
        self.modes = self.single.modes
        self.order = self.single.order
        self.coupling = self.single.coupling

    def scale(self, order: int) -> float:
        N, c = float(self.n_emitters), float(self.correlation)
        return {1: N, 2: N * (1.0 + (N - 1.0) * c)}.get(int(order), N)

    def cumulants(self, order: int = 2) -> Cumulants:
        base = self.single.cumulants(order)

        def contract(n: int, phases):
            r = base.contract(n, phases)
            s = self.scale(n)
            return tuple(s * x for x in r) if isinstance(r, tuple) else s * r
        return Cumulants(base.order, base.modes, base.grid, contract, base.coupling,
                         {**dict(base.meta), "collective": {"n_emitters": int(self.n_emitters), "correlation": float(self.correlation)}})

    def capability(self) -> Capability:
        cap = self.single.capability()
        return Capability(f"{cap.engine}:collective(N={int(self.n_emitters)},c={self.correlation:g})", frozenset(set(cap.provides) | {"collective"}),
                          cap.requires, cap.regime, cap.cost, provenance=cap.provenance, flags=tuple(cap.flags) + ("pairwise_correlation",))


# the one cumulant path of the collective intensity laws lives in the lowest layer (theory), so every layer can use it
from ..theory.correlated_emitters import pairwise_intensity_statistics  # noqa: E402
