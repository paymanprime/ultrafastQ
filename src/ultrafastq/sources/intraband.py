# SPDX-License-Identifier: MIT
"""Intraband semiconductor QHHG as an EmissionSource: the Bloch-electron current of a driven band as an order-1/order-2
source whose field displacement depends on the driving quadrature (Gonoskov 2024) — the same kernel machinery as every
other medium."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..modes import harmonic_spec
from . import KernelSource


@dataclass(frozen=True)
class IntrabandBand:
    """A one-dimensional tight-binding band ε(k) = −2 t_hop cos(k a) with lattice constant a."""

    hopping: float = 0.05
    lattice: float = 1.0

    def velocity(self, k: np.ndarray) -> np.ndarray:
        return 2.0 * self.hopping * self.lattice * np.sin(np.asarray(k) * self.lattice)


def intraband_source(band: IntrabandBand, E0: float, omega: float, orders: Sequence[int], *, coupling: float = 1e-3,
                     n_cycles: float = 4.0, pts_per_cycle: int = 48, k0: float = 0.0, thermal_spread: float = 0.0,
                     n_k: int = 64) -> KernelSource:
    """The intraband current j(t) = Σ_k v(k + A(t)) of a Gaussian-broadened Bloch wavepacket in a pulse with a sin²
    envelope, E = E₀ sin²(πt/T) cos(ωt), as an
    order-2 source: the mean current is the classical Bloch oscillation; the connected kernel is the covariance of
    the current over the wavepacket's crystal-momentum distribution (a thermal spread), which vanishes for a single
    k — the coherent-displacement limit of Gonoskov's quadrature-dependent picture."""
    T = n_cycles * 2 * np.pi / omega
    t = np.linspace(0.0, T, int(n_cycles * pts_per_cycle) + 1)
    env = np.sin(np.pi * t / T) ** 2
    A = -(E0 / omega) * env * np.sin(omega * t)                  # vector potential of E = E0 env cos(omega t) (leading order)
    ks = np.array([k0]) if thermal_spread <= 0.0 else k0 + thermal_spread * np.linspace(-3.0, 3.0, n_k)
    wk = np.ones(ks.size) if thermal_spread <= 0.0 else np.exp(-0.5 * np.linspace(-3.0, 3.0, n_k) ** 2)
    wk = wk / wk.sum()
    J = np.array([band.velocity(k + A) for k in ks])             # (n_k, n_t)
    j_mean = wk @ J
    dJ = J - j_mean[None, :]
    K = (dJ * wk[:, None]).T @ dJ                                 # classical covariance of the current over the wavepacket
    return KernelSource(j_mean, K.astype(complex), t, harmonic_spec(omega, list(orders)), float(coupling), "intraband",
                        meta={"provenance": "peer-reviewed", "band": band, "E0": float(E0), "thermal_spread": float(thermal_spread)})


__all__ = ["IntrabandBand", "intraband_source"]
