# SPDX-License-Identifier: MIT
"""Rainbow KRAKEN: the single-scan variant of the KRAKEN protocol.

The multi-scan KRAKEN probes one subdiagonal ρ(ε, ε + δω) per bichromatic probe splitting δω and delay scan.  The
rainbow variant uses a broadband probe whose different spectral components address different splittings at once,
so one delay scan returns every subdiagonal — each encoded at a distinct final sideband energy (a spectral
multiplex).  The forward model is the sum of the multi-scan signals, each carried by its own sideband index; the
inversion demultiplexes and reuses the multi-scan reconstruction (Sci. Rep. 15, 3937 (2025), fidelity 0.98)."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .tomography import kraken_reconstruct, kraken_signal


def rainbow_kraken_signal(rho: np.ndarray, energies: np.ndarray, delta_omegas: Sequence[float], delays: np.ndarray,
                          *, noise: float = 0.0, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Single-scan forward model: one sideband signal (base energy × delay) per spectral component of the rainbow probe
    (splitting δω_k), all acquired in the same delay scan and returned as a list indexed by k."""
    return [kraken_signal(rho, energies, float(d), delays, noise=noise, rng=rng) for d in delta_omegas]


def rainbow_kraken_reconstruct(energies: np.ndarray, delta_omegas: Sequence[float], signal: Sequence[np.ndarray], delays: np.ndarray,
                               *, diagonal: Optional[np.ndarray] = None) -> np.ndarray:
    """Demultiplex the rainbow signal into its per-splitting traces and reconstruct with the multi-scan machinery."""
    signals = [np.asarray(s) for s in signal]
    return kraken_reconstruct(energies, list(delta_omegas), signals, delays, diagonal=diagonal)


def physical_projection(rho: np.ndarray) -> np.ndarray:
    """Nearest density matrix: Hermitian part, negative eigenvalues clipped, unit trace (a raw reconstruction need not be one)."""
    H = 0.5 * (np.asarray(rho, complex) + np.asarray(rho, complex).conj().T)
    w, v = np.linalg.eigh(H)
    w = np.clip(w, 0.0, None)
    out = (v * w) @ v.conj().T
    return out / np.trace(out)


def fidelity(rho_a: np.ndarray, rho_b: np.ndarray) -> float:
    """Uhlmann fidelity between two (projected-to-physical) density matrices."""
    from scipy.linalg import sqrtm
    A, B = physical_projection(rho_a), physical_projection(rho_b)
    sa = sqrtm(A)
    return float(min(1.0, np.real(np.trace(sqrtm(sa @ B @ sa))) ** 2))


__all__ = ["rainbow_kraken_signal", "rainbow_kraken_reconstruct", "fidelity", "physical_projection"]
