# SPDX-License-Identifier: MIT
"""Scalable tomography: low-rank (compressed-sensing) reconstruction and the sample-complexity scaling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class LowRankReport:
    rank: int
    residual: float
    iterations: int
    n_measurements: int
    fidelity_to_model: float = float("nan")


def _project_psd_trace_one(M: np.ndarray, rank: int) -> np.ndarray:
    H = 0.5 * (M + M.conj().T)
    w, v = np.linalg.eigh(H)
    order = np.argsort(-w)[:rank]
    w = np.clip(w[order], 0.0, None)
    if w.sum() <= 0:
        w = np.ones_like(w) / len(w)
    w = w / w.sum()
    return (v[:, order] * w) @ v[:, order].conj().T


def compressed_sensing_reconstruct(observables: Sequence[np.ndarray], expectations: Sequence[float], dim: int, *,
                                   rank: int = 1, iterations: int = 400, step: float = 0.5,
                                   model: np.ndarray | None = None) -> tuple:
    """ρ from ⟨O_k⟩ by projected gradient descent onto rank-r, PSD, trace-one matrices (singular-value thresholding).

    With O(r d log d) random measurements a rank-r state is recovered; the report carries the residual and the
    fidelity to a model when one is given.
    """
    ops = [np.asarray(O, dtype=complex) for O in observables]
    y = np.asarray(expectations, float)
    rho = np.eye(dim, dtype=complex) / dim
    for it in range(int(iterations)):
        pred = np.array([np.real(np.trace(rho @ O)) for O in ops])
        grad = sum((p - t) * O for p, t, O in zip(pred, y, ops))
        rho = _project_psd_trace_one(rho - step * grad / len(ops), rank)
    pred = np.array([np.real(np.trace(rho @ O)) for O in ops])
    resid = float(np.sqrt(np.mean((pred - y) ** 2)))
    fid = float("nan")
    if model is not None:
        sq = _sqrtm_psd(np.asarray(model, complex))
        fid = float(np.real(np.trace(_sqrtm_psd(sq @ rho @ sq))) ** 2)
    return rho, LowRankReport(int(rank), resid, int(iterations), len(ops), fid)


def _sqrtm_psd(M: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh(0.5 * (M + M.conj().T))
    return (v * np.sqrt(np.clip(w, 0.0, None))) @ v.conj().T


def sample_complexity(dim: int, rank: int, *, constant: float = 4.0) -> dict:
    """Measurements needed for a rank-r state in dimension d: c · r d log d (compressed sensing), against d² − 1 (full)."""
    m = int(np.ceil(constant * rank * dim * np.log(dim)))
    return {"compressed": m, "full_tomography": dim**2 - 1, "saving": (dim**2 - 1) / m}


def random_pauli_observables(dim: int, n: int, rng: np.random.Generator) -> list:
    """Random Hermitian observables from the Gaussian unitary ensemble, normalized to unit operator norm."""
    out = []
    for _ in range(int(n)):
        A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        H = 0.5 * (A + A.conj().T)
        out.append(H / np.linalg.norm(H, 2))
    return out


__all__ = ["LowRankReport", "compressed_sensing_reconstruct", "sample_complexity", "random_pauli_observables"]
