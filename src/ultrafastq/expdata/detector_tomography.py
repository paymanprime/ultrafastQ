# SPDX-License-Identifier: MIT
"""Detector tomography: reconstruct a phase-insensitive POVM from coherent-state probes, with its condition number."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import numpy as np
from scipy.stats import poisson

from ..capability import UnsupportedCapability


@dataclass(frozen=True)
class TomographyReport:
    residual: float
    condition_number: float
    regularization: float
    fidelity_to_model: Optional[float] = None
    n_probes: int = 0
    note: str = ""
    rank: int = 0                     # numerical rank of the probe matrix
    identified: bool = True           # rank == n_max + 1: the data determine every parameter of each element
    outcome_labels: tuple = ()        # the outcomes' names, from the detector model


def probe_matrix(alphas: Sequence[float], n_max: int) -> np.ndarray:
    """P_alpha(n) for coherent probes of mean photon number |alpha|^2, n = 0..n_max."""
    return np.array([poisson.pmf(np.arange(n_max + 1), abs(a) ** 2) for a in alphas])


def reconstruct_povm(alphas: Sequence[float], frequencies: np.ndarray, n_max: int, *, regularization: float = 1e-6,
                     model: Optional[np.ndarray] = None, allow_underdetermined: bool = False) -> tuple:
    """POVM elements Π_k = Σ_n θ_kn |n><n| from outcome frequencies f_k(α) of coherent probes.

    Solves min Σ_{α,k} (Σ_n P_α(n) θ_kn − f_k(α))² + λ Σ_{k,n} (θ_k,n+1 − θ_kn)² subject to θ ≥ 0 and
    Σ_k θ_kn = 1 for every n; the report carries the data misfit, the condition number of the probe matrix (an
    under-informative probe set is the classic route to a confident wrong POVM) and the fidelity to a model.

    Identifiability. Each element has ``n_max + 1`` parameters, and the probes determine as many combinations of them as
    the rank of the probe matrix. A probe set of lower rank (fewer distinct intensities than ``n_max + 1``) leaves the
    other directions to the smoothness prior alone, and a small residual then proves nothing: it is refused
    (``UnsupportedCapability``) unless ``allow_underdetermined=True``, which returns the prior-completed reconstruction
    with ``identified=False`` in the report. A probe set brighter than the cutoff, or with a condition number above
    1e10, is refused.
    """
    P = probe_matrix(alphas, n_max)
    F = np.asarray(frequencies, float)
    K = F.shape[1]
    cond = float(np.linalg.cond(P))
    if np.any(P.sum(axis=1) < 0.99):
        raise UnsupportedCapability("a probe is brighter than the Fock cutoff resolves (P_alpha(n) truncated below 0.99); "
                                    "raise n_max or dim the probe")
    if cond > 1e10:
        raise UnsupportedCapability(f"probe set is under-informative (condition number {cond:.2e}); add probes spanning the "
                                    "photon numbers of interest")
    sv = np.linalg.svd(P, compute_uv=False)
    rank = int(np.sum(sv > 1e-10 * sv[0]))
    identified = rank >= n_max + 1
    if not identified and not allow_underdetermined:
        raise UnsupportedCapability(f"the {len(alphas)} probes determine only {rank} of the {n_max + 1} parameters of each "
                                    f"POVM element (the rank of the probe matrix): the others would come from the smoothness "
                                    f"prior alone; use at least {n_max + 1} distinct probe intensities spanning the photon "
                                    "numbers of interest, or pass allow_underdetermined=True to accept a prior-completed "
                                    "reconstruction")
    lam = float(regularization)
    n_var = K * (n_max + 1)                                        # theta_kn, ordered k-major

    def col(k, n):
        return k * (n_max + 1) + n

    rows, rhs = [], []
    for a in range(P.shape[0]):                                     # data: Σ_n P_a(n) θ_kn = f_k(a)
        for k in range(K):
            r = np.zeros(n_var)
            r[col(k, 0):col(k, n_max) + 1] = P[a]
            rows.append(r)
            rhs.append(F[a, k])
    w_complete = 1e3                                                # completeness Σ_k θ_kn = 1, as a strong penalty
    for n in range(n_max + 1):
        r = np.zeros(n_var)
        for k in range(K):
            r[col(k, n)] = w_complete
        rows.append(r)
        rhs.append(w_complete)
    for k in range(K):                                              # smoothness along n
        for n in range(n_max):
            r = np.zeros(n_var)
            r[col(k, n)], r[col(k, n + 1)] = -np.sqrt(lam), np.sqrt(lam)
            rows.append(r)
            rhs.append(0.0)
    from scipy.optimize import lsq_linear
    res = lsq_linear(np.array(rows), np.array(rhs), bounds=(0.0, 1.0), method="bvls", max_iter=5000)
    T = res.x.reshape(K, n_max + 1)
    T = np.clip(T, 0.0, None)
    T = T / T.sum(axis=0, keepdims=True)
    resid = float(np.sqrt(np.mean((P @ T.T - F) ** 2)))
    fid = None
    if model is not None:
        M = np.asarray(model, float)
        fid = float(np.mean([np.sum(np.sqrt(T[:, n] * M[:, n])) ** 2 for n in range(n_max + 1)]))
    note = "phase-insensitive POVM, diagonal in the Fock basis"
    if not identified:
        note += (f"; NOT identified by the data: the probes fix {rank} of {n_max + 1} parameters per element, the rest "
                 "come from the smoothness prior")
    return T, TomographyReport(resid, cond, lam, fid, len(alphas), note, rank, identified)


def reconstruct_detector(detector: Any, frequencies: np.ndarray, **kw: Any) -> tuple:
    """Reconstruct a POVM from its adjoint problem (``POVM.adjoint(alphas, n_max)`` → DetectorModel) and the
    measured frequencies; the report keeps the model's outcome labels (a click detector's "no click", "click")."""
    import dataclasses
    theta, rep = reconstruct_povm(detector.alphas, frequencies, detector.n_max, **kw)
    labels = tuple(getattr(getattr(detector, "outcomes", None), "labels", None) or ())
    return theta, dataclasses.replace(rep, outcome_labels=labels) if labels else rep


def click_povm_model(eta: float, n_max: int, dark: float = 0.0) -> np.ndarray:
    """θ_kn for a single click detector: P(no click | n) = (1 − dark)(1 − η)^n."""
    n = np.arange(n_max + 1)
    p0 = (1.0 - dark) * (1.0 - eta) ** n
    return np.array([p0, 1.0 - p0])


__all__ = ["TomographyReport", "probe_matrix", "reconstruct_povm", "reconstruct_detector", "click_povm_model"]
