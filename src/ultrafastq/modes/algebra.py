# SPDX-License-Identifier: MIT
"""Mode algebra: overlaps, basis changes, carrier-polymorphic Schmidt decompositions, mode-selective measurement.

One Schmidt routine serves every carrier: a joint spectral amplitude, a spiral (OAM) amplitude, an atomic pair amplitude
and an intensity-covariance kernel are all decomposed by the same call, with the convention (``"amplitude"``: weights
are the squared singular values of a pure-state kernel; ``"intensity"``: the singular values of a normalized covariance
kernel, the supermode count of shot-to-shot fluctuations) carried in the result.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from .spec import Mode, ModeSpec, require_compatible, validate_carrier


@dataclass(frozen=True)
class SchmidtResult:
    weights: np.ndarray               # normalized, descending
    left: np.ndarray                  # columns: Schmidt functions on the first index
    right: np.ndarray                 # columns: Schmidt functions on the second index
    K: float                          # (Σλ)² / Σλ²
    convention: str                   # "amplitude" | "intensity"
    carrier: str
    modes: ModeSpec = ()
    meta: dict = field(default_factory=dict, compare=False)

    def truncated(self, n_modes: int) -> "SchmidtResult":
        """The first ``n_modes`` Schmidt modes, their weights renormalized to one and ``K = (Σλ)²/Σλ²`` of those
        weights, so that the result is the decomposition of the truncated kernel. The Schmidt number of the kernel
        before the truncation is kept in ``meta["K_untruncated"]`` (the modes keep their ``meta["weight"]``, the
        fractions of the full kernel)."""
        w = self.weights[:n_modes]
        w = w / w.sum()
        meta = dict(self.meta)
        meta.setdefault("K_untruncated", float(self.K))
        return SchmidtResult(w, self.left[:, :n_modes], self.right[:, :n_modes], float(w.sum() ** 2 / np.sum(w ** 2)),
                             self.convention, self.carrier, self.modes[:n_modes], meta)


def overlap_matrix(a: ModeSpec, b: ModeSpec, *, functions_a: Optional[Sequence[np.ndarray]] = None,
                   functions_b: Optional[Sequence[np.ndarray]] = None, weights: Optional[np.ndarray] = None) -> np.ndarray:
    """⟨u_i|v_j⟩ between two mode sets.

    Mode functions are taken from ``functions_*`` (sampled on a common grid,
    integrated with ``weights``) or from ``Mode.meta["function"]``; when
    neither is available the overlap is the label identity within a carrier
    (orthonormal, labelled bases).
    """
    fa = functions_a if functions_a is not None else [m.meta.get("function") for m in a]
    fb = functions_b if functions_b is not None else [m.meta.get("function") for m in b]
    if all(f is not None for f in fa) and all(f is not None for f in fb):
        w = np.ones(len(np.asarray(fa[0]))) if weights is None else np.asarray(weights, float)
        out = np.zeros((len(fa), len(fb)), dtype=complex)
        for i, u in enumerate(fa):
            for j, v in enumerate(fb):
                nu = np.sqrt(np.sum(w * np.abs(u) ** 2))
                nv = np.sqrt(np.sum(w * np.abs(v) ** 2))
                out[i, j] = np.sum(w * np.conj(u) * v) / (nu * nv)
        return out
    out = np.zeros((len(a), len(b)))
    for i, ma in enumerate(a):
        for j, mb in enumerate(b):
            out[i, j] = float(ma.carrier == mb.carrier and ma.label == mb.label and (ma.basis or None) == (mb.basis or None))
    return out


def unitary_to_symplectic(U: np.ndarray) -> np.ndarray:
    """Passive symplectic (xpxp) of a unitary mode transformation a' = U a."""
    U = np.asarray(U, dtype=complex)
    n = U.shape[0]
    S = np.zeros((2 * n, 2 * n))
    S[0::2, 0::2] = U.real
    S[0::2, 1::2] = -U.imag
    S[1::2, 0::2] = U.imag
    S[1::2, 1::2] = U.real
    return S


def basis_change(state: Any, U: np.ndarray, new_basis: str, *, labels: Optional[Sequence] = None,
                 carrier: Optional[str] = None) -> Any:
    """Apply a unitary mode transformation to a Gaussian state and relabel its spec."""
    from ..gaussian_multimode import MultimodeGaussianState
    U = np.asarray(U, dtype=complex)
    if not np.allclose(U @ U.conj().T, np.eye(U.shape[0]), atol=1e-10):
        raise ValueError("basis_change needs a unitary mode transformation")
    S = unitary_to_symplectic(U)
    if isinstance(state, MultimodeGaussianState):
        out = MultimodeGaussianState(S @ state.mean, S @ state.cov @ S.T)
    else:
        out = MultimodeGaussianState(S @ np.asarray(state.mean, float), S @ np.asarray(state.cov, float) @ S.T)
    old = getattr(state, "modes", None)
    n = U.shape[0]
    if old is not None or labels is not None:
        car = carrier or (old[0].carrier if old else "frequency")
        ctr = [m.center for m in old] if old else [0.0] * n
        lab = list(labels) if labels is not None else list(range(n))
        out.modes = tuple(Mode(car, lab[k], center=float(np.abs(U[k]) ** 2 @ np.asarray(ctr)), basis=new_basis)
                          for k in range(n))
    return out


def schmidt(kernel: np.ndarray, carrier: str, *, n_modes: Optional[int] = None, convention: str = "amplitude",
            labels: Optional[Sequence] = None, center: float = 0.0) -> SchmidtResult:
    """Schmidt decomposition of a two-index kernel on any carrier.

    ``convention="amplitude"``: ``kernel`` is a (pure-state) joint amplitude,
    weights are the normalized squared singular values.  ``"intensity"``:
    ``kernel`` is a covariance matrix; it is normalized to a correlation
    kernel and the weights are its normalized singular values, the supermode
    convention of :func:`ultrafastq.expdesign.schmidt_mode_decomposition`.
    """
    validate_carrier(carrier)
    Kmat = np.asarray(kernel)
    if convention == "amplitude":
        U, s, Vt = np.linalg.svd(Kmat, full_matrices=False)
        lam = s ** 2
    elif convention == "intensity":
        C = np.asarray(Kmat, dtype=float)
        d = np.sqrt(np.clip(np.abs(np.diag(C)), 1e-300, None))
        U, s, Vt = np.linalg.svd(C / np.outer(d, d))
        lam = np.clip(s, 0.0, None)
    else:
        raise ValueError("convention must be 'amplitude' or 'intensity'")
    if lam.sum() <= 0:
        raise ValueError("kernel has no weight")
    lam = lam / lam.sum()
    K = float(lam.sum() ** 2 / np.sum(lam ** 2))
    if n_modes is not None:
        U, Vt, lam = U[:, :n_modes], Vt[:n_modes], lam[:n_modes]
    lab = list(labels) if labels is not None else list(range(len(lam)))
    spec = tuple(Mode(carrier, lab[k], center=float(center), basis="schmidt", meta={"weight": float(lam[k])})
                 for k in range(len(lam)))
    return SchmidtResult(lam, U, Vt.conj().T, K, convention, carrier, spec)


def supermodes(covariance: np.ndarray, carrier: str = "frequency", **kw: Any) -> SchmidtResult:
    """Supermode (intensity-covariance) Schmidt analysis on any carrier."""
    return schmidt(covariance, carrier, convention="intensity", **kw)


def mode_filter(overlap: float | np.ndarray, *, modes: Optional[ModeSpec] = None) -> Any:
    """Mode mismatch (a local oscillator overlapping the signal mode with |⟨u_LO|u⟩|² = overlap) as a loss channel."""
    from ..channels import GaussianChannel
    eta = np.atleast_1d(np.abs(np.asarray(overlap, dtype=float)))
    if np.any(eta > 1.0 + 1e-12) or np.any(eta < 0):
        raise ValueError("overlaps must lie in [0, 1]")
    ch = GaussianChannel.loss(list(np.clip(eta, 0.0, 1.0)), modes=modes)
    return GaussianChannel(ch.X, ch.Y, ch.d, modes=modes, name="mode_filter")


def mode_selective_povm(target: Mode, selectivity: float, *, base: Any) -> Any:
    """A quantum-pulse-gate-type measurement: the base POVM applied to ``target`` through a mode filter of the given
    selectivity (the fraction of the target mode the gate converts), refusing incompatible specs."""
    if not (0.0 <= selectivity <= 1.0):
        raise ValueError("selectivity must lie in [0, 1]")
    if base.modes is not None:
        require_compatible((target,), base.modes, what="target mode and base POVM")
    filt = mode_filter(selectivity, modes=(target,))
    out = base.with_pre(filt, prepend=True)
    out.meta["target"] = target
    out.meta["selectivity"] = float(selectivity)
    return out


__all__ = ["SchmidtResult", "overlap_matrix", "unitary_to_symplectic", "basis_change", "schmidt", "supermodes",
           "mode_filter", "mode_selective_povm"]
