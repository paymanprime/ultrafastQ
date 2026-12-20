# SPDX-License-Identifier: MIT
"""Frequency combs as multimode Gaussian resources: SPOPO supermodes, cluster states by basis change, nullifier
variances as observables — assembly on the Gaussian core and the mode algebra."""

from __future__ import annotations

from typing import Any, Hashable, Optional, Sequence, Union

import numpy as np

from ..modes import Mode, unitary_to_symplectic
from .core import MultimodeGaussianState, squeezer_symplectic


def _swap_xp(n: int, k: int) -> np.ndarray:
    """Rotation by pi/2 of mode k (x -> p, p -> -x): a symplectic that exchanges the squeezed quadrature."""
    S = np.eye(2 * n)
    S[2 * k, 2 * k] = 0.0
    S[2 * k, 2 * k + 1] = 1.0
    S[2 * k + 1, 2 * k] = -1.0
    S[2 * k + 1, 2 * k + 1] = 0.0
    return S


def spopo_supermode_state(squeezings: Union[Sequence[float], np.ndarray], *, omega0: float, spacing: float, phases: Optional[Sequence[float]] = None,
                          labels: Optional[Sequence[Hashable]] = None) -> MultimodeGaussianState:
    """A synchronously pumped OPO below threshold as independently squeezed supermodes (the Schmidt/supermode picture
    of the comb: r_k per supermode, every supermode squeezed in p when ``phases`` is omitted)."""
    r = np.asarray(squeezings, float)
    n = r.size
    ph = np.asarray(phases, float) if phases is not None else np.zeros(n)
    st = MultimodeGaussianState.vacuum(n).apply_symplectic(squeezer_symplectic(list(r), list(ph)))
    if phases is None:                                   # prepare every supermode squeezed in p (the cluster's input)
        cov = np.asarray(st.cov, float)
        for k in range(n):
            if cov[2 * k + 1, 2 * k + 1] > cov[2 * k, 2 * k]:
                st = st.apply_symplectic(_swap_xp(n, k))
    lab = list(labels) if labels is not None else list(range(n))
    st.modes = tuple(Mode("frequency", lab[k], center=float(omega0) + k * float(spacing), basis="supermode",
                          meta={"squeezing": float(r[k]), "phase": float(ph[k])}) for k in range(n))
    return st


def cz_shear_symplectic(adjacency: np.ndarray) -> np.ndarray:
    """The C_Z network of a graph: x_k → x_k, p_k → p_k + Σ_j A_kj x_j (xpxp ordering)."""
    A = np.asarray(adjacency, float)
    n = A.shape[0]
    S = np.eye(2 * n)
    for k in range(n):
        for j in range(n):
            S[2 * k + 1, 2 * j] += A[k, j]
    return S


def cluster_state(supermode_state: MultimodeGaussianState, adjacency: np.ndarray, *, labels: Optional[Sequence[Hashable]] = None) -> dict[str, Any]:
    """A CV cluster state from p-squeezed supermodes by the C_Z network of the graph (Menicucci et al. 2006).

    With adjacency A (symmetric, zero diagonal) the nullifiers δ_k = p_k − Σ_j A_kj x_j of the output are the
    squeezed input quadratures, so Var(δ_k) = e^{−2r_k}/2 exactly; the C_Z network is an active Gaussian
    operation applied with ``apply_symplectic`` (the comb's supermodes are prepared squeezed in p).
    """
    A = np.asarray(adjacency, float)
    n = A.shape[0]
    if supermode_state.n_modes != n:
        raise ValueError("adjacency size must equal the number of supermodes")
    if not np.allclose(A, A.T) or np.any(np.diag(A) != 0):
        raise ValueError("adjacency must be symmetric with zero diagonal")
    out = supermode_state.apply_symplectic(cz_shear_symplectic(A))
    lab = list(labels) if labels is not None else [f"node{k}" for k in range(n)]
    out.modes = tuple(Mode("frequency", lab[k], center=float(supermode_state.modes[k].center) if supermode_state.modes else 0.0,
                           basis="cluster", meta={"degree": int(A[k].sum())}) for k in range(n))
    return {"state": out, "symplectic": cz_shear_symplectic(A), "nullifier_variances": nullifier_variances(out, A), "adjacency": A}


def nullifier_variances(state: MultimodeGaussianState, adjacency: np.ndarray) -> np.ndarray:
    """Var(p_k − Σ_j A_kj x_j) for every node: the cluster-state witness (vacuum level 1/2 each)."""
    A = np.asarray(adjacency, float)
    n = A.shape[0]
    cov = np.asarray(state.cov, float)
    out = np.zeros(n)
    for k in range(n):
        v = np.zeros(2 * n)
        v[2 * k + 1] = 1.0
        for j in range(n):
            v[2 * j] -= A[k, j]
        out[k] = float(v @ cov @ v)
    return out


def comb_covariance_from_jsa(jsa: np.ndarray, gain: float, *, omega0: float, spacing: float, n_modes: int = 6) -> MultimodeGaussianState:
    """The comb's Gaussian state from a joint spectral amplitude at a given gain: Schmidt modes squeezed by
    r_k = gain·sqrt(λ_k) (the low-gain supermode picture), labelled by their spectral centres."""
    from ..modes import schmidt
    res = schmidt(np.asarray(jsa), "frequency", n_modes=n_modes, convention="amplitude")
    r = float(gain) * np.sqrt(res.weights)
    return spopo_supermode_state(r, omega0=omega0, spacing=spacing)


def graph_unitary_is_passive(unitary: np.ndarray) -> bool:
    S = unitary_to_symplectic(np.asarray(unitary))
    from ..conventions import omega
    n = S.shape[0] // 2
    return bool(np.allclose(S @ omega(n) @ S.T, omega(n), atol=1e-10))


__all__ = ["spopo_supermode_state", "cz_shear_symplectic", "cluster_state", "nullifier_variances", "comb_covariance_from_jsa", "graph_unitary_is_passive"]
