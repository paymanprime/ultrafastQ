# SPDX-License-Identifier: MIT
"""Moment-matrix nonclassicality criteria (Vogel 2000; Shchukin & Vogel 2005): a negative minor of the matrix of
normally ordered moments witnesses nonclassicality. At second order the matrix is 3 × 3 in the basis (1, a, a†) and, for
Gaussian states, its determinant is negative exactly when the state is squeezed."""

from __future__ import annotations

from typing import Any

import numpy as np


def normally_ordered_moments(state: Any) -> dict:
    """⟨a⟩, ⟨a†a⟩, ⟨aa⟩ of a single-mode Gaussian state (or any state exposing ``moments()``)."""
    m = state.moments() if hasattr(state, "moments") else None
    if m is None:
        from ..gaussian_multimode import MultimodeGaussianState
        st = MultimodeGaussianState(np.asarray(state.mean, float), np.asarray(state.cov, float))
        from ..gaussian_multimode.harmonics import _complex_moments
        a, n, mm = _complex_moments(st)
        alpha, N, M = a[0], n[0, 0], mm[0, 0]
    else:
        alpha, N, M = m.alpha[0], m.normal[0, 0], m.pair[0, 0]
    return {"a": complex(alpha), "adag_a": complex(N) + abs(alpha) ** 2, "aa": complex(M) + complex(alpha) ** 2}


def moment_matrix(state: Any, order: int = 2) -> np.ndarray:
    """The 3 × 3 matrix of normally ordered moments ⟨:f†f:⟩ over f ∈ (1, a, a†)."""
    if order != 2:
        raise NotImplementedError("the second-order (3 x 3) moment matrix is implemented; higher orders need the moments beyond the Gaussian rung")
    mo = normally_ordered_moments(state)
    a, n, aa = mo["a"], mo["adag_a"], mo["aa"]
    return np.array([[1.0, a, np.conj(a)],
                     [np.conj(a), n, np.conj(aa)],
                     [a, aa, n]], dtype=complex)


def moment_matrix_witness(state: Any, order: int = 2) -> dict:
    """Negative determinant of the second-order moment matrix ⇒ nonclassical (squeezing); the value is the witness."""
    D = moment_matrix(state, order)
    det = float(np.real(np.linalg.det(D)))
    return {"determinant": det, "nonclassical": bool(det < -1e-12), "matrix": D}


__all__ = ["normally_ordered_moments", "moment_matrix", "moment_matrix_witness"]
