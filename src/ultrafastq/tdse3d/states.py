# SPDX-License-Identifier: MIT
"""Bound states of the radial Numerov Hamiltonians.

The effective Hamiltonian H_eff = M^-1 H_l is symmetric (see :mod:`grid`), so its lowest states follow from symmetric
shift-invert Lanczos (ARPACK) with the operator (H_eff - sigma)^-1 = (H_l - sigma M)^-1 M, applied by one tridiagonal
solve per iteration.  Eigenvectors are normalized in the plain inner product sum |phi|^2 dr = 1, with the sign fixed
(the largest component positive).
"""
from __future__ import annotations

from typing import Any, cast

import numpy as np
from scipy.linalg import solve_banded
from scipy.sparse.linalg import LinearOperator, eigsh

from .grid import RadialGrid

__all__ = ["bound_states", "radial_potential"]

#: The largest distance (hartree) of a model atom's valence level on the grid of a run from minus its ionization
#: potential. On converged grids the model potentials lie within 1 mHa of their ionization potentials; a grid that does
#: not resolve the core misses by tens of mHa (argon on the uniform grid: 117 mHa at dr = 0.1, 21 mHa at 0.05), and
#: the tunnelling rate depends exponentially on the level.
_VALENCE_LEVEL_TOLERANCE = 2e-3


def _check_valence_level(potential: Any, energy: float, grid_text: str) -> None:
    """Raise ``ValueError`` when the valence level ``energy`` of a model atom (a potential with ``valence`` and
    ``ionization_potential``) on a grid lies farther than 2 mHa from minus its ionization potential: such a grid
    does not carry the atom the potential models."""
    ip = float(potential.ionization_potential)
    if abs(float(energy) + ip) > _VALENCE_LEVEL_TOLERANCE:
        name = getattr(potential, "name", type(potential).__name__)
        raise ValueError(
            f"the valence level of {name} on {grid_text} is {float(energy):.4f} hartree, {1e3 * (float(energy) + ip):+.1f} mHa "
            f"from -Ip = {-ip:.4f} (tolerance {1e3 * _VALENCE_LEVEL_TOLERANCE:g} mHa): the grid does not resolve the core of "
            "the model potential, and the ionization rate depends exponentially on the level. The graded finite-element "
            "grid resolves it (tdse3d.TDSE3DFEDVR with its default elements, or TDSEAtom3D(radial='fedvr')), and so does a "
            "finer step of the uniform grid.")


def radial_potential(grid: RadialGrid, potential: Any, l: int, m: int = 0) -> np.ndarray:
    r = grid.r
    return cast(np.ndarray, potential.V(r) + l * (l + 1) / (2.0 * r**2))


def _banded(lower: np.ndarray, diag: np.ndarray, upper: np.ndarray) -> np.ndarray:
    ab = np.zeros((3, diag.size), dtype=np.result_type(lower, diag, upper))
    ab[0, 1:] = upper
    ab[1] = diag
    ab[2, :-1] = lower
    return ab


def _tri_mul(lower: np.ndarray, diag: np.ndarray, upper: np.ndarray, x: np.ndarray) -> np.ndarray:
    y: np.ndarray = diag * x
    y[:-1] += upper * x[1:]
    y[1:] += lower * x[:-1]
    return y


def bound_states(grid: RadialGrid, potential: Any, l: int, k: int = 1, sigma: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The k lowest bound states of partial wave l: energies (ascending) and reduced radial functions (k, N).

    On the uniform grid the three-point Laplacian converges as dr², with a large coefficient for a potential that is
    deep near the nucleus: argon's 3p level in the Tong-Lin potential is −0.6965, −0.6007 and −0.5813 at dr = 0.1, 0.05
    and 0.02 against −0.5797 on the graded FE-DVR grid (:func:`~ultrafastq.tdse3d.fedvr_bound_states`) and the measured
    0.5792 (stated), while hydrogen's 1s is −0.500009 at dr = 0.1. Use the
    FE-DVR grid for many-electron atoms."""
    V = radial_potential(grid, potential, l)
    Hl, Hd, Hu = grid.hamiltonian_bands(V, l)
    Ml, Md, Mu = grid.m_bands(l)
    if sigma is None:
        ip = getattr(potential, "ionization_potential", None) or 0.5
        sigma = -1.2 * float(ip)
    shifted = _banded(Hl - sigma * Ml, Hd - sigma * Md, Hu - sigma * Mu)
    m_ab = _banded(Ml, Md, Mu)
    n = grid.n

    def h_eff(x: np.ndarray) -> np.ndarray:
        return cast(np.ndarray, solve_banded((1, 1), m_ab, _tri_mul(Hl, Hd, Hu, x)))

    def op_inv(y: np.ndarray) -> np.ndarray:
        return cast(np.ndarray, solve_banded((1, 1), shifted, _tri_mul(Ml, Md, Mu, y)))
    A = LinearOperator((n, n), matvec=h_eff, dtype=float)
    OPinv = LinearOperator((n, n), matvec=op_inv, dtype=float)
    vals, vecs = eigsh(A, k=int(k), sigma=float(sigma), which="LM", OPinv=OPinv, tol=1e-14, maxiter=20000,
                       v0=np.random.default_rng(0).standard_normal(n))  # a fixed start vector: without one ARPACK draws a random start, and the result repeats only to round-off
    order = np.argsort(vals)
    vals, vecs = vals[order], vecs[:, order].T
    out = []
    for v in vecs:
        v = v / np.sqrt(np.sum(v**2) * grid.dr)
        v = v * np.sign(v[np.argmax(np.abs(v))])
        out.append(v)
    return vals, np.array(out)
