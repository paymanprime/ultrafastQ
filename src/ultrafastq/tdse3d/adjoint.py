# SPDX-License-Identifier: MIT
"""Adjoint gradients of the 3D propagation with respect to the field.

**The discrete propagator.**  :class:`fedvr.TDSE3DFEDVR` advances the partial waves in the length gauge by

    U_k = A G(E_k) A,      A = (1 + i a H)^-1 (1 - i a H)  (every l),      G(E) = S_e(E, h/2) S_o(E, h) S_e(E, h/2),

with H = T + V + V_abs complex symmetric (the FE-DVR kinetic matrix is real symmetric, the potentials and the absorber
diagonal) and S_e, S_o the exact 2 x 2 rotations exp(-i E tau r c_l sigma_x) of the even and odd l-pairs.  Both factors
are complex symmetric and G is a palindrome, so U_k^dagger v = conj(U_k conj v): the adjoint state runs backwards
through the forward step itself, without new kernels.

**The gradient.**  For J = <phi_N| O |phi_N> with O Hermitian and the field samples E_k (one per step, at its midpoint),

    dJ/dE_k = 2 Re <A^dagger mu_{k+1} | dG/dE (E_k) | A phi_k>,      mu_N = O phi_N,  mu_k = U_k^dagger mu_{k+1},

and dG/dE is the sum of the three factors' derivatives, dS_x(E, tau)/dE = -i tau r C_x S_x (C_x the pair coupling
r c_l, which commutes with S_x).  The gradient is that of the discrete scheme: finite differences of the propagation
reproduce it to their own truncation error, and the derivative with respect to any pulse parameter p follows by the
chain rule, sum_k dJ/dE_k dE_k/dp.  The cost is one forward propagation that keeps A phi_k (L x N numbers per step) and
one backward propagation.

Objectives: ``"ground"`` (the population of the initial state), ``"norm"`` (the norm left inside the absorber),
``"dipole"`` (<r cos theta> at the end), or a callable phi -> (J, O phi).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable, Optional, Union, cast

import numpy as np

from .propagate import HAVE_NUMBA, _angular_numpy

if TYPE_CHECKING:
    from .fedvr import TDSE3DFEDVR, FEDVRAtomicPropagator

_pairs: Callable[[np.ndarray, np.ndarray, np.ndarray, float, float, int], None]
if HAVE_NUMBA:
    from .propagate import _angular_numba as _pairs
else:                                                                 # pragma: no cover
    _pairs = _angular_numpy

__all__ = ["fedvr_propagate_samples", "fedvr_field_gradient"]


def _prepare(solver: TDSE3DFEDVR, h: float) -> tuple[FEDVRAtomicPropagator, np.ndarray]:
    from .fedvr import FEDVRAtomicPropagator
    r = solver.grid.r
    V_full = np.array([solver.potential.V(r) + l * (l + 1) / (2 * r**2) + solver.V_abs for l in solver.l_values])
    return FEDVRAtomicPropagator(solver.grid, V_full, 0.5 * float(h)), r


def _G(phi: np.ndarray, r: np.ndarray, c: np.ndarray, E: float, h: float) -> None:
    """The dipole step in place (``propagate.length_gauge_step``)."""
    _pairs(phi, r, c, E, 0.5 * h, 0)
    _pairs(phi, r, c, E, h, 1)
    _pairs(phi, r, c, E, 0.5 * h, 0)


def _C(phi: np.ndarray, r: np.ndarray, c: np.ndarray, tau: float, start: int) -> np.ndarray:
    """-i tau r C_x phi for the pairs (k, k + 1), k = start, start + 2, ... (zero outside the pairs)."""
    out = np.zeros_like(phi)
    k = np.arange(start, phi.shape[0] - 1, 2)
    if k.size:
        f = -1j * tau * np.outer(c[k], r)
        out[k] = f * phi[k + 1]
        out[k + 1] = f * phi[k]
    return out


def _dG(psi: np.ndarray, r: np.ndarray, c: np.ndarray, E: float, h: float) -> np.ndarray:
    """dG/dE psi for G = S_e(h/2) S_o(h) S_e(h/2) (operators applied right to left)."""
    a = psi.copy()
    _pairs(a, r, c, E, 0.5 * h, 0)                                  # S_e psi
    t3 = _C(a, r, c, 0.5 * h, 0)                                    # dS_e psi
    _pairs(t3, r, c, E, h, 1)
    _pairs(t3, r, c, E, 0.5 * h, 0)                                 # S_e S_o dS_e psi
    b = a.copy()
    _pairs(b, r, c, E, h, 1)                                        # S_o S_e psi
    t2 = _C(b, r, c, h, 1)                                          # dS_o S_e psi
    _pairs(t2, r, c, E, 0.5 * h, 0)                                 # S_e dS_o S_e psi
    _pairs(b, r, c, E, 0.5 * h, 0)                                  # G psi
    t1 = _C(b, r, c, 0.5 * h, 0)                                    # dS_e G psi
    return cast(np.ndarray, t1 + t2 + t3)


def fedvr_propagate_samples(solver: TDSE3DFEDVR, E: np.ndarray, h: float, *,
                            keep: bool = False) -> Union[np.ndarray, tuple[np.ndarray, Optional[list[np.ndarray]]]]:
    """Propagate the solver's initial state through the field samples ``E`` (one per step of length ``h``, length
    gauge); returns the final state, and with ``keep`` also the states A phi_k before every dipole step."""
    ap, r = _prepare(solver, h)
    phi = np.zeros((len(solver.l_values), solver.grid.n), complex)
    phi[solver.l_init - abs(solver.m)] = solver.phi_init
    kept: Optional[list[np.ndarray]] = [] if keep else None
    for Ek in np.asarray(E, float):
        ap(phi)
        if kept is not None:
            kept.append(phi.copy())
        _G(phi, r, solver.c, float(Ek), float(h))
        ap(phi)
    return (phi, kept) if keep else phi


def _objective(solver: TDSE3DFEDVR, objective: Union[str, Callable[[np.ndarray], tuple[float, np.ndarray]]], phi: np.ndarray,
               r: np.ndarray) -> tuple[float, np.ndarray]:
    if callable(objective):
        return objective(phi)
    if objective == "ground":
        i0 = solver.l_init - abs(solver.m)
        amp = np.vdot(solver.phi_init, phi[i0])
        O = np.zeros_like(phi)
        O[i0] = solver.phi_init * amp
        return float(abs(amp) ** 2), O
    if objective == "norm":
        return float(np.sum(np.abs(phi) ** 2)), phi.copy()
    if objective == "dipole":
        c = solver.c
        O = np.zeros_like(phi)
        O[1:] += (c[:, None] * r[None, :]) * phi[:-1]
        O[:-1] += (c[:, None] * r[None, :]) * phi[1:]
        return float(np.real(np.vdot(phi, O))), O
    raise ValueError("objective is 'ground', 'norm', 'dipole' or a callable phi -> (J, O phi)")


def fedvr_field_gradient(solver: TDSE3DFEDVR, E: np.ndarray, h: float,
                         objective: Union[str, Callable[[np.ndarray], tuple[float, np.ndarray]]] = "ground") -> dict[str, Any]:
    """J = <phi_N| O |phi_N> and its gradient dJ/dE_k with respect to every field sample (module docstring)."""
    E = np.asarray(E, float)
    phi, kept = cast(tuple[np.ndarray, list[np.ndarray]], fedvr_propagate_samples(solver, E, h, keep=True))
    ap, r = _prepare(solver, h)
    J, mu = _objective(solver, objective, phi, r)
    grad = np.empty(E.size)
    c = solver.c
    for k in range(E.size - 1, -1, -1):
        nu = np.conj(mu)                                            # A^dagger mu = conj(A conj mu)
        ap(nu)
        nu = np.conj(nu)
        grad[k] = 2.0 * float(np.real(np.vdot(nu, _dG(kept[k], r, c, float(E[k]), float(h)))))
        w = np.conj(nu)                                             # mu_k = A^dagger G^dagger nu = conj(A G conj nu)
        _G(w, r, c, float(E[k]), float(h))
        ap(w)
        mu = np.conj(w)
    return {"J": J, "gradient": grad, "phi_final": phi, "steps": int(E.size), "h": float(h)}
