# SPDX-License-Identifier: MIT
"""Hybrid propagation: closed-system evolution of matter ⊗ field with a recorded step convergence."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
from scipy.linalg import expm
from scipy.sparse import csr_matrix, identity, kron
from scipy.sparse.linalg import expm_multiply

from ..capability import UnsupportedCapability
from ..numerics import ConvergenceReport
from .spec import FieldSpec, Frame, MatterSpec
from .state import HybridDiagnostics, HybridState


def field_operators(dim: int) -> tuple:
    a = np.diag(np.sqrt(np.arange(1, dim)), 1).astype(complex)
    return a, a.conj().T


@dataclass(frozen=True)
class HybridGenerator:
    """H(t) = H_matter(t) ⊗ 1 + 1 ⊗ H_field + Σ_k g_k C_k^matter ⊗ C_k^field (closed system)."""

    matter: MatterSpec
    field: FieldSpec
    h_matter: Callable[[float], np.ndarray]
    h_field: np.ndarray
    couplings: tuple = ()               # ((g, C_matter, C_field), ...)
    frame: Frame = Frame.LAB
    dissipators: tuple = field(default=())

    def __post_init__(self) -> None:
        if self.dissipators:
            raise UnsupportedCapability("dissipative hybrid dynamics arrive with the open-system core")

    def full(self, t: float) -> np.ndarray:
        dm, df = self.matter.dim, self.field.dim
        H = np.kron(np.asarray(self.h_matter(t), dtype=complex), np.eye(df)) + np.kron(np.eye(dm), np.asarray(self.h_field, dtype=complex))
        for g, Cm, Cf in self.couplings:
            H = H + complex(g) * np.kron(np.asarray(Cm, dtype=complex), np.asarray(Cf, dtype=complex))
        return H

    def sparse(self, t: float) -> csr_matrix:
        dm, df = self.matter.dim, self.field.dim
        H = kron(csr_matrix(np.asarray(self.h_matter(t), dtype=complex)), identity(df, dtype=complex, format="csr")) \
            + kron(identity(dm, dtype=complex, format="csr"), csr_matrix(np.asarray(self.h_field, dtype=complex)))
        for g, Cm, Cf in self.couplings:
            H = H + complex(g) * kron(csr_matrix(np.asarray(Cm, dtype=complex)), csr_matrix(np.asarray(Cf, dtype=complex)))
        return H.tocsr()


def _step(psi: np.ndarray, H: Any, dt: float, method: str) -> np.ndarray:
    if method == "expm":
        return expm(-1j * dt * H) @ psi
    if method == "krylov":
        return expm_multiply(-1j * dt * H, psi)
    raise ValueError("method must be 'expm', 'krylov' or 'auto'")


def propagate(state: HybridState, generator: HybridGenerator, t: np.ndarray, *, method: str = "auto",
              store: bool = False, observables: Optional[dict] = None) -> HybridState | dict:
    """Midpoint (second-order Magnus) propagation of a pure hybrid state on the grid ``t``.

    ``method="expm"`` builds dense exponentials (small systems), ``"krylov"``
    uses sparse expm-multiply (ladders and large cutoffs); ``"auto"`` picks by
    dimension.  With ``observables`` (name -> full-space operator) the
    expectation values along the grid are returned as well.
    """
    if not state.pure:
        raise UnsupportedCapability("propagate evolves pure states; mixed hybrid states arrive with the open-system core")
    t = np.asarray(t, dtype=float)
    d = state.matter.dim * state.field.dim
    if method == "auto":
        method = "expm" if d <= 256 else "krylov"
    psi = state.data.copy()
    expect = {k: [] for k in (observables or {})}
    history = [psi.copy()] if store else []
    for k in range(1, t.size):
        dt = t[k] - t[k - 1]
        tm = 0.5 * (t[k] + t[k - 1])
        H = generator.full(tm) if method == "expm" else generator.sparse(tm)
        psi = _step(psi, H, dt, method)
        if store:
            history.append(psi.copy())
        for name, op in (observables or {}).items():
            expect[name].append(complex(np.vdot(psi, op @ psi)))
    out = HybridState(psi, state.matter, state.field, pure=True)
    if observables or store:
        return {"state": out, "history": history, "expect": {k: np.array(v) for k, v in expect.items()}, "method": method}
    return out


def propagate_converged(state: HybridState, generator: HybridGenerator, t_end: float, pts_per_unit: tuple,
                        observable: Callable[[HybridState], float], tol: float = 1e-4, **kw: Any) -> tuple:
    """Refine the time step until ``observable`` of the final state is stable; the report goes into the diagnostics."""
    from ..numerics import refine
    results = {}

    def run(n):
        grid = np.linspace(0.0, t_end, int(n) + 1)
        results[int(n)] = propagate(state, generator, grid, **kw)
        return float(observable(results[int(n)]))

    rep: ConvergenceReport = refine(run, "points", list(pts_per_unit), tol)
    final = results[int(rep.history[-1][0])]
    d = final.diagnostics
    final.diagnostics = HybridDiagnostics(d.matter_rank, d.matter_rank_residual, d.field_top_population, d.frame_residual,
                                          d.backend, rep)
    return final, rep


__all__ = ["field_operators", "HybridGenerator", "propagate", "propagate_converged"]
