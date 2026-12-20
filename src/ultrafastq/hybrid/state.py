# SPDX-License-Identifier: MIT
"""The hybrid state: matter ⊗ field, dense with a Schmidt view, carrying its truncation evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from ..capability import Budget, BudgetExceeded, ConventionMismatch
from ..states.protocol import Moments, StateMethods
from .spec import FieldSpec, Frame, MatterSpec


@dataclass(frozen=True)
class HybridDiagnostics:
    matter_rank: int
    matter_rank_residual: float
    field_top_population: float
    frame_residual: float
    backend: str
    step_convergence: Optional[Any] = None


class HybridState(StateMethods):
    """A pure (vector) or mixed (density-matrix) state on H_matter ⊗ H_field.

    The field part is truncated to ``field.dims``; every construction records the population of the top Fock level, the
    Schmidt rank across the matter|field cut and the residual mean after a frame displacement. It implements
    :class:`ultrafastq.states.protocol.StateProtocol` (``moments``, ``reduced``, ``apply``, ``probability``, ``to``).
    """

    def __init__(self, data: np.ndarray, matter: MatterSpec, field: FieldSpec, *, pure: Optional[bool] = None,
                 budget: Optional[Budget] = None, rank_tol: float = 1e-10):
        arr = np.asarray(data, dtype=complex)
        d = matter.dim * field.dim
        if budget is not None and budget.fock_dimension is not None and field.dim > budget.fock_dimension:
            raise BudgetExceeded(f"field dimension {field.dim} exceeds the budget {budget.fock_dimension}; "
                                 "use Frame.DISPLACED for a bright mode or a structured backend")
        if pure is None:
            pure = arr.ndim == 1
        if pure and arr.shape != (d,):
            raise ConventionMismatch(f"state vector must have length {d} = {matter.dim} x {field.dim}, got {arr.shape}")
        if not pure and arr.shape != (d, d):
            raise ConventionMismatch(f"density matrix must be {d} x {d}, got {arr.shape}")
        self.data = arr
        self.matter = matter
        self.field = field
        self.pure = bool(pure)
        self.rank_tol = float(rank_tol)
        self.modes = field.modes
        self.diagnostics = self._diagnose()

    # ---- construction ----------------------------------------------------------------------------------------
    @classmethod
    def product(cls, matter_state: np.ndarray, field_state: np.ndarray, matter: MatterSpec, field: FieldSpec,
                **kw: Any) -> "HybridState":
        m = np.asarray(matter_state, dtype=complex)
        f = np.asarray(field_state, dtype=complex)
        if m.ndim == 1 and f.ndim == 1:
            return cls(np.kron(m, f), matter, field, pure=True, **kw)
        mm = np.outer(m, m.conj()) if m.ndim == 1 else m
        ff = np.outer(f, f.conj()) if f.ndim == 1 else f
        return cls(np.kron(mm, ff), matter, field, pure=False, **kw)

    @classmethod
    def from_qobj(cls, q: Any, matter: MatterSpec, field: FieldSpec, **kw: Any) -> "HybridState":
        arr = np.asarray(q.full())
        if q.isket:
            return cls(arr.ravel(), matter, field, pure=True, **kw)
        return cls(arr, matter, field, pure=False, **kw)

    # ---- views -------------------------------------------------------------------------------------------------
    @property
    def dims(self) -> tuple:
        return (self.matter.dim, self.field.dim)

    def density_matrix(self) -> np.ndarray:
        return np.outer(self.data, self.data.conj()) if self.pure else self.data

    def tensor(self) -> np.ndarray:
        """The pure state as a (d_matter, d_field) matrix."""
        if not self.pure:
            raise ConventionMismatch("tensor() is defined for pure states")
        return self.data.reshape(self.dims)

    def schmidt(self) -> tuple:
        """Schmidt weights across the matter|field cut (pure states)."""
        s = np.linalg.svd(self.tensor(), compute_uv=False)
        w = s**2
        return w / w.sum()

    def trace(self) -> float:
        return float(np.real(np.vdot(self.data, self.data))) if self.pure else float(np.real(np.trace(self.data)))

    def _diagnose(self) -> HybridDiagnostics:
        dm_f, dm_m = self.field.dim, self.matter.dim
        if self.pure:
            w = self.schmidt()
            rank = int(np.count_nonzero(w > self.rank_tol))
            residual = float(w[rank:].sum())
            top = float(np.sum(np.abs(self.tensor()[:, -1]) ** 2))
        else:
            rho = self.data
            idx = np.arange(dm_m) * dm_f + (dm_f - 1)
            top = float(np.real(np.trace(rho[np.ix_(idx, idx)])))
            rank, residual = -1, float("nan")
        res = 0.0
        if self.field.frame is Frame.DISPLACED:
            a, _ = self._field_ops()
            raw = abs(complex(np.trace(self.reduced_field_dm() @ a)))       # the mean left inside the frame
            res = float(raw / max(abs(self.field.displacement or 0.0), 1e-300))
        return HybridDiagnostics(rank, residual, top, res, "dense")

    # ---- moments of the field ----------------------------------------------------------------------------------
    def _field_ops(self) -> tuple:
        d = self.field.dim
        a = np.diag(np.sqrt(np.arange(1, d)), 1).astype(complex)
        return a, a.conj().T

    def expect_field(self, op: np.ndarray) -> complex:
        rho_f = self.reduced_field_dm()
        return complex(np.trace(rho_f @ op))

    def reduced_field_dm(self) -> np.ndarray:
        if self.pure:
            T = self.tensor()
            return T.T @ T.conj()                      # ρ_f[i, j] = Σ_m ψ_{m i} ψ*_{m j}
        rho = self.data.reshape(self.matter.dim, self.field.dim, self.matter.dim, self.field.dim)
        return np.einsum("mimj->ij", rho)

    def reduced_matter_dm(self) -> np.ndarray:
        if self.pure:
            T = self.tensor()
            return T @ T.conj().T
        rho = self.data.reshape(self.matter.dim, self.field.dim, self.matter.dim, self.field.dim)
        return np.einsum("imjm->ij", rho)

    def field_moments(self) -> Moments:
        """Displacement, normal and pair moments of the (single) field mode, in the lab frame when displaced."""
        a, ad = self._field_ops()
        rho = self.reduced_field_dm()
        mean_a = complex(np.trace(rho @ a))
        aa = complex(np.trace(rho @ a @ a))
        n = float(np.real(np.trace(rho @ ad @ a)))
        if self.field.frame is Frame.DISPLACED and self.field.displacement is not None:
            al = complex(self.field.displacement)
            aa = aa + 2 * al * mean_a + al**2
            n = n + 2 * np.real(np.conj(al) * mean_a) + abs(al) ** 2
            mean_a = mean_a + al
        N = n - abs(mean_a) ** 2
        M = aa - mean_a**2
        return Moments(np.array([mean_a]), np.array([[N]], dtype=complex), np.array([[M]], dtype=complex), 2, self.modes)

    def moments(self, order: int = 2) -> Moments:
        return self.field_moments()

    def reduced(self, keep: str) -> np.ndarray:
        """The reduced density matrix of ``"matter"`` or of the ``"field"`` (in the field's own basis and frame)."""
        if keep == "matter":
            return self.reduced_matter_dm()
        if keep == "field":
            return self.reduced_field_dm()
        raise ValueError(f"keep must be 'matter' or 'field', not {keep!r}")

    def third_cumulant_mixed(self) -> complex:
        """κ₂₁ = ⟨δa† δa δa⟩ of the field (lab frame when displaced)."""
        a, ad = self._field_ops()
        rho = self.reduced_field_dm()
        m1 = complex(np.trace(rho @ a))
        n_full = complex(np.trace(rho @ ad @ a))
        m2 = complex(np.trace(rho @ a @ a))
        m21 = complex(np.trace(rho @ ad @ a @ a))
        if self.field.frame is Frame.DISPLACED and self.field.displacement is not None:
            al = complex(self.field.displacement)
            m21 = m21 + np.conj(al) * m2 + 2 * al * n_full + 2 * al * np.conj(al) * m1 + al**2 * np.conj(m1) + np.conj(al) * al**2
            n_full = n_full + np.conj(al) * m1 + al * np.conj(m1) + abs(al) ** 2
            m2 = m2 + 2 * al * m1 + al**2
            m1 = m1 + al
        return m21 - np.conj(m1) * m2 - 2 * m1 * n_full + 2 * abs(m1) ** 2 * m1

    def third_cumulant(self) -> complex:
        a, _ = self._field_ops()
        rho = self.reduced_field_dm()
        m1 = complex(np.trace(rho @ a))
        m2 = complex(np.trace(rho @ a @ a))
        m3 = complex(np.trace(rho @ a @ a @ a))
        if self.field.frame is Frame.DISPLACED and self.field.displacement is not None:
            al = complex(self.field.displacement)
            m3 = m3 + 3 * al * m2 + 3 * al**2 * m1 + al**3
            m2 = m2 + 2 * al * m1 + al**2
            m1 = m1 + al
        return m3 - 3 * m2 * m1 + 2 * m1**3

    def __repr__(self) -> str:
        return f"HybridState(dims={self.dims}, pure={self.pure}, frame={self.field.frame.value})"


__all__ = ["HybridDiagnostics", "HybridState"]
