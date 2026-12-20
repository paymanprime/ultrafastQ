# SPDX-License-Identifier: MIT
"""Frames for the field part of a hybrid state: the displaced frame for bright modes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from ..capability import ConventionMismatch
from .spec import FieldSpec, Frame
from .state import HybridState


def displacement_operator(alpha: complex, dim: int) -> np.ndarray:
    a = np.diag(np.sqrt(np.arange(1, dim)), 1).astype(complex)
    return expm(alpha * a.conj().T - np.conj(alpha) * a)


@dataclass(frozen=True)
class FrameTransform:
    """D(−α) on the field: the state's field mean is removed, and observables are reported in the lab frame."""

    alpha: complex

    def forward(self, state: HybridState) -> HybridState:
        if state.field.frame is Frame.DISPLACED:
            raise ConventionMismatch("state is already in the displaced frame")
        D = displacement_operator(-self.alpha, state.field.dim)
        full = np.kron(np.eye(state.matter.dim), D)
        spec = FieldSpec(state.field.rep, state.field.modes, state.field.dims, Frame.DISPLACED, complex(self.alpha))
        data = full @ state.data if state.pure else full @ state.data @ full.conj().T
        return HybridState(data, state.matter, spec, pure=state.pure)

    def inverse(self, state: HybridState) -> HybridState:
        if state.field.frame is not Frame.DISPLACED:
            raise ConventionMismatch("state is not in the displaced frame")
        D = displacement_operator(self.alpha, state.field.dim)
        full = np.kron(np.eye(state.matter.dim), D)
        spec = FieldSpec(state.field.rep, state.field.modes, state.field.dims, Frame.LAB, None)
        data = full @ state.data if state.pure else full @ state.data @ full.conj().T
        return HybridState(data, state.matter, spec, pure=state.pure)

    def residual(self, state: HybridState) -> float:
        return float(state.diagnostics.frame_residual)


__all__ = ["displacement_operator", "FrameTransform"]
