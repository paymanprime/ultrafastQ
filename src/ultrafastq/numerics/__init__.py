# SPDX-License-Identifier: MIT
"""Numerics services (level 0): quadrature, grids, convergence and truncation guards."""

from .backends import (
    BackendInfo,
    backend_report,
    batched,
    certification_allowed,
    contract_order2,
    current_backend,
    set_backend,
    xp,
)
from .convergence import ConvergenceReport, refine, richardson
from .grids import (
    NyquistReport,
    ResolutionReport,
    cdf_midpoint_nodes,
    gaussian_phase_nodes,
    nyquist_report,
    resolution_report,
    size_for,
)
from .propagators import (
    FieldHamiltonian,
    adaptive_propagate,
    arnoldi_expm,
    chebyshev_expm,
    convergence_order,
    lanczos_expm,
    lanczos_expm_fixed,
    magnus_step,
    propagate,
)
from .quadrature import double, integrate, weights
from .restoration import RestorationReport, minimal_noise, physicality_margin
from .truncation import TruncationReport, component_guard, fock_guard, rank_guard

__all__ = ["weights", "integrate", "double", "size_for", "NyquistReport", "nyquist_report", "ResolutionReport",
           "resolution_report", "ConvergenceReport", "refine", "richardson", "TruncationReport", "fock_guard",
           "component_guard", "rank_guard", "BackendInfo", "backend_report", "set_backend", "current_backend", "xp",
           "certification_allowed", "batched", "contract_order2", "RestorationReport", "minimal_noise", "physicality_margin", "cdf_midpoint_nodes",
           # the Gaussian random-phase nodes (exact phase averages for the stochastic channels)
           "gaussian_phase_nodes",
           # the shared propagators
           "FieldHamiltonian", "lanczos_expm", "lanczos_expm_fixed", "chebyshev_expm", "magnus_step", "propagate",
           "adaptive_propagate", "convergence_order",
           # the general (Arnoldi) Krylov exponential (the irECS step)
           "arnoldi_expm"]
