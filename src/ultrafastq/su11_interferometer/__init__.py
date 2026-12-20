# SPDX-License-Identifier: MIT
"""SU(1,1)/nonlinear-interferometer metrology: Yurke dark-fringe
Heisenberg scaling, gain-unbalanced detection-loss tolerance
(Manceau/Frascella), exact Gaussian-covariance implementation."""
from .advanced import (
    adaptive_bayesian_phase,
    hybrid_su11_su2_state,
    multiparameter_bound,
    qfi_matrix,
    seeded_su11_state,
    su11_spectroscopy,
    truncated_su11_cfi,
    truncated_su11_state,
)
from .fisher import (
    classical_fisher_information,
    fisher_summary,
    gaussian_qfi,
    qfi_autodiff,
    quantum_fisher_information,
    su11_covariance_jax,
)
from .su11 import (
    heisenberg_limit,
    loss_tolerance_curve,
    phase_sensitivity,
    snr_enhancement,
    su11_state,
)

__all__ = [
    "qfi_autodiff", "su11_covariance_jax",
    "adaptive_bayesian_phase", "hybrid_su11_su2_state", "multiparameter_bound", "qfi_matrix", "seeded_su11_state",
    "su11_spectroscopy", "truncated_su11_cfi", "truncated_su11_state",
    "classical_fisher_information", "fisher_summary",
    "gaussian_qfi", "quantum_fisher_information",
    "heisenberg_limit", "loss_tolerance_curve", "phase_sensitivity",
    "snr_enhancement", "su11_state",
]
