# SPDX-License-Identifier: MIT
"""Mode registry and algebra (level 1): carriers, labelled mode specs, compatibility, Schmidt and basis changes."""

from .algebra import (
    SchmidtResult,
    basis_change,
    mode_filter,
    mode_selective_povm,
    overlap_matrix,
    schmidt,
    supermodes,
    unitary_to_symplectic,
)
from .spatiotemporal import separable_mode, spatiotemporal_overlap, stov_mode, stov_schmidt
from .spec import (
    CARRIERS,
    CompatibilityReport,
    Mode,
    ModeSpec,
    carrier_rule,
    compatible,
    harmonic_spec,
    merge,
    oam_spec,
    polarization_spec,
    register_carrier,
    require_compatible,
    schmidt_spec,
    validate_carrier,
)
from .temporal import (
    QuantumPulseGate,
    hermite_gauss_modes,
    multi_output_qpg,
    selectivity_vs_gate_width,
    temporal_profile,
    temporal_schmidt_modes,
)

__all__ = ["CARRIERS", "Mode", "ModeSpec", "CompatibilityReport", "validate_carrier", "harmonic_spec", "schmidt_spec",
           "oam_spec", "polarization_spec", "merge", "compatible", "require_compatible", "SchmidtResult",
           "overlap_matrix", "unitary_to_symplectic", "basis_change", "schmidt", "supermodes", "mode_filter",
           "mode_selective_povm", "register_carrier", "carrier_rule", "QuantumPulseGate", "hermite_gauss_modes", "separable_mode", "spatiotemporal_overlap", "stov_mode", "stov_schmidt",
           "multi_output_qpg", "selectivity_vs_gate_width", "temporal_schmidt_modes", "temporal_profile"]
