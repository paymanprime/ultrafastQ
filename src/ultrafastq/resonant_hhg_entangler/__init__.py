# SPDX-License-Identifier: MIT
"""Resonant-media massively-entangled harmonics: dressed-state bridge
channel, pump-shape control, squeezing and log-negativity of the comb
(Yi et al., PRX 15, 011023 (2025))."""
from .entangler import (
    dressed_state_transitions,
    effective_resonance_factor,
    entangled_harmonic_state,
    logneg_vs_pump,
    pump_envelope,
    squeezing_per_harmonic,
)
from .microscopic import (
    STRUCTURAL_SCOPE,
    dipole_coupling_au,
    illustrative_gas_jet_couplings,
    microscopic_coupling_estimate,
)
from .multipath import (
    mollow_pair_state,
    multipath_harmonic_state,
    multipath_xi,
    xi_rank_analysis,
)

__all__ = [
    "mollow_pair_state", "multipath_harmonic_state",
    "multipath_xi", "xi_rank_analysis",
    "dressed_state_transitions", "effective_resonance_factor",
    "entangled_harmonic_state", "logneg_vs_pump", "pump_envelope",
    "squeezing_per_harmonic",
    "STRUCTURAL_SCOPE", "dipole_coupling_au", "microscopic_coupling_estimate",
    "illustrative_gas_jet_couplings",
]
