# SPDX-License-Identifier: MIT
"""Macroscopic propagation: phase matching, 1D buildup, quantum-state
evolution through the medium."""
from .phasematching import (
    GAS_DELTA_N_800,
    RHO_ATM,
    absorption_length,
    coherence_length,
    constant_yield,
    critical_ionization,
    delta_k_budget,
    dipole_phase_coefficient,
    phase_matching_report,
    xuv_cross_section,
)
from .propagate1d import (
    apply_macroscopic_response,
    gaussian_beam_profile,
    ionization_fraction_adk,
    thin_slab_propagator,
)
from .quantum import (
    absorption_channel,
    bsv_ensemble_propagation,
    covariance_spatial_propagator,
    n_emitter_scaling,
    phase_mismatch_squeezing,
    two_mode_entanglement_after_loss,
)
from .quantum_medium import channel_composition_check, harmonic_nonclassicality_vs_length, propagate_driver_state

__all__ = ["adiabatic_permittivity", "coupling_noise_correlation", "reservoir_noise_correlation", "reservoir_noise_decomposition", "stationary_noise_correlation", "step_permittivities", "stepanov_permittivity", "stepanov_polarization_response", "MixtureMoments", "ionization_gated_channel", "propagate_open", "mixture_moments", "nonclassicality_length",
    "channel_composition_check", "harmonic_nonclassicality_vs_length", "propagate_driver_state",
    "GAS_DELTA_N_800", "RHO_ATM", "absorption_channel",
    "absorption_length", "apply_macroscopic_response",
    "bsv_ensemble_propagation", "coherence_length", "constant_yield",
    "covariance_spatial_propagator", "critical_ionization",
    "delta_k_budget", "dipole_phase_coefficient", "gaussian_beam_profile",
    "ionization_fraction_adk", "n_emitter_scaling",
    "phase_matching_report", "phase_mismatch_squeezing",
    "thin_slab_propagator", "two_mode_entanglement_after_loss",
    "xuv_cross_section",
]
# Cylindrical beams and harmonic fields with diffraction (the linear core of (r, z, t) propagation)
from .hankel import QDHT, gaussian_beam, propagate_paraxial  # noqa: E402
from .harmonic_rz import bjorklund_integral, far_field, gaussian_driver, propagate_harmonic  # noqa: E402
from .macroscopic_bsv import (  # noqa: E402,F401
    macroscopic_spectrum,
    phase_matching_factor,
    plateau_ends,
    single_atom_grid,
)
from .quantum_open import (  # noqa: E402
    MixtureMoments,  # re-exported: __all__ has named it since it was added, and `import *` failed without it
    ionization_gated_channel,
    mixture_moments,
    nonclassicality_length,
    propagate_open,
)
from .time_varying_drude import (  # noqa: E402
    adiabatic_permittivity,
    coupling_noise_correlation,
    reservoir_noise_correlation,
    reservoir_noise_decomposition,
    stationary_noise_correlation,
    step_permittivities,
    stepanov_permittivity,
    stepanov_polarization_response,
)

if "__all__" in globals():
    __all__ = list(__all__) + ["QDHT", "gaussian_beam", "propagate_paraxial", "bjorklund_integral", "far_field",
                               "gaussian_driver", "propagate_harmonic"]
from .driver_rzt import Gas, cycle_averaged_rate, propagate_driver, pulse_energy, radial_weights  # noqa: E402
from .harmonic_rz import macroscopic_hhg, macroscopic_hhg_ensemble  # noqa: E402

if "__all__" in globals():
    __all__ = list(__all__) + ["Gas", "cycle_averaged_rate", "propagate_driver", "pulse_energy", "radial_weights", "macroscopic_hhg",
                               "macroscopic_hhg_ensemble"]
from .rzt import macroscopic_hhg_rzt  # noqa: E402 (the (r, z, t) level)

if "__all__" in globals():
    __all__ = list(__all__) + ["macroscopic_hhg_rzt"]

# The atom and medium engines: the carrier-resolved driver (unidirectional pulse propagation)
from .uppe import (  # noqa: E402
    dispersion_coefficients,
    envelope_from_field,
    field_from_envelope,
    gas_index,
    propagate_uppe,
)

if "__all__" in globals():
    __all__ = list(__all__) + ["propagate_uppe", "gas_index", "dispersion_coefficients", "field_from_envelope",
                               "envelope_from_field"]

from .xuv_optics import (  # noqa: E402
    Capillary,
    broadband_wavenumber,
    henke_cross_section,
    neutral_index_difference,
    xuv_index,
    xuv_wavenumber,
)

__all__ = list(__all__) + ["Capillary", "broadband_wavenumber", "henke_cross_section", "neutral_index_difference", "xuv_index",
                           "xuv_wavenumber"]

# stochastic Maxwell-Bloch propagation (amplified spontaneous emission, superfluorescence) at the package level
from .maxwell_bloch import MaxwellBlochMedium, cascaded_exact, simulate  # noqa: E402

__all__ = list(__all__) + ["MaxwellBlochMedium", "cascaded_exact", "simulate"]
