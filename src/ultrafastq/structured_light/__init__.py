# SPDX-License-Identifier: MIT
"""Structured-light HHG: OAM/vortex selection rules, bicircular chiral
fields, vector beams, and OAM-entangled harmonic pairs (quantum layer)."""
from .oam_quantum import (
    chsh_value,
    heralded_oam_state,
    hybrid_frequency_oam_state,
    oam_analyzer_correlation,
    oam_bell_state,
    oam_pair_amplitude,
    oam_pair_state,
)
from .selection_rules import (
    bicircular_allowed_harmonics,
    bicircular_channels,
    chiral_hhg_signal,
    circular_dichroism,
    two_color_oam,
    vector_beam_decomposition,
    vortex_hhg_oam,
)
from .spatial_gaussian import (
    coherent_vortex_state,
    harmonic_oam_spectrum,
    lg_mode,
    spin_orbit_entanglement,
    stokes_map,
    vector_beam_stokes,
)

__all__ = ["allowed_amplitude", "background_for_signal", "chiral_achiral_signal", "excess_from_spectrum", "forbidden_amplitude", "helicity", "asymmetry_for_excess", "delay_from_phase", "delay_uncertainty", "electrons_for_excess", "excess_uncertainty", "mirror_delay", "pecd_from_counts", "phase_for_delay", "dissymmetry", "enantiosensitive_amplitude", "enantiosensitive_report", "field_pseudoscalar", "magnetic_dipole_dissymmetry", "mirror_image", "molecular_pseudoscalar", "rotational_average", "ChiralWavePacketModel", "delayed_handedness", "instantaneous_optical_chirality", "orientation_averaged_asymmetry", "pecd", "pulse_train", "rotation_quadrature", "angular_fisher_information", "certified_dimension", "cglmp_value", "enantiosensitive_signal", "schmidt_number_from_amplitude",
           "self_torque", "synthetic_chiral_field", "angular_kernel", "high_gain_angular_schmidt", "oam_schmidt", "spiral_bandwidth", "stokes_covariance", "chirality_distribution", "degree_of_chirality", "maximally_chiral", "optical_chirality_density",
           "plane_wave_fields", "polarization_ensemble_from_husimi",
    "coherent_vortex_state", "harmonic_oam_spectrum", "lg_mode", "spin_orbit_entanglement", "stokes_map", "vector_beam_stokes",
    "bicircular_allowed_harmonics", "bicircular_channels",
    "chiral_hhg_signal", "chsh_value", "circular_dichroism",
    "heralded_oam_state", "hybrid_frequency_oam_state",
    "oam_analyzer_correlation", "oam_bell_state", "oam_pair_amplitude",
    "oam_pair_state", "two_color_oam", "vector_beam_decomposition",
    "vortex_hhg_oam",
]
from .certification import (  # noqa: E402
    angular_fisher_information,
    certified_dimension,
    cglmp_value,
    enantiosensitive_signal,
    schmidt_number_from_amplitude,
    self_torque,
    synthetic_chiral_field,
)
from .chiral_hhg_symmetry import (  # noqa: E402
    allowed_amplitude,
    background_for_signal,
    chiral_achiral_signal,
    excess_from_spectrum,
    forbidden_amplitude,
    helicity,
)
from .chirality import (  # noqa: E402
    chirality_distribution,
    degree_of_chirality,
    maximally_chiral,
    optical_chirality_density,
    plane_wave_fields,
    polarization_ensemble_from_husimi,
)
from .local_chirality import (  # noqa: E402
    dissymmetry,
    enantiosensitive_amplitude,
    enantiosensitive_report,
    field_pseudoscalar,
    magnetic_dipole_dissymmetry,
    mirror_image,
    molecular_pseudoscalar,
    rotational_average,
)
from .nonhelical_pecd import (  # noqa: E402
    ChiralWavePacketModel,
    delayed_handedness,
    instantaneous_optical_chirality,
    orientation_averaged_asymmetry,
    pecd,
    pulse_train,
    rotation_quadrature,
)
from .pecd_metrology import (  # noqa: E402
    asymmetry_for_excess,
    delay_from_phase,
    delay_uncertainty,
    electrons_for_excess,
    excess_uncertainty,
    mirror_delay,
    pecd_from_counts,
    phase_for_delay,
)
from .spiral import (  # noqa: E402
    angular_kernel,
    high_gain_angular_schmidt,
    oam_schmidt,
    spiral_bandwidth,
    stokes_covariance,
)
