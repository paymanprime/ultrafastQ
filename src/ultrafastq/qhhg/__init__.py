# SPDX-License-Identifier: MIT
"""Quantum-light-driven HHG: ensemble spectra and photon-statistics force."""
from .cutoff_fluctuations import (
    cutoff_slope,
    cutoff_variance,
    driver_fano,
    fano_reference,
    shots_to_certify_sub_sql,
    sub_sql_witness,
)
from .ensemble import (
    cutoff_extension_estimate,
    photon_statistics_force,
    quantum_hhg_spectrum,
    saturation_field,
)
from .fluctuation_operator import (
    driver_covariance,
    fluctuation_hhg,
    harmonic_correlations,
    hhg_spectrum_fluctuation,
    inheritance_closed_form,
    ordering_comparison,
    response_derivatives,
)
from .fock_sfa import (
    driver_fock_vector,
    ensemble_joint_distribution,
    fock_sfa_state,
    husimi_validity_report,
    joint_photon_electron_distribution,
)
from .hierarchy import (
    ROUTES,
    decision_table,
    hierarchy_report,
    markov_scan,
    markov_state_photonic,
    route_recommendation,
)

__all__ = ["coherent_amplitudes", "fubini_study_metric", "hhg_cat", "loop_phase_closed_form", "mean_photons_cat", "number_variance_cat", "pancharatnam_phase", "rotation_loop", "ContinuumBSV", "weak_coupling_scan", "critical_ionization", "daughter_energies", "emission_angle", "optimal_pressure", "pair_absorption_length", "pair_mismatch", "pair_yield", "app_counterpart", "app_error", "classical_no_go", "emitted_ensemble", "ensemble_moments", "error_scaling", "mandel_q", "min_quadrature_variance", "source_quadrature", "validity_criterion", "certification_rate", "condition_on_homodyne", "duan_variances", "entanglement_witnesses", "logarithmic_negativity", "partial_transpose", "ppt_symplectic_eigenvalue", "three_mode_shared_drive", "three_mode_squeezed_chain", "two_mode_squeezed_covariance", "witness_shot_budget", "damage_statistics", "effective_exponent", "enhancement_factor", "bsv_husimi_average", "husimi_field_density", "intensity_density", "joint_photon_distribution", "photon_number_span", "recover_exponent", "superbunching", "thermal_bunching", "bose_gas", "condensate_fraction_law", "critical_temperature", "franck_condon_diagonal", "harmonic_amplitude_statistics", "harmonic_purity", "mixture_purity_characteristic", "mixture_purity_enumerated", "mixture_quadrature_variance", "mixture_quadrature_variance_grid", "cloud_statistics", "g2_forward_from_moments", "g2_independent_emitters", "g2_many_body", "g2_product_state", "generalized_structure_factor", "PairSource", "single_mode_limit", "coherent_husimi", "diagonal_approximation_error", "diagonal_marginal",
           "husimi_average", "jc_excited_population_exact", "jc_excited_population_propagated", "jc_husimi_average",
           "jc_semiclassical", "photon_number_for_intensity", "photons_for_field", "positive_p_weight", "revival_time",
           "single_photon_field", "coherent_fraction", "dipole_correlations", "first_order_coherence",
           "g2_zero", "g2_zero_tensor_product", "harmonic_mode_operator", "normally_ordered_moments", "parity_contrast",
           "spectrum_decomposition", "action_coefficients", "classify_response", "emitter_scaling",
           "independent_emitter_bunching", "multi_emitter", "phase_state", "shear_symplectic", "state_moments",
           "wigner_from_wavefunction", "DRIVER_MODES", "cross_correlation_map", "driver_shape",
           "effective_nonlinearity_from_g2", "g2_spectrum", "harmonic_g2", "mechanism_label", "sbe_nonlinearity_scan", "SFPGSource", "cherenkov_angle", "classify_pair_region", "correlation_by_regression", "driven_two_level_dipole",
           "hhg_emission_probability", "pair_emission_angle", "pair_to_single_ratio", "pair_yield_estimate", "sfpg_cutoffs",
           "sfpg_emission_probability", "sfpg_from_pair_source", "sfpg_yield_scaling", "BSVDrivenTLS", "bsv_rabi_frequency", "field_variance_rabi", "perturbative_bsv_g2",
           "squeezing_frame_map", "wigner_from_fock_density", "wigner_in_lab_frame",
    "cutoff_slope", "cutoff_variance", "driver_fano", "fano_reference", "shots_to_certify_sub_sql", "sub_sql_witness",
    "ROUTES", "decision_table", "hierarchy_report", "markov_scan", "markov_state_photonic", "route_recommendation",
    "driver_fock_vector", "ensemble_joint_distribution", "fock_sfa_state", "husimi_validity_report", "joint_photon_electron_distribution",
    "driver_covariance", "fluctuation_hhg", "harmonic_correlations", "hhg_spectrum_fluctuation", "inheritance_closed_form", "ordering_comparison", "response_derivatives",
    "cutoff_extension_estimate", "photon_statistics_force",
    "quantum_hhg_spectrum", "saturation_field",
]
from .app_validity import (  # noqa: E402
    app_counterpart,
    app_error,
    classical_no_go,
    emitted_ensemble,
    ensemble_moments,
    error_scaling,
    mandel_q,
    min_quadrature_variance,
    source_quadrature,
    validity_criterion,
)
from .bec_harmonics import (  # noqa: E402
    bose_gas,
    condensate_fraction_law,
    critical_temperature,
    franck_condon_diagonal,
    harmonic_amplitude_statistics,
    harmonic_purity,
    mixture_purity_characteristic,
    mixture_purity_enumerated,
    mixture_quadrature_variance,
    mixture_quadrature_variance_grid,
)
from .bsv_continuum import ContinuumBSV, weak_coupling_scan  # noqa: E402
from .bsv_driven_tls import (  # noqa: E402
    BSVDrivenTLS,
    bsv_rabi_frequency,
    field_variance_rabi,
    perturbative_bsv_g2,
    squeezing_frame_map,
    wigner_from_fock_density,
    wigner_in_lab_frame,
)
from .bsv_solid_hhg import (  # noqa: E402
    bsv_husimi_average,
    damage_statistics,
    effective_exponent,
    enhancement_factor,
    husimi_field_density,
    intensity_density,
    joint_photon_distribution,
    photon_number_span,
    recover_exponent,
    superbunching,
    thermal_bunching,
)
from .cat_geometry import (  # noqa: E402
    coherent_amplitudes,
    fubini_study_metric,
    hhg_cat,
    loop_phase_closed_form,
    mean_photons_cat,
    number_variance_cat,
    pancharatnam_phase,
    rotation_loop,
)
from .emitter_ensemble_statistics import (  # noqa: E402
    cloud_statistics,
    g2_forward_from_moments,
    g2_independent_emitters,
    g2_many_body,
    g2_product_state,
    generalized_structure_factor,
)
from .entangled_xuv import (  # noqa: E402
    certification_rate,
    condition_on_homodyne,
    duan_variances,
    entanglement_witnesses,
    logarithmic_negativity,
    partial_transpose,
    ppt_symplectic_eigenvalue,
    three_mode_shared_drive,
    three_mode_squeezed_chain,
    two_mode_squeezed_covariance,
    witness_shot_budget,
)
from .harmonic_state import (  # noqa: E402
    HarmonicState,
    fock_coherent,
    fock_number,
    fock_squeezed_vacuum,
    fock_thermal,
    fock_two_mode_squeezed_vacuum,
)
from .optical_coherence import (  # noqa: E402
    coherent_fraction,
    dipole_correlations,
    first_order_coherence,
    g2_zero,
    g2_zero_tensor_product,
    harmonic_mode_operator,
    normally_ordered_moments,
    parity_contrast,
    spectrum_decomposition,
)
from .pair_driven_spectroscopy import (  # noqa: E402
    DRIVER_MODES,
    cross_correlation_map,
    driver_shape,
    effective_nonlinearity_from_g2,
    g2_spectrum,
    harmonic_g2,
    mechanism_label,
    sbe_nonlinearity_scan,
)
from .pair_generation import PairSource, single_mode_limit  # noqa: E402
from .parametric_factorization import (  # noqa: E402
    action_coefficients,
    classify_response,
    emitter_scaling,
    independent_emitter_bunching,
    multi_emitter,
    phase_state,
    shear_symplectic,
    state_moments,
    wigner_from_wavefunction,
)
from .sfpg_phase_matching import (  # noqa: E402
    critical_ionization,
    daughter_energies,
    emission_angle,
    optimal_pressure,
    pair_absorption_length,
    pair_mismatch,
    pair_yield,
)
from .strong_field_pairs import (  # noqa: E402
    SFPGSource,
    cherenkov_angle,
    classify_pair_region,
    correlation_by_regression,
    driven_two_level_dipole,
    hhg_emission_probability,
    pair_emission_angle,
    pair_to_single_ratio,
    pair_yield_estimate,
    sfpg_cutoffs,
    sfpg_emission_probability,
    sfpg_from_pair_source,
    sfpg_yield_scaling,
)
from .temporal_mode_drive import (  # noqa: E402
    coherent_husimi,
    diagonal_approximation_error,
    diagonal_marginal,
    husimi_average,
    jc_excited_population_exact,
    jc_excited_population_propagated,
    jc_husimi_average,
    jc_semiclassical,
    photon_number_for_intensity,
    photons_for_field,
    positive_p_weight,
    revival_time,
    single_photon_field,
)

__all__ += ["HarmonicState", "fock_coherent", "fock_number", "fock_squeezed_vacuum", "fock_thermal", "fock_two_mode_squeezed_vacuum"]

from .collective import dicke_cascade  # noqa: E402

__all__ += ["dicke_cascade"]
