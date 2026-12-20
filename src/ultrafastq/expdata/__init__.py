# SPDX-License-Identifier: MIT
"""Experimental-data interface + finite-statistics layer: file loaders
into standard trace/click dicts, weighted moment fits with error
propagation, certification with confidence, inverse experiment design."""
from .calibration import (
    calibration_reference,
    certify_against_calibration,
    classical_alternative_test,
    false_certification_rate,
)
from .inference import (
    METHODS,
    certify_squeezing_calibrated,
    lr_statistic,
    power_curve,
    size_calibration_curve,
)
from .io import (
    empirical_trace,
    load_click_records_csv,
    load_streaking_csv,
    load_trace_npz,
    save_trace_csv,
    save_trace_npz,
)
from .likelihood import (
    bayes_factor_laplace,
    bayes_factor_nested,
    bayes_factor_report,
    bayes_factor_squeezed,
    blind_trace,
    coverage_check,
    log_marginal_likelihoods,
    mle_fit,
    posterior_sample,
    prior_probability_squeezed,
    profile_likelihood_interval,
    sequential_test,
    unblind,
)
from .statistics import (
    bootstrap_trace_refit,
    certify_squeezing_with_confidence,
    click_witness_with_uncertainty,
    fit_moments_with_uncertainty,
    required_electrons,
    sample_streaking_counts,
)
from .tomography_mle import (
    SystematicBudget,
    cross_validated_rank,
    fock_homodyne_mle,
    gaussian_homodyne_mle,
    homodyne_settings,
    sample_homodyne,
    simulate_homodyne_histograms,
    streaking_certification_budget,
)

__all__ = ["coverage_exact_qubit", "coverage_mle_bound", "exact_qubit_region", "pauli_product_povm", "pauli_six_povm", "enlargement_heuristic", "polynomial_factor", "region_weight", "binomial_pvalue", "empirical_tail", "gaussian_pvalue", "memory_local_model", "rounds_for_pvalue", "as_density_matrix", "confidence_level", "enlarge_qubit_region", "enlargement", "evaluation_cost", "purified_distance", "qubit_fidelity", "shots_for_enlargement", "electron_distribution", "electron_statistics", "gamma_shape", "imprinted_g2", "mode_tailoring", "poisson_log10_tail", "tail_probability", "analytic_schmidt_number", "double_gaussian_jsa", "recover_modulus", "schmidt_number", "schmidt_number_reduced", "set_schmidt_number", "stimulated_spectrum", "ccdf_bound", "ccdf_bound_asymptote", "chi2_threshold", "coverage_simulation", "degrees_of_freedom",
           "ellipsoid_leakage", "likelihood_ratio_region", "log_likelihood", "loglikelihood_ratio", "mle_state",
           "multinomial_deviance", "pauli_povm", "povm_probabilities", "probability_ratio_statistic", "robust_threshold",
           "sample_qubit_states", "AnytimeResult", "anytime_test", "e_process", "fixed_sample_test", "optional_stopping_report", "sequential_budget",
           "CalibrationResult", "cross_check_calibration", "klyshko_efficiency", "nrf_efficiency", "squeezing_efficiency",
           "TomographyReport", "click_povm_model", "probe_matrix", "reconstruct_povm", "reconstruct_detector", "ASSUMPTION_CLASSES", "PValue",
           "Certification", "MeasurementPlan", "covariance_map", "partial_covariance_map", "correlation_statistic", "permutation_reference", "SelfGuidedReport", "self_guided_tomography", "SelfGuidedReport", "self_guided_tomography", "LowRankReport", "compressed_sensing_reconstruct", "random_pauli_observables",
           "sample_complexity",
    "bootstrap_trace_refit", "certify_squeezing_with_confidence",
    "click_witness_with_uncertainty", "empirical_trace",
    "fit_moments_with_uncertainty", "load_click_records_csv",
    "load_streaking_csv", "load_trace_npz", "required_electrons",
    "sample_streaking_counts", "save_trace_csv", "save_trace_npz",
    "calibration_reference", "certify_against_calibration",
    "classical_alternative_test", "false_certification_rate",
    "bayes_factor_laplace", "bayes_factor_nested", "bayes_factor_report", "log_marginal_likelihoods",
    "bayes_factor_squeezed", "blind_trace", "coverage_check", "mle_fit", "posterior_sample",
    "prior_probability_squeezed", "profile_likelihood_interval", "sequential_test", "unblind",
    "SystematicBudget", "cross_validated_rank", "fock_homodyne_mle", "gaussian_homodyne_mle",
    "homodyne_settings", "sample_homodyne", "simulate_homodyne_histograms", "streaking_certification_budget",
    "certify_squeezing_calibrated", "lr_statistic", "size_calibration_curve",
    "power_curve", "METHODS",
]
# the package provides its mechanism view (the visual layer may not import this layer-4 package)
from . import views as views  # noqa: E402,F401
from .absolute_calibration import (  # noqa: E402
    CalibrationResult,
    cross_check_calibration,
    klyshko_efficiency,
    nrf_efficiency,
    squeezing_efficiency,
)
from .anytime import (  # noqa: E402
    AnytimeResult,
    anytime_test,
    e_process,
    fixed_sample_test,
    optional_stopping_report,
    sequential_budget,
)
from .bell_pvalues import (  # noqa: E402
    binomial_pvalue,
    empirical_tail,
    gaussian_pvalue,
    memory_local_model,
    rounds_for_pvalue,
)
from .confidence_regions import (
    ccdf_bound,
    ccdf_bound_asymptote,
    chi2_threshold,
    coverage_simulation,
    degrees_of_freedom,
    ellipsoid_leakage,
    likelihood_ratio_region,
    log_likelihood,
    loglikelihood_ratio,
    mle_state,
    multinomial_deviance,
    pauli_povm,
    povm_probabilities,
    probability_ratio_statistic,
    robust_threshold,
    sample_qubit_states,
)
from .covariance_mapping import covariance_map, partial_covariance_map  # noqa: E402
from .cr_confidence import (  # noqa: E402  # noqa: E402,F401
    as_density_matrix,
    confidence_level,
    coverage_exact_qubit,
    coverage_mle_bound,
    enlarge_qubit_region,
    enlargement,
    enlargement_heuristic,
    evaluation_cost,
    exact_qubit_region,
    pauli_product_povm,
    pauli_six_povm,
    polynomial_factor,
    purified_distance,
    qubit_fidelity,
    region_weight,
    shots_for_enlargement,
)
from .detector_tomography import (  # noqa: E402
    TomographyReport,
    click_povm_model,
    probe_matrix,
    reconstruct_detector,
    reconstruct_povm,
)
from .nanotip_bsv_emission import (  # noqa: E402
    electron_distribution,
    electron_statistics,
    gamma_shape,
    imprinted_g2,
    mode_tailoring,
    poisson_log10_tail,
    tail_probability,
)
from .permutation import correlation_statistic, permutation_reference  # noqa: E402
from .plans import Certification, MeasurementPlan  # noqa: E402
from .pvalues import ASSUMPTION_CLASSES, PValue  # noqa: E402
from .self_guided import SelfGuidedReport, self_guided_tomography  # noqa: E402
from .stimulated_emission_tomography import (  # noqa: E402
    analytic_schmidt_number,
    double_gaussian_jsa,
    recover_modulus,
    schmidt_number,
    schmidt_number_reduced,
    set_schmidt_number,
    stimulated_spectrum,
)
from .tomography_scalable import (  # noqa: E402
    LowRankReport,
    compressed_sensing_reconstruct,
    random_pauli_observables,
    sample_complexity,
)
