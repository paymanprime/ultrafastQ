# SPDX-License-Identifier: MIT
"""Application layer: spectroscopy, sensing, metrology, and imaging built
on ultrafastQ's quantum-light sources and measurement primitives."""
from .chiral_ensemble import chiral_hhg_dissymmetry_ensemble, instantaneous_chirality, pecd_asymmetry_ensemble
from .chiral_sensing import (
    cd_significance,
    minimum_dissymmetry,
    required_photons_for_g,
)
from .communication import (
    PROTOCOLS,
    bosonic_entropy,
    comb_multiplexed_key_rate,
    gaussian_key_rate,
    key_rate_from_state,
    mbqc_resource_depth,
    protocol_comparison,
    protocol_terms,
    tmsv_channel_key_rate,
)
from .detector_calibration import (
    klyshko_efficiency,
    nrf_quantum_efficiency,
    simulate_pair_clicks,
    simulate_twin_beam_currents,
)
from .dose_metrology import (
    damage_threshold_shots,
    dose_normalized_fisher,
    optimal_probe_dose_limited,
    phase_qfi_lossy,
    probe_comparison,
    transmission_qfi,
)
from .field_sensing import (
    eos_sensing_budget,
    minimum_detectable_field,
    required_electrons_for_field,
    streaking_field_sensitivity,
)
from .forbidden_harmonics import (
    fluctuation_response_linear,
    fluctuation_sensitivity,
    forbidden_harmonic_g2,
    forbidden_harmonic_spectrum,
    gaussian_yield_moments,
    helicity_switching_map,
)
from .imaging import (
    coincidence_imaging_snr,
    ghost_imaging,
    xray_ghost_imaging_budget,
)
from .metrology import cramer_rao_bound, phase_qfi, scaling_comparison
from .nanotip import NanotipMedium, cutoff_energy_scaling, edge_sharpness, postselected_spectra, spectrum_cutoff_energy
from .qkd_finite_size import (
    comb_demultiplexing_rate,
    discrete_modulation_rate,
    finite_size_key_rate,
    trusted_noise_rate,
)
from .sensing import (
    AU_TIME_AS,
    attosecond_delay_metrology,
    interferometer_phase_sensitivity,
    twin_beam_absorption,
)
from .spectroscopy import (
    etpa_rates,
    heralded_absorption_snr,
    xuv_absorption_scan,
)
from .spectroscopy_imaging import (
    dose_limited_microscopy,
    etpa_rates_from_jsa,
    ghost_image_snr,
    transient_absorption_snr,
)

__all__ = ["band_properties", "encoding_error", "kerr_shear_covariance", "optimal_squeezing", "rotated_amplitude_variance", "uncertainty_dynamics", "chain_efficiency", "detection_rate_gain", "radiation_pressure_factor", "shot_noise_amplitude_factor", "source_purity", "efficiency_band", "efficiency_for_band", "generated_from_measured", "inferred_efficiency", "microscopy_gain", "required_efficiency", "etpa_detectability", "key_rate_with_ceiling", "plob_ceiling", "ghost_imaging_with_sensor",
           "quantum_oct_resolution", "quantum_illumination", "rayleigh_curse", "sensing_advantage", "undetected_photon_visibility",
    "NanotipMedium", "cutoff_energy_scaling", "edge_sharpness", "postselected_spectra", "spectrum_cutoff_energy",
    "fluctuation_response_linear", "gaussian_yield_moments", "fluctuation_sensitivity", "forbidden_harmonic_g2", "forbidden_harmonic_spectrum", "helicity_switching_map",
    "PROTOCOLS", "protocol_comparison", "protocol_terms",
    "chiral_hhg_dissymmetry_ensemble", "instantaneous_chirality", "pecd_asymmetry_ensemble",
    "comb_demultiplexing_rate", "discrete_modulation_rate", "finite_size_key_rate", "trusted_noise_rate",
    "dose_limited_microscopy", "etpa_rates_from_jsa", "ghost_image_snr", "transient_absorption_snr",
    "cd_significance", "minimum_dissymmetry",
    "required_photons_for_g",
    "klyshko_efficiency", "nrf_quantum_efficiency",
    "simulate_pair_clicks", "simulate_twin_beam_currents",
    "damage_threshold_shots", "dose_normalized_fisher",
    "optimal_probe_dose_limited", "phase_qfi_lossy",
    "probe_comparison", "transmission_qfi",
    "eos_sensing_budget", "minimum_detectable_field",
    "required_electrons_for_field", "streaking_field_sensitivity",
    "bosonic_entropy", "comb_multiplexed_key_rate",
    "gaussian_key_rate", "key_rate_from_state",
    "mbqc_resource_depth", "tmsv_channel_key_rate",
    "AU_TIME_AS", "attosecond_delay_metrology", "coincidence_imaging_snr",
    "cramer_rao_bound", "etpa_rates", "ghost_imaging",
    "heralded_absorption_snr", "interferometer_phase_sensitivity",
    "phase_qfi", "scaling_comparison", "twin_beam_absorption",
    "xray_ghost_imaging_budget", "xuv_absorption_scan",
]
from .gw_squeezing import (  # noqa: E402
    chain_efficiency,
    detection_rate_gain,
    radiation_pressure_factor,
    shot_noise_amplitude_factor,
    source_purity,
)
from .integrity import etpa_detectability, key_rate_with_ceiling, plob_ceiling  # noqa: E402
from .pulsed_squeezed_microscopy import (  # noqa: E402
    efficiency_band,
    efficiency_for_band,
    generated_from_measured,
    inferred_efficiency,
    microscopy_gain,
    required_efficiency,
)
from .quantum_imaging import (  # noqa: E402
    ghost_imaging_with_sensor,
    quantum_illumination,
    quantum_oct_resolution,
    rayleigh_curse,
    sensing_advantage,
    undetected_photon_visibility,
)
from .ultrafast_uncertainty import (  # noqa: E402
    band_properties,
    encoding_error,
    kerr_shear_covariance,
    optimal_squeezing,
    rotated_amplitude_variance,
    uncertainty_dynamics,
)
