# SPDX-License-Identifier: MIT
"""High-gain PDC / BSV source: Bogoliubov-Schmidt generation, explicit
g2 conventions, gain narrowing, single-shot pulse structure."""
from .gain_dependent import (
    double_gaussian_jsa,
    driver_from_source,
    fixed_shape_error,
    gain_dependent_modes,
    gain_induced_group_delay,
    mode_number_vs_gain_dynamic,
    twin_beam_degeneracy_report,
)
from .geometries import (
    aperture_mode_number,
    beamlike_enhancement,
    beamlike_jsa,
    gas_filled_pcf_jsa,
    gvd_engineered_spectrum,
    gvd_scan,
    pcf_bandwidth,
)
from .heavy_tail import (
    empirical_mean_instability,
    fit_tail_exponent,
    moment_existence,
    pareto_photon_distribution,
    sample_pareto_photons,
)
from .heralded import heralded_fano, heralding_scan, nrf_to_fano
from .high_gain import (  # noqa: F401
    fiber_fwm_jsa,
    gaussian_jsa,
    high_gain_pdc,
    magnus_correction,
    mode_number_vs_gain,
    time_ordering_report,
)
from .polarization import brightness_scan, polarization_log_negativity, stokes_entanglement_witness, stokes_moments
from .source import (
    bogoliubov_evolve,
    g2_and_modenumber,
    kern2026_preset,
    photons_per_pulse,
    schmidt_spectrum,
    single_shot_ensemble,
    single_shot_pulse,
)

__all__ = [
    "aperture_mode_number", "beamlike_enhancement", "beamlike_jsa", "gas_filled_pcf_jsa", "gvd_engineered_spectrum", "gvd_scan", "pcf_bandwidth",
    "heralded_fano", "heralding_scan", "nrf_to_fano",
    "brightness_scan", "polarization_log_negativity", "stokes_entanglement_witness", "stokes_moments",
    "empirical_mean_instability", "fit_tail_exponent", "moment_existence", "pareto_photon_distribution", "sample_pareto_photons",
    "magnus_correction", "time_ordering_report",
    "double_gaussian_jsa", "driver_from_source", "fixed_shape_error", "gain_dependent_modes", "gain_induced_group_delay", "mode_number_vs_gain_dynamic", "twin_beam_degeneracy_report",
    "fiber_fwm_jsa", "gaussian_jsa", "high_gain_pdc", "mode_number_vs_gain",
    "bogoliubov_evolve", "g2_and_modenumber", "kern2026_preset",
    "photons_per_pulse", "schmidt_spectrum", "single_shot_ensemble",
    "single_shot_pulse",
]
from .source import (  # noqa: E402,F401 # noqa: E402,F401
    bright_intensity_correlations,
    calibrate_to_duration_statistics,  # noqa: E402,F401
    fit_source_to_g2,
    peak_intensity_from_photons,
    photons_for_peak_intensity,
)
from .statistics import (  # noqa: E402,F401
    effective_mode_number,
    g2_of,
    geometric_weights,
    grid_weights,
    intensity_samples,
    saturate,
    saturation_scale_for_g2,
)
