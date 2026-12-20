# SPDX-License-Identifier: MIT
"""XUV/X-ray quantum optics: FEL statistics, X-ray SPDC, nuclear cavity QED."""
from .nuclear import (
    NuclearCavity,
    fel_photon_statistics,
    xray_spdc_rates,
)

__all__ = ["accidental_limited_product", "certification_time", "detected_widths", "double_gaussian_pair", "epr_product", "measurement_time", "pairs_for_precision", "accidental_pair_rate", "acceptance_edges", "cross_section_eisenberger", "detected_pair_fraction", "detected_pair_fraction_mc", "emission_angle", "ghost_imaging_time", "pair_acceptance", "phase_matching_constant", "photon_energy", "single_acceptance", "spdc_spectrum", "xray_pair_source", "nuclear_eit_spectrum", "nuclear_memory", "nuclear_rabi_oscillations", "ChaoticSource", "hbt_contrast", "mode_number_from_contrast", "seeded_vs_sase", "collective_lamb_shift", "nuclear_cavity_generator", "single_excitation_eigenvalue", "NuclearCavity", "fel_photon_statistics", "xray_spdc_rates"]
from .chaotic import (  # noqa: E402
    ChaoticSource,
    hbt_contrast,
    mode_number_from_contrast,
    seeded_vs_sase,
    xray_pair_source,
)
from .nuclear_cavity import collective_lamb_shift, nuclear_cavity_generator, single_excitation_eigenvalue  # noqa: E402
from .nuclear_dynamics import nuclear_eit_spectrum, nuclear_memory, nuclear_rabi_oscillations  # noqa: E402
from .pair_covariance import (  # noqa: E402
    accidental_limited_product,
    certification_time,
    detected_widths,
    double_gaussian_pair,
    epr_product,
    measurement_time,
    pairs_for_precision,
)
from .xray_spdc_imaging import (  # noqa: E402
    acceptance_edges,
    accidental_pair_rate,
    cross_section_eisenberger,
    detected_pair_fraction,
    detected_pair_fraction_mc,
    emission_angle,
    ghost_imaging_time,
    pair_acceptance,
    phase_matching_constant,
    photon_energy,
    single_acceptance,
    spdc_spectrum,
)
