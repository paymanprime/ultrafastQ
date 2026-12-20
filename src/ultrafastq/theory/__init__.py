# SPDX-License-Identifier: MIT
"""Theory frameworks: coherence, quantum tunneling, BSV photoemission, harmonic squeezing, multimode conditioning."""
from .bsv_matter import (
    collective_spin,
    effective_field_strength,
    heralded_matter_state,
    janszky_nodes,
    preparation_time,
    quantum_fisher_information,
    resolution_crossover_time,
    stroboscopic_cat_state,
    tc_dicke_overlap,
    tc_heralded_coefficients,
    tc_qfi,
    tc_success_probability,
    tc_unconditional_density_matrix,
    tc_unconditional_qfi,
    tc_weighted_qfi_scaling,
    unconditional_matter_state,
)
from .cavity_ull import cavity_kernel, cavity_purcell_scan, cavity_ull_state
from .correlated_emitters import correlated_emitter_g2, emitter_number_scan, interruption_scan
from .frameworks import (
    adk_rate,
    bsv_photoemission_statistics,
    conditioned_harmonic_entanglement,
    harmonic_mode_squeezing,
    hhg_field_coherence,
    quantum_tunneling_enhancement,
)
from .hubbard_hhg import (
    HubbardHHG,
    admissible_frequencies,
    closed_shell,
    doublon_density,
    exciton_energy,
    floquet_quasienergies,
    hubbard_convergence,
    hubbard_current_correlation,
    hubbard_quantum_spectrum,
    hubbard_quantum_state,
    hubbard_squeezing_peak,
    noninteger_offsets,
    noninteger_peaks,
    nyquist_omega,
)
from .sbe_quantum import sbe_quantum_spectrum, sbe_spectrum
from .sfpg import (
    sfpg_energy_ridge,
    sfpg_jsa,
    sfpg_pair_rate,
    sfpg_schmidt_analysis,
)

__all__ = ["free_band_current", "kernel_strength", "mott_source", "one_body_blocks", "particle_numbers", "thermal_mean_amplitude", "floquet_spectrum", "fourier_harmonic_strength", "generated_field_statistics", "harmonic_strength", "husimi_fock_moments", "intraband_current", "perturbative_limit", "predicted_cutoff", "radial_distribution", "radial_moments", "zno_coefficients", "MidInfraredPulse", "TightBindingBands", "calibrate_coupling", "conditioned_fundamental", "conditioned_fundamental_state", "displacement_from_fidelities", "displacements_from_current", "fidelity_closed_forms", "mode_displacements", "mode_linear_entropies", "peak_contrast", "solve_bloch", "transverse_gap_offsets", "zno_bands", "collective_spin", "effective_field_strength", "heralded_matter_state", "janszky_nodes", "preparation_time",
           "quantum_fisher_information", "tc_unconditional_density_matrix", "resolution_crossover_time", "stroboscopic_cat_state", "tc_dicke_overlap", "tc_heralded_coefficients", "tc_qfi",
           "tc_success_probability", "tc_unconditional_qfi", "tc_weighted_qfi_scaling", "unconditional_matter_state",
    "correlated_emitter_g2", "emitter_number_scan", "interruption_scan",
    "cavity_kernel", "cavity_purcell_scan", "cavity_ull_state",
    "admissible_frequencies", "closed_shell", "doublon_density", "exciton_energy", "hubbard_convergence", "nyquist_omega", "floquet_quasienergies", "noninteger_offsets", "noninteger_peaks", "hubbard_current_correlation", "hubbard_quantum_state", "hubbard_squeezing_peak",
    "HubbardHHG", "hubbard_quantum_spectrum", "sbe_quantum_spectrum",
    "sbe_spectrum", "sfpg_energy_ridge", "sfpg_jsa", "sfpg_pair_rate",
    "sfpg_schmidt_analysis",
    "adk_rate", "bsv_photoemission_statistics",
    "conditioned_harmonic_entanglement", "harmonic_mode_squeezing",
    "hhg_field_coherence", "quantum_tunneling_enhancement",
]
from .bloch_quantum_optics import (  # noqa: E402
    MidInfraredPulse,
    TightBindingBands,
    calibrate_coupling,
    conditioned_fundamental,
    conditioned_fundamental_state,
    displacement_from_fidelities,
    displacements_from_current,
    fidelity_closed_forms,
    mode_displacements,
    mode_linear_entropies,
    peak_contrast,
    solve_bloch,
    transverse_gap_offsets,
    zno_bands,
)
from .intraband_quantum_drive import (  # noqa: E402
    floquet_spectrum,
    fourier_harmonic_strength,
    generated_field_statistics,
    harmonic_strength,
    husimi_fock_moments,
    intraband_current,
    perturbative_limit,
    predicted_cutoff,
    radial_distribution,
    radial_moments,
    thermal_mean_amplitude,
    zno_coefficients,
)
from .mott_source import (  # noqa: E402
    free_band_current,
    kernel_strength,
    mott_source,
    one_body_blocks,
    particle_numbers,
)
