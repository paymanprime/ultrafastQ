# SPDX-License-Identifier: MIT
"""QuTiP-backed dynamics engines: harmonic buildup, Q-PINEM, decoherence."""
from .advanced import (
    LANGE_MADSEN_G0,
    FreeElectronCatGenerator,
    cavity_hhg_spectrum,
    qsfa_fock_mode,
)
from .backaction import (
    fundamental_response,
    linearization_check,
    lossy_gaussian_covariance,
    plasma_defocusing_length,
    self_consistent_driver,
    temporal_mode_backaction,
    truncated_wigner,
)
from .engines import (
    QPinemInteraction,
    harmonic_buildup,
    ion_photoelectron_decoherence,
    jaynes_cummings_hhg_mode,
    pinem_coupling_from_field,
)

__all__ = ["fringe_closed_form", "fringe_visibility", "jittered_fringe", "qubit_leakage", "ramsey_sequence", "zero_loss_probability", "coherence_profile", "invert_shearing", "measure", "noise_study", "pinem_reconstruct", "pinem_spectrograms", "pinem_stability", "psd_projection", "reconstruct", "sheared_spectrum", "stability_report", "coupling_from_pulse_duration", "density_matrix", "dispersion_operator", "duration_from_fraction",
           "electron_wigner", "measured_spectra", "optimal_compression", "pinem_amplitudes", "pinem_operator",
           "pulse_fwhm_fraction", "reconstruct_density_matrix", "state_fidelity",
    "fundamental_response", "linearization_check", "plasma_defocusing_length", "temporal_mode_backaction",
    "lossy_gaussian_covariance", "self_consistent_driver", "truncated_wigner",
    "LANGE_MADSEN_G0", "FreeElectronCatGenerator", "QPinemInteraction",
    "cavity_hhg_spectrum", "harmonic_buildup",
    "ion_photoelectron_decoherence", "jaynes_cummings_hhg_mode",
    "pinem_coupling_from_field", "qsfa_fock_mode",
]
from .cv_electron_tomography import (  # noqa: E402
    coherence_profile,
    invert_shearing,
    measure,
    noise_study,
    pinem_reconstruct,
    pinem_spectrograms,
    pinem_stability,
    psd_projection,
    reconstruct,
    sheared_spectrum,
    stability_report,
)
from .electron_tomography import (  # noqa: E402
    coupling_from_pulse_duration,
    density_matrix,
    dispersion_operator,
    duration_from_fraction,
    electron_wigner,
    measured_spectra,
    optimal_compression,
    pinem_amplitudes,
    pinem_operator,
    pulse_fwhm_fraction,
    reconstruct_density_matrix,
    state_fidelity,
)
from .free_electron_ramsey import (  # noqa: E402
    fringe_closed_form,
    fringe_visibility,
    jittered_fringe,
    qubit_leakage,
    ramsey_sequence,
    zero_loss_probability,
)
