# SPDX-License-Identifier: MIT
"""Measurement schemes: quadrature, photon-counting, interferometric, and
photoelectron quantum-state tomography."""
from .detectors import (
                         ClickDetector,
                         EMCCDCamera,
                         PNRDetector,
                         Spectrometer,
                         XUVDetector,
                         filtered_mode_number,
                         filtered_mode_number_svd,
                         multiplexed_clicks,
)
from .electronic import (
                         added_noise_cancellation,
                         environment_spectral_density,
                         junction_shot_noise,
                         vacuum_third_cumulant,
)
from .kraken_noise import (
                         ion_electron_state,
                         kraken_invert,
                         kraken_measurement,
                         propagate_systematics,
                         rabbitt_classical_contrast,
                         rabbitt_contrast_discrimination,
)
from .schemes import (
                         condition_on_click,
                         emccd_detection,
                         g2_inequality,
                         heterodyne_covariance,
                         hom_coincidence,
                         homodyne_distribution,
                         loss_channel,
                         mode_resolved_squeezing,
                         quadrature_variance,
                         squeezing_measurement,
)
from .tomography import (
                         coherence_length,
                         gaussian_wavepacket,
                         kraken_reconstruct,
                         kraken_signal,
                         photoelectron_density_matrix,
                         purity,
                         spin_orbit_channels,
                         vn_entropy,
)
from .xuv_tomography import (
                         displaced_parity_reconstruction,
                         heralded_xuv_photon,
                         retrieve_from_spectrogram,
                         sfa_streaking_spectrogram,
                         xuv_homodyne_distribution,
)

__all__ = ["accidental_fraction", "background_variance", "certification_fraction", "epr_factor", "fitted_width", "formal_certification_fraction", "formal_width", "histogram_variance", "spad_array_sensor", "tpx3cam_sensor", "fidelity", "physical_projection", "rainbow_kraken_reconstruct", "rainbow_kraken_signal", "EMCCDModel", "EventSensorModel", "PixelGrid", "QCMOSModel", "ReadoutNoise", "SPADArrayModel", "correlation_bias", "EventBased",
           "FrameBased", "accidentals", "car", "frames_from_events", "simulate_pair_source", "multiplexed_click_moments", "CalibrationRequirement",
           "ConfusionMatrix", "SNSPDResponse", "SPADResponse", "TESResponse", "UnfoldingReport", "efficiency_confusion",
    "added_noise_cancellation", "environment_spectral_density", "junction_shot_noise", "vacuum_third_cumulant",
    "ClickDetector", "EMCCDCamera", "PNRDetector", "Spectrometer", "XUVDetector", "filtered_mode_number", "filtered_mode_number_svd",
    "multiplexed_clicks", "ion_electron_state", "kraken_invert", "kraken_measurement", "propagate_systematics",
    "rabbitt_classical_contrast", "rabbitt_contrast_discrimination", "displaced_parity_reconstruction",
    "heralded_xuv_photon", "retrieve_from_spectrogram", "sfa_streaking_spectrogram", "xuv_homodyne_distribution",
    "condition_on_click", "emccd_detection", "g2_inequality",
    "heterodyne_covariance", "hom_coincidence", "homodyne_distribution",
    "loss_channel", "quadrature_variance", "squeezing_measurement", "mode_resolved_squeezing",
    "coherence_length", "gaussian_wavepacket", "kraken_reconstruct",
    "kraken_signal", "photoelectron_density_matrix", "purity",
    "spin_orbit_channels", "vn_entropy",
]
from .arrays import (  # noqa: E402
                         EMCCDModel,
                         EventSensorModel,
                         PixelGrid,
                         QCMOSModel,
                         ReadoutNoise,
                         SPADArrayModel,
                         correlation_bias,
)
from .camera_entanglement import (  # noqa: E402
                         accidental_fraction,
                         background_variance,
                         certification_fraction,
                         epr_factor,
                         fitted_width,
                         formal_certification_fraction,
                         formal_width,
                         histogram_variance,
                         spad_array_sensor,
                         tpx3cam_sensor,
)
from .coincidence import (  # noqa: E402
                         EventBased,
                         FrameBased,
                         accidentals,
                         car,
                         frames_from_events,
                         multiplexed_click_moments,
                         simulate_pair_source,
)
from .rainbow_kraken import (  # noqa: E402
                         fidelity,
                         physical_projection,
                         rainbow_kraken_reconstruct,
                         rainbow_kraken_signal,
)
from .response import (  # noqa: E402
                         CalibrationRequirement,
                         ConfusionMatrix,
                         SNSPDResponse,
                         SPADResponse,
                         TESResponse,
                         UnfoldingReport,
                         efficiency_confusion,
)
