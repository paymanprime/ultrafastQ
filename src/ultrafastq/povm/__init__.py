# SPDX-License-Identifier: MIT
"""Measurement algebra (level 1): POVMs with ordered pre-channels, outcome specs and detector adapters."""

from .adapters import (
    crosstalk_channel,
    from_click_detector,
    from_electron_homodyne,
    from_heterodyne,
    from_homodyne,
    from_mode_sorter,
    from_pnr,
    pnr_response_matrix,
    saturate,
    time_binned_click_povm,
)
from .base import POVM, DetectorModel, OutcomeSpec
from .counting import count_moments, excess_kurtosis_of, from_electron_counter, multi_hit_matrix
from .distributions import EfficiencyChannel, JitterChannel, thin
from .spectrometer import (
    FILTER_WINDOWS,
    SpectrometerDetector,
    SpectrometerResponse,
    ccd_quantum_efficiency,
    filter_transmission,
    from_spectrometer,
    grating_efficiency,
    recorded_end,
    recorded_end_uncertain,
)

__all__ = ["POVM", "OutcomeSpec", "DetectorModel", "EfficiencyChannel", "JitterChannel", "thin", "from_click_detector",
           "FILTER_WINDOWS", "SpectrometerResponse", "ccd_quantum_efficiency", "filter_transmission", "grating_efficiency",
           "recorded_end", "recorded_end_uncertain", "SpectrometerDetector", "from_spectrometer", "from_electron_counter", "count_moments",
           "excess_kurtosis_of", "multi_hit_matrix",
           "time_binned_click_povm", "from_pnr", "pnr_response_matrix", "crosstalk_channel", "saturate", "from_homodyne", "from_heterodyne", "from_electron_homodyne", "from_mode_sorter"]

# the photoelectron spectrometer at the package level (the visual layer draws it)
from .electron_spectrometer import ElectronSpectrometer  # noqa: E402

__all__ += ["ElectronSpectrometer"]
