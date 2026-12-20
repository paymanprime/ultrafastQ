# SPDX-License-Identifier: MIT
"""Light-source drivers: unified abstraction over driving-field states.

:mod:`ultrafastq.drivers.ensemble_sampling` supplies the complex-amplitude
and stochastic-waveform samplers used by the ``"amplitude"`` and
``"trajectory"`` modes of :func:`ultrafastq.experiment.run_experiment`.
"""
from .ensemble_sampling import (
    effective_mode_number,
    field_fn_from_amplitude,
    sample_amplitudes,
    sample_mode_coefficients,
    sample_waveforms,
    temporal_modes,
)
from .sources import (
    AmplitudeSqueezedDriver,
    BSVDriver,
    CoherentDriver,
    Driver,
    HeavyTailDriver,
    PhaseSqueezedDriver,
    PumpProbeDriver,
    ThermalDriver,
)

__all__ = [
    "HeavyTailDriver",
    "AmplitudeSqueezedDriver", "BSVDriver", "CoherentDriver", "Driver",
    "PhaseSqueezedDriver", "PumpProbeDriver", "ThermalDriver",
    "temporal_modes", "sample_mode_coefficients", "sample_amplitudes",
    "sample_waveforms", "field_fn_from_amplitude", "effective_mode_number",
]

# The atom and medium engines: one sampler for the driver's phase-space representations
from .sampling import (  # noqa: E402
    DriveEstimate,
    DriveSamples,
    estimate,
    normal_order_moment,
    normal_order_values,
    sample_drive,
)

__all__ += ["DriveSamples", "DriveEstimate", "sample_drive", "estimate", "normal_order_moment", "normal_order_values"]
