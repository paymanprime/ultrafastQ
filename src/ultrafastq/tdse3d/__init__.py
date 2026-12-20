# SPDX-License-Identifier: MIT
"""Native three-dimensional TDSE of one active electron.

The radial core, the length- and velocity-gauge propagators (their gauge invariance verified), the pulses and the shared
spectral measure, checkpointed segments and the medium."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .grid import RadialGrid
from .potentials import TONG_LIN_PARAMETERS, Coulomb, CustomPotential, TongLin, TruncatedPotential
from .pulses import FlatTopPulse, LibraryPulse, VectorPotentialPulse
from .rules import auto_grid
from .solver import TDSE3D
from .states import bound_states
from .store import RunStore, run_key
from .tsurff import tsurff_spectrum

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt

__all__ = ["RadialGrid", "Coulomb", "CustomPotential", "TongLin", "TONG_LIN_PARAMETERS", "LibraryPulse", "VectorPotentialPulse", "FlatTopPulse", "auto_grid", "TDSE3D",
           "bound_states", "RunStore", "run_key", "TruncatedPotential", "tsurff_spectrum"]


def depletion_curve(medium: Any, intensities_wcm2: npt.ArrayLike, omega: float = 0.057, n_cycles: float = 8.0, **kwargs: Any) -> np.ndarray:
    """The ground-state depletion of ``medium`` (e.g. :class:`media.TDSEAtom3D`, closed shells included) at each peak
    intensity, through ``response_batch`` (shared grids per band, the run store): the parent curve that
    :func:`strong_field.calibration.calibrate_rates` fits a rate model to (plan Section 5.7)."""
    import numpy as _np
    E0s = _np.sqrt(_np.asarray(intensities_wcm2, float) / 3.50944758e16)
    batch = medium.response_batch(list(E0s), omega, n_cycles=n_cycles, **kwargs) if hasattr(medium, "response_batch") else \
        [medium.response(e, omega, n_cycles=n_cycles, **kwargs) for e in E0s]
    return _np.array([float(r["ground_state_depletion"]) for r in batch])


__all__ = __all__ + ["depletion_curve"]

from .fedvr import TDSE3DFEDVR, FEDVRGrid, fedvr_bound_states, graded_elements  # noqa: E402

__all__ = __all__ + ["FEDVRGrid", "TDSE3DFEDVR", "fedvr_bound_states", "graded_elements"]

# The SFA-level engines: continuum states on the FE-DVR grid and photoelectron flux on the irECS grid (tSURFF with a
# surface record, iSURF, partial-wave channels, window operators)
from .continuum import (  # noqa: E402
    ScatteringState,
    coulomb_functions,
    coulomb_phase,
    elastic_amplitude,
    phase_shifts,
    photoionization_cross_section,
    quantum_defects,
    recombination_dipole,
    scattering_state,
)
from .flux import irecs_surface_run, isurf_spectrum, partial_wave_spectrum, window_spectrum  # noqa: E402

__all__ = __all__ + ["ScatteringState", "coulomb_functions", "coulomb_phase", "elastic_amplitude", "phase_shifts",
                     "photoionization_cross_section", "quantum_defects", "recombination_dipole", "scattering_state",
                     "irecs_surface_run", "isurf_spectrum", "partial_wave_spectrum", "window_spectrum"]

# The atom and medium engines: backpropagation of photoelectron wave packets (the attoclock)
from .attoclock import (  # noqa: E402
    ExitResult,
    asymptotic_momentum,
    attoclock_analysis,
    backpropagate,
    wavefunction_sample,
)

__all__ = __all__ + ["ExitResult", "asymptotic_momentum", "attoclock_analysis", "backpropagate", "wavefunction_sample"]

from .nondipole3d import NondipoleAtom  # noqa: E402

__all__ = __all__ + ["NondipoleAtom"]

from .xp_batch import (  # noqa: E402
    PCRSolver,
    array_namespace,
    run_batch_xp,
)

__all__ = __all__ + ["PCRSolver", "array_namespace", "run_batch_xp"]
