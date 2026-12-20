# SPDX-License-Identifier: MIT
"""The hybrid CV ⊗ DV core (level 2): matter ⊗ field states, frames, operations, dynamics and sources."""

from .backends import LowRankHybridState, propagate_lowrank, rank_convergence
from .dynamics import HybridGenerator, field_operators, propagate, propagate_converged
from .frames import FrameTransform, displacement_operator
from .operations import (
    chsh,
    coherence,
    condition,
    entanglement,
    entropy,
    fock_projectors,
    from_channel_amplitudes,
    joint_distribution,
    purity,
    purity_vs_parameter,
    reduce_field,
    reduce_matter,
)
from .sources import (
    IonizationBackActionSource,
    JaynesCummingsSource,
    PINEMSource,
    TwoLevelEmitterSource,
    coherent_vector,
    heralded_photon_statistics,
)
from .spec import FieldSpec, Frame, MatterImport, MatterLevel, MatterSpec
from .state import HybridDiagnostics, HybridState

__all__ = ["coincidence_to_accidental", "coupling_from_mean_photons", "electron_photon_correlation", "hbt_simulation", "heralded_distribution", "joint_amplitudes", "electron_photon_joint", "klyshko_efficiency", "loss_distribution", "measured_g2", "photon_statistics", "unheralded_statistics", "Frame", "MatterLevel", "MatterImport", "MatterSpec", "FieldSpec", "HybridState", "HybridDiagnostics",
           "HybridGenerator", "field_operators", "propagate", "propagate_converged", "FrameTransform",
           "displacement_operator", "reduce_matter", "reduce_field", "purity", "entropy", "coherence", "condition",
           "entanglement", "chsh", "joint_distribution", "fock_projectors", "from_channel_amplitudes", "purity_vs_parameter", "TwoLevelEmitterSource",
           "JaynesCummingsSource", "PINEMSource", "coherent_vector", "IonizationBackActionSource", "LowRankHybridState",
           "propagate_lowrank", "rank_convergence", "heralded_photon_statistics"]
from .electron_heralded_light import (  # noqa: E402
    coincidence_to_accidental,
    coupling_from_mean_photons,
    electron_photon_correlation,
    electron_photon_joint,
    hbt_simulation,
    heralded_distribution,
    joint_amplitudes,
    klyshko_efficiency,
    loss_distribution,
    measured_g2,
    photon_statistics,
    unheralded_statistics,
)
