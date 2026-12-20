# SPDX-License-Identifier: MIT
"""The many-electron core.

* :mod:`~ultrafastq.manybody.hartree_fock` -- closed-shell atomic Hartree-Fock on the FE-DVR radial grid (He to Xe), the
  radial Poisson solver of the multipole potentials, the angular algebra (3j, Gaunt, Clebsch-Gordan) and the
  one-electron reference of the single-orbital identity.
* :mod:`~ultrafastq.manybody.tdcis` -- time-dependent configuration interaction singles with intra- and interchannel
  coupling, spin-orbit-split holes, the ionic density matrix, channel-resolved surface flux and linear-response
  cross-sections.
* :mod:`~ultrafastq.manybody.core_polarization` -- the single-active-electron TDSE with the polarization of the ionic
  core.



* :mod:`~ultrafastq.manybody.tdcasscf` -- TD-CASSCF of two electrons in partial waves on the TDCIS grid (frozen-orbital singles equal TDCIS, one orbital equals TDHF);
* :mod:`~ultrafastq.manybody.molecular_channels` -- molecular channels of a linear molecule (haCC style): a single-centre
  FE-DVR electron with Hartree-Fock ionic channels, a PySCF frozen core (cell molecular-channels-trecx against tRecX's haCC);
* :mod:`~ultrafastq.manybody.nuclear_motion` -- the decoherence and revivals of an ionic or electronic coherence by
  nuclear motion on harmonic surfaces (the SiH4 target of Matselyukh et al.).



* :mod:`~ultrafastq.manybody.tdcis_vector` -- TDCIS in a field of any polarization (all (l, m) partial waves, the ion's
  dipole coupling and monopole), the ion-photoelectron spin density matrix and its entanglement (circular fields);
* :mod:`~ultrafastq.manybody.vibronic` -- the quadratic vibronic-coupling model of electronic states coupled to normal
  modes (Jahn-Teller and non-adiabatic couplings), propagated as a matrix product state.
"""
from __future__ import annotations

from .core_polarization import CorePolarizationPotential, PolarizedCoreSAE, effective_coupling_radius
from .hartree_fock import (
    CLOSED_SHELL_CONFIGURATIONS,
    HF_REFERENCE,
    CentralPotentialReference,
    HFAtom,
    RadialPoisson,
    atomic_grid,
    clebsch_gordan,
    derivative_matrix,
    fedvr_values,
    gaunt,
    hartree_fock,
    inner_points,
    kinetic_matrix,
    wigner3j,
)
from .molecular_channels import (
    MolecularChannels,
    SingleCentreBasis,
    SingleCentreHF,
    linear_molecule,
    molecular_grid,
    pyscf_setup,
)
from .nuclear_motion import HarmonicSurfaces, decoherence_times, harmonic_surfaces_from_scan, pyscf_mode_scan
from .tdcasscf import (
    HELIUM_EXACT,
    TDCASSCF,
    PairState,
    PartialWaveSpace,
    cis_singles_matrix,
    frozen_singles_run,
    tdhf_pair,
)
from .tdcis import (
    AU_MEGABARN,
    COUPLINGS,
    TDCIS,
    Hole,
    SAEEigenbasis,
    absorption_cross_section,
    channel_spectra,
    cis_dipole_expectation,
    cos_coupling,
)
from .tdcis_vector import VectorTDCIS, ion_spin_entanglement
from .vibronic import (
    VibronicModel,
    jahn_teller_constant,
    manifold_coherence,
    oscillator_operators,
    t2_coupling_matrices,
    tetrahedral_t2_model,
)

__all__ = ["CLOSED_SHELL_CONFIGURATIONS", "HF_REFERENCE", "CentralPotentialReference", "HFAtom", "RadialPoisson", "atomic_grid",
           "clebsch_gordan", "derivative_matrix", "fedvr_values", "gaunt", "hartree_fock", "inner_points", "kinetic_matrix", "wigner3j",
           "AU_MEGABARN", "COUPLINGS", "TDCIS", "Hole", "SAEEigenbasis", "absorption_cross_section", "channel_spectra",
           "cis_dipole_expectation", "cos_coupling", "CorePolarizationPotential", "PolarizedCoreSAE",
           "effective_coupling_radius", "MolecularChannels", "SingleCentreBasis", "SingleCentreHF", "linear_molecule",
           "molecular_grid", "pyscf_setup", "HarmonicSurfaces", "decoherence_times", "harmonic_surfaces_from_scan",
           "pyscf_mode_scan", "HELIUM_EXACT", "TDCASSCF", "PairState", "PartialWaveSpace", "cis_singles_matrix",
           "frozen_singles_run", "tdhf_pair", "VectorTDCIS", "ion_spin_entanglement", "VibronicModel", "jahn_teller_constant",
           "manifold_coherence", "oscillator_operators", "t2_coupling_matrices", "tetrahedral_t2_model"]
