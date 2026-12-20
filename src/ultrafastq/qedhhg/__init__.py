# SPDX-License-Identifier: MIT
"""Second-quantized high-harmonic generation: the electron–photon wavefunction solved without semiclassical or
perturbative approximations.

Two references are implemented in full.

* :mod:`~ultrafastq.qedhhg.single_mode` — de-la-Peña, Neufeld, Even Tzur, Cohen, Appel & Rubio, J. Chem. Theory
  Comput. 21, 283 (2025); arXiv:2409.13614.  One quantized driving mode and one active electron on a joint grid, the
  exact benchmark against which multi-trajectory Ehrenfest dynamics is tested.
* :mod:`~ultrafastq.qedhhg.harmonic_modes` — de-la-Peña, Appel, Rubio & Neufeld, arXiv:2512.03987.  Two quantized
  harmonic modes starting in vacuum under a classical driver, giving the inter-harmonic correlations g² and R and
  their focal average.

:mod:`~ultrafastq.qedhhg.atoms` and :mod:`~ultrafastq.qedhhg.envelopes` hold the model atoms, the cavity coupling
λ = √(8π/L_C) and the two pulse envelopes both references use."""

from .atoms import (
                    HELIUM_IP,
                    NEON_IP,
                    NEON_SOFTENING,
                    POTENTIALS,
                    ElectronGrid,
                    ModelAtom,
                    gaussian_neon,
                    keldysh_parameter,
                    quiver_length,
                    screened_helium,
                    soft_coulomb,
)
from .envelopes import cavity_length, duration_jctc, duration_letter, effective_coupling, envelope_jctc, envelope_letter
from .harmonic_modes import (
                    AU_INTENSITY_W_CM2,
                    HarmonicModeQED,
                    adaptive_fock_cutoff,
                    cauchy_schwarz_violation,
                    field_from_intensity,
                    fluctuation_share_from_rdm,
                    focal_average,
                    focal_weights,
                    fock_tail_weights,
                    grid_certificate,
                    intensity_from_field,
                    log_intensity_grid,
                    photon_observables,
)
from .jaynes_cummings import (  # noqa: E402
                    JaynesCummingsHHG,
                    coherent_amplitude,
                    joint_observables,
                    mode_density_matrix,
                    mode_observables,
)
from .single_mode import (
                    SingleModeQED,
                    dipole_spectrum,
                    entanglement_entropy,
                    harmonic_yield,
                    normalized_yields,
                    squeezed_coherent_wavefunction,
                    squeezed_correlation,
                    squeezed_fock_mean,
                    squeezed_moments,
                    wigner_samples,
)

__all__ = ["fluctuation_share_from_rdm", "AU_INTENSITY_W_CM2", "JaynesCummingsHHG", "coherent_amplitude", "joint_observables",
           "mode_density_matrix", "mode_observables", "ElectronGrid", "HELIUM_IP", "HarmonicModeQED", "ModelAtom", "NEON_IP",
           "NEON_SOFTENING", "POTENTIALS", "SingleModeQED", "cauchy_schwarz_violation", "grid_certificate", "adaptive_fock_cutoff",
           "fock_tail_weights", "cavity_length",
           "dipole_spectrum", "duration_jctc", "duration_letter", "effective_coupling", "entanglement_entropy",
           "envelope_jctc", "envelope_letter", "field_from_intensity", "focal_average", "focal_weights",
           "gaussian_neon", "harmonic_yield", "intensity_from_field", "keldysh_parameter", "log_intensity_grid",
           "normalized_yields", "photon_observables", "quiver_length", "screened_helium", "soft_coulomb",
           "squeezed_coherent_wavefunction", "squeezed_correlation", "squeezed_fock_mean", "squeezed_moments",
           "wigner_samples"]

from .mode_chain import MultimodeQEDChain, chain_mapping  # noqa: E402

__all__ += ["MultimodeQEDChain", "chain_mapping"]

# the cylindrical (rho, z) atom and its grid at the package level
from .cylindrical import CylindricalAtom, CylindricalGrid  # noqa: E402

__all__ += ["CylindricalAtom", "CylindricalGrid"]
