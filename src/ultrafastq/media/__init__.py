# SPDX-License-Identifier: MIT
"""Interaction media: unified abstraction over strong-field targets."""
from .finite_chain import SSHChain
from .plasma import (
    PlasmaFWM,
    PlasmaMirror,
    PlasmaSRSqueezer,
    cwe_cutoff_order,
    gamma_max_surface,
    nlc_squeezing_factor,
    nlc_validity_xi,
    rom_cutoff_order,
    rom_spectrum_exponent,
    squeezing_db_to_zeta,
    two_photon_synchrotron_rate,
)
from .quantum_material import BicircularDriver, helicity_spectrum, vector_response
from .sbe_multiband import ExternalMedium, SBEMedium, gapped_graphene, harmonic_yields, rice_mele_chain
from .targets import (
    BlochSolid,
    GasJet,
    Medium,
    MottInsulator,
    SemiconductorMedium,
)
from .tdse1d import TDSEAtom1D, ati_direct_amplitude

__all__ = [
    "SSHChain", "BicircularDriver", "helicity_spectrum", "vector_response",
    "ExternalMedium", "SBEMedium", "gapped_graphene", "harmonic_yields", "rice_mele_chain",
    "TDSEAtom1D", "ati_direct_amplitude",
    "BlochSolid", "GasJet", "Medium", "MottInsulator", "SemiconductorMedium",
    "PlasmaFWM", "PlasmaMirror", "PlasmaSRSqueezer", "cwe_cutoff_order",
    "gamma_max_surface", "nlc_squeezing_factor", "nlc_validity_xi",
    "rom_cutoff_order", "rom_spectrum_exponent", "squeezing_db_to_zeta",
    "two_photon_synchrotron_rate",
]
from .tdse3d import TDSEAtom3D  # noqa: E402 (the native 3D TDSE as a medium)

if "__all__" in globals():
    __all__ = list(__all__) + ["TDSEAtom3D"]

# The atom and medium engines: single-atom response tables with their interpolation error
from .response_table import (  # noqa: E402
    ResponseTable,
    focal_average,
    interpolation_error,
    medium_response,
    sfa_response,
    tdse1d_response,
)

__all__ = list(__all__) + ["ResponseTable", "focal_average", "interpolation_error", "medium_response", "sfa_response",
                           "tdse1d_response"]
