# SPDX-License-Identifier: MIT
"""Solids: tight-binding (Wannier-basis) Hamiltonians, multi-band semiconductor Bloch equations in the velocity gauge
with a length-gauge reference, band models with dipoles and the band-basis SBE with intraband and interband currents
crystals as response models of the theory core (``SolidResponse``), a registry of materials with sourced
parameters, and crystals as media of the ensemble layer."""
from .band_models import BandModel
from .clamp import breakdown_field, bsv_ensemble
from .materials import list_materials, material, register_material
from .medium import CrystalMedium, Material
from .response import SolidResponse
from .saturation import (
           critical_fraction,
           effective_mass,
           population_estimate,
           single_shot_scan,
           single_shot_validity,
           solid_harmonic_end,
)
from .sbe import harmonic_spectrum, sbe_length_gauge_1d, sbe_velocity_gauge
from .sbe_bands import sbe_band_basis
from .thin_film import coherence_length, film_yield, film_yield_reflected, fresnel_t
from .tight_binding import TightBinding, monkhorst_pack, rice_mele, single_band_chain
from .topological_models import edge_crossings, haldane, kane_mele, kane_mele_spin_blocks, ribbon, spin_chern_number
from .topology import chain_hhg, chern_number, edge_states, open_chain, qi_wu_zhang, zak_phase
from .wannier import read_wannier90_hr, read_wannier90_r, write_wannier90_hr, write_wannier90_r

__all__ = ["TightBinding", "monkhorst_pack", "rice_mele", "single_band_chain", "sbe_velocity_gauge", "sbe_length_gauge_1d",
           "harmonic_spectrum", "Material", "CrystalMedium", "read_wannier90_hr",
           "write_wannier90_hr", "read_wannier90_r", "write_wannier90_r",
           "zak_phase", "chern_number", "qi_wu_zhang", "open_chain", "edge_states", "chain_hhg",
           "BandModel", "sbe_band_basis", "SolidResponse", "material", "list_materials", "register_material",
           "effective_mass", "critical_fraction", "population_estimate", "single_shot_validity", "solid_harmonic_end", "single_shot_scan",
           "breakdown_field", "bsv_ensemble", "haldane", "kane_mele", "kane_mele_spin_blocks", "ribbon", "edge_crossings",
           "spin_chern_number", "film_yield", "film_yield_reflected", "coherence_length", "fresnel_t"]

# The atom and medium engines: dephasing and excitons in the SBE, thick crystals with
# Maxwell's equations and Sellmeier dispersion
from .dephasing import (  # noqa: E402
           BandShifted,
           WannierGrid,
           high_order_floor,
           intraband_weights,
           phonon_jitter_ensemble,
           relax_band_basis,
           sbe_velocity_gauge_dephasing,
)
from .excitonic import (  # noqa: E402
           BoxKernel,
           Interaction,
           LatticeKernel,
           ParabolicTwoBand,
           coulomb_2d,
           keldysh_2d,
           peak_frequency,
           sbe_excitonic,
           soft_coulomb_1d,
           wannier_equation,
)
from .maxwell_thick import (  # noqa: E402
           BatchedSBEMedium,
           CompositeMedium,
           LorentzPoleMedium,
           pml_reflection,
           propagate_thick,
)
from .sellmeier import LorentzPoles, Sellmeier, TaucLorentz, fit_lorentz_poles, published_sellmeier  # noqa: E402

__all__ += ["sbe_velocity_gauge_dephasing", "intraband_weights", "relax_band_basis", "WannierGrid", "BandShifted",
            "phonon_jitter_ensemble", "high_order_floor", "sbe_excitonic", "wannier_equation", "Interaction", "soft_coulomb_1d",
            "coulomb_2d", "keldysh_2d", "LatticeKernel", "BoxKernel", "ParabolicTwoBand", "peak_frequency",
            "BatchedSBEMedium", "CompositeMedium", "LorentzPoleMedium", "pml_reflection", "propagate_thick",
            "LorentzPoles", "Sellmeier", "TaucLorentz", "fit_lorentz_poles", "published_sellmeier"]

from .excitonic import hartree_matrix  # noqa: E402
from .supercell import Supercell, sbe_supercell, supercell_jitter_ensemble  # noqa: E402

__all__ += ["hartree_matrix", "Supercell", "sbe_supercell", "supercell_jitter_ensemble"]

# paths and zones in reciprocal space (the driven path k0 + A(t) of the SBE, the Brillouin zone, the high-symmetry path)
from .kspace import brillouin_zone, driven_path, high_symmetry_path  # noqa: E402

__all__ += ["driven_path", "brillouin_zone", "high_symmetry_path"]
