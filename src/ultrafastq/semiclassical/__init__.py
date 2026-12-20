# SPDX-License-Identifier: MIT
"""Classical-driver strong-field baseline (three-step model, SFA)."""
from .qadk import (
                   boost_vs_g2,
                   effective_intensity_boost,
                   infer_intensity_from_boost,
                   infer_nonlinearity_from_boost,
                   ionization_conditioned_state,
                   keldysh_parameter,
                   multiphoton_boost,
                   qadk_rate,
)
from .saddlepoint import (
                   GaussianBound,
                   Hydrogenic1s,
                   LCAODiatomic,
                   classical_return_map,
                   harmonic_phase_coherence,
                   harmonic_phase_derivative,
                   noble_gas,
                   orbit_amplitude,
                   quantum_orbits,
                   saddle_point_spectrum,
)
from .sfa import (
                   adk_rate_absolute,
                   classical_paths,
                   classical_trajectories,
                   cutoff_energy,
                   ground_state_survival,
                   harmonic_peak_envelope,
                   orbit_partition,
                   periodic_sfa_amplitudes,
                   plateau_knee,
                   ponderomotive_energy,
                   set_sfa_kernel_backend,
                   sfa_dipole_response,
                   sfa_dipole_response_batch,
                   sfa_dipole_spectrum,
                   spectrum_cutoff,
)

__all__ = ["orbit_partition", "periodic_sfa_amplitudes", "amplitude_spread_coherence", "intensity_phase_coefficients", "p_marginal", "p_marginal_numerical", "p_marginal_widths", "path_amplitudes", "phase_and_amplitude_spread_coherence", "phase_jitter_is_path_blind",
    "boost_vs_g2", "effective_intensity_boost", "infer_intensity_from_boost", "infer_nonlinearity_from_boost", "ionization_conditioned_state", "keldysh_parameter", "multiphoton_boost", "qadk_rate",
    "set_sfa_kernel_backend",
    "GaussianBound", "Hydrogenic1s", "LCAODiatomic", "classical_return_map",
    "harmonic_phase_coherence", "harmonic_phase_derivative", "noble_gas",
    "orbit_amplitude", "quantum_orbits", "saddle_point_spectrum",
    "classical_paths", "classical_trajectories", "cutoff_energy", "ponderomotive_energy",
    "sfa_dipole_spectrum", "spectrum_cutoff",
    "sfa_dipole_response", "sfa_dipole_response_batch", "ground_state_survival", "adk_rate_absolute",
    "plateau_knee", "harmonic_peak_envelope",
]
# quantum orbits for sin^2 pulses with depletion; the module is quantum_orbit_sfa so that it does not shadow the
# function quantum_orbits of saddlepoint
from .quantum_orbit_sfa import (  # noqa: E402
                   QuantumOrbitJet,
                   SinSquaredPulse,
                   quantum_orbit_births,
                   quantum_orbit_dipole_response,
)
from .squeezed_path_control import (  # noqa: E402
                   amplitude_spread_coherence,
                   intensity_phase_coefficients,
                   p_marginal,
                   p_marginal_numerical,
                   p_marginal_widths,
                   path_amplitudes,
                   phase_and_amplitude_spread_coherence,
                   phase_jitter_is_path_blind,
)

__all__ += ["QuantumOrbitJet", "SinSquaredPulse", "quantum_orbit_births", "quantum_orbit_dipole_response"]
# weak fields perturbing high-harmonic generation, order by order on the grid and in the quantum-orbit picture
from .perturbed_hhg import (  # noqa: E402
                   binned_intensities,
                   line_amplitudes,
                   line_catalogue,
                   orbit_response,
                   periodic_response,
                   periodic_sfa_lines,
                   periodic_train_lines,
                   response_lines,
                   train_amplitudes,
)

__all__ += ["binned_intensities", "line_amplitudes", "line_catalogue", "orbit_response", "periodic_response",
            "periodic_sfa_lines", "periodic_train_lines", "response_lines", "train_amplitudes"]
# The SFA-level engines: the shared saddle-point machinery (continuation, continuous branches, the uniform Airy pair,
# Stokes multipliers) and the uniform asymptotics of the quantum orbits through the cutoff
from .saddles import (  # noqa: E402
                   continue_roots,
                   continuous_power,
                   continuous_sign,
                   focal_crossings,
                   hessian_root,
                   stokes_multiplier,
                   uniform_pair,
)
from .uniform import (  # noqa: E402
                   UnitDipole,
                   complex_cutoff,
                   orbit_terms,
                   pair_orbits,
                   uniform_spectrum,
                   uniform_vs_grid,
)

__all__ += ["continue_roots", "continuous_power", "continuous_sign", "focal_crossings", "hessian_root", "stokes_multiplier",
            "uniform_pair", "UnitDipole", "complex_cutoff", "orbit_terms", "pair_orbits", "uniform_spectrum", "uniform_vs_grid"]

# The atom and medium engines: three coalescing saddles -- Picard-Lefschetz thimbles, the uniform cusp (Pearcey)
# approximation, and the two-colour grid SFA through a classical cusp. The Pearcey integral itself is
# semiclassical.pearcey.pearcey (the submodule's name).
from .pearcey import cusp_normal_form, thimble_integral, uniform_three_saddle  # noqa: E402
from .two_colour import TwoColourField, classical_cusp, cusp_comparison  # noqa: E402

__all__ += ["cusp_normal_form", "thimble_integral", "uniform_three_saddle", "TwoColourField", "classical_cusp", "cusp_comparison"]
