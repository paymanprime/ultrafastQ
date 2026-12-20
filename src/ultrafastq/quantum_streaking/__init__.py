# SPDX-License-Identifier: MIT
"""Quantum-optical attosecond streaking certification: spectrograms
from quantum IR states, moment analysis, sub-shot-noise certification,
and the g2 blind-spot demonstration (Stammer arXiv:2607.06395,
Zhou/He arXiv:2604.13485 -- preprints)."""
from .streaking import (
    blur_factor,
    certification_limits,
    certification_regime,
    certify_squeezing,
    classical_noise_trace,
    coupling_from_mode_volume,
    first_moment_displacement,
    g2_blind_spot_demo,
    mode_volume_from_coupling,
    second_moment_2omega,
    streaking_trace,
    wavepacket_nodes,
)

__all__ = [
    "certify_squeezing", "first_moment_displacement",
    "g2_blind_spot_demo", "second_moment_2omega", "streaking_trace",
    "classical_noise_trace", "certification_limits", "blur_factor",
    "wavepacket_nodes", "certification_regime", "coupling_from_mode_volume",
    "mode_volume_from_coupling",
]
