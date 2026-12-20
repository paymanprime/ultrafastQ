# SPDX-License-Identifier: MIT
"""QSHHG sideband entanglement engine: seed-sideband channel network,
multimode entanglement, projective state engineering, super-bunching
cascade (Boroumand arXiv:2505.22536 preprint; Lemieux Nat. Photonics
19, 767 (2025) peer-reviewed)."""
from .sidebands import (
    multimode_entanglement,
    projective_state_engineering,
    sideband_g2_cascade,
    sideband_modes,
)

__all__ = [
    "multimode_entanglement", "projective_state_engineering",
    "sideband_g2_cascade", "sideband_modes",
]
