# SPDX-License-Identifier: MIT
"""Kerr-induced deterministic non-Gaussianity of BSV: SPM phase map,
S-shaped Husimi, f-2f retrieval, squeezed-coherent mixture
decomposition (Rasputnyi et al., Optica 13, 1232 (2026); arXiv:2512.17797 -- peer-reviewed)."""
from .kerr import (
    f2f_single_shot,
    husimi_s_shape,
    kerr_map_ensemble,
    kerr_phase,
    nongaussianity_measures,
    rasputnyi2026_preset,
    retrieve_kerr_constant,
    sample_bsv_husimi,
    squeezed_coherent_mixture_decomposition,
)

__all__ = [
    "f2f_single_shot", "husimi_s_shape", "kerr_map_ensemble",
    "kerr_phase", "nongaussianity_measures", "rasputnyi2026_preset",
    "retrieve_kerr_constant", "sample_bsv_husimi",
    "squeezed_coherent_mixture_decomposition",
]
