# SPDX-License-Identifier: MIT
"""Click statistics & quantum-non-Gaussianity witness layer for HHG
light: multiplexed clicks, sub-binomial witness, interorder heralding,
QNG depth, Duan-Simon entanglement criterion."""
from .antibunching import (
                           antibunching_witness,
                           diluted_g2,
                           emitter_number_crossover,
                           fock_reference,
                           shots_to_certify_antibunching,
)
from .clicks import (
                           binomial_thinning,
                           click_histogram,
                           gaussian_photon_statistics,
                           heralded_interorder_stats,
                           photon_statistics,
                           sub_binomial_witness,
)
from .qng import (
                           duan_simon_criterion,
                           gaussian_boundary,
                           is_quantum_non_gaussian,
                           qng_depth,
)
from .topology import gaussian_counting_statistics, topological_photon_statistics, topology_counting_scan

__all__ = [
    "gaussian_counting_statistics", "topological_photon_statistics", "topology_counting_scan",
    "antibunching_witness", "diluted_g2", "emitter_number_crossover", "fock_reference", "shots_to_certify_antibunching",
    "binomial_thinning", "click_histogram", "duan_simon_criterion",
    "gaussian_boundary", "gaussian_photon_statistics",
    "heralded_interorder_stats", "is_quantum_non_gaussian",
    "photon_statistics", "qng_depth", "sub_binomial_witness",
]
