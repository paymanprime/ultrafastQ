# SPDX-License-Identifier: MIT
"""Non-Gaussian core: exact few-component LCoG states — cat/kitten states, coherent-state
superpositions, photon-subtracted/added squeezed states."""

from .bsv_mixture import (
    bsv_mixture_decomposition,
    component_state,
    kerr_component_negativity,
    kerr_mixture_negativity,
    mixture_covariance_residual,
)
from .fisher import cat_phase_qfi, kitten_phase_qfi, phase_qfi_pure, qfi_under_loss
from .gaussian_breakdown import (
    cumulant_diagnostic,
    gaussian_breakdown_report,
    response_linearity,
)
from .hhg_cat import (
    conditioned_cat_state,
    css_photon_distribution,
    kitten_state,
    kitten_wigner_reference,
)
from .multimode_lcog import (
    MultimodeLCoG,
    entangled_coherent_state,
    gaussian_reference,
    gaussian_unitary_distance,
    gkp_state,
    hs_non_gaussianity,
    negativity_under_loss,
)
from .photon_ops import (
    photon_add,
    photon_subtract,
    pssv_wigner_reference,
)
from .polynomial import PolyGaussianState, gaussian_expectation
from .states import SumOfGaussians
from .stellar import stellar_hierarchy_table, stellar_rank_upper
from .witnesses import (
    css_photon_moments,
    mari_eisert_flag,
    negativity_volume,
    photon_number_distribution,
    photon_number_moments,
    qng_certify,
)

__all__ = ["herald_click", "heralded_tmsv_reference", "condition_mixture", "condition_on_driver",
    "coherent_likelihood", "marginalize", "EdgeworthState",
    "MultimodeLCoG", "entangled_coherent_state", "gaussian_reference", "gaussian_unitary_distance",
    "gkp_state", "hs_non_gaussianity", "negativity_under_loss", "PolyGaussianState", "gaussian_expectation",
    "css_photon_moments", "photon_number_moments",
    "bsv_mixture_decomposition", "component_state",
    "kerr_component_negativity", "kerr_mixture_negativity",
    "mixture_covariance_residual", "cat_phase_qfi", "kitten_phase_qfi", "phase_qfi_pure",
    "qfi_under_loss",
    "cumulant_diagnostic", "gaussian_breakdown_report",
    "response_linearity", "stellar_hierarchy_table",
    "stellar_rank_upper", "mari_eisert_flag", "negativity_volume",
    "photon_number_distribution", "qng_certify",
    "SumOfGaussians",
    "conditioned_cat_state",
    "css_photon_distribution",
    "kitten_state",
    "kitten_wigner_reference",
    "photon_add",
    "photon_subtract",
    "pssv_wigner_reference",
]
from .edgeworth import EdgeworthState  # noqa: E402
from .heralding import (  # noqa: E402
    coherent_likelihood,
    condition_mixture,
    condition_on_driver,
    herald_click,
    heralded_tmsv_reference,
    marginalize,
)
