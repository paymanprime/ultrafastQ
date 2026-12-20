# SPDX-License-Identifier: MIT
"""The generalized ensemble (level 2): weighted states, channels or parameters with bias and validity reports."""

from .core import Ensemble, fluctuating_channel, focal_volume, gauss_gamma_nodes, gauss_nodes, stratified_nodes

__all__ = ["antinormal_moment", "average_validity", "normal_moment", "ordering_error", "photon_distribution", "Ensemble", "stratified_nodes", "gauss_gamma_nodes", "gauss_nodes", "focal_volume", "fluctuating_channel"]
# the M-mode BSV intensity law at the package level (the visual layer prints it)
from .estimators import GammaIntensityLaw  # noqa: E402
from .ordering import (  # noqa: E402
    antinormal_moment,
    average_validity,
    normal_moment,
    ordering_error,
    photon_distribution,
)

__all__ += ["GammaIntensityLaw"]
