# SPDX-License-Identifier: MIT
"""The model hierarchy: levels with their approximations, domains, parents and calibration maps; the cross-level
consistency matrix; a report of the levels that apply to a scenario."""
from .consistency import Cell, consistency_matrix, sfa_vs_3d_ends
from .registry import Level, Scenario, get_level, hierarchy_report, list_levels, plasma_phase, register_level

__all__ = ["Level", "Scenario", "register_level", "get_level", "list_levels", "hierarchy_report", "plasma_phase", "Cell",
           "consistency_matrix", "sfa_vs_3d_ends"]

# the hierarchy provides its mechanism view (the visual layer may not import this layer-4 package)
from . import views as views  # noqa: E402,F401
