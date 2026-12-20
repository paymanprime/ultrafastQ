# SPDX-License-Identifier: MIT
"""Inverse design: bounded global optimization of library figures of
merit (QFI, log-negativity, K_pair, certification margin, mode-number
targets), Pareto trade-off scans, robustness analysis."""
from .inverse import (
    OBJECTIVES,
    optimize_design,
    pareto_front,
    sensitivity_scan,
)

__all__ = ["OBJECTIVES", "optimize_design", "pareto_front",
           "sensitivity_scan"]
