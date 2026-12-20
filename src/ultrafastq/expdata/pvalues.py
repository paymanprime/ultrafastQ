# SPDX-License-Identifier: MIT
"""Every p-value carries its assumption class (rule G16)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

ASSUMPTION_CLASSES = ("iid_asymptotic", "parametric_bootstrap", "size_calibrated", "anytime_valid")


@dataclass(frozen=True)
class PValue:
    value: float
    assumptions: str
    reference: str = ""
    n_effective: Optional[int] = None

    def __post_init__(self) -> None:
        if self.assumptions not in ASSUMPTION_CLASSES:
            raise ValueError(f"assumptions must be one of {ASSUMPTION_CLASSES}")
        if not (0.0 <= float(self.value) <= 1.0):
            raise ValueError("a p-value lies in [0, 1]")


__all__ = ["ASSUMPTION_CLASSES", "PValue"]
