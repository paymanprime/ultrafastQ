# SPDX-License-Identifier: MIT
"""Specifications of the hybrid CV ⊗ DV core: matter levels, imported matter data, field spaces, frames."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Hashable, Mapping, Optional


class Frame(Enum):
    LAB = "lab"
    DISPLACED = "displaced"
    ROTATING = "rotating"


@dataclass(frozen=True)
class MatterLevel:
    label: Hashable
    energy: float = 0.0
    degeneracy: int = 1
    meta: Mapping[str, Any] = field(default_factory=dict, compare=False)


@dataclass(frozen=True)
class MatterImport:
    """Provenance of matter data computed outside the library (quarantined: never a quantitative check)."""

    source: str
    quantity: str
    checked: str
    provenance: str = "unpublished"


@dataclass(frozen=True)
class MatterSpec:
    levels: tuple
    kind: str = "few_level"             # "few_level" | "ladder" | "channels" | "continuum_discretized"
    structure: Optional[str] = None     # "shift" for ladders (the coupling moves n -> n ± 1 only)
    modes: Optional[tuple] = None
    imports: tuple = ()

    @property
    def dim(self) -> int:
        return sum(int(lv.degeneracy) for lv in self.levels)

    @classmethod
    def two_level(cls, delta: float = 0.0) -> "MatterSpec":
        return cls((MatterLevel("e", 0.5 * delta), MatterLevel("g", -0.5 * delta)), "few_level")

    @classmethod
    def ladder(cls, n_sidebands: int, quantum: float = 1.0) -> "MatterSpec":
        levels = tuple(MatterLevel(n, n * quantum) for n in range(-int(n_sidebands), int(n_sidebands) + 1))
        return cls(levels, "ladder", structure="shift")

    @classmethod
    def channels(cls, labels, energies=None, imports=()) -> "MatterSpec":
        energies = energies if energies is not None else [0.0] * len(labels)
        return cls(tuple(MatterLevel(lab, float(e)) for lab, e in zip(labels, energies)), "channels", imports=tuple(imports))


@dataclass(frozen=True)
class FieldSpec:
    rep: str = "F"
    modes: Optional[tuple] = None
    dims: tuple = (20,)
    frame: Frame = Frame.LAB
    displacement: Optional[complex] = None      # the mean removed in the displaced frame

    @property
    def dim(self) -> int:
        out = 1
        for d in self.dims:
            out *= int(d)
        return out


__all__ = ["Frame", "MatterLevel", "MatterImport", "MatterSpec", "FieldSpec"]
