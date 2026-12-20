# SPDX-License-Identifier: MIT
"""Central potentials of the single active electron (the SAE model potentials of the noble gases).

A potential provides V(r), dV/dr (for the Ehrenfest acceleration), the charge at the origin (for the l = 0 corner
correction of the Numerov grid) and its published ionization potential when it models an atom.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional, cast

import numpy as np
import numpy.typing as npt

__all__ = ["Coulomb", "CustomPotential", "TongLin", "TONG_LIN_PARAMETERS", "TruncatedPotential"]


def _arr(r: npt.ArrayLike) -> np.ndarray:
    """r as a float array, or complex when it is complex (the scaled coordinates of irECS)."""
    a = np.asarray(r)
    return a if np.iscomplexobj(a) else np.asarray(a, float)


@dataclass(frozen=True)
class Coulomb:
    Z: float = 1.0

    def V(self, r: npt.ArrayLike) -> np.ndarray:
        return -self.Z / _arr(r)

    def dVdr(self, r: npt.ArrayLike) -> np.ndarray:
        return self.Z / _arr(r) ** 2

    @property
    def z_origin(self) -> float:
        return float(self.Z)

    @property
    def ionization_potential(self) -> float:
        return 0.5 * self.Z**2

    name: str = "Coulomb"


@dataclass(frozen=True)
class CustomPotential:
    V_fn: Callable[[np.ndarray], npt.ArrayLike]
    dVdr_fn: Callable[[np.ndarray], npt.ArrayLike]
    z_origin: float = 1.0
    ionization_potential: Optional[float] = None
    name: str = "custom"
    reference: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def V(self, r: npt.ArrayLike) -> np.ndarray:
        a = _arr(r)
        return np.asarray(self.V_fn(a), a.dtype)

    def dVdr(self, r: npt.ArrayLike) -> np.ndarray:
        a = _arr(r)
        return np.asarray(self.dVdr_fn(a), a.dtype)


#: The model potential V(r) = -[Zc + a1 exp(-a2 r) + a3 r exp(-a4 r) + a5 exp(-a6 r)] / r of Tong and Lin, J. Phys. B
#: 38, 2593 (2005), with (Zc, a1 .. a6), the valence shell (n, l) as the eigenstate of the model potential, and the
#: ionization potential of the library (a.u.). He, Ne and Ar are Table 1 of that paper. The Xe parameters have the same
#: form but are not in it (its Table 1 lists H, He, Ne, Ar, Rb and the ions Ne+ and Ar+; their source is not traced), so
#: Xe is checked by its level alone; krypton has no parameters of this
#: form in the library (no SAE potential of krypton: its runs use Hartree-Fock and TDCIS, ``manybody``). The charge at
#: the origin Zc + a1 + a5 equals the nuclear charge (2, 10, 18, 54): a check of the transcription; the computed valence
#: level is checked against the ionization potential (Xe within 1.5 mHa).
TONG_LIN_PARAMETERS: dict[str, dict[str, Any]] = {
    "He": {"params": (1.0, 1.231, 0.662, -1.325, 1.236, -0.231, 0.480), "Z": 2, "valence": (1, 0), "Ip": 0.9036},
    "Ne": {"params": (1.0, 8.069, 2.148, -3.570, 1.986, 0.931, 0.602), "Z": 10, "valence": (2, 1), "Ip": 0.7925},
    "Ar": {"params": (1.0, 16.039, 2.007, -25.543, 4.525, 0.961, 0.443), "Z": 18, "valence": (3, 1), "Ip": 0.5792},
    "Xe": {"params": (1.0, 51.356, 2.112, -99.927, 3.737, 1.644, 0.431), "Z": 54, "valence": (5, 1), "Ip": 0.4458},
}


@dataclass(frozen=True)
class TongLin:
    """The single-active-electron model potential of Tong and Lin (2005) for He, Ne and Ar, and of that form for Xe
    (parameters not from that paper: :data:`TONG_LIN_PARAMETERS`)."""
    atom: str = "Ar"

    @property
    def params(self) -> tuple[float, ...]:
        return cast(tuple[float, ...], TONG_LIN_PARAMETERS[self.atom]["params"])

    def _f(self, r: np.ndarray) -> np.ndarray:
        Zc, a1, a2, a3, a4, a5, a6 = self.params
        return Zc + a1 * np.exp(-a2 * r) + a3 * r * np.exp(-a4 * r) + a5 * np.exp(-a6 * r)

    def V(self, r: npt.ArrayLike) -> np.ndarray:
        r = _arr(r)
        return cast(np.ndarray, -self._f(r) / r)

    def dVdr(self, r: npt.ArrayLike) -> np.ndarray:
        r = _arr(r)
        Zc, a1, a2, a3, a4, a5, a6 = self.params
        fp = -a1 * a2 * np.exp(-a2 * r) + a3 * np.exp(-a4 * r) * (1 - a4 * r) - a5 * a6 * np.exp(-a6 * r)
        return cast(np.ndarray, self._f(r) / r**2 - fp / r)

    @property
    def z_origin(self) -> float:
        Zc, a1, a2, a3, a4, a5, a6 = self.params
        return float(Zc + a1 + a5)

    @property
    def ionization_potential(self) -> float:
        return float(TONG_LIN_PARAMETERS[self.atom]["Ip"])

    @property
    def valence(self) -> tuple[int, int]:
        return cast(tuple[int, int], TONG_LIN_PARAMETERS[self.atom]["valence"])

    @property
    def name(self) -> str:
        return f"Tong-Lin {self.atom}"

    @property
    def meta(self) -> dict[str, Any]:
        ref = ("Tong and Lin, J. Phys. B 38, 2593 (2005), Table 1" if self.atom != "Xe" else
               "the form of Tong and Lin, J. Phys. B 38, 2593 (2005); parameters not from that paper (source not traced)")
        return {"atom": self.atom, "params": list(self.params), "reference": ref}


@dataclass(frozen=True)
class TruncatedPotential:
    """A potential switched off smoothly before the tSURFF surface: V(r) s(r) with s = 1 for r < r_cut - width, s =
    cos^2(pi (r - r_cut + width) / (2 width)) up to r_cut and 0 beyond, so that the electron is free outside r_cut and
    the Volkov waves of the surface flux are exact there. For Coulomb the long-range tail is cut, which restricts the
    accuracy at low photoelectron energies."""
    base: Any
    r_cut: float
    width: float = 5.0

    def _s(self, r: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
        r = np.asarray(np.real(np.asarray(r)), float)     # the switch of the scaled coordinates (irECS) is that of Re z
        x = np.clip((r - (self.r_cut - self.width)) / self.width, 0.0, 1.0)
        s = np.where(x >= 1.0, 0.0, np.cos(0.5 * np.pi * x) ** 2)            # exactly zero outside (free electrons)
        return s, -np.pi / (2 * self.width) * np.sin(np.pi * x) * ((x > 0) & (x < 1))

    def V(self, r: npt.ArrayLike) -> np.ndarray:
        s, _ = self._s(r)
        return cast(np.ndarray, self.base.V(r) * s)

    def dVdr(self, r: npt.ArrayLike) -> np.ndarray:
        s, ds = self._s(r)
        return cast(np.ndarray, self.base.dVdr(r) * s + self.base.V(r) * ds)

    @property
    def z_origin(self) -> float:
        return float(self.base.z_origin)

    @property
    def ionization_potential(self) -> float:
        return float(self.base.ionization_potential)

    @property
    def valence(self) -> Optional[tuple[int, int]]:
        return getattr(self.base, "valence", None)

    @property
    def name(self) -> str:
        return f"{getattr(self.base, 'name', 'potential')} truncated at {self.r_cut}"
