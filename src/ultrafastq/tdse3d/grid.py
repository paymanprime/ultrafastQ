# SPDX-License-Identifier: MIT
"""Uniform radial grid with the Numerov-type kinetic operator.

Reduced radial functions phi_l(r_j), r_j = j dr (j = 1 .. N), discretize H_l = -1/2 d^2/dr^2 + l(l+1)/(2 r^2) + V(r)
in the scheme of Muller and of Qprop (Bauer and Koval 2006): Delta_2 = tridiag(1, -2, 1)/dr^2, M = tridiag(1, 10, 1)/12,
and H_l phi = -1/2 Delta_2 phi + M V_l phi = E M phi.  For l = 0 the first diagonal elements are corrected so that the
discrete ground state of -Z/r is exact (Qprop's corner correction, reproduced from the Qprop adapter):
d2[0] = -2/dr^2 (1 - Z dr / (12 - 10 Z dr)), M[0] = 1 + dr^2/12 d2[0].

Since M = 1 + (dr^2/12) Delta_2 (also with the correction), M and Delta_2 commute, and the effective Hamiltonian
H_eff = M^-1 H = -1/2 M^-1 Delta_2 + V_l is symmetric: its eigenvectors are orthogonal in the plain inner product
sum_j phi_j psi_j dr (Qprop's), and the Crank-Nicolson step (M + i a H) phi+ = (M - i a H) phi, the Cayley transform of
H_eff, conserves that norm exactly.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["RadialGrid"]


@dataclass(frozen=True)
class RadialGrid:
    dr: float
    r_max: float
    z_origin: float = 1.0          # charge seen at the origin (the l = 0 corner correction); Z for -Z/r

    @property
    def n(self) -> int:
        return int(round(self.r_max / self.dr))

    @property
    def r(self) -> np.ndarray:
        return self.dr * np.arange(1, self.n + 1)

    @property
    def corner_corrected(self) -> bool:
        """Qprop's l = 0 correction is applied only while Z dr < 0.6: it diverges as Z dr -> 1.2 (the heavy SAE atoms on
        coarse grids), where the standard Numerov element is kept."""
        return bool(self.z_origin * self.dr < 0.6)

    def d2_diag(self, l: int) -> np.ndarray:
        d = np.full(self.n, -2.0 / self.dr**2)
        if l == 0 and self.corner_corrected:
            Z, h = float(self.z_origin), self.dr
            d[0] = -2.0 / h**2 * (1.0 - Z * h / (12.0 - 10.0 * Z * h))
        return d

    def m_diag(self, l: int) -> np.ndarray:
        m = np.full(self.n, 10.0 / 12.0)
        if l == 0 and self.corner_corrected:
            m[0] = 1.0 + self.dr**2 / 12.0 * self.d2_diag(0)[0]
        return m

    def hamiltonian_bands(self, V_l: np.ndarray, l: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The tridiagonal H_l = -1/2 Delta_2 + M V_l (lower, diagonal, upper), V_l the full diagonal potential (with the
        centrifugal term, possibly complex)."""
        V_l = np.asarray(V_l)
        off = 1.0 / self.dr**2
        diag = -0.5 * self.d2_diag(l) + self.m_diag(l) * V_l
        upper = -0.5 * off + V_l[1:] / 12.0            # (M V)_{j, j+1} = M_{j, j+1} V_{j+1}
        lower = -0.5 * off + V_l[:-1] / 12.0           # (M V)_{j+1, j} = M_{j+1, j} V_j
        return lower, diag, upper

    def m_bands(self, l: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        o = np.full(self.n - 1, 1.0 / 12.0)
        return o, self.m_diag(l), o
