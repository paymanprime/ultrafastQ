# SPDX-License-Identifier: MIT
"""Cylindrically symmetric beams: the quasi-discrete Hankel transform and paraxial propagation (linear core).

:class:`QDHT` is the zeroth-order quasi-discrete Hankel transform of Guizar-Sicairos and Gutierrez-Vega (J. Opt. Soc. Am. A
21, 53 (2004)).  With the first N + 1 zeros alpha_k of J_0, S = alpha_{N+1}, the radius R and the band limit
V = S / (2 pi R), the sample points are r_k = alpha_k R / S and nu_k = alpha_k / (2 pi R), and the transform
F(nu) = 2 pi int f(r) J_0(2 pi nu r) r dr becomes F~ = T f~ with f~_j = f(r_j) R / |J_1(alpha_j)|,
F~_k = F(nu_k) V / |J_1(alpha_k)| and the symmetric matrix T_kj = 2 J_0(alpha_k alpha_j / S) / (|J_1(alpha_k)| |J_1(alpha_j)| S),
which is orthogonal to the accuracy of the band limit (T^2 = I), so the transform conserves the beam energy.

:func:`propagate_paraxial` propagates a field E(r) by z in the paraxial approximation: each spatial frequency nu acquires
exp(-i pi lambda z nu^2) (the common factor exp(i k z) is left out).  The Gaussian-beam closed forms (width
w(z) = w0 sqrt(1 + (z/z_R)^2), z_R = pi w0^2 / lambda, on-axis amplitude (w0/w) and Gouy phase -arctan(z/z_R)) are the
checks of the linear propagation.
"""
from __future__ import annotations

import numpy as np
from scipy.special import j0, j1, jn_zeros

__all__ = ["QDHT", "propagate_paraxial", "gaussian_beam"]


class QDHT:
    """Zeroth-order quasi-discrete Hankel transform on N points within radius R (lengths in any one unit)."""

    def __init__(self, n: int, radius: float):
        self.n = int(n)
        self.R = float(radius)
        a = jn_zeros(0, self.n + 1)
        self.alpha = a[:-1]
        self.S = float(a[-1])
        self.V = self.S / (2 * np.pi * self.R)
        self.r = self.alpha * self.R / self.S
        self.nu = self.alpha / (2 * np.pi * self.R)
        self._J1 = np.abs(j1(self.alpha))
        self.T = 2.0 * j0(np.outer(self.alpha, self.alpha) / self.S) / (np.outer(self._J1, self._J1) * self.S)

    def _col(self, v: np.ndarray, ndim: int) -> np.ndarray:
        return v.reshape((-1,) + (1,) * (ndim - 1))

    def forward(self, f: np.ndarray) -> np.ndarray:
        """F(nu_k) = 2 pi int f(r) J_0(2 pi nu_k r) r dr from f(r_j); r along the first axis of ``f``."""
        f = np.asarray(f)
        ft = f * self._col(self.R / self._J1, f.ndim)
        return (self.T @ ft) * self._col(self._J1 / self.V, f.ndim)

    def inverse(self, F: np.ndarray) -> np.ndarray:
        """f(r_j) from F(nu_k) (the transform is its own inverse in the scaled variables); nu along the first axis."""
        F = np.asarray(F)
        Ft = F * self._col(self.V / self._J1, F.ndim)
        return (self.T @ Ft) * self._col(self._J1 / self.R, F.ndim)

    def energy(self, f: np.ndarray) -> float:
        """sum_j |f(r_j)|^2 R^2 / |J_1(alpha_j)|^2 / ... : the discrete Parseval weight of the transform (proportional to
        int |f|^2 2 pi r dr), conserved by forward and inverse transforms."""
        return float(np.sum(np.abs(np.asarray(f) * self.R / self._J1) ** 2))


def propagate_paraxial(E: np.ndarray, z: float, wavelength: float, qdht: QDHT) -> np.ndarray:
    """E(r, z) from E(r, 0) on the points of ``qdht`` (paraxial; same length unit for z, wavelength and the grid)."""
    F = qdht.forward(E)
    return qdht.inverse(F * np.exp(-1j * np.pi * float(wavelength) * float(z) * qdht.nu**2))


def gaussian_beam(r: np.ndarray, z: float, w0: float, wavelength: float) -> np.ndarray:
    """The paraxial Gaussian beam with waist w0 at z = 0 (without exp(i k z)):
    (w0/w) exp(-r^2/w^2) exp(i k r^2 / 2R(z)) exp(-i arctan(z/z_R))."""
    zR = np.pi * w0**2 / wavelength
    w = w0 * np.sqrt(1 + (z / zR) ** 2)
    k = 2 * np.pi / wavelength
    curv = 0.0 if z == 0 else 1.0 / (z * (1 + (zR / z) ** 2))
    return (w0 / w) * np.exp(-np.asarray(r) ** 2 / w**2) * np.exp(1j * k * np.asarray(r) ** 2 * curv / 2) * np.exp(-1j * np.arctan(z / zR))
