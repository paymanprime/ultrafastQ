# SPDX-License-Identifier: MIT
"""Few-mode input–output from the layered Green function: quasi-normal modes with a reported residual."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import least_squares

from .generators import LindbladGenerator, MarkovReport


@dataclass(frozen=True)
class LayeredStructure:
    """A 1D stack at grazing incidence: thicknesses (nm), complex refractive-index decrements ``delta + i beta`` per
    layer at the working energy, and the nuclear layers (indices) carrying a Lorentzian resonance of strength
    ``resonance_strength`` (in units of Γ₀) and natural width ``gamma0``."""

    thicknesses: np.ndarray
    indices: np.ndarray                       # n = 1 - delta + i beta, given as complex delta + i beta
    resonant_layers: tuple = ()
    resonance_strength: float = 0.0           # nuclear contribution to (1 - n) at resonance, in units of 1e-6
    gamma0: float = 1.0                       # natural linewidth (the unit of detuning)
    angle_mrad: float = 3.5                   # grazing angle
    wavelength_nm: float = 0.086              # 14.4 keV

    def refractive_index(self, detuning: float) -> np.ndarray:
        dec = np.asarray(self.indices, dtype=complex)
        n = 1.0 - 1e-6 * dec.real + 1e-6j * dec.imag        # n = 1 - delta + i beta (absorptive for beta > 0)
        for k in self.resonant_layers:
            # nuclear Lorentzian: absorptive (Im n > 0) at resonance, dispersive off resonance
            n[k] = n[k] + 1e-6 * self.resonance_strength * 1j * (0.5 * self.gamma0) / (0.5 * self.gamma0 - 1j * detuning)
        return n


def reflectivity(structure: LayeredStructure, detunings: np.ndarray, substrate_index: complex = 1.0 - 7e-6 + 0.3e-6j) -> np.ndarray:
    """Parratt transfer-matrix reflectivity |r(Δ)|² of the stack at its grazing angle."""
    th = structure.angle_mrad * 1e-3
    k0 = 2 * np.pi / structure.wavelength_nm
    out = []
    for D in np.asarray(detunings, dtype=float):
        n = structure.refractive_index(D)
        layers = list(zip(np.asarray(structure.thicknesses, float), n))
        kz = [k0 * np.sqrt(np.sin(th) ** 2 - (1.0 - nn**2) + 0j) for _, nn in layers]
        kz_top = k0 * np.sin(th)
        kz_sub = k0 * np.sqrt(np.sin(th) ** 2 - (1.0 - substrate_index**2) + 0j)
        # Parratt recursion from the substrate up
        r = (kz[-1] - kz_sub) / (kz[-1] + kz_sub)
        for j in range(len(layers) - 1, 0, -1):
            rj = (kz[j - 1] - kz[j]) / (kz[j - 1] + kz[j])
            phase = np.exp(2j * kz[j] * layers[j][0])
            r = (rj + r * phase) / (1.0 + rj * r * phase)
        r0 = (kz_top - kz[0]) / (kz_top + kz[0])
        phase = np.exp(2j * kz[0] * layers[0][0])
        r = (r0 + r * phase) / (1.0 + r0 * r * phase)
        out.append(abs(r) ** 2)
    return np.array(out)


@dataclass(frozen=True)
class FewModeReport:
    frequencies: np.ndarray          # resonance positions (detuning units)
    widths: np.ndarray               # FWHM of each pole
    amplitudes: np.ndarray           # residues (signed)
    baseline: float
    residual: float                  # max |R_exact − R_fewmode| / max R_exact over the bandwidth
    n_modes: int
    history: tuple = ()              # (n_modes, residual) for increasing n_modes

    def n_modes_for(self, tol: float) -> Optional[int]:
        for n, res in self.history:
            if res <= tol:
                return int(n)
        return None


def _lorentz_model(p: np.ndarray, x: np.ndarray, n: int) -> np.ndarray:
    base = p[0]
    y = np.full_like(x, base)
    for k in range(n):
        x0, w, a = p[1 + 3 * k: 4 + 3 * k]
        y = y + a * (0.5 * w) ** 2 / ((x - x0) ** 2 + (0.5 * w) ** 2)
    return y


def few_mode_fit(detunings: np.ndarray, response: np.ndarray, n_modes: int, *, max_modes: Optional[int] = None) -> FewModeReport:
    """Fit a sum of Lorentzian poles to a response and report the residual for 1..n_modes poles; ``max_modes`` caps the
    number of poles."""
    x = np.asarray(detunings, float)
    y = np.asarray(response, float)
    scale = float(np.max(np.abs(y))) or 1.0
    hist = []
    best = None
    prev = None
    top = int(n_modes) if max_modes is None else min(int(n_modes), int(max_modes))
    if top < 1:
        raise ValueError("few_mode_fit needs at least one pole: n_modes and max_modes >= 1")
    for n in range(1, top + 1):
        if prev is None:
            k0 = int(np.argmax(np.abs(y - np.median(y))))
            p0 = [float(np.median(y)), float(x[k0]), float((x[-1] - x[0]) / 8), float(y[k0] - np.median(y))]
        else:                                                    # greedy: keep the previous poles, add one at the largest residual
            resid = y - _lorentz_model(prev, x, n - 1)
            k0 = int(np.argmax(np.abs(resid)))
            p0 = list(prev) + [float(x[k0]), float((x[-1] - x[0]) / (8 * n)), float(resid[k0])]
        res = least_squares(lambda p: (_lorentz_model(p, x, n) - y) / scale, p0, max_nfev=4000)
        prev = res.x
        r = float(np.max(np.abs(_lorentz_model(res.x, x, n) - y)) / scale)
        hist.append((n, r))
        p = res.x
        best = FewModeReport(np.array([p[1 + 3 * k] for k in range(n)]), np.abs(np.array([p[2 + 3 * k] for k in range(n)])),
                             np.array([p[3 + 3 * k] for k in range(n)]), float(p[0]), r, n, tuple(hist))
    return best


def few_mode_generator(report: FewModeReport, *, n_nuclei: int, gamma0: float, coupling_scale: float = 1.0,
                       kappa: Optional[Sequence[float]] = None) -> LindbladGenerator:
    """Single-excitation few-mode model: a collective nuclear excitation |E⟩ coupled to the poles as cavity-like modes.

    Basis: |G⟩ (no excitation), |E⟩ (collective nuclear excitation), |1_k⟩ (one photon in mode k).  Couplings
    g_k = coupling_scale·√(N)·√(amplitude_k) and mode decay rates κ_k = width_k unless given; the nuclear decay Γ₀
    and the mode decays enter as collapse operators, so the effective non-Hermitian Hamiltonian's eigenvalue on
    the nuclear excitation gives the collective Lamb shift and the superradiant width.  The cavity modes are part
    of the system and the decays are assumed Markovian without a bath model: the generator's report is
    ``MarkovReport.unchecked()``.
    """
    n = report.n_modes
    d = 2 + n
    H = np.zeros((d, d), dtype=complex)
    for k in range(n):
        H[2 + k, 2 + k] = report.frequencies[k]
        g = coupling_scale * np.sqrt(max(float(n_nuclei), 0.0)) * np.sqrt(max(abs(report.amplitudes[k]), 0.0))
        H[1, 2 + k] = g
        H[2 + k, 1] = g
    kap = np.asarray(kappa, float) if kappa is not None else report.widths
    c_ops = []
    L = np.zeros((d, d), dtype=complex)
    L[0, 1] = 1.0
    c_ops.append(np.sqrt(gamma0) * L)
    for k in range(n):
        Lk = np.zeros((d, d), dtype=complex)
        Lk[0, 2 + k] = 1.0
        c_ops.append(np.sqrt(kap[k]) * Lk)
    return LindbladGenerator(H, tuple(c_ops), MarkovReport.unchecked(), dims=(d,))


__all__ = ["LayeredStructure", "reflectivity", "FewModeReport", "few_mode_fit", "few_mode_generator"]
