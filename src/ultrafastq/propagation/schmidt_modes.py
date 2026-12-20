# SPDX-License-Identifier: MIT
"""Spatial and temporal Schmidt modes of the emitted harmonic field.

**The field of one shot.** Of peak intensity I, on a grid x (radius or time) on which the driver's relative intensity
is u(x): in the adiabatic local-emission picture,

    E_q(x; I) = sqrt(S_q(I u(x))) exp(-i alpha_q I u(x)),

with the single-atom yield S_q (``macroscopic_bsv.single_atom_grid``) and the dipole phase -alpha_q I (short
trajectories about 3e-14 cm^2/W, long about 22e-14 cm^2/W at 800 nm: ``phasematching.dipole_phase_coefficient``).
* The radial profile of a focus gives u(r) = exp(-2 r^2/w^2), with area weights r dr.
* The temporal profile of the pulse gives u(t) = envelope(t)^2.

**The mutual coherence** over the shots of a driver law is G(x, x') = <E(x) E*(x')>. A shot's random overall phase
cancels in it. Its eigenvalues lambda_n, in the metric of the grid weights, are the occupations of the Schmidt
(coherent) modes. The Schmidt number K = (sum lambda)^2 / sum lambda^2 counts the modes over which the emitted field
is spread.

**The closed form** (the check of this module): when the dipole phase vanishes and S_q is a pure power law, every shot
has the same shape, E(x; I) = I^{p/2} f(x). G then has rank one and K = 1 exactly. Saturation of S_q and the dipole
phase both change the shape from shot to shot, and K > 1: the fluctuating driver spreads the emission over several
spatial and temporal modes.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np

__all__ = ["shot_fields", "schmidt_decomposition", "emission_schmidt_modes"]


def shot_fields(yield_fn: Callable, shot_intensities: Sequence[float], u: np.ndarray, alpha: float = 0.0) -> np.ndarray:
    """E(x; I) for every shot (rows) on the grid with relative intensity ``u`` (columns); ``yield_fn`` maps local
    intensities (any shape) to the single-atom yield, ``alpha`` is the dipole-phase coefficient in 1/(intensity unit)."""
    I = np.asarray(shot_intensities, float)[:, None]
    loc = I * np.asarray(u, float)[None, :]
    return np.sqrt(np.maximum(yield_fn(loc), 0.0)) * np.exp(-1j * float(alpha) * loc)


def schmidt_decomposition(fields: np.ndarray, shot_weights: np.ndarray, grid_weights: np.ndarray) -> dict:
    """The eigen-decomposition of G = sum_s w_s E_s E_s^dagger in the metric of the grid weights: occupations
    (normalized, descending), the Schmidt number and the modes (columns, orthonormal in that metric)."""
    E = np.asarray(fields, complex)
    ws = np.asarray(shot_weights, float)
    gw = np.sqrt(np.asarray(grid_weights, float))
    A = (E * gw[None, :]) * np.sqrt(ws)[:, None]                 # rows: sqrt(w_s) E_s sqrt(dx)
    s = np.linalg.svd(A, compute_uv=False)                        # eigenvalues of A^dagger A are s^2
    lam = s**2
    lam = lam / lam.sum()
    _, _, Vh = np.linalg.svd(A, full_matrices=False)
    modes = (Vh.conj().T) / gw[:, None]
    return {"occupations": lam, "schmidt_number": float(1.0 / np.sum(lam**2)), "first_mode_fraction": float(lam[0]), "modes": modes}


def emission_schmidt_modes(yield_fn: Callable, mean_intensity: float, *, n_modes: float = 1.0, alpha: float = 0.0,
                           geometry: str = "spatial", n_grid: int = 160, n_shots: int = 64, tail: float = 1e-6,
                           envelope: Optional[Callable] = None) -> dict:
    """Schmidt modes of the emission under M-mode BSV of mean ``mean_intensity``: spatial (radius in units of the waist,
    area weights) or temporal (time in units of the pulse duration, u = envelope^2, default sin^2 field envelope)."""
    from ..ensembles.estimators import GammaIntensityLaw
    law = GammaIntensityLaw(float(mean_intensity), float(n_modes))
    q = np.geomspace(float(tail), 0.5, int(n_shots) // 2)
    p = np.concatenate([np.linspace(1e-6, 0.5, int(n_shots) // 2, endpoint=False), (1 - q)[::-1]])
    ws = np.gradient(p)
    ws = ws / ws.sum()
    I = law.ppf(p)
    if geometry == "spatial":
        dx = 2.0 / int(n_grid)
        x = (np.arange(int(n_grid)) + 0.5) * dx                     # midpoints: the area weight r dr never vanishes
        u = np.exp(-2 * x**2)
        gw = dx * x
    elif geometry == "temporal":
        x = np.linspace(0.0, 1.0, int(n_grid))
        env = envelope(x) if envelope is not None else np.sin(np.pi * x) ** 2
        u = env**2
        gw = np.gradient(x)
    else:
        raise ValueError("geometry is 'spatial' or 'temporal'")
    out = schmidt_decomposition(shot_fields(yield_fn, I, u, alpha), ws, gw)
    out.update({"grid": x, "geometry": geometry, "alpha": float(alpha), "mean_intensity": float(mean_intensity), "n_modes": float(n_modes)})
    return out
