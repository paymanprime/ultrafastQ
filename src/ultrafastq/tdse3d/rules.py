# SPDX-License-Identifier: MIT
"""Converged grid rules of the Qprop campaigns (plan Appendix C; hydrogen, 800 nm, 8 cycles, velocity gauge)."""
from __future__ import annotations

from typing import Any

import numpy as np

__all__ = ["auto_grid"]


def auto_grid(I_wcm2: float, omega: float = 0.057, gauge: str = "length") -> dict[str, Any]:
    """l_max, dr, r_abs, absorber width and dt by intensity band (the 3D hydrogen runs and 3D hydrogen ensemble runs):
    r_abs = max(100, 3 alpha) with alpha = E0/omega^2. Outside 800 nm the rules are marked unverified until a
    certificate confirms them. ``verified`` refers to hydrogen on the uniform grid, the atom of those runs: the step
    dr = 0.1 does not resolve the core of a model atom, and ``TDSEAtom3D`` clears the flag for any other potential and
    for the finite-element grid.

    ``gauge="velocity"`` halves dt: the velocity-gauge step of this solver (exact angular rotations around a Crank-Nicolson
    pair step with the cusp-corrected derivative) leaves a broadband floor in the acceleration at Qprop's dt = 0.05 that
    hides the cutoff, and is clean at 0.025 (at 1e14 W/cm^2 on Qprop's grid: end 27.38 against Qprop's 27.37, spectra
    within 0.003 decades of the length gauge over H3-H21).  Qprop itself is clean at 0.05 in this gauge; its treatment of
    the derivative at the origin, not available here, presumably differs."""
    E0 = np.sqrt(float(I_wcm2) / 3.50944758e16)
    alpha = E0 / omega**2
    if I_wcm2 <= 2.0e14 * (1 + 1e-9):
        g = dict(l_max=60, dr=0.1, width=100.0, dt=0.05)
    elif I_wcm2 <= 6.0e14 * (1 + 1e-9):
        g = dict(l_max=100, dr=0.1, width=150.0, dt=0.03)
    elif I_wcm2 <= 1.2e15 * (1 + 1e-9):
        g = dict(l_max=150, dr=0.1, width=200.0, dt=0.01)
    else:
        g = dict(l_max=200, dr=0.1, width=200.0, dt=0.005)
    g["r_abs"] = max(100.0, 3.0 * alpha)
    g["imag_ampl"] = 100.0
    g["verified"] = bool(abs(omega - 0.057) < 1e-3)
    if gauge == "velocity":
        g["dt"] = 0.5 * g["dt"]
    elif gauge != "length":
        raise ValueError("gauge must be 'length' or 'velocity'")
    return g
