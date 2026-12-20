# SPDX-License-Identifier: MIT
"""The spatiotemporal mode carrier (extension archetype A9): a mode whose function is a product of a transverse-spatial
and a temporal factor, registered with the ``separable_product`` overlap rule, so spatiotemporal optical vortices
(STOVs, with transverse OAM) and space–time couplings enter the Schmidt machinery unchanged."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .spec import Mode, register_carrier

try:
    register_carrier("spatiotemporal", overlap="separable_product", bases=("stov", "product"))
except ValueError:
    pass


def stov_mode(x: np.ndarray, t: np.ndarray, *, transverse_oam: int, width_x: float = 1.0, width_t: float = 1.0, label=None) -> Mode:
    """A spatiotemporal optical vortex: a Gaussian in x and t carrying a phase winding in the (x, t) plane,
    u(x, t) ∝ (x/w_x + i s t/w_t)^{|l|} exp(−x²/2w_x² − t²/2w_t²), with transverse OAM l (Chong 2020; Gui 2021)."""
    X, T = np.meshgrid(np.asarray(x, float), np.asarray(t, float), indexing="ij")
    ell = int(transverse_oam)
    s = np.sign(ell) if ell else 1
    u = (X / width_x + 1j * s * T / width_t) ** abs(ell) * np.exp(-X**2 / (2 * width_x**2) - T**2 / (2 * width_t**2))
    u = u / np.sqrt(np.sum(np.abs(u) ** 2))
    return Mode("spatiotemporal", ell if label is None else label, width=float(width_x), basis="stov",
                meta={"function": u, "transverse_oam": ell, "grid": (np.asarray(x, float), np.asarray(t, float))})


def separable_mode(space_function: np.ndarray, time_function: np.ndarray, label=None) -> Mode:
    """A separable spatiotemporal mode u(x, t) = f(x) g(t) (no space–time coupling)."""
    f = np.asarray(space_function, complex)
    g = np.asarray(time_function, complex)
    u = np.outer(f / np.linalg.norm(f), g / np.linalg.norm(g))
    return Mode("spatiotemporal", label if label is not None else 0, basis="product",
                meta={"function": u, "space_function": f, "time_function": g})


def spatiotemporal_overlap(a: Mode, b: Mode) -> complex:
    """⟨u_a|u_b⟩ on the shared (x, t) grid; for two separable modes it factorizes into ⟨f_a|f_b⟩⟨g_a|g_b⟩ (the carrier's rule)."""
    ua, ub = a.meta["function"], b.meta["function"]
    return complex(np.vdot(ua.ravel(), ub.ravel()))


def stov_schmidt(modes: Sequence[Mode]) -> dict:
    """Schmidt (space | time) decomposition of a spatiotemporal mode function: an STOV with |l| ≥ 1 is not separable,
    so its space–time Schmidt number exceeds one (transverse-OAM entanglement of the mode function itself)."""
    out = []
    for m in modes:
        s = np.linalg.svd(np.asarray(m.meta["function"]), compute_uv=False)
        w = s**2 / np.sum(s**2)
        out.append(float(1.0 / np.sum(w**2)))
    return {"schmidt_numbers": np.asarray(out), "separable": [bool(abs(k - 1.0) < 1e-9) for k in out]}


__all__ = ["stov_mode", "separable_mode", "spatiotemporal_overlap", "stov_schmidt"]
