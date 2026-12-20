# SPDX-License-Identifier: MIT
"""Quantum-light driving in temporal modes, and when the Husimi average is exact (González-Monge, Reibnitz Willemann &
Feist, arXiv:2512.06602).

Expanding the driving field in normalizable temporal modes rather than a single infinite plane wave, the paper writes
the input state in the positive-P representation, which for any state satisfies

    P(α, β*) = (4π)^{-k} exp(−|α − β|²/4) Q((α + β)/2),                                        (paper Eq. 8)

so that each pair (α, β) evolves the atom under the classical fields E_α and E_β.  Keeping only the diagonal α = β
turns the HHG yield into an average of semiclassical calculations over the Husimi distribution; the off-diagonal part
is what a genuine quantum effect of the driving statistics would have to come from.  The paper derives a correction
factor for it and finds it below 10⁻⁴ at HHG intensities, because reaching ~10¹⁴ W/cm² in free space takes ~10¹¹
photons: every classical field in the Husimi support is then indistinguishable from its neighbours on the scale of
the single-photon field.  Few-photon strong-field physics, and hence genuine quantum signatures, would need
nanophotonic mode volumes.

This module makes that argument exact in the one strongly driven model where every side can be computed in closed
form — a two-level emitter resonantly driven by a quantized mode (Jaynes–Cummings, rotating-wave):

* the **exact** excited population is the Poisson-weighted Fock sum Σ_n p_n sin²(g√n t);
* the **diagonal (Husimi) approximation** averages the semiclassical Rabi result sin²(g|α|t) over Q(α);
* a **single classical field** gives sin²(g√n̄ t).

At a fixed classical Rabi frequency Ω = 2g√n̄ the coupling falls as g ∝ 1/√n̄ (a larger mode volume).  The Husimi
average reproduces the collapse of the Rabi oscillations — the dephasing from the spread of field amplitudes, which a
single classical field misses entirely — and its deviation from the exact result over a fixed window falls with n̄.
What it cannot reproduce is the *revival*, which comes from the discreteness of photon number and appears at
t_rev = 2π√n̄/g = 4πn̄/Ω: at fixed field it moves out of any fixed pulse as n̄ grows, which is the paper's conclusion
in miniature, and it moves in when few photons carry the field.

The paper's own correction factor refers to its atomic HHG model and is not reproduced; the photon-number and
single-photon-field estimates behind its free-space argument are (:func:`photon_number_for_intensity`,
:func:`photons_for_field`)."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy.special import gammaln

HBAR = 1.054571817e-34
C = 2.99792458e8
EPS0 = 8.8541878128e-12
AU_FIELD = 5.14220674763e11          # V/m per atomic unit of field


# ------------------------------------------------------------------ positive-P and Husimi

def positive_p_weight(alpha: complex, beta: complex, husimi: Callable[[complex], float]) -> float:
    """P(α, β*) = exp(−|α−β|²/4) Q((α+β)/2) / (4π) for one mode (paper Eq. 8)."""
    return float(np.exp(-abs(alpha - beta) ** 2 / 4.0) * husimi(0.5 * (alpha + beta)) / (4.0 * np.pi))


def diagonal_marginal(n_grid: int = 201, half_width: float = 12.0) -> float:
    """∫ d²δ exp(−|δ|²/4)/(4π) over the difference δ = α − β: exactly one, so the marginal of the positive-P on the
    sum variable is the Husimi function — the diagonal approximation keeps precisely Q."""
    x = np.linspace(-half_width, half_width, int(n_grid))
    dx = x[1] - x[0]
    X, Y = np.meshgrid(x, x)
    return float(np.sum(np.exp(-(X**2 + Y**2) / 4.0)) * dx * dx / (4.0 * np.pi))


def coherent_husimi(alpha: np.ndarray | complex, alpha0: complex) -> np.ndarray:
    """Q(α) = exp(−|α − α₀|²)/π for a coherent state."""
    return np.exp(-np.abs(np.asarray(alpha) - complex(alpha0)) ** 2) / np.pi


def husimi_average(func: Callable[[np.ndarray], np.ndarray], alpha0: complex, *, n_grid: int = 241,
                   half_width: float = 6.0) -> np.ndarray:
    """∫ d²α Q(α) f(α) for a coherent-state driver on a square grid centred on α₀; ``func`` maps an array of complex
    amplitudes to values (scalars or arrays over a trailing axis)."""
    x = np.linspace(-half_width, half_width, int(n_grid))
    dx = x[1] - x[0]
    X, Y = np.meshgrid(x, x)
    a = (complex(alpha0) + X + 1j * Y).ravel()
    w = coherent_husimi(a, alpha0) * dx * dx
    vals = np.asarray(func(a))
    return np.tensordot(w, vals, axes=(0, 0)) / w.sum()


# ------------------------------------------------------------------ the exactly solvable driven emitter

def _poisson(nbar: float, n_max: int) -> np.ndarray:
    n = np.arange(int(n_max) + 1)
    with np.errstate(divide="ignore"):
        logp = n * np.log(max(float(nbar), 1e-300)) - float(nbar) - gammaln(n + 1)
    p = np.exp(logp)
    return p / p.sum()


def jc_excited_population_exact(nbar: float, g: float, t: np.ndarray, *, n_max: Optional[int] = None) -> np.ndarray:
    """Exact resonant Jaynes–Cummings excited population for a coherent driver: Σ_n p_n sin²(g√n t)."""
    nm = int(n_max) if n_max is not None else int(nbar + 12 * np.sqrt(nbar + 1) + 30)
    p = _poisson(nbar, nm)
    n = np.arange(nm + 1)
    return np.sin(float(g) * np.sqrt(n)[:, None] * np.asarray(t, float)[None, :]).__pow__(2).T @ p


def jc_excited_population_propagated(nbar: float, g: float, t: np.ndarray, *, n_max: Optional[int] = None) -> np.ndarray:
    """The same population by explicit propagation of H = g(a σ₊ + a† σ₋) from |g⟩|α⟩ in a truncated Fock space —
    an independent route to the closed-form Fock sum."""
    from scipy.linalg import expm
    nm = int(n_max) if n_max is not None else int(nbar + 12 * np.sqrt(nbar + 1) + 30)
    N = nm + 1
    a = np.diag(np.sqrt(np.arange(1, N)), 1)
    sp = np.array([[0, 0], [1, 0]], complex)                  # |e><g| with basis (g, e)
    H = float(g) * (np.kron(sp, a) + np.kron(sp.conj().T, a.conj().T))
    c = np.sqrt(_poisson(nbar, nm)).astype(complex)
    psi0 = np.kron(np.array([1.0, 0.0], complex), c)
    t = np.asarray(t, float)
    out = np.zeros(t.size)
    Pe = np.kron(np.diag([0.0, 1.0]), np.eye(N))
    for i, tt in enumerate(t):
        psi = expm(-1j * H * tt) @ psi0
        out[i] = float(np.real(psi.conj() @ Pe @ psi))
    return out


def jc_semiclassical(nbar: float, g: float, t: np.ndarray) -> np.ndarray:
    """A single classical field of amplitude √n̄: sin²(g√n̄ t), undamped Rabi oscillation."""
    return np.sin(float(g) * np.sqrt(float(nbar)) * np.asarray(t, float)) ** 2


def jc_husimi_average(nbar: float, g: float, t: np.ndarray, *, n_grid: int = 241, half_width: float = 6.0) -> np.ndarray:
    """The diagonal approximation: the semiclassical result sin²(g|α|t) averaged over the Husimi function of |√n̄⟩."""
    t = np.asarray(t, float)
    return husimi_average(lambda a: np.sin(float(g) * np.abs(a)[:, None] * t[None, :]) ** 2, np.sqrt(float(nbar)),
                          n_grid=n_grid, half_width=half_width)


def revival_time(nbar: float, g: float) -> float:
    """First revival of the Rabi oscillation, t_rev = 2π√n̄/g — a consequence of photon-number discreteness."""
    return float(2 * np.pi * np.sqrt(float(nbar)) / float(g))


def diagonal_approximation_error(nbar: float, rabi: float, t_max: float, *, n_t: int = 400) -> dict:
    """Largest deviation of the Husimi-averaged and the single-field semiclassical results from the exact population
    over a fixed window [0, t_max], at a fixed classical Rabi frequency Ω = 2g√n̄ (so g = Ω/(2√n̄))."""
    g = float(rabi) / (2.0 * np.sqrt(float(nbar)))
    t = np.linspace(0.0, float(t_max), int(n_t))
    ex = jc_excited_population_exact(nbar, g, t)
    hu = jc_husimi_average(nbar, g, t)
    sc = jc_semiclassical(nbar, g, t)
    return {"nbar": float(nbar), "g": g, "t": t, "exact": ex, "husimi": hu, "semiclassical": sc,
            "husimi_error": float(np.max(np.abs(ex - hu))), "semiclassical_error": float(np.max(np.abs(ex - sc))),
            "revival_time": revival_time(nbar, g), "revival_in_window": bool(revival_time(nbar, g) < t_max)}


# ------------------------------------------------------------------ the free-space photon-number argument

def photon_number_for_intensity(intensity_w_cm2: float, *, area_m2: float = 1e-12, duration_s: float = 30e-15,
                                wavelength_m: float = 800e-9) -> float:
    """Photons in a pulse of the given peak intensity, focal area and duration: I·A·τ/(ħω).  A diffraction-limited
    focus of about 1 µm² at 10¹⁴ W/cm² and 30 fs gives ~10¹¹, the paper's free-space estimate."""
    energy = float(intensity_w_cm2) * 1e4 * float(area_m2) * float(duration_s)
    return float(energy / (HBAR * 2 * np.pi * C / float(wavelength_m)))


def single_photon_field(wavelength_m: float, mode_volume_m3: float) -> float:
    """Vacuum field per photon, E₁ = √(ħω / (2ε₀V)), in V/m."""
    omega = 2 * np.pi * C / float(wavelength_m)
    return float(np.sqrt(HBAR * omega / (2 * EPS0 * float(mode_volume_m3))))


def photons_for_field(field_au: float, wavelength_m: float, mode_volume_m3: float) -> float:
    """Photons needed to reach a classical field amplitude in a mode of volume V: (E/E₁)² ∝ V — so shrinking the mode
    volume is the only route to few-photon strong-field physics."""
    return float((float(field_au) * AU_FIELD / single_photon_field(wavelength_m, mode_volume_m3)) ** 2)


__all__ = ["coherent_husimi", "diagonal_approximation_error", "diagonal_marginal", "husimi_average",
           "jc_excited_population_exact", "jc_excited_population_propagated", "jc_husimi_average", "jc_semiclassical",
           "photon_number_for_intensity", "photons_for_field", "positive_p_weight", "revival_time",
           "single_photon_field"]
