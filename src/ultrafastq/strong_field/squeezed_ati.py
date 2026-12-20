# SPDX-License-Identifier: MIT
"""Above-threshold ionization driven by squeezed light, with the mutual back-action of electron and field (Rivera-Dean,
Stammer, Figueira de Morisson Faria & Lewenstein, Phys. Rev. A 112, 063101 (2025); arXiv:2508.01621).

Moving into the frame that removes the displacement and the squeezing ξ = r e^{iθ} of the driving mode leaves the
vacuum as the initial field state, but the field operator acquires the coupling (reference Eq. 4)

    f(ξ, t) = g[cosh r e^{−iωt} + sinh r e^{i(ωt−θ)}],     |f| oscillating between g e^{−r} and g e^{r},

so squeezing enhances the light–matter coupling exponentially, and the quantum field can no longer be treated as a
perturbation of the classical one.  Its vector potential enters through (Eq. 21)

    F(ξ, t) = i g[(cosh r/ω) e^{iωt} − (sinh r/ω) e^{−i(ωt−θ)}],

which for strong squeezing tends to −(ε/ω) sin ωt for phase squeezing (θ = 0) and i(ε/ω) cos ωt for amplitude
squeezing (θ = π), with ε = e^r g.

Immediately after ionization at t₁ the electron at position x displaces the field by xF(ξ, t₁) (Eq. 24), so the
joint state ∫dx h(x) D(xF)|x⟩|0⟩, with the tunnelling amplitude h(x) ∝ x e^{−αx²/2} (α = 0.8 I_p, Eq. A29), is
entangled.  The purity of the field's reduced state is a Gaussian integral with a closed form, depending only on
s = |F(ξ, t₁)|²:

    γ = √α [(α + s)² + 2s²] / (α + 2s)^{5/2},

one without squeezing, and oscillating at twice the laser frequency with phase and amplitude squeezing a quarter
cycle apart.  During the excursion the electron displaces the field further by (Eq. 27)
δ(v, t, t₁) = (1/2)∫_{t₁}^{t}dτ [v + A_cl(τ)] F(ξ, τ), to be compared with the mean-field displacement of coherent
driving, ∝ ∫∫[v + A_cl(τ)] e^{iωτ} (Eq. 28), which the reference shows does not follow from it at r = 0.

Left out: the complex ionization times modified by the back-action (Fig. 4) and the saddle-point state behind the
negative volumes and linear entropies of Figs. 5 and 6, which need the reference's multi-dimensional saddle-point
solutions."""

from __future__ import annotations

import numpy as np


def squeezed_frame_coupling(t, *, g: float = 1e-8, r: float = 0.0, theta: float = 0.0, omega: float = 0.057) -> dict:
    """f(ξ, t) and F(ξ, t) of the squeezed frame (reference Eqs. 4 and 21)."""
    t = np.asarray(t, float)
    c, s = np.cosh(r), np.sinh(r)
    f = g * (c * np.exp(-1j * omega * t) + s * np.exp(1j * (omega * t - theta)))
    F = 1j * g * (c / omega * np.exp(1j * omega * t) - s / omega * np.exp(-1j * (omega * t - theta)))
    return {"f": f, "F": F}


def strong_squeezing_vector_potential(t, epsilon: float, *, squeezing: str = "phase", omega: float = 0.057):
    """The large-r limits of F(ξ, t): −(ε/ω) sin ωt (phase) and i(ε/ω) cos ωt (amplitude), ε = e^r g."""
    t = np.asarray(t, float)
    if squeezing == "phase":
        return -epsilon / omega * np.sin(omega * t) + 0j
    return 1j * epsilon / omega * np.cos(omega * t)


def ionization_purity(t1, epsilon: float, *, squeezing: str = "phase", omega: float = 0.057, ip: float = 0.5):
    """Purity of the field's reduced state right after ionization at t₁ (closed form in s = |F(ξ, t₁)|²)."""
    a = 0.8 * float(ip)
    s = np.abs(strong_squeezing_vector_potential(t1, epsilon, squeezing=squeezing, omega=omega)) ** 2
    return np.sqrt(a) * ((a + s) ** 2 + 2 * s**2) / (a + 2 * s) ** 2.5


def ionization_purity_numerical(t1: float, epsilon: float, *, squeezing: str = "phase", omega: float = 0.057,
                                ip: float = 0.5, n: int = 801) -> float:
    """The same purity by direct quadrature: ρ_field = ∫dx |h(x)|² |xF⟩⟨xF|, tr ρ² = ∫∫|h(x)|²|h(y)|² e^{−|F|²(x−y)²}."""
    a = 0.8 * float(ip)
    F = complex(strong_squeezing_vector_potential(float(t1), epsilon, squeezing=squeezing, omega=omega))
    x = np.linspace(-10 / np.sqrt(a), 10 / np.sqrt(a), int(n))
    w = x**2 * np.exp(-a * x**2)
    K = np.exp(-abs(F) ** 2 * (x[:, None] - x[None, :]) ** 2)
    num = w @ K @ w
    return float(num / w.sum() ** 2)


def continuum_displacement(v: float, t: float, t1: float, epsilon: float, *, squeezing: str = "phase",
                           omega: float = 0.057, E0: float = 0.053, n: int = 4001) -> complex:
    """δ(v, t, t₁) = ½∫_{t₁}^{t}dτ [v + A_cl(τ)] F(ξ, τ) for E_cl = E₀ cos ωt, A_cl = −(E₀/ω) sin ωt (reference Eq. 27)."""
    tau = np.linspace(float(t1), float(t), int(n))
    A = -E0 / omega * np.sin(omega * tau)
    F = strong_squeezing_vector_potential(tau, epsilon, squeezing=squeezing, omega=omega)
    return complex(0.5 * np.trapezoid((v + A) * F, tau))


def mean_field_displacement(v: float, t: float, t1: float, *, omega: float = 0.057, E0: float = 0.053,
                            n: int = 1201) -> complex:
    """The coherent-driving displacement ∝ ∫_{t₁}^{t}dt₂∫_{t₁}^{t₂}dτ [v + A_cl(τ)] e^{iωτ} (reference Eq. 28)."""
    tau = np.linspace(float(t1), float(t), int(n))
    A = -E0 / omega * np.sin(omega * tau)
    inner = np.concatenate([[0.0], np.cumsum(0.5 * ((v + A[1:]) * np.exp(1j * omega * tau[1:]) + (v + A[:-1]) * np.exp(1j * omega * tau[:-1])) * np.diff(tau))])
    return complex(np.trapezoid(inner, tau))


__all__ = ["continuum_displacement", "ionization_purity", "ionization_purity_numerical", "mean_field_displacement",
           "squeezed_frame_coupling", "strong_squeezing_vector_potential"]
