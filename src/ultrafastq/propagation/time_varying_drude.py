# SPDX-License-Identifier: MIT
"""Permittivity and quantum noise currents of a Drude medium whose carrier density changes in time
(Horsley & Baker, Phys. Rev. A 111, 053511 (2025); arXiv:2409.11873).

A carrier density switched on in time — as by strong-field ionization — is often modelled by the adiabatic
replacement ε(ω) → ε(t, ω) = ε_∞ − ω_p²(t)/ω(ω + iγ) (reference Eq. 6).  Carriers created at t′ start at rest, so the
polarization is P(t) = ε₀∫^t dt′ ω_p²(t′)∫^{t′}dt″ e^{−γ(t′−t″)}E(t″) (Stepanov's model, Eq. 8), giving

    ε_D(t, ω) = ε_∞ − [ω_p²(t) − σ₀(t, ω)]/ω(ω + iγ),    σ₀ = ∫^t dτ e^{iω(t−τ)} dω_p²/dτ          (Eq. 9),

which stays continuous across a step while Eq. 6 jumps.  Quantizing through macroscopic QED requires a choice of how
the modulation enters the field–reservoir Lagrangian.  Modulating the coupling (Eqs. 11–17) makes the permittivity
jump at a step — here by −ω_p0(ω_p1 − ω_p0)/ω(ω + iγ) — so the current and the noise currents are singular; modulating
the reservoir's oscillator masses (Eqs. 19–26) keeps them continuous and tends to Stepanov's model for small damping.
Its vacuum noise-current correlation (Eq. 40), with Δ = 1 − N₁/N₀ and the stationary correlation K_st of the initial
medium, decomposes exactly into

    t > 0 > t′:   K = (1 − Δ/2) K_st(t − t′) − (Δ/2) K_st(t + t′)
    t, t′ > 0:    K = (1 − Δ + Δ²/2) K_st(t − t′) − (Δ − Δ²/2) K_st(t + t′),

so the noise after the step is correlated with the noise at the mirror time before it (temporal reflection in the
reservoir), and settles Δ²/2 above the equilibrium level (1 − Δ)K_st of the new density — excitations created by the
step.  The modulated-coupling correlation has no (t + t′) term: ω_p(t)ω_p(t′)/ω_p0² K_st(t − t′) away from the step.
For N₁ = N₀ both reduce to the fluctuation–dissipation theorem, K̃(ω) = ε₀ħω² Im ε(ω) (Eqs. 41–42).  Units: ε₀ = ħ = 1."""

from __future__ import annotations

import numpy as np


def adiabatic_permittivity(t, omega: complex, wp2, *, gamma: float = 0.1, eps_inf: float = 1.0):
    """ε_∞ − ω_p²(t)/ω(ω + iγ) (reference Eq. 6); wp2 is a callable or an array matching t."""
    w2 = wp2(np.asarray(t, float)) if callable(wp2) else np.asarray(wp2, float)
    return eps_inf - w2 / (omega * (omega + 1j * gamma))


def stepanov_permittivity(t, omega: float, wp2, *, gamma: float = 0.1, eps_inf: float = 1.0, t0: float = -60.0,
                          n: int = 20001):
    """ε_D(t, ω) of Eq. 9 with the memory term σ₀ = ∫_{t0}^t dτ e^{iω(t−τ)} dω_p²/dτ by quadrature."""
    t = np.atleast_1d(np.asarray(t, float))
    out = np.empty(t.shape, complex)
    for i, ti in enumerate(t):
        tau = np.linspace(t0, ti, int(n))
        w2 = wp2(tau)
        dw2 = np.gradient(w2, tau)
        sigma0 = np.trapezoid(np.exp(1j * omega * (ti - tau)) * dw2, tau)
        out[i] = eps_inf - (w2[-1] - sigma0) / (omega * (omega + 1j * gamma))
    return out


def stepanov_polarization_response(t: float, omega: float, wp2, *, gamma: float = 0.1, t_start: float = -20.0,
                                   n: int = 40001) -> complex:
    """χ_D(t, ω) = P(t)/ε₀E(t) for E = e^{−iωt} by direct integration of Eq. 8: the steady carrier velocity
    E(t′)/(γ − iω) summed over the carriers present at t′, i.e. (γ − iω)^{−1}∫^t dt′ ω_p²(t′)e^{iω(t−t′)}, with the
    constant-density past before t_start done in closed form — the route that does not use the memory term σ₀."""
    tau = np.linspace(float(t_start), float(t), int(n))
    past = wp2(np.array([float(t_start)]))[0] * np.exp(1j * omega * (t - t_start)) / (-1j * omega)
    recent = np.trapezoid(wp2(tau) * np.exp(1j * omega * (t - tau)), tau)
    return complex((past + recent) / (gamma - 1j * omega))


def step_permittivities(t, omega: float, *, wp0: float = 1.0, wp1: float = np.sqrt(1.4), gamma: float = 0.1,
                        eps_inf: float = 1.0) -> dict:
    """Closed forms for an abrupt step ω_p0 → ω_p1 at t = 0: adiabatic (Eq. 6), Stepanov (Eq. 9), modulated coupling
    (Eqs. 16–17) and modulated reservoir (Eqs. 25–26)."""
    t = np.asarray(t, float)
    after = t > 0
    wp2 = np.where(after, wp1**2, wp0**2)
    den = omega * (omega + 1j * gamma)
    adiab = eps_inf - wp2 / den
    sig0 = np.where(after, (wp1**2 - wp0**2) * np.exp(1j * omega * t), 0.0)
    stepanov = eps_inf - (wp2 - sig0) / den
    wp_t = np.where(after, wp1, wp0)
    sig1 = np.where(after, 1j * wp_t / gamma * (wp1 - wp0) * np.exp(1j * omega * t)
                    * (omega * (np.exp(-gamma * t) - 1) - 1j * gamma), 0.0)
    coupling = eps_inf - (wp2 - sig1) / den
    delta = 1 - wp1**2 / wp0**2
    sig2 = np.where(after, wp0**2 * delta / (1 - 1j * gamma / omega)
                    * (1j * gamma / omega * np.exp(2j * omega * t) - np.exp((1j * omega - gamma) * t)), 0.0)
    reservoir = eps_inf - (wp2 - sig2) / den
    return {"adiabatic": adiab, "stepanov": stepanov, "coupling": coupling, "reservoir": reservoir}


def stationary_noise_correlation(tau, *, wp2: float = 1.0, gamma: float = 0.1, cutoff: float | None = None,
                                 n: int = 400001):
    """K_st(τ) = ∫₀^∞ (dω/2π) γωω_p²/(ω² + γ²) e^{−iωτ} + c.c. (reference Eq. 41).  Without a cutoff, the closed form
    −(γω_p²/2π)[e^{−γ|τ|}Ei(γ|τ|) + e^{γ|τ|}Ei(−γ|τ|)] (τ ≠ 0); with one, by quadrature with the factor e^{−ω/Λ}."""
    from scipy.special import expi
    tau = np.abs(np.asarray(tau, float))
    if cutoff is None:
        g = gamma * tau
        return -(gamma * wp2 / (2 * np.pi)) * 2 * 0.5 * (np.exp(-g) * expi(g) + np.exp(g) * expi(-g))
    w = np.linspace(0, 40 * cutoff, int(n))
    f = gamma * w * wp2 / (w**2 + gamma**2) * np.exp(-w / cutoff) / (2 * np.pi)
    return np.array([2 * np.trapezoid(f * np.cos(w * x), w) for x in np.atleast_1d(tau)]).reshape(np.shape(tau))


def reservoir_noise_correlation(t: float, tp: float, *, n1_over_n0: float = 1.4, wp0: float = 1.0, gamma: float = 0.1,
                                cutoff: float = 20.0, n: int = 400001) -> float:
    """The vacuum noise-current autocorrelation of the modulated-reservoir theory for a step at t = 0 (reference
    Eq. 40), evaluated directly by quadrature over ω with the regulator e^{−ω/Λ}."""
    delta = 1 - float(n1_over_n0)
    w = np.linspace(1e-12, 40 * cutoff, int(n))
    f = gamma * w * wp0**2 / (w**2 + gamma**2) * np.exp(-w / cutoff) / (2 * np.pi)
    a = np.exp(-1j * w * t) - delta * (t > 0) * np.cos(w * t)
    b = np.exp(1j * w * tp) - delta * (tp > 0) * np.cos(w * tp)
    return float(2 * np.real(np.trapezoid(f * a * b, w)))


def reservoir_noise_decomposition(t: float, tp: float, *, n1_over_n0: float = 1.4, wp0: float = 1.0,
                                  gamma: float = 0.1, cutoff: float = 20.0) -> dict:
    """The same correlation assembled from the stationary one: direct (t − t′) and reflected (t + t′) parts."""
    delta = 1 - float(n1_over_n0)
    kd = float(stationary_noise_correlation(t - tp, wp2=wp0**2, gamma=gamma, cutoff=cutoff))
    kr = float(stationary_noise_correlation(t + tp, wp2=wp0**2, gamma=gamma, cutoff=cutoff))
    if t > 0 and tp > 0:
        cd, cr = 1 - delta + delta**2 / 2, -(delta - delta**2 / 2)
    elif (t > 0) != (tp > 0):
        cd, cr = 1 - delta / 2, -delta / 2
    else:
        cd, cr = 1.0, 0.0
    return {"direct": cd * kd, "reflected": cr * kr, "total": cd * kd + cr * kr, "coefficients": (cd, cr)}


def coupling_noise_correlation(t: float, tp: float, *, wp0: float = 1.0, wp1: float = np.sqrt(1.4), gamma: float = 0.1,
                               cutoff: float = 20.0) -> float:
    """The modulated-coupling correlation away from the step lines (reference Eq. 39 without its δ(t) terms):
    ω_p(t)ω_p(t′)/ω_p0² K_st(t − t′) — no reflected part."""
    a = wp1 if t > 0 else wp0
    b = wp1 if tp > 0 else wp0
    return float(a * b / wp0**2 * stationary_noise_correlation(t - tp, wp2=wp0**2, gamma=gamma, cutoff=cutoff))


__all__ = ["adiabatic_permittivity", "coupling_noise_correlation", "reservoir_noise_correlation",
           "reservoir_noise_decomposition", "stationary_noise_correlation", "step_permittivities",
           "stepanov_permittivity", "stepanov_polarization_response"]
