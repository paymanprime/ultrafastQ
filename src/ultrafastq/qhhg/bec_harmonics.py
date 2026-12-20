# SPDX-License-Identifier: MIT
"""Harmonics emitted by an ideal Bose gas in a harmonic trap, above and below condensation (Stammer,
J. Phys. B 59 (2026), doi:10.1088/1361-6455/ae8630; arXiv:2509.19022).

In the reference's strong-field treatment each configuration n = {N_k} of the atoms over the trap modes emits the
product coherent state ⊗_q|χ_q(n)⟩, with χ_q(n) = ξ(q)∫dt e^{iω_qt}⟨n,0|D_q(t)|n,0⟩, and the harmonics of a thermal
gas are the mixture Σ_n P(n) ⊗_q|χ_q(n)⟩⟨χ_q(n)| (its Eq. 12); below T_c a condensate of N₀ atoms in the lowest mode
leaves a single configuration and a pure state (Eq. 13); dipole correlations add multimode squeezing (Eqs. 14–16).
The reference leaves the amplitudes uncalculated.

Here the amplitude of one harmonic mode is modelled as χ(n) = χ₁ Σ_k N_k F_k: a single-atom amplitude χ₁ times the
diagonal Franck–Condon (Debye–Waller) factor F_k = ⟨k|e^{iκx}|k⟩ = e^{−η²/2} L_{k_x}(η²) of the trap mode k for the
net momentum κ transferred to the atom (η = κx₀/√2).  For phase-matched forward emission the absorbed and emitted
photon momenta cancel, κ = 0 and F_k = 1, so every configuration of N atoms emits the same amplitude χ₁N; only emission
with a net momentum transfer distinguishes the configurations.  The purity of the mixture,
Σ P(n)P(n′)|⟨χ(n)|χ(n′)⟩|² = E exp(−|χ₁|²(S − S′)²) with S = Σ_k N_kF_k, follows exactly for independent geometric
(grand-canonical) mode occupations from their characteristic functions, via one Gaussian quadrature.

The trap is isotropic (E = ω_T(n_x + n_y + n_z), shell degeneracy (ℓ+1)(ℓ+2)/2); the fugacity is solved for N atoms at
temperature T, with T_c = ω_T(N/ζ(3))^{1/3}.  Two ensembles are provided: 'fixed' keeps the condensate occupation at
its mean, as the reference's pure state requires, and 'grand' lets it fluctuate with the grand-canonical geometric
distribution, whose variance N₀² mixes the state below T_c.  A mixture of squeezed states keeps its squeezing unless
the configurations also spread its displacement: by the law of total variance the quadrature variance is
⟨e^{−2r}⟩/4 + Var(displacement)."""

from __future__ import annotations

import numpy as np
from scipy.special import eval_laguerre, zeta

ZETA3 = float(zeta(3.0))


def critical_temperature(n_atoms: float) -> float:
    """T_c = ω_T (N/ζ(3))^{1/3} (in units of the trap frequency, zero-point energy removed)."""
    return float((float(n_atoms) / ZETA3) ** (1.0 / 3.0))


def _shells(temperature: float, l_max: int | None = None) -> np.ndarray:
    lm = int(l_max) if l_max is not None else int(max(60, 14 * float(temperature)))
    return np.arange(lm + 1)


def bose_gas(n_atoms: float, t_over_tc: float, *, l_max: int | None = None) -> dict:
    """Fugacity and shell occupations of N ideal bosons in an isotropic harmonic trap at T = (T/T_c) T_c."""
    from scipy.optimize import brentq
    N = float(n_atoms)
    T = float(t_over_tc) * critical_temperature(N)
    ell = _shells(T, l_max)
    g = (ell + 1) * (ell + 2) / 2.0
    beta = 1.0 / T

    def total(y):                                            # y = −ln z > 0
        return float(np.sum(g / np.expm1(y + beta * ell))) - N

    y = brentq(total, 1e-16, 50.0 + beta, xtol=1e-18, rtol=1e-14, maxiter=500)
    occ = 1.0 / np.expm1(y + beta * ell)
    return {"temperature": T, "fugacity": float(np.exp(-y)), "shells": ell, "degeneracy": g, "occupation": occ,
            "condensate": float(occ[0]), "condensate_fraction": float(occ[0] / N)}


def condensate_fraction_law(n_atoms: float, t_over_tc: float) -> float:
    """1 − (T/T_c)³ − (3ζ(2)/2ζ(3)^{2/3})(T/T_c)² N^{−1/3}: the trap law with its leading finite-size correction."""
    t = float(t_over_tc)
    return float(1 - t**3 - 3 * zeta(2.0) / (2 * ZETA3 ** (2 / 3)) * t**2 * float(n_atoms) ** (-1 / 3))


def franck_condon_diagonal(n: np.ndarray, eta2: float) -> np.ndarray:
    """⟨n|e^{iκx}|n⟩ = e^{−η²/2} L_n(η²) for a 1D oscillator state, η² = κ²x₀²/2."""
    return np.exp(-eta2 / 2) * eval_laguerre(np.asarray(n), eta2)


def harmonic_purity(n_atoms: float, t_over_tc: float, *, chi1: float, eta2: float, ensemble: str = "fixed",
                    n_u: int = 4001, u_max: float = 9.0) -> float:
    """Purity of one harmonic mode's state, the mixture of coherent states |χ₁Σ_kN_kF_k⟩ over the gas configurations.

    ensemble 'fixed' holds the condensate occupation at its mean (the reference's pure-state assumption) and
    'grand' lets every mode, the condensate included, fluctuate geometrically."""
    gas = bose_gas(n_atoms, t_over_tc)
    ell, occ = gas["shells"], gas["occupation"]
    # modes grouped by (ℓ, n_x): (ℓ − n_x + 1) modes share the occupation of shell ℓ and the factor F(n_x)
    L, NX = np.meshgrid(ell, ell, indexing="ij")
    mask = NX <= L
    deg = (L - NX + 1)[mask].astype(float)
    m = occ[L[mask]]
    F = franck_condon_diagonal(NX[mask], eta2)
    if ensemble == "fixed":
        keep = ~((L[mask] == 0) & (NX[mask] == 0))
        deg, m, F = deg[keep], m[keep], F[keep]
    elif ensemble != "grand":
        raise ValueError("ensemble must be 'fixed' or 'grand'")
    return mixture_purity_characteristic(m, F, deg, chi1, n_u=n_u, u_max=u_max)


def mixture_purity_characteristic(means, factors, degeneracy, chi1: float, *, n_u: int = 4001,
                                  u_max: float = 9.0) -> float:
    """Purity E exp(−|χ₁|²(S − S′)²) of the coherent-state mixture with S = Σ_k N_kF_k over independent geometric
    occupations N_k (means m_k, each repeated degeneracy_k times): the Gaussian identity turns it into
    ∫du φ(u)|Π_k[1 + m_k(1 − e^{i√2|χ₁|uF_k})]^{−deg_k}|² with φ the standard normal density."""
    m = np.asarray(means, float)
    F = np.asarray(factors, float)
    deg = np.asarray(degeneracy, float)
    u = np.linspace(-u_max, u_max, int(n_u))
    w = np.exp(-u**2 / 2) / np.sqrt(2 * np.pi) * (u[1] - u[0])
    s = np.sqrt(2.0) * abs(float(chi1))
    logphi = np.zeros_like(u)
    for c in range(0, len(u), 500):
        t = s * u[c:c + 500]
        z = 1 + m[:, None] * (1 - np.exp(1j * t[None, :] * F[:, None]))
        logphi[c:c + 500] = -np.sum(deg[:, None] * np.log(np.abs(z) ** 2), axis=0)
    return float(np.sum(w * np.exp(logphi)))


def mixture_purity_enumerated(means, factors, chi1: float, *, n_max: int = 90) -> float:
    """The same purity by explicit enumeration of the configurations of a few geometric modes (truncated at n_max)."""
    m = np.asarray(means, float)
    F = np.asarray(factors, float)
    n = np.arange(int(n_max) + 1)
    vals, probs = np.array([0.0]), np.array([1.0])
    for mk, fk in zip(m, F):
        pk = (mk / (1 + mk)) ** n / (1 + mk)
        vals = (vals[:, None] + fk * n[None, :]).ravel()
        probs = (probs[:, None] * pk[None, :]).ravel()
    d = vals[:, None] - vals[None, :]
    return float(probs @ np.exp(-float(chi1) ** 2 * d**2) @ probs)


def harmonic_amplitude_statistics(n_atoms: float, t_over_tc: float, *, chi1: float, eta2: float,
                                  ensemble: str = "fixed") -> dict:
    """Mean and standard deviation of χ(n) = χ₁Σ_kN_kF_k (geometric occupations: Var N_k = N̄_k(N̄_k + 1))."""
    gas = bose_gas(n_atoms, t_over_tc)
    ell, occ = gas["shells"], gas["occupation"]
    L, NX = np.meshgrid(ell, ell, indexing="ij")
    mask = NX <= L
    deg = (L - NX + 1)[mask].astype(float)
    m = occ[L[mask]]
    F = franck_condon_diagonal(NX[mask], eta2)
    mean = chi1 * float(np.sum(deg * m * F))
    var_terms = deg * m * (m + 1) * F**2
    if ensemble == "fixed":
        var_terms = np.where((L[mask] == 0) & (NX[mask] == 0), 0.0, var_terms)
    return {"mean": mean, "std": abs(chi1) * float(np.sqrt(np.sum(var_terms)))}


def mixture_quadrature_variance(squeezing, displacements, weights=None) -> float:
    """Quadrature variance of a mixture of squeezed states (vacuum 1/4), each squeezed along the measured quadrature:
    Σ w_i e^{−2r_i}/4 + Σ w_i (d_i − d̄)² (law of total variance)."""
    r = np.atleast_1d(np.asarray(squeezing, float))
    d = np.atleast_1d(np.asarray(displacements, float))
    w = np.full(max(len(r), len(d)), 1.0 / max(len(r), len(d))) if weights is None else np.asarray(weights, float)
    r = np.broadcast_to(r, w.shape)
    d = np.broadcast_to(d, w.shape)
    dbar = float(np.sum(w * d))
    return float(np.sum(w * np.exp(-2 * r) / 4) + np.sum(w * (d - dbar) ** 2))


def mixture_quadrature_variance_grid(squeezing, displacements, weights=None, *, n: int = 20001, span: float = 12.0) -> float:
    """The same variance from the quadrature distribution of the mixture on a grid (sum of Gaussians)."""
    r = np.atleast_1d(np.asarray(squeezing, float))
    d = np.atleast_1d(np.asarray(displacements, float))
    w = np.full(max(len(r), len(d)), 1.0 / max(len(r), len(d))) if weights is None else np.asarray(weights, float)
    r = np.broadcast_to(r, w.shape)
    d = np.broadcast_to(d, w.shape)
    x = np.linspace(d.min() - span, d.max() + span, int(n))
    p = np.zeros_like(x)
    for ri, di, wi in zip(r, d, w):
        v = np.exp(-2 * ri) / 4
        p += wi * np.exp(-(x - di) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v)
    p /= np.trapezoid(p, x)
    mu = np.trapezoid(x * p, x)
    return float(np.trapezoid((x - mu) ** 2 * p, x))


__all__ = ["bose_gas", "condensate_fraction_law", "critical_temperature", "franck_condon_diagonal",
           "harmonic_amplitude_statistics", "harmonic_purity", "mixture_purity_characteristic", "mixture_purity_enumerated",
           "mixture_quadrature_variance", "mixture_quadrature_variance_grid"]
