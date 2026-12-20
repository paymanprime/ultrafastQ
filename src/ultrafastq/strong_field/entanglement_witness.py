# SPDX-License-Identifier: MIT
"""Witnesses of electron-light entanglement and their event budgets.

**The coupling.** The current part of the light's shift (``quantum_driver_entanglement``) displaces the mode by
i kappa p for an electron of momentum p: U = exp(i s p_e X_L) with s = sqrt(2) kappa, the quadratures X_L, P_L of the
mode (vacuum variance 1/2) and the electron's x_e, p_e ([x, p] = i).  It is a quantum-non-demolition coupling:

    x_e' = x_e - s X_L,   p_e' = p_e,   X_L' = X_L,   P_L' = P_L + s p_e.

For an electron wave packet of spreads (sigma_x, sigma_p) and the light in a coherent state the joint state is Gaussian
(:func:`coupled_covariance`), so its entanglement is decided by the PPT criterion (Simon 2000): the least symplectic
eigenvalue nu of the partially transposed covariance below 1/2, the log-negativity max(0, -ln 2 nu).

**Momentum alone witnesses nothing** (:func:`momentum_resolved_statistics`).  Every joint statistic of the electron's
momentum with any measurement of the light is reproduced by the state dephased in p, sum_p |c(p)|^2 |p><p| (x)
|alpha + i kappa p><...|, which is separable.  A witness needs an electron observable that does not commute with p:
its position at the source, or the phase of an electron interferometer.

**EPR-Reid witness** (:func:`epr_witness`).  The light infers the electron: Var(p_e | P_L) Var(x_e | X_L) below 1/4
(the inferred variances of the best linear estimates) demonstrates steering, hence entanglement.  For a minimum-
uncertainty packet (sigma_x sigma_p = 1/2) the product is (1/4)/(1 + 4 kappa^2 sigma_p^2): a margin of
4 kappa^2 sigma_p^2.  N_e electrons in one shot couple to the same mode through their total momentum: the margin is
4 kappa^2 N_e sigma_p^2 (the collective variables of the electrons).

**Event budget** (:func:`event_budget`).  With N shots the two inferred variances (regression residuals) have relative
standard errors sqrt(2/(N - 2)) each, the product sqrt(4/(N - 2)) (independent Gaussian estimates), so certifying the
product below 1/4 at k standard errors needs

    N >= 2 + 4 (k W / (1/4 - W))^2,      W the product.

Over a fluctuating driver the electrons per shot vary, N_e(u) = N_at eta(<I> u): a shot-resolved analysis adds the
information of the shots, about N >= 4 k^2 / E_u[m(u)^2] for small margins m, so a driver whose shots ionize more on
average and fluctuate (BSV, eta convex) needs fewer shots than a coherent driver of the same mean intensity
(:func:`driver_averaged_budget`).  With kappa ~ 1e-4 (a mode of a cubic wavelength at 800 nm) and one electron the
margin is ~4e-8 and the budget ~1e16 events: unattainable; the collective coupling of 1e6 electrons per shot brings it
to ~2e4 shots, but needs the electrons' collective position as well as their total momentum.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

__all__ = ["coupled_covariance", "ppt_eigenvalue", "momentum_resolved_statistics", "epr_witness", "event_budget",
           "driver_averaged_budget"]


def coupled_covariance(kappa: float, sigma_x: float, sigma_p: float, n_electrons: float = 1.0) -> np.ndarray:
    """The covariance of (x_e, p_e, X_L, P_L) after the coupling (module docstring), for a Gaussian packet of spreads
    sigma_x, sigma_p and the light in a coherent state; ``n_electrons`` couples the electrons' collective variables
    (total momentum over sqrt(N_e), centre-of-mass position times sqrt(N_e)), s -> s sqrt(N_e)."""
    s = np.sqrt(2.0) * float(kappa) * np.sqrt(float(n_electrons))
    C0 = np.diag([float(sigma_x) ** 2, float(sigma_p) ** 2, 0.5, 0.5])
    M = np.array([[1.0, 0.0, -s, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, s, 0.0, 1.0]])
    return M @ C0 @ M.T


def ppt_eigenvalue(C: np.ndarray) -> float:
    """The least symplectic eigenvalue of the partially transposed covariance (order x_1, p_1, x_2, p_2; the second
    mode transposed, p_2 -> -p_2): below 1/2 the Gaussian state is entangled (Simon 2000)."""
    T = np.diag([1.0, 1.0, 1.0, -1.0])
    Ct = T @ np.asarray(C, float) @ T
    Om = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]], float)
    ev = np.abs(np.linalg.eigvals(1j * Om @ Ct))
    return float(np.min(ev))


def momentum_resolved_statistics(p: np.ndarray, c: np.ndarray, kappa: float, x_grid: np.ndarray, theta: float = np.pi / 2,
                                 n_fock: int = 40) -> dict:
    """Joint statistics of an electron measurement and a homodyne outcome x of the light's quadrature
    X_theta = (a e^{-i theta} + a^dag e^{i theta})/sqrt2 (pi/2: P_L, the quadrature the coupling shifts), computed in
    the light's Fock basis (``n_fock`` states) for the pure state sum_j c_j |p_j>|i kappa p_j> and for the same state
    dephased in p (separable).  In the momentum basis the two tables agree to rounding: momentum-resolved coincidences
    witness nothing.  In the basis (|p_1> +- |p_2>)/sqrt2 of the first two momenta (an observable that does not commute
    with p) they differ by the interference term.  Returns both pairs of tables and the largest differences."""
    from math import factorial

    from scipy.special import eval_hermite
    p = np.asarray(p, float)
    c = np.asarray(c, complex)
    c = c / np.sqrt(np.sum(np.abs(c) ** 2))
    x = np.asarray(x_grid, float)
    n = np.arange(int(n_fock))
    beta = 1j * float(kappa) * p
    norm_n = np.array([np.sqrt(float(2**k) * factorial(int(k))) for k in n])
    coh = np.exp(-0.5 * np.abs(beta)[:, None] ** 2) * beta[:, None] ** n[None, :] / np.sqrt([float(factorial(int(k))) for k in n])[None, :]
    psi = np.array([eval_hermite(int(k), x) for k in n]) * np.exp(-0.5 * x**2)[None, :] / (np.pi**0.25 * norm_n[:, None])
    A = coh @ (np.exp(-1j * n * float(theta))[:, None] * psi)          # <x_theta | i kappa p_j>, rows j
    pure = np.abs(c)[:, None] ** 2 * np.abs(A) ** 2                     # <p_j| projects out the coherences of the pure state
    deph = np.einsum("j,jx->jx", np.abs(c) ** 2, np.abs(A) ** 2)        # sum_j |c_j|^2 |p_j><p_j| (x) |beta_j><beta_j|
    plus_pure = np.abs(c[0] * A[0] + c[1] * A[1]) ** 2 / 2.0
    minus_pure = np.abs(c[0] * A[0] - c[1] * A[1]) ** 2 / 2.0
    pm_deph = (np.abs(c[0]) ** 2 * np.abs(A[0]) ** 2 + np.abs(c[1]) ** 2 * np.abs(A[1]) ** 2) / 2.0
    dx = float(x[1] - x[0])
    return {"momentum_basis": (pure, deph), "max_difference_momentum": float(np.max(np.abs(pure - deph))),
            "superposition_basis": ((plus_pure, minus_pure), (pm_deph, pm_deph)),
            "max_difference_superposition": float(max(np.max(np.abs(plus_pure - pm_deph)), np.max(np.abs(minus_pure - pm_deph)))),
            "normalization": float(pure.sum() * dx)}


def epr_witness(kappa: float, sigma_p: float, sigma_x: float | None = None, n_electrons: float = 1.0) -> dict:
    """The EPR-Reid product Var(p_e | P_L) Var(x_e | X_L) of the coupled state (from :func:`coupled_covariance`),
    its margin below 1/4, the closed form for a minimum-uncertainty packet, and the PPT eigenvalue and log-negativity
    of the same state."""
    sx = 0.5 / float(sigma_p) if sigma_x is None else float(sigma_x)
    C = coupled_covariance(kappa, sx, sigma_p, n_electrons)

    def inferred(i, j):
        return C[i, i] - C[i, j] ** 2 / C[j, j]
    W = inferred(1, 3) * inferred(0, 2)
    nu = ppt_eigenvalue(C)
    s2 = 2.0 * float(kappa) ** 2 * float(n_electrons)
    closed = 0.25 / (1.0 + 2.0 * s2 * float(sigma_p) ** 2) if sigma_x is None else float("nan")
    return {"product": float(W), "margin": float(0.25 - W), "relative_margin": float(1.0 - 4.0 * W), "closed_form": closed,
            "ppt_eigenvalue": nu, "log_negativity": float(max(0.0, -np.log(2.0 * nu))), "steering": bool(W < 0.25),
            "entangled": bool(nu < 0.5)}


def event_budget(product: float, k_sigma: float = 3.0) -> float:
    """Shots needed to certify an EPR-Reid product below 1/4 at ``k_sigma`` standard errors (module docstring)."""
    W = float(product)
    if not W < 0.25:
        return float("inf")
    return float(2.0 + 4.0 * (float(k_sigma) * W / (0.25 - W)) ** 2)


def driver_averaged_budget(ionization_fn: Callable, *, kappa: float, sigma_p: float, n_atoms: float, mean_intensity_wcm2: float,
                           n_modes: float = 1.0, k_sigma: float = 3.0, n_nodes: int = 400, tail: float = 1e-9) -> dict:
    """The shot budget of a shot-resolved EPR-Reid analysis over the M-mode BSV law against the coherent driver at the
    same mean intensity: margins m(u) = 1 - 4 W(N_e(u)), shots ~ 4 k^2 / E_u[m^2] (small margins), and the budgets of
    the mean shot."""
    from ..ensembles.estimators import GammaIntensityLaw
    law = GammaIntensityLaw(1.0, float(n_modes))
    qq = np.geomspace(float(tail), 0.5, int(n_nodes) // 2)
    pr = np.concatenate([np.linspace(1e-9, 0.5, int(n_nodes) // 2, endpoint=False), (1 - qq)[::-1]])
    w = np.gradient(pr)
    w = w / w.sum()
    u = law.ppf(pr)
    ne = float(n_atoms) * np.asarray(ionization_fn(float(mean_intensity_wcm2) * u), float)
    ne_c = float(n_atoms) * float(np.asarray(ionization_fn(np.array([float(mean_intensity_wcm2)])), float)[0])

    def margin(n):
        return 1.0 - 4.0 * 0.25 / (1.0 + 4.0 * float(kappa) ** 2 * n * float(sigma_p) ** 2)
    m_bsv = np.array([margin(n) for n in ne])
    m_coh = margin(ne_c)
    k2 = float(k_sigma) ** 2
    return {"bsv_shots": float(4 * k2 / max(float(w @ m_bsv**2), 1e-300)), "coherent_shots": float(4 * k2 / max(m_coh**2, 1e-300)),
            "bsv_mean_electrons": float(w @ ne), "coherent_electrons": ne_c, "bsv_rms_margin": float(np.sqrt(w @ m_bsv**2)),
            "coherent_margin": float(m_coh), "n_modes": float(n_modes)}
