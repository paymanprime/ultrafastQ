# SPDX-License-Identifier: MIT
"""Photonic time crystals with general modulation, loss and dispersion (F.2).

The Mathieu engine of :mod:`.ptc` covers a sinusoidal modulation of the refractive index, ``n(t) = n₀(1 + 2δ cos Ωt)``
with gap half-width ``κ = δΩ/2``. Here the modulation ``ε(t)`` is the relative PERMITTIVITY, ``ε = n²``, an arbitrary
periodic function: to reproduce the closed forms of :mod:`.ptc` pass ``ε(t) = (1 + 2δ cos Ωt)²`` (≈ 1 + 4δ cos Ωt);
``ε(t) = 1 + 2δ cos Ωt`` is an index modulation of depth δ/2 and opens half the gap (0.025 instead of 0.05 at δ = 0.05,
Ω = 2). This convention is stated; the functions are unchanged. For each wave number the classical mode equation ``ẍ +
2γẋ + ω_k²/ε(t)·x = 0`` (``ω_k = ck/n(k)`` with an optional material-dispersion function) is integrated over one period
to obtain the monodromy matrix ``M_k``, whose Floquet exponents give the momentum band gaps (``|Tr M| > 2``) and the
growth rate per period. The quantum state of a mode after ``n`` periods follows by continuous integration of the
Lyapunov equation ``dΣ/dt = AΣ + ΣAᵀ + D`` over the periods (fluctuation–dissipation noise of the damped oscillator),
exact at the Gaussian level; the per-period lumped-noise recursion is ``ptc_lossy_output_lumped``, for
comparison. The lasing threshold of a lossy time crystal is the loss at which the growth rate of the damped mode
vanishes (:func:`lasing_threshold`, a root): at smaller loss the photon number grows without bound, at larger loss it
saturates. A finite modulation bandwidth enters through an envelope over the periods.

Finite-squeezing cluster states: :func:`cluster_from_squeezers` builds a
linear or square cluster of ``N`` nodes from ``N`` single-mode squeezers of
parameter ``r`` (as produced by the time crystal's supermodes) by ideal
CZ gates and reports the nullifier variances ``½e^{−2r}`` and the fraction
of nodes whose nullifier squeezing meets the ≈10 dB threshold commonly
quoted for fault-tolerant GKP-encoded CV cluster states.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np
from scipy.integrate import solve_ivp


def monodromy(omega_k: float, eps_fn: Callable[[float], float], period: float, loss_rate: float = 0.0,
              rtol: float = 1e-10) -> np.ndarray:
    """Monodromy matrix of ẍ + 2γẋ + ω_k²/ε(t) x = 0 over one period in the
    (x, ẋ/ω_k) phase space.  ``eps_fn`` is the relative permittivity
    ε(t) = n(t)², not the refractive index: the index modulation
    n = 1 + 2δ cos Ωt of :mod:`.ptc` is ``eps_fn = (1 + 2δ cos Ωt)²``."""
    def rhs(t, y):
        x, v = y
        return [omega_k * v, -omega_k * x / eps_fn(t) - 2 * loss_rate * v]
    M = np.zeros((2, 2))
    for col, y0 in enumerate(([1.0, 0.0], [0.0, 1.0])):
        sol = solve_ivp(rhs, (0.0, period), y0, rtol=rtol, atol=1e-12)
        M[:, col] = sol.y[:, -1]
    return M


def floquet_exponent(M: np.ndarray, period: float) -> dict:
    """Growth rate per period from the monodromy: for a lossless system
    |Tr M| > 2 marks a band gap with Re μ = arccosh(|Tr M|/2)/T."""
    tr = float(np.trace(M))
    det = float(np.linalg.det(M))
    # eigenvalues λ± = (tr ± sqrt(tr² − 4det))/2; growth = ln|λ_max|
    disc = tr**2 - 4 * det
    lam = (tr + np.sqrt(disc + 0j)) / 2, (tr - np.sqrt(disc + 0j)) / 2
    growth = max(np.log(abs(l)) for l in lam) / period
    return {"trace": tr, "det": det, "in_gap": bool(abs(tr) > 2 * np.sqrt(max(det, 0))),
            "growth_rate": float(growth), "eigenvalues": lam}


def ptc_bands_general(k_grid: np.ndarray, eps_fn: Callable[[float], float], period: float, c: float = 1.0,
                      dispersion_fn: Optional[Callable[[float], float]] = None, loss_rate: float = 0.0) -> dict:
    """Band structure of the general modulation: growth rate per period
    versus wave number (``ω_k = c k / n(k)``).  ``eps_fn`` is the relative
    permittivity ε(t) = n(t)² (module docstring): ``(1 + 2δ cos Ωt)²``
    reproduces the gap κ = δΩ/2 of :func:`.ptc.floquet_band_structure`,
    ``1 + 2δ cos Ωt`` gives half of it."""
    growth, gaps = [], []
    for k in k_grid:
        n_k = dispersion_fn(k) if dispersion_fn else 1.0
        M = monodromy(c * k / n_k, eps_fn, period, loss_rate)
        fe = floquet_exponent(M, period)
        growth.append(fe["growth_rate"])
        gaps.append(fe["in_gap"])
    growth = np.array(growth)
    gaps = np.array(gaps)
    return {"k": np.asarray(k_grid, float), "growth_rate": growth, "in_gap": gaps,
            "gap_k": (np.asarray(k_grid, float)[gaps] if gaps.any() else np.array([])),
            "lasing": growth > 0.0 if loss_rate > 0 else growth > 0.0,
            "threshold_note": "with loss γ the mode lases when the gap growth per period exceeds γT (growth_rate > 0 here already includes the damping)"}


def ptc_lossy_output(omega_k: float, eps_fn: Callable[[float], float], period: float, n_periods: int,
                     loss_rate: float = 0.0, envelope: Optional[Callable[[int], float]] = None,
                     rtol: float = 1e-8) -> dict:
    """Gaussian state of one mode after ``n_periods`` of modulation with
    loss, by continuous integration of the Lyapunov equation
    ``dΣ/dt = A(t)Σ + ΣA(t)ᵀ + D`` with ``A = [[0, ω_k], [−ω_k/ε(t), −2γ]]``
    in the (x, ẋ/ω_k) phase space and the fluctuation–dissipation noise
    ``D = diag(0, 2γ)``, which keeps the vacuum stationary for the undriven
    damped oscillator.  This is exact at the Gaussian level for the damped
    linear dynamics (the per-period lumped-noise recursion,
    :func:`ptc_lossy_output_lumped`, is a first-order-in-γT approximation,
    2–5 % low in photon number).  An
    optional envelope scales the modulation depth period by period.
    ``eps_fn`` is the relative permittivity ε(t) = n(t)² (module
    docstring), not the refractive index."""
    Sig = 0.5 * np.eye(2)
    log_growth = []

    def rhs(t, y, amp):
        S = y.reshape(2, 2)
        eps_t = 1.0 + amp * (eps_fn(t) - 1.0)
        A = np.array([[0.0, omega_k], [-omega_k / eps_t, -2.0 * loss_rate]])
        D = np.array([[0.0, 0.0], [0.0, 2.0 * loss_rate]])
        return (A @ S + S @ A.T + D).ravel()
    for m in range(int(n_periods)):
        amp = envelope(m) if envelope else 1.0
        sol = solve_ivp(rhs, (0.0, period), Sig.ravel(), args=(amp,), rtol=rtol, atol=1e-12)
        Sig = sol.y[:, -1].reshape(2, 2)
        Sig = 0.5 * (Sig + Sig.T)
        log_growth.append(np.log(max(np.trace(Sig), 1e-300)))
    n_photons = 0.5 * (np.trace(Sig) - 1.0)
    ev = np.linalg.eigvalsh(Sig)
    return {"covariance": Sig, "photons": float(n_photons), "min_variance": float(ev[0]), "max_variance": float(ev[1]),
            "squeezing_db": float(-10 * np.log10(2 * ev[0])) if ev[0] > 0 else float("inf"),
            "purity": float(0.5 / np.sqrt(np.linalg.det(Sig))), "log_trace_path": np.array(log_growth),
            "method": "continuous Lyapunov integration (exact at the Gaussian level)"}


def ptc_lossy_output_lumped(omega_k: float, eps_fn: Callable[[float], float], period: float, n_periods: int,
                            loss_rate: float = 0.0) -> dict:
    """The per-period lumped-noise recursion Σ → MΣMᵀ + (1 − e^{−2γT})½𝟙, for
    comparison (first order in γT)."""
    Sig = 0.5 * np.eye(2)
    for _ in range(int(n_periods)):
        M = monodromy(omega_k, eps_fn, period, loss_rate)
        noise = (1.0 - np.exp(-2 * loss_rate * period)) * 0.5 * np.eye(2) if loss_rate > 0 else np.zeros((2, 2))
        Sig = M @ Sig @ M.T + noise
    return {"covariance": Sig, "photons": float(0.5 * (np.trace(Sig) - 1.0)), "method": "lumped noise (approximate)"}


def lasing_threshold(omega_k: float, eps_fn: Callable[[float], float], period: float,
                     loss_rates: Sequence[float]) -> dict:
    """Loss rate at which the Floquet growth rate of the mode vanishes: at smaller loss the photon number grows without
    bound, at larger loss it saturates.

    ``threshold_loss`` is the root of the growth rate in γ, bracketed between zero loss and the first loss of a doubling
    ladder at which the mode decays and found by Brent's method; ``growth_at_threshold`` is the residual growth rate
    there. It does not depend on ``loss_rates``, the grid on which the growth curve ``growth_rate`` is returned. A mode
    that does not grow without loss (outside the gaps) has the threshold 0."""
    from scipy.optimize import brentq

    def growth_of(g):
        return float(floquet_exponent(monodromy(omega_k, eps_fn, period, float(g)), period)["growth_rate"])

    lr = np.asarray(loss_rates, float)
    growth = np.array([growth_of(g) for g in lr])
    lossless = growth_of(0.0)
    if lossless <= 1e-8:
        threshold, residual = 0.0, lossless
    else:
        lo, hi = 0.0, lossless
        for _ in range(60):
            if growth_of(hi) <= 0.0:
                break
            lo, hi = hi, 2.0 * hi
        else:
            raise RuntimeError("lasing_threshold: the growth rate stays positive up to a loss rate of "
                               f"{hi:.3g}; no threshold bracketed")
        threshold = float(brentq(growth_of, lo, hi, xtol=1e-13, rtol=1e-11))
        residual = growth_of(threshold)
    return {"loss_rates": lr, "growth_rate": growth, "threshold_loss": float(threshold),
            "growth_at_threshold": float(residual), "lossless_growth": float(lossless)}


def sellmeier_like(n0: float = 1.5, a: float = 0.05) -> Callable[[float], float]:
    """Toy material dispersion n(k) = n0 + a k² (normalized units)."""
    return lambda k: n0 + a * k**2


def cluster_from_squeezers(n_nodes: int, r: float, geometry: str = "linear", gkp_threshold_db: float = 10.0) -> dict:
    """Cluster state from N single-mode squeezers of parameter r and ideal
    CZ gates: nullifier variances and the fraction of nodes whose nullifier
    squeezing meets the fault-tolerance threshold (``gkp_threshold_db``,
    the commonly quoted ≈10 dB for GKP-encoded CV cluster states)."""
    from .ptc import cluster_state_synthesis, nullifier_variances
    N = int(n_nodes)
    A = np.zeros((N, N))
    if geometry == "linear":
        for i in range(N - 1):
            A[i, i + 1] = A[i + 1, i] = 1.0
    elif geometry == "square":
        side = int(np.sqrt(N))
        for i in range(N):
            if (i + 1) % side and i + 1 < N:
                A[i, i + 1] = A[i + 1, i] = 1.0
            if i + side < N:
                A[i, i + side] = A[i + side, i] = 1.0
    else:
        raise ValueError("geometry must be 'linear' or 'square'")
    state = cluster_state_synthesis(A, float(r))
    nv = nullifier_variances(state, A)
    var = np.asarray(nv["variances"] if isinstance(nv, dict) else nv, float)
    tol_var = 0.5 * 10 ** (-gkp_threshold_db / 10.0)
    return {"adjacency": A, "nullifier_variances": var, "expected": 0.5 * np.exp(-2 * r),
            "squeezing_db": float(10 * np.log10(np.exp(2 * r))),
            "fraction_below_gkp_threshold": float(np.mean(var < tol_var)),
            "gkp_threshold_variance": float(tol_var), "gkp_threshold_db": float(gkp_threshold_db),
            "n_nodes": N, "geometry": geometry}
