# SPDX-License-Identifier: MIT
"""Heralded macroscopic quantum states of matter driven by bright squeezed vacuum (Imai, New J. Phys. (2026),
DOI 10.1088/1367-2630/ae868e; arXiv:2605.30224).

The setting is the external-field approximation (XFA) in the photonic thermodynamic limit, g → 0 with the effective
field strength F_c = g e^r held fixed, combined with the Janszky representation of squeezed vacuum as a
*one-dimensional* Gaussian-weighted superposition of coherent states.  The total state is then

    |Ψ(t)⟩ = ∫ dF  N(F; F_c) |ψ_{iF}(t)⟩_m |iF/g⟩_p,          N(F; F_c) ∝ exp[−(F/F_c)²],

so light and matter are entangled through the label F, and two things follow.

*Unconditional* (paper Eq. 12): tracing the light out — the coherent states are orthogonal in this limit — leaves a
Gaussian-weighted **classical mixture** of classically driven matter states.  Nothing nonclassical can appear:
convex measures do not increase under mixing.  In the collective-spin basis the mixture shows up as a Gaussian decay
of coherences, ρ_{mm'} = ρ⁰_{mm'} exp[−τ²(m−m')²/2] with τ = F_c t.

*Heralded* (Eq. 18): a single-shot quadrature measurement of the outgoing light with scaled outcome q̃ = q/g projects
the superposition instead of dephasing it, giving the effective evolution operator
𝒰^q(t) = ∫ dF N(F; F_c) e^{i√2 F q̃} U_F(t) — a Gaussian-weighted **coherent superposition** of the same driven states.

For the Tavis--Cummings model the classically driven evolution is U_F(t) = exp(−2iF J^x t), the F integral is
Gaussian, and the heralded operator collapses to a closed form (Eq. 24)

    𝒰^q_TC(t) ∝ exp{ −(F_c t)² [ J^x − q̃/(√2 t) ]² },

an ultrafast **Gaussian filter on the collective polarization** J^x, i.e. imaginary-time one-axis twisting.  Its
width is 1/(F_c t), so the preparation rate is set by F_c = g e^r ≈ 2g√⟨n⟩: brighter squeezed vacuum prepares the
zero-eigenvalue Dicke state |J,0⟩ₓ faster, the paper's central claim.  Any outcome converges to the same state,
since the filter centre q̃/(√2 t) drifts to zero.

Consequences implemented here: the exact heralded coefficients and quantum Fisher information (Eqs. 25--26, whose
density saturates at N/2 + 1, the Dicke-state value, against < 1 unconditionally), the success probability
(Eq. 30, ∝ N^{-1/2}) and hence the probability-weighted QFI scaling as N^{3/2} — beyond the standard quantum limit
though short of the Heisenberg scaling that cat-state light retains — the finite-resolution crossover time
t ≳ Δq̃/(2√2) (Eq. 38), and, beyond the rotating-wave approximation, the stroboscopic transition driven by the
counter-rotating terms: at t = (2m+1)π/2ω the heralded operator becomes exp[−(F_c/ω)²(J^y)²]|J,0⟩ₓ⟨J,0|, which at
F_c/ω = N^{-1/2} turns the Dicke state into the z-polarized GHZ-like cat of Eq. 45.

The generic entry points (:func:`unconditional_matter_state`, :func:`heralded_matter_state`) take any callable
F ↦ U_F, so a semiconductor Bloch, Hubbard or two-level engine from elsewhere in the library can be driven by BSV
and heralded in the same way; the Tavis--Cummings routines are the analytically checkable special case."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from scipy.special import gammaln

# ------------------------------------------------------------------ the Janszky/XFA representation

def effective_field_strength(coupling: float, *, r: Optional[float] = None, mean_photons: Optional[float] = None) -> dict:
    """F_c = g e^r (paper Eq. 7), the one control parameter of the theory.  With ⟨n⟩ = sinh² r, brightness enters as
    e^r ≈ 2√⟨n⟩, so F_c ≈ 2 g √⟨n⟩ — the photonic thermodynamic limit keeps it fixed as g → 0."""
    if r is None:
        if mean_photons is None:
            raise ValueError("give r or mean_photons")
        r = float(np.arcsinh(np.sqrt(float(mean_photons))))
    n = float(np.sinh(r) ** 2)
    return {"F_c": float(coupling) * float(np.exp(r)), "r": float(r), "mean_photons": n,
            "F_c_over_sqrt_n": float(coupling) * float(np.exp(r)) / max(np.sqrt(n), 1e-300)}


def janszky_nodes(F_c: float, n_nodes: int = 96, *, weight: str = "amplitude") -> tuple:
    """Gauss--Hermite nodes and weights of the Janszky Gaussian.  ``amplitude`` gives exp[−(F/F_c)²] (the weight in
    the superposition, Eq. 9); ``probability`` gives its square exp[−2(F/F_c)²] (the unconditional mixture, Eq. 12).
    Weights are normalized to sum to one in the probability case."""
    from scipy.special import roots_hermite
    x, w = roots_hermite(int(n_nodes))          # SciPy's rule stays stable where numpy's companion-matrix solve fails
    scale = float(F_c) if weight == "probability" else float(F_c) * np.sqrt(2.0)
    F = x * scale / np.sqrt(2.0) if weight == "probability" else x * float(F_c)
    if weight == "probability":
        F = x * float(F_c) / np.sqrt(2.0)
        return F, w / np.sum(w)
    _ = scale
    return F, w / np.sum(w)      # amplitude nodes: weights are the Gaussian quadrature weights of exp(-(F/F_c)^2)


def _driven_states(evolve: Callable[[float], np.ndarray], F: np.ndarray, psi0: Optional[np.ndarray]) -> np.ndarray:
    states = []
    for f in F:
        out = np.asarray(evolve(float(f)), complex)
        states.append(out if out.ndim == 1 else out @ np.asarray(psi0, complex))
    return np.array(states)


def _refine_janszky(evaluate: Callable[[int], tuple], n_nodes: int, tol: Optional[float], max_nodes: int,
                    what: str) -> tuple:
    """Evaluate a Gauss--Hermite sum over the Janszky Gaussian with ``n_nodes`` and double the number of nodes until
    two successive rules agree to ``tol``; returns the finer result, its number of nodes and the difference of the
    last two rules (the estimate of the quadrature error). ``evaluate(n)`` returns ``(value, payload)``; the values
    are compared by their largest absolute difference relative to the largest element. With ``tol=None`` one rule is
    evaluated and no estimate is made. Beyond ``max_nodes`` the sum is refused: the phases of the driven states turn
    faster across the Gaussian than the rule resolves."""
    n = int(n_nodes)
    value, payload = evaluate(n)
    if tol is None:
        return value, payload, n, None
    while True:
        if 2 * n > int(max_nodes):
            raise ValueError(f"{what}: the Gauss-Hermite sum over the Janszky Gaussian has not converged to {tol:g} "
                             f"with {n} nodes (doubling would exceed max_nodes = {int(max_nodes)}); the driven states' "
                             "phases turn too fast across the Gaussian (F_c t times the spread of the generator "
                             "beyond about a tenth of the square root of the number of nodes). Raise max_nodes, "
                             "loosen tol, or use a closed form (the Tavis-Cummings routines of this module)")
        n *= 2
        finer, payload = evaluate(n)
        err = float(np.max(np.abs(finer - value)) / max(float(np.max(np.abs(finer))), 1e-300))
        value = finer
        if err <= float(tol):
            return value, payload, n, err


def unconditional_matter_state(evolve: Callable[[float], np.ndarray], F_c: float, *, n_nodes: int = 96,
                               psi0: Optional[np.ndarray] = None, tol: Optional[float] = 1e-8,
                               max_nodes: int = 6144) -> dict:
    """ρ_m = ∫ dF w(F) |ψ_{iF}⟩⟨ψ_{iF}| with the Janszky probability weight (paper Eq. 12): a classical mixture of
    classically driven states.  ``evolve(F)`` returns either the driven state vector or the propagator (applied to
    ``psi0``).

    The integral is a Gauss--Hermite sum, which resolves the phases of the driven states only while they turn slowly
    across the Gaussian (for a generator of spread ΔJ, while F_c t ΔJ stays below about a tenth of the square root
    of the number of nodes). The sum starts from ``n_nodes`` and the number of nodes is doubled until two
    successive rules agree to ``tol`` in ρ (largest element, relative); ``quadrature_error`` is their difference,
    ``n_nodes`` the number of nodes of the returned rule. A sum that has not converged at ``max_nodes`` is refused
    (``ValueError``). ``tol=None`` evaluates the one rule of ``n_nodes`` without an estimate."""
    def evaluate(n):
        F, w = janszky_nodes(F_c, n, weight="probability")
        S = _driven_states(evolve, F, psi0)
        return np.einsum("b,bi,bj->ij", w, S, S.conj()), (F, w, S)

    rho, (F, w, S), n_used, err = _refine_janszky(evaluate, n_nodes, tol, max_nodes, "unconditional_matter_state")
    ev = np.linalg.eigvalsh(rho)
    return {"rho": rho, "F": F, "weights": w, "states": S, "purity": float(np.real(np.trace(rho @ rho))),
            "entropy": float(-np.sum(ev[ev > 1e-15] * np.log2(ev[ev > 1e-15]))), "n_nodes": n_used,
            "quadrature_error": err}


def heralded_matter_state(evolve: Callable[[float], np.ndarray], F_c: float, q_tilde: float = 0.0, *,
                          n_nodes: int = 96, psi0: Optional[np.ndarray] = None, tol: Optional[float] = 1e-8,
                          max_nodes: int = 6144) -> dict:
    """|ψ^q(t)⟩ ∝ ∫ dF e^{−(F/F_c)²} e^{i√2 F q̃} |ψ_{iF}(t)⟩ (paper Eq. 18): a Gaussian-weighted *coherent*
    superposition of the same driven states, with the success-probability density ⟨ψ^q|ψ^q⟩ (Eq. 17).

    The Gauss--Hermite sum is refined as in :func:`unconditional_matter_state`: the nodes are doubled from
    ``n_nodes`` until the unnormalized state agrees to ``tol`` (relative to its largest element);
    ``quadrature_error`` and ``n_nodes`` report the result, and a sum that has not converged at ``max_nodes`` is
    refused."""
    def evaluate(n):
        F, w = janszky_nodes(F_c, n, weight="amplitude")
        S = _driven_states(evolve, F, psi0)
        phase = np.exp(1j * np.sqrt(2.0) * F * float(q_tilde))
        return np.einsum("b,b,bi->i", w, phase, S), (F, w)

    vec, (F, w), n_used, err = _refine_janszky(evaluate, n_nodes, tol, max_nodes, "heralded_matter_state")
    norm = float(np.linalg.norm(vec))
    return {"state": vec / max(norm, 1e-300), "unnormalized": vec, "success_density": norm**2,
            "q_tilde": float(q_tilde), "F": F, "weights": w, "n_nodes": n_used, "quadrature_error": err}


# ------------------------------------------------------------------ collective spin algebra

def collective_spin(N: int) -> dict:
    """J^x, J^y, J^z in the symmetric (J = N/2) Dicke ladder, dimension N+1, together with the J^x eigenbasis."""
    J = N / 2.0
    m = np.arange(J, -J - 1, -1.0)
    jz = np.diag(m)
    off = np.sqrt(J * (J + 1) - m[1:] * (m[1:] + 1))
    jp = np.diag(off, 1)
    jm = jp.conj().T
    jx = 0.5 * (jp + jm)
    jy = -0.5j * (jp - jm)
    vals, vecs = np.linalg.eigh(jx)
    return {"J": J, "m_z": m, "Jz": jz, "Jx": jx, "Jy": jy, "Jp": jp,
            "x_eigenvalues": vals, "x_basis": vecs}


def _binom_log(n, k):
    return gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1)


# ------------------------------------------------------------------ the Tavis--Cummings closed forms

def tc_heralded_coefficients(N: int, tau: float, mu: float = 0.0) -> dict:
    """c_m = 2^{−J} √C(2J, J+m) exp[−τ²(m−μ)²] in the J^x Dicke basis (paper, below Eq. 25), with τ = F_c t and
    μ = q̃/(√2 t): the initial all-down state filtered by the Gaussian of Eq. 24."""
    J = N / 2.0
    m = np.arange(-J, J + 1)
    log_c = -J * np.log(2.0) + 0.5 * _binom_log(2 * J, J + m) - float(tau) ** 2 * (m - float(mu)) ** 2
    c = np.exp(log_c - log_c.max())          # rescaled to avoid underflow: only ratios of the c_m are used
    return {"m": m, "c": c, "probabilities": c**2 / np.sum(c**2), "tau": float(tau), "mu": float(mu), "J": J}


def tc_qfi(N: int, tau: float, mu: float = 0.0) -> dict:
    """Quantum Fisher information of the quadrature-heralded Tavis--Cummings state (paper Eq. 25),
    F_Q = N + 2(1 − e^{−2τ²}) Σ(J² − m²)|c_m|² / Σ|c_m|², with the large-N form of Eq. 26 for comparison.
    The density saturates at N/2 + 1, the value of the Dicke state |J,0⟩ₓ."""
    co = tc_heralded_coefficients(N, tau, mu)
    J, m, c2 = co["J"], co["m"], co["c"] ** 2
    fq = N + 2.0 * (1.0 - np.exp(-2.0 * float(tau) ** 2)) * float(np.sum((J**2 - m**2) * c2) / np.sum(c2))
    large = N + (1.0 - np.exp(-2.0 * float(tau) ** 2)) * (N**2 / 2.0 - N / (2.0 * (1.0 + N * float(tau) ** 2)))
    return {"qfi": float(fq), "qfi_density": float(fq / N), "qfi_large_n": float(large),
            "qfi_density_large_n": float(large / N), "saturation_density": N / 2.0 + 1.0, "tau": float(tau)}


def quantum_fisher_information(rho: np.ndarray, observable: np.ndarray) -> float:
    """F_Q = Σ_{ij} 2(λ_i − λ_j)²/(λ_i + λ_j) |⟨λ_i|A|λ_j⟩|² (paper Eq. 22); equals 4 Var(A) for a pure state and is
    convex, so a classical mixture of states can never exceed the largest branch value."""
    lam, v = np.linalg.eigh(np.asarray(rho))
    lam = np.clip(lam, 0.0, None)
    lam = lam / max(lam.sum(), 1e-300)
    Ab = v.conj().T @ np.asarray(observable) @ v
    num = (lam[:, None] - lam[None, :]) ** 2
    den = lam[:, None] + lam[None, :]
    term = np.where(den > 1e-12, 2.0 * num / np.where(den > 1e-12, den, 1.0), 0.0)
    return float(np.sum(term * np.abs(Ab) ** 2))


def tc_unconditional_density_matrix(N: int, tau: float) -> np.ndarray:
    """Closed form of the unconditional mixture (paper Eq. 12) for U_F = exp(−2iF J^x t): averaging the phases over
    the Janszky Gaussian leaves the initial density matrix with its J^x coherences damped,
    ρ_{mm'} = ρ⁰_{mm'} exp[−τ²(m − m')²/2] with τ = F_c t — no filtering, only decoherence."""
    sp = collective_spin(N)
    psi0 = np.zeros(N + 1, complex)
    psi0[-1] = 1.0                                   # |J, -J>_z, the matter ground state (m_z ordered +J .. -J)
    cx = sp["x_basis"].conj().T @ psi0               # components in the J^x eigenbasis, with their true phases
    mx = sp["x_eigenvalues"]
    rho_x = np.outer(cx, cx.conj()) * np.exp(-0.5 * float(tau) ** 2 * (mx[:, None] - mx[None, :]) ** 2)
    return sp["x_basis"] @ rho_x @ sp["x_basis"].conj().T


def tc_unconditional_qfi(N: int, tau: float) -> dict:
    """QFI of the *unconditional* mixture for the same model: the classical mixture keeps the QFI density below one
    — no many-body quantumness — and relaxes to the stationary value (N − 1)/[2(N + 1)], against the heralded
    saturation at N/2 + 1."""
    sp = collective_spin(N)
    rho = tc_unconditional_density_matrix(N, tau)
    fq = quantum_fisher_information(rho, sp["Jy"])
    return {"qfi": fq, "qfi_density": fq / N, "rho": rho, "tau": float(tau),
            "stationary_density": (N - 1.0) / (2.0 * (N + 1.0)),
            "purity": float(np.real(np.trace(rho @ rho))),
            "note": "the maximizing additive observable in the rotating frame is J^y"}


def tc_dicke_overlap(N: int, tau: float, mu: float = 0.0) -> float:
    """Population of the zero-eigenvalue x-Dicke state |J,0⟩ₓ in the heralded state (even N)."""
    co = tc_heralded_coefficients(N, tau, mu)
    return float(co["probabilities"][int(np.argmin(np.abs(co["m"])))])


def tc_success_probability(N: int, tau: float, *, F_c: float = 1.0, coupling: float = 1.0) -> dict:
    """⟨ψ⁰|ψ⁰⟩ = (F_c/√π g) Σ_m 2^{−N} C(2J, J+m) e^{−2τ²m²} (paper Eq. 30) with its two limits; P(0) ∝ N^{−1/2}
    in both, which is what costs the Heisenberg scaling of the probability-weighted Fisher information."""
    J = N / 2.0
    m = np.arange(-J, J + 1)
    s = float(np.sum(np.exp(-N * np.log(2.0) + _binom_log(2 * J, J + m) - 2.0 * float(tau) ** 2 * m**2)))
    pref = float(F_c) / (np.sqrt(np.pi) * float(coupling))
    return {"probability_density": pref * s, "sum": s, "small_tau_limit": pref / np.sqrt(1.0 + N * float(tau) ** 2),
            "large_tau_limit": pref / np.sqrt(np.pi * N / 2.0)}


def tc_weighted_qfi_scaling(taus_or_N, *, tau: float = 3.0) -> dict:
    """Exponent of the success-probability-weighted QFI against particle number (paper Eq. 31: ∝ N^{3/2})."""
    Ns = np.asarray(taus_or_N, float)
    vals = np.array([tc_qfi(int(n), tau)["qfi"] * tc_success_probability(int(n), tau)["probability_density"] for n in Ns])
    p = np.polyfit(np.log(Ns), np.log(vals), 1)
    return {"N": Ns, "weighted_qfi": vals, "exponent": float(p[0]), "expected": 1.5}


def resolution_crossover_time(delta_q_tilde: float) -> float:
    """t ≳ Δq̃/(2√2) (paper Eq. 38): beyond this the finite-resolution heralding recovers the ideal asymptotics."""
    return float(delta_q_tilde) / (2.0 * np.sqrt(2.0))


def preparation_time(N: int, *, F_c: float, target_density: float = 0.9) -> dict:
    """Time to reach a given fraction of the saturated heralded QFI density, found by bisection on τ = F_c t.  The
    threshold τ* depends only on N, so the time itself is τ*/F_c: with F_c = g e^r ≈ 2g√⟨n⟩ the preparation time
    falls as 1/√⟨n⟩ — brighter squeezed vacuum prepares the Dicke state proportionally faster."""
    target = float(target_density) * (N / 2.0 + 1.0)
    lo, hi = 0.0, 1.0
    while tc_qfi(N, hi)["qfi_density"] < target and hi < 1e4:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if tc_qfi(N, mid)["qfi_density"] < target:
            lo = mid
        else:
            hi = mid
    tau = 0.5 * (lo + hi)
    return {"tau": float(tau), "time": float(tau / float(F_c)), "F_c": float(F_c),
            "target_density": target, "saturation_density": N / 2.0 + 1.0}


# ------------------------------------------------------------------ beyond the rotating-wave approximation

def stroboscopic_cat_state(N: int, F_c_over_omega: float) -> dict:
    """Counter-rotating terms at the strobe times t = (2m+1)π/2ω add a second Gaussian filter on J^y (paper
    Eq. 44): exp[−(F_c/ω)²(J^y)²] |J,0⟩ₓ.  At F_c/ω = N^{−1/2} this is the z-polarized GHZ-like cat of Eq. 45,
    (|J,J⟩_z + (−1)^J |J,−J⟩_z)/√2."""
    sp = collective_spin(N)
    J = sp["J"]
    k = int(np.argmin(np.abs(sp["x_eigenvalues"])))
    psi = sp["x_basis"][:, k].astype(complex)
    lam, vec = np.linalg.eigh(sp["Jy"])
    filt = vec @ np.diag(np.exp(-(float(F_c_over_omega) ** 2) * lam**2)) @ vec.conj().T
    out = filt @ psi
    out = out / max(np.linalg.norm(out), 1e-300)
    ghz = np.zeros(N + 1, complex)
    ghz[0] = 1.0                      # |J, +J>_z  (m_z ordered from +J down)
    ghz[-1] = (-1.0) ** J
    ghz = ghz / np.linalg.norm(ghz)
    pz = np.abs(out) ** 2
    return {"state": out, "ghz_fidelity": float(abs(np.vdot(ghz, out)) ** 2),
            "z_extremal_weight": float(pz[0] + pz[-1]), "m_z": sp["m_z"],
            "populations_z": pz, "F_c_over_omega": float(F_c_over_omega)}


__all__ = ["collective_spin", "effective_field_strength", "quantum_fisher_information", "tc_unconditional_density_matrix", "heralded_matter_state", "janszky_nodes",
           "preparation_time", "resolution_crossover_time", "stroboscopic_cat_state", "tc_dicke_overlap",
           "tc_heralded_coefficients", "tc_qfi", "tc_success_probability", "tc_unconditional_qfi",
           "tc_weighted_qfi_scaling", "unconditional_matter_state"]
