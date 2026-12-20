# SPDX-License-Identifier: MIT
"""Likelihood-ratio confidence regions for quantum tomography (Blume-Kohout, arXiv:1202.5270).

A point estimate has probability zero of being right, so a tomographic claim only means something as a *region*.
This module builds likelihood-ratio (LR) regions, which are the smallest regions with a given coverage:

    L(ρ) = Pr(D|ρ),   λ(ρ) = −2 log[L(ρ)/max_{ρ'} L(ρ')],   R̂_α(D) = {ρ : λ(ρ) < λ_α}.

Two results from the paper are carried here.  *Optimality*: the minimum-average-volume confidence region is the
probability-ratio region Pr(D|ρ)/Pr(D) ≥ r_α(ρ) for whatever averaging measure one picks, and it is optimal for
*any* volume measure; choosing the least-favourable-prior ansatz Pr(D) ∝ max_ρ Pr(D|ρ) turns that ratio into the
likelihood ratio, which is why LR regions are nearly minimax (:func:`probability_ratio_statistic`).  *The
threshold*: for Gaussian data λ would be χ²_k with k the number of linearly independent measured observables
(k = d² − 1 for an informationally complete set), but tomographic data are multinomial, so the χ² threshold holds
only on average and can under-cover for particular states.  The paper's bound

    F(λ_α) ≤ F_{χ²_k}(λ_α) + e^{−λ_α/2} [ (1 + √(3eλ_α)/π)^k − (√(3eλ_α)/π)^k ]

is valid for independent measurements on identically prepared copies, and solving F(λ_α) = 1 − α for it gives a
threshold that guarantees coverage at the cost of a slightly larger region (:func:`robust_threshold` against
:func:`chi2_threshold`).  :func:`coverage_simulation` checks both by simulation, which is how the difference shows
up: the χ² regions sit near the nominal level and dip below it for states near the boundary of the state space,
while the robust regions stay above it.

Two further points the paper makes and this module keeps visible.  LR regions contain only physical states by
construction, whereas the error ellipsoid of a point estimate leaks outside the state space whenever the state is
near the boundary (:func:`ellipsoid_leakage`), and standard errors of *biased* estimators — which every positive
tomographic estimator is — do not describe uncertainty at all.

The rigorous alternative of Christandl and Renner (Phys. Rev. Lett. 109, 120403; arXiv:1108.5329) extends
credibility regions for a symmetric prior instead; it is proved rather than asymptotic, but the regions are much
larger, and it is not implemented here (see `benchmarks.watchlist`)."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2

# ------------------------------------------------------------------ likelihood

def povm_probabilities(rho: np.ndarray, povms: Sequence[np.ndarray]) -> np.ndarray:
    """Outcome probabilities Tr(E_i ρ) of a POVM, clipped away from zero for the logarithm."""
    p = np.array([float(np.real(np.trace(np.asarray(E) @ np.asarray(rho)))) for E in povms])
    return np.clip(p, 1e-300, None)


def log_likelihood(counts: Sequence[float], rho: np.ndarray, povms: Sequence[np.ndarray]) -> float:
    """log L(ρ) = Σ_i n_i log Tr(E_i ρ) (the multinomial coefficient cancels in every ratio used here)."""
    return float(np.dot(np.asarray(counts, float), np.log(povm_probabilities(rho, povms))))


def mle_state(counts: Sequence[float], povms: Sequence[np.ndarray], *, iterations: int = 400,
              tol: float = 1e-12) -> dict:
    """Maximum-likelihood state by the RρR iteration: ρ ← N[R ρ R] with R = Σ_i (n_i/p_i) E_i, projected to unit
    trace at each step.  Returns the estimate, its log-likelihood and the iteration diagnostics."""
    n = np.asarray(counts, float)
    E = [np.asarray(e, complex) for e in povms]
    d = E[0].shape[0]
    rho = np.eye(d, dtype=complex) / d
    prev = -np.inf
    for it in range(int(iterations)):
        p = povm_probabilities(rho, E)
        R = sum((n[i] / p[i]) * E[i] for i in range(len(E)))
        rho = R @ rho @ R
        rho = rho / np.trace(rho)
        rho = 0.5 * (rho + rho.conj().T)
        ll = log_likelihood(n, rho, E)
        if abs(ll - prev) < tol:
            break
        prev = ll
    return {"rho": rho, "log_likelihood": float(log_likelihood(n, rho, E)), "iterations": it + 1,
            "eigenvalues": np.linalg.eigvalsh(rho)}


def loglikelihood_ratio(rho: np.ndarray, counts: Sequence[float], povms: Sequence[np.ndarray], *,
                        max_log_likelihood: Optional[float] = None) -> float:
    """λ(ρ) = −2[log L(ρ) − log L_max] (paper Definition 1); zero at the maximum-likelihood state."""
    lmax = max_log_likelihood if max_log_likelihood is not None else mle_state(counts, povms)["log_likelihood"]
    return float(-2.0 * (log_likelihood(counts, rho, povms) - lmax))


def multinomial_deviance(counts: Sequence[float], rho: np.ndarray, povms: Sequence[np.ndarray]) -> float:
    """2 Σ_i n_i log(f_i / p_i(ρ)) with f the observed frequencies: the log-likelihood ratio against the *saturated*
    model.  It coincides with :func:`loglikelihood_ratio` whenever the observed frequencies are themselves
    reproducible by a state, and is an upper bound otherwise."""
    n = np.asarray(counts, float)
    f = n / max(n.sum(), 1e-300)
    p = povm_probabilities(rho, povms)
    mask = n > 0
    return float(2.0 * np.sum(n[mask] * np.log(f[mask] / p[mask])))


def probability_ratio_statistic(counts: Sequence[float], rho: np.ndarray, povms: Sequence[np.ndarray], *,
                                evidence: Optional[float] = None) -> dict:
    """r(D; ρ) = Pr(D|ρ)/Pr(D) (paper Eq. 7).  With the least-favourable ansatz Pr(D) ∝ max_ρ Pr(D|ρ) (Eq. 9) it
    becomes exactly the likelihood ratio Λ = e^{−λ/2}, which is the sense in which LR regions are nearly minimax."""
    ll = log_likelihood(counts, rho, povms)
    log_ev = evidence if evidence is not None else mle_state(counts, povms)["log_likelihood"]
    return {"log_ratio": float(ll - log_ev), "ratio": float(np.exp(ll - log_ev)),
            "equals_likelihood_ratio": evidence is None}


# ------------------------------------------------------------------ thresholds

def chi2_threshold(k: int, alpha: float = 0.9) -> float:
    """λ_α from the Gaussian ansatz: the χ²_k value with upper-tail mass 1 − α (paper Eq. 12).  Correct on average,
    but tomographic data are multinomial, so it can under-cover for particular states."""
    return float(chi2.isf(1.0 - float(alpha), int(k)))


def ccdf_bound(lam: float, k: int) -> float:
    """Upper bound on Pr(λ(ρ) > λ_α) for independent measurements on identically prepared copies (paper Eq. 14)."""
    lam = float(lam)
    x = np.sqrt(3.0 * np.e * lam) / np.pi
    bracket = (1.0 + x) ** int(k) - x ** int(k)
    return float(chi2.sf(lam, int(k)) + np.exp(-lam / 2.0) * bracket)


def ccdf_bound_asymptote(lam: float, k: int) -> float:
    """The λ → ∞ form of the bound, F_{χ²_k} + e^{−λ/2} k √λ^{k−1} (paper Eq. 14, second line); it drops the factor
    (3e/π²)^{(k−1)/2} of the exact bracket, so the two differ by that constant at large λ."""
    return float(chi2.sf(lam, int(k)) + np.exp(-float(lam) / 2.0) * int(k) * np.sqrt(float(lam)) ** (int(k) - 1))


def robust_threshold(k: int, alpha: float = 0.9, *, hi: float = 1e4) -> float:
    """λ_α solving the paper's bound F(λ_α) = 1 − α: guarantees coverage at least α for every state, at the cost of
    a slightly larger region than the χ² threshold."""
    target = 1.0 - float(alpha)
    lo = chi2_threshold(k, alpha)
    while ccdf_bound(hi, k) > target and hi < 1e8:
        hi *= 2.0
    return float(brentq(lambda x: ccdf_bound(x, k) - target, lo, hi, xtol=1e-10))


def degrees_of_freedom(dim: int, *, informationally_complete: bool = True, n_observables: Optional[int] = None) -> int:
    """k, the number of linearly independent observables measured: d² − 1 for an informationally complete set."""
    return int(n_observables) if n_observables is not None else int(dim) ** 2 - 1


# ------------------------------------------------------------------ the region

def _bloch_to_rho(v: np.ndarray) -> np.ndarray:
    sx = np.array([[0, 1], [1, 0]], complex)
    sy = np.array([[0, -1j], [1j, 0]], complex)
    sz = np.array([[1, 0], [0, -1]], complex)
    return 0.5 * (np.eye(2, dtype=complex) + v[0] * sx + v[1] * sy + v[2] * sz)


def sample_qubit_states(n: int, seed: int = 0) -> np.ndarray:
    """Bloch vectors drawn uniformly from the Bloch ball (the Hilbert--Schmidt measure for a qubit)."""
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(int(n), 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    r = rng.random(int(n)) ** (1.0 / 3.0)
    return u * r[:, None]


def likelihood_ratio_region(counts: Sequence[float], povms: Sequence[np.ndarray], *, alpha: float = 0.9,
                            threshold: str = "robust", k: Optional[int] = None, n_samples: int = 4000,
                            seed: int = 0) -> dict:
    """The LR region for qubit data, sampled on the Bloch ball: returns the threshold, the membership test, the
    sampled members and the region's size (volume fraction of the ball and greatest Bloch distance from the
    maximum-likelihood state)."""
    E = [np.asarray(e, complex) for e in povms]
    d = E[0].shape[0]
    kk = degrees_of_freedom(d) if k is None else int(k)
    lam_a = robust_threshold(kk, alpha) if threshold == "robust" else chi2_threshold(kk, alpha)
    mle = mle_state(counts, E)
    lmax = mle["log_likelihood"]
    v = sample_qubit_states(n_samples, seed)
    lam = np.array([loglikelihood_ratio(_bloch_to_rho(vi), counts, E, max_log_likelihood=lmax) for vi in v])
    inside = lam < lam_a
    mle_bloch = np.array([np.real(np.trace(mle["rho"] @ s)) for s in
                          (np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]], complex),
                           np.array([[1, 0], [0, -1]], complex))])
    dist = np.linalg.norm(v[inside] - mle_bloch, axis=1) if inside.any() else np.array([0.0])

    def contains(rho: np.ndarray) -> bool:
        return bool(loglikelihood_ratio(rho, counts, E, max_log_likelihood=lmax) < lam_a)

    return {"threshold": lam_a, "k": kk, "alpha": float(alpha), "mle": mle["rho"], "mle_bloch": mle_bloch,
            "bloch": v, "lambda": lam, "inside": inside, "contains": contains,
            "volume_fraction": float(inside.mean()), "max_bloch_distance": float(dist.max()),
            "all_members_physical": True}


def coverage_simulation(rho_true: np.ndarray, povms: Sequence[np.ndarray], *, shots: int = 60, n_trials: int = 400,
                        alpha: float = 0.9, threshold: str = "robust", k: Optional[int] = None,
                        seed: int = 0) -> dict:
    """Empirical coverage: draw multinomial datasets from the true state, build the region for each and record how
    often λ(ρ_true) < λ_α.  The robust threshold should stay at or above the nominal level; the χ² threshold sits
    near it and dips below for states close to the boundary of the state space."""
    E = [np.asarray(e, complex) for e in povms]
    d = E[0].shape[0]
    kk = degrees_of_freedom(d) if k is None else int(k)
    lam_a = robust_threshold(kk, alpha) if threshold == "robust" else chi2_threshold(kk, alpha)
    p = povm_probabilities(np.asarray(rho_true, complex), E)
    p = p / p.sum()
    rng = np.random.default_rng(seed)
    hits = 0
    lams = np.empty(int(n_trials))
    for t in range(int(n_trials)):
        counts = rng.multinomial(int(shots), p)
        lams[t] = loglikelihood_ratio(rho_true, counts, E)
        hits += int(lams[t] < lam_a)
    cov = hits / float(n_trials)
    return {"coverage": cov, "nominal": float(alpha), "threshold": lam_a, "lambda_samples": lams,
            "standard_error": float(np.sqrt(max(cov * (1 - cov), 1e-12) / n_trials)), "shots": int(shots)}


def ellipsoid_leakage(rho_true: np.ndarray, sigma: float, *, alpha: float = 0.9, n_samples: int = 20000,
                      seed: int = 0) -> dict:
    """Fraction of a Gaussian error ellipsoid (the naive error bars of a point estimate, isotropic with standard
    deviation ``sigma`` in Bloch space) that lies outside the state space.  Near the boundary the ellipsoid leaks
    into unphysical territory, which is one of the failures LR regions do not share."""
    v0 = np.array([np.real(np.trace(np.asarray(rho_true) @ s)) for s in
                   (np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]], complex),
                    np.array([[1, 0], [0, -1]], complex))])
    radius = float(np.sqrt(chi2.isf(1.0 - float(alpha), 3))) * float(sigma)
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(int(n_samples), 3))
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    pts = v0 + u * (rng.random(int(n_samples)) ** (1 / 3))[:, None] * radius
    outside = np.linalg.norm(pts, axis=1) > 1.0
    return {"radius": radius, "unphysical_fraction": float(outside.mean()), "bloch_centre": v0,
            "purity_of_centre": float(np.linalg.norm(v0))}


def pauli_povm(shots_per_basis: Optional[Sequence[float]] = None) -> list:
    """The six-outcome POVM of the three Pauli bases measured equally often (each element weighted by 1/3), the
    standard single-qubit tomographic set; k = 3 degrees of freedom."""
    sx = np.array([[0, 1], [1, 0]], complex)
    sy = np.array([[0, -1j], [1j, 0]], complex)
    sz = np.array([[1, 0], [0, -1]], complex)
    w = np.ones(3) / 3.0 if shots_per_basis is None else np.asarray(shots_per_basis, float) / np.sum(shots_per_basis)
    out = []
    for wi, s in zip(w, (sx, sy, sz)):
        out.append(wi * 0.5 * (np.eye(2, dtype=complex) + s))
        out.append(wi * 0.5 * (np.eye(2, dtype=complex) - s))
    return out


__all__ = ["ccdf_bound", "ccdf_bound_asymptote", "chi2_threshold", "coverage_simulation", "degrees_of_freedom",
           "ellipsoid_leakage", "likelihood_ratio_region", "log_likelihood", "loglikelihood_ratio", "mle_state",
           "multinomial_deviance", "pauli_povm", "povm_probabilities", "probability_ratio_statistic",
           "robust_threshold", "sample_qubit_states"]
