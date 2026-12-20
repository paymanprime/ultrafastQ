# SPDX-License-Identifier: MIT
"""Confidence regions by enlargement of a high-weight region (Christandl & Renner, 'Reliable quantum state
tomography', Phys. Rev. Lett. 109, 120403 (2012); arXiv:1108.5329).

Blume-Kohout's likelihood-ratio regions, already in :mod:`ultrafastq.expdata.confidence_regions`, are credible or
nearly minimax but their coverage is guaranteed only on average.  Christandl and Renner give a construction whose
coverage is guaranteed for every state.  From the data B_n on n systems form the estimate density
μ(ρ) ∝ tr(ρ^{⊗n}B_n) with respect to the Hilbert–Schmidt measure; choose a region Γ of weight

    μ(Γ) ≥ 1 − ε/(2c),

and enlarge it by δ in purified distance, Γ^δ = {σ : ∃ρ ∈ Γ with P(ρ, σ) ≤ δ}, P = √(1 − F²), with

    δ² = (2/n) [ln(2/ε) + 2 ln c].

Then Γ^δ is a confidence region at level 1 − ε.  The polynomial factor c counts the parameters of the state; the
module takes the larger of its two published forms, (n + 1)^{d²−1} and the binomial C(2n + d² − 1, d² − 1), so that
the enlargement is never smaller than the published one.  For n = 55 677 two-qubit measurements at ε = 5% this
gives δ ≈ 0.11, the value quoted when the construction is applied to superconducting qubits (Faist & Renner,
Phys. Rev. Lett. 117, 010404 (2016)).  :func:`enlargement_heuristic`, δ² = (2/n)[ln(1/ε) + (d² − 1) ln(n + 1)], is
smaller and carries no guarantee; it is kept only for comparison."""

from __future__ import annotations

import numpy as np


def as_density_matrix(state) -> np.ndarray:
    """Accept either a qubit Bloch vector, as the library's samplers produce, or a density matrix."""
    a = np.asarray(state)
    if a.ndim == 1 and a.size == 3:
        v = np.asarray(a, float)
        return 0.5 * (np.eye(2, dtype=complex) + v[0] * np.array([[0, 1], [1, 0]], complex)
                      + v[1] * np.array([[0, -1j], [1j, 0]], complex) + v[2] * np.array([[1, 0], [0, -1]], complex))
    return np.asarray(a, complex)


def _psd_root(rho: np.ndarray) -> np.ndarray:
    """The square root of a positive semidefinite matrix through its eigenvalues; those below round-off of the largest
    (the null space of a pure or rank-deficient state) are zero."""
    w, v = np.linalg.eigh(0.5 * (rho + rho.conj().T))
    w = np.where(w > w.shape[0] * np.finfo(float).eps * max(float(w.max()), 0.0), w, 0.0)
    return np.asarray((v * np.sqrt(w)) @ v.conj().T)


def fidelity(rho: np.ndarray, sigma: np.ndarray) -> float:
    """Uhlmann fidelity F(ρ, σ) = tr|√ρ√σ|: the sum of the singular values of √ρ√σ, with the roots through the
    eigenvalues of the two Hermitian matrices (accurate also for pure and rank-deficient states, where the square root
    of a general matrix is ill-conditioned)."""
    r = as_density_matrix(rho)
    s = as_density_matrix(sigma)
    return float(np.sum(np.linalg.svd(_psd_root(r) @ _psd_root(s), compute_uv=False)))


def purified_distance(rho: np.ndarray, sigma: np.ndarray) -> float:
    """P(ρ, σ) = √(1 − F²), the metric the reference's enlargement is measured in."""
    f = min(max(fidelity(rho, sigma), 0.0), 1.0)
    return float(np.sqrt(max(1.0 - f**2, 0.0)))


def qubit_fidelity(rho, sigma) -> float:
    """Closed form for qubits, F = √(tr(ρσ) + 2√(det ρ det σ)) — the route that needs no matrix square roots."""
    r, s_ = as_density_matrix(rho), as_density_matrix(sigma)
    val = float(np.real(np.trace(r @ s_)) + 2 * np.sqrt(max(np.real(np.linalg.det(r)) * np.real(np.linalg.det(s_)), 0.0)))
    return float(np.sqrt(max(val, 0.0)))


def polynomial_factor(n_shots: int, dim: int) -> float:
    """c(n, d): the larger of (n + 1)^{d²−1} and C(2n + d² − 1, d² − 1), returned as its natural logarithm."""
    from scipy.special import gammaln
    n, k = float(n_shots), int(dim) ** 2 - 1
    power = k * np.log(n + 1)
    binom = gammaln(2 * n + k + 1) - gammaln(k + 1) - gammaln(2 * n + 1)
    return float(max(power, binom))


def region_weight(n_shots: int, dim: int, epsilon: float = 0.01) -> float:
    """Weight 1 − ε/(2c) the region Γ must carry under the estimate density before it is enlarged."""
    return float(1.0 - float(epsilon) / 2.0 * np.exp(-polynomial_factor(n_shots, dim)))


def enlargement(n_shots: int, dim: int, epsilon: float = 0.01) -> float:
    """δ = √((2/n)[ln(2/ε) + 2 ln c]): the enlargement of the published construction for confidence 1 − ε."""
    n, e = float(n_shots), float(epsilon)
    return float(np.sqrt(2 * (np.log(2 / e) + 2 * polynomial_factor(n_shots, dim)) / n))


def enlargement_heuristic(n_shots: int, dim: int, epsilon: float = 0.01) -> float:
    """δ = √(2[ln(1/ε) + (d²−1)ln(n+1)]/n): a smaller variant without a coverage guarantee, for comparison."""
    n, d, e = float(n_shots), int(dim), float(epsilon)
    return float(np.sqrt(2 * (np.log(1 / e) + (d**2 - 1) * np.log(n + 1)) / n))


def confidence_level(delta: float, n_shots: int, dim: int) -> float:
    """The confidence 1 − ε an enlargement δ buys, the inverse of :func:`enlargement`: ε = 2c² e^{−nδ²/2}."""
    n = float(n_shots)
    log_eps = np.log(2.0) + 2 * polynomial_factor(n_shots, dim) - n * float(delta) ** 2 / 2
    return float(1.0 - min(float(np.exp(log_eps)), 1.0))


def shots_for_enlargement(delta: float, dim: int, epsilon: float = 0.01, *, hi: float = 1e12) -> float:
    """Shots needed so that the enlargement is at most δ at confidence 1 − ε."""
    from scipy.optimize import brentq
    lo = 2.0

    def f(n):
        return enlargement(n, dim, epsilon) - float(delta)
    if f(lo) < 0:
        return lo
    return float(brentq(f, lo, hi))


def enlarge_qubit_region(region: np.ndarray, delta: float, *, candidates: np.ndarray | None = None,
                         n_candidates: int = 4000, seed: int = 0) -> dict:
    """Grow a set of qubit states by δ in purified distance, reporting which candidates enter and by how much the
    Bloch-space radius grows."""
    from .confidence_regions import sample_qubit_states
    reg = np.array([as_density_matrix(r) for r in np.asarray(region)])
    raw = sample_qubit_states(int(n_candidates), seed=int(seed)) if candidates is None else np.asarray(candidates)
    cand = np.array([as_density_matrix(c) for c in raw])
    inside = np.zeros(cand.shape[0], bool)
    for i, sig in enumerate(cand):
        for rho in reg:
            if purified_distance(rho, sig) <= float(delta):
                inside[i] = True
                break

    def radius(states):
        if states.size == 0:
            return 0.0
        v = np.array([[2 * np.real(s[0, 1]), -2 * np.imag(s[0, 1]), np.real(s[0, 0] - s[1, 1])] for s in states])
        centre = v.mean(axis=0)
        return float(np.max(np.linalg.norm(v - centre, axis=1)))
    return {"states": cand[inside], "fraction": float(inside.mean()), "radius_before": radius(reg),
            "radius_after": radius(cand[inside]), "delta": float(delta)}


def coverage_simulation(rho_true, povms, *, shots: int = 200, n_trials: int = 200, alpha: float = 0.9,
                        epsilon: float = 0.05, dim: int = 2, n_states: int = 400, seed: int = 0,
                        base: str = "cr") -> dict:
    """Simulated qubit tomography measuring what the construction delivers.  With ``base="cr"`` the region is the
    published one: the highest-density set carrying weight 1 − ε/(2c) under the estimate density, computed exactly on a
    grid over the Bloch ball (:func:`exact_qubit_region`), enlarged by δ in purified distance.  With ``base="mle"``
    it is the δ-ball around the maximum-likelihood state alone, and with ``base="region"`` the likelihood-ratio
    region of :mod:`confidence_regions` grown by δ; neither is covered by the theorem."""
    from scipy.stats import chi2

    from .confidence_regions import likelihood_ratio_region
    rng = np.random.default_rng(int(seed))
    povms = [np.asarray(p, complex) for p in povms]
    target = as_density_matrix(rho_true)
    probs = np.array([float(np.real(np.trace(target @ p))) for p in povms])
    probs = np.clip(probs, 1e-12, None)
    delta = enlargement(shots, dim, epsilon)
    weight = region_weight(shots, dim, epsilon)
    radius_sigmas = float(np.sqrt(chi2.isf(max(1 - weight, 1e-300), 3)))
    paulis = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]], complex), np.array([[1, 0], [0, -1]], complex)]
    plain = enlarged = 0
    sizes: list = []
    v_true = np.array([float(np.real(np.trace(target @ s_))) for s_ in paulis])
    for _ in range(int(n_trials)):
        counts = rng.multinomial(int(shots), probs / probs.sum())
        reg = likelihood_ratio_region(counts, povms, alpha=alpha, n_samples=int(n_states),
                                      seed=int(rng.integers(1 << 30)))
        sizes.append(float(reg["volume_fraction"]))
        if callable(reg.get("contains")):
            plain += int(bool(reg["contains"](target)))
        if base == "cr":
            # the published construction with the region weight computed exactly (not in the Laplace approximation)
            ex = exact_qubit_region(counts, povms, epsilon=epsilon, n_grid=81)
            dmin = float(np.min(_qubit_purified_distance(ex["points"], v_true))) if ex["cells"] else float("inf")
        elif base == "mle":
            dmin = purified_distance(target, reg["mle"])
        else:
            members = np.asarray(reg["bloch"])[np.asarray(reg["inside"]).astype(bool)]
            if members.size == 0:
                continue
            dmin = min(purified_distance(target, m) for m in members)
        if dmin <= delta:
            enlarged += 1
    return {"delta": float(delta), "claimed_confidence": 1 - float(epsilon), "base": base,
            "region_weight": weight, "region_radius_sigmas": radius_sigmas,
            "enlarged_coverage": enlarged / float(n_trials), "plain_coverage": plain / float(n_trials),
            "region_volume_fraction": float(np.mean(sizes)) if sizes else float("nan"),
            "shots": int(shots), "trials": int(n_trials)}


def evaluation_cost(dim: int, n_shots: int, *, n_grid: int = 4000) -> dict:
    """What the guarantee costs to evaluate: the state space has d² − 1 parameters, the likelihood must be evaluated
    on each sampled state, and the enlargement adds a purified-distance test against the region for every candidate."""
    params = int(dim) ** 2 - 1
    return {"parameters": params, "likelihood_evaluations": int(n_grid),
            "distance_evaluations": int(n_grid) * int(n_grid // 10),
            "polynomial_factor": float((n_shots + 1) ** params),
            "log_polynomial_factor": float(params * np.log(n_shots + 1))}


__all__ = ["as_density_matrix", "confidence_level", "qubit_fidelity", "coverage_simulation", "enlarge_qubit_region", "enlargement", "evaluation_cost",
           "fidelity", "purified_distance", "shots_for_enlargement"]


# ---------------------------------------------------------------------------------------------------------------------
# Exact region weight for a qubit, and a distribution-free coverage bound for any dimension
# ---------------------------------------------------------------------------------------------------------------------

def pauli_six_povm() -> list:
    """The six-outcome Pauli measurement of a qubit, (1 +- sigma_a)/6 for a = x, y, z, in the order x+, x-, y+, y-, z+, z-."""
    sig = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]], complex), np.array([[1, 0], [0, -1]], complex)]
    return [(np.eye(2) + sgn * s_) / 6.0 for s_ in sig for sgn in (1.0, -1.0)]


def pauli_product_povm(n_qubits: int = 2) -> list:
    """Product Pauli measurements on n qubits: every one of the 3^n settings with probability 3^-n, all 2^n outcomes."""
    import itertools
    sig = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]], complex), np.array([[1, 0], [0, -1]], complex)]
    one = []
    for s_ in sig:
        vals, vecs = np.linalg.eigh(s_)
        one.append([np.outer(vecs[:, k], vecs[:, k].conj()) for k in range(2)])
    povm = []
    for setting in itertools.product(range(3), repeat=int(n_qubits)):
        for outcome in itertools.product(range(2), repeat=int(n_qubits)):
            op = np.array([[1.0 + 0j]])
            for a, o in zip(setting, outcome):
                op = np.kron(op, one[a][o])
            povm.append(op / 3.0 ** int(n_qubits))
    return povm


def _bloch(rho) -> np.ndarray:
    r = as_density_matrix(rho)
    return np.array([2 * float(np.real(r[0, 1])), -2 * float(np.imag(r[0, 1])), float(np.real(r[0, 0] - r[1, 1]))])


def _qubit_purified_distance(u: np.ndarray, v) -> np.ndarray:
    """Purified distance between Bloch vectors u (rows) and v: F^2 = [1 + u.v + sqrt((1-|u|^2)(1-|v|^2))]/2."""
    u = np.atleast_2d(u)
    v = np.asarray(v, float)
    f2 = 0.5 * (1 + u @ v + np.sqrt(np.clip(1 - np.sum(u**2, axis=1), 0, None) * max(1 - float(v @ v), 0.0)))
    return np.sqrt(np.clip(1 - f2, 0.0, None))


def exact_qubit_region(counts, povms=None, *, epsilon: float = 0.05, n_grid: int = 121, log_drop: float = 40.0,
                       coarse: int = 81) -> dict:
    """The region of the published construction for a qubit, with its weight computed exactly rather than in the
    Laplace approximation.

    For effects E_k = a_k 1 + b_k . sigma the outcome probabilities are p_k(v) = a_k + b_k . v (default: the six-outcome
    Pauli POVM), and the estimate density is mu(v) ~ prod_k p_k(v)^{n_k} on the Bloch ball, where the Hilbert-Schmidt
    measure is uniform.  A coarse grid over the ball locates the box where the log-likelihood lies within ``log_drop`` of
    its maximum (the neglected mass is below e^-log_drop relative); a fine grid over that box gives the density, and
    the region is the set of highest density whose complement carries at most eta = epsilon/(2c).  Also returned: the
    exact mass outside the Laplace ellipsoid of the same nominal weight, over eta (above one: the Laplace region is too
    small for the guarantee)."""
    from scipy.stats import chi2
    sig = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]], complex), np.array([[1, 0], [0, -1]], complex)]
    povms = pauli_six_povm() if povms is None else [np.asarray(e, complex) for e in povms]
    a = np.array([0.5 * float(np.real(np.trace(e))) for e in povms])
    b = np.array([[0.5 * float(np.real(np.trace(e @ s_))) for s_ in sig] for e in povms])
    counts = np.asarray(counts, float).ravel()
    n = int(round(counts.sum()))
    eta = float(epsilon) / 2.0 * np.exp(-polynomial_factor(n, 2))

    def loglik(X, Y, Z):
        p = a[:, None] + b[:, 0:1] * X.ravel()[None, :] + b[:, 1:2] * Y.ravel()[None, :] + b[:, 2:3] * Z.ravel()[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            ll = np.sum(np.where(counts[:, None] > 0, counts[:, None] * np.log(np.clip(p, 1e-300, None)), 0.0), axis=0)
        return ll.reshape(X.shape)
    g = np.linspace(-1, 1, int(coarse))
    Xc, Yc, Zc = np.meshgrid(g, g, g, indexing="ij")
    ballc = Xc**2 + Yc**2 + Zc**2 <= 1.0
    llc = np.where(ballc, loglik(Xc, Yc, Zc), -np.inf)
    hot = llc >= llc.max() - float(log_drop) - 5.0
    step = g[1] - g[0]
    lo = [max(-1.0, float(C[hot].min()) - 2 * step) for C in (Xc, Yc, Zc)]
    hi = [min(1.0, float(C[hot].max()) + 2 * step) for C in (Xc, Yc, Zc)]
    axes = []
    for lo_, hi_ in zip(lo, hi):
        edges = np.linspace(lo_, hi_, int(n_grid) + 1)
        axes.append(0.5 * (edges[1:] + edges[:-1]))
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    ball = X**2 + Y**2 + Z**2 <= 1.0
    ll = np.where(ball, loglik(X, Y, Z), -np.inf)
    w = np.where(ball, np.exp(ll - ll[ball].max()), 0.0)
    w /= w.sum()
    order = np.argsort(w, axis=None)
    tail = np.cumsum(w.ravel()[order])
    n_out = int(np.searchsorted(tail, eta, side="right"))
    region = np.zeros(w.size, bool)
    region[order[n_out:]] = True
    region = region.reshape(w.shape) & ball
    weight = float(1.0 - (tail[n_out - 1] if n_out > 0 else 0.0))
    # Laplace ellipsoid: the observed Fisher information at the density maximum
    k = int(np.argmax(np.where(ball, ll, -np.inf)))
    vmax = np.array([X.ravel()[k], Y.ravel()[k], Z.ravel()[k]])
    pk = np.clip(a + b @ vmax, 1e-12, None)
    fisher = (b * (counts / pk**2)[:, None]).T @ b
    d = np.stack([X - vmax[0], Y - vmax[1], Z - vmax[2]], axis=-1)
    q = np.einsum("...i,ij,...j->...", d, fisher, d)
    r2 = float(chi2.isf(max(eta, 1e-300), 3))
    laplace_out = float(w[(q > r2) & ball].sum())
    return {"region": region, "axes": axes, "weight": weight, "eta": eta, "n_shots": n, "cells": int(region.sum()),
            "laplace_tail": laplace_out, "laplace_tail_over_eta": laplace_out / eta,
            "points": np.stack([X[region], Y[region], Z[region]], axis=1)}


def coverage_exact_qubit(rho_true, povms=None, *, shots: int = 600, n_trials: int = 100, epsilon: float = 0.05,
                         seed: int = 0, n_grid: int = 101) -> dict:
    """Coverage of the published construction for a qubit with the region weight computed exactly
    (:func:`exact_qubit_region`): the fraction of trials whose enlarged region contains the true state, the fraction whose
    unenlarged region already does, and the largest ratio of the Laplace ellipsoid's true tail to the nominal one."""
    rng = np.random.default_rng(int(seed))
    v = _bloch(rho_true)
    povms = pauli_six_povm() if povms is None else [np.asarray(e, complex) for e in povms]
    target = as_density_matrix(rho_true)
    probs = np.clip(np.array([float(np.real(np.trace(target @ e))) for e in povms]), 0.0, None)
    delta = enlargement(shots, 2, epsilon)
    covered = inside = 0
    lap, dmins = [], []
    for _ in range(int(n_trials)):
        c = rng.multinomial(int(shots), probs / probs.sum())
        reg = exact_qubit_region(c, povms, epsilon=epsilon, n_grid=n_grid)
        d = float(np.min(_qubit_purified_distance(reg["points"], v))) if reg["cells"] else float("inf")
        dmins.append(d)
        covered += int(d <= delta)
        spacing = max(float(a[1] - a[0]) for a in reg["axes"])
        inside += int(float(np.min(np.linalg.norm(reg["points"] - v, axis=1))) <= spacing)
        lap.append(reg["laplace_tail_over_eta"])
    return {"shots": int(shots), "trials": int(n_trials), "delta": float(delta), "claimed_confidence": 1 - float(epsilon),
            "enlarged_coverage": covered / float(n_trials), "region_coverage": inside / float(n_trials),
            "max_distance_to_region": float(np.max(dmins)), "laplace_tail_over_eta_max": float(np.max(lap)),
            "laplace_tail_over_eta_median": float(np.median(lap))}


def coverage_mle_bound(rho_true, povms, *, shots: int = 900, n_trials: int = 100, epsilon: float = 0.05, seed: int = 0,
                       iterations: int = 400) -> dict:
    """A distribution-free lower bound on the coverage of the published construction in any dimension: the region of
    highest estimate density contains the maximum-likelihood state (the Hilbert-Schmidt measure is flat), so its
    delta-enlargement covers the true state whenever the purified distance from the true to the maximum-likelihood
    state is at most delta.  The fraction of such trials bounds the coverage from below without the region weight."""
    from .confidence_regions import mle_state
    rng = np.random.default_rng(int(seed))
    target = as_density_matrix(rho_true)
    dim = target.shape[0]
    povms = [np.asarray(p, complex) for p in povms]
    probs = np.clip(np.array([float(np.real(np.trace(target @ p))) for p in povms]), 0.0, None)
    delta = enlargement(shots, dim, epsilon)
    dist = []
    for _ in range(int(n_trials)):
        c = rng.multinomial(int(shots), probs / probs.sum())
        est = as_density_matrix(mle_state(c, povms, iterations=int(iterations))["rho"])
        dist.append(purified_distance(target, est))
    dist = np.array(dist)
    return {"dim": int(dim), "shots": int(shots), "trials": int(n_trials), "delta": float(delta),
            "claimed_confidence": 1 - float(epsilon), "coverage_lower_bound": float(np.mean(dist <= delta)),
            "median_distance": float(np.median(dist)), "max_distance": float(np.max(dist))}
